from __future__ import annotations

import copy
import json
import threading
from typing import Any, Callable, Dict, List, Optional

try:
    import litellm
    _SDK_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:
    litellm = None  # type: ignore[assignment]
    _SDK_IMPORT_ERROR = _exc

from .base import LLMEngine, _redact_secrets
from ..models.results.llm import LiteLLMTokenUsage, RemoteLLMModelData
from ..utils.core import format_missing_dependency, is_json_value

__all__ = ["LiteLLMEngine"]

# Serializes the process-wide ``litellm.suppress_debug_info`` toggle around provider lookups.
_PROVIDER_LOOKUP_LOCK = threading.Lock()


class LiteLLMEngine(LLMEngine):
    """
    Provider-agnostic adapter over litellm's ``completion``/``acompletion``.

    No SDK client
    -------------
    ``litellm.completion``/``acompletion`` are module functions, so there is no
    client to hold; a ``litellm.Router`` is not supported (to balance across
    deployments, run a LiteLLM proxy and use ``"litellm_proxy/alias"``).
    ``kwargs`` are per-call litellm settings (``api_key``, ``base_url``,
    ``api_version``, ``timeout``, ``num_retries``, ...) merged into every call
    and kept private.

    Model identity
    --------------
    ``model`` is litellm's own model string (``"openai/gpt-4o-mini"``,
    ``"ollama/llama3"``, ``"litellm_proxy/alias"``). It is a plain mutable attribute, sent
    as ``model=`` on every call, so reassigning it takes effect on the next
    call. The provider reported in model data is derived from it through
    ``litellm.get_llm_provider`` (``"unknown"`` when litellm cannot resolve
    it).

    Runtime parameters
    ------------------
    Keys are litellm's own ``completion`` keyword arguments (``temperature``,
    ``max_tokens``, ``drop_params``, ``reasoning_effort``, ...), forwarded
    verbatim; nothing is set by default. ``drop_params`` is an ordinary
    runtime key: litellm raises ``UnsupportedParamsError`` for a knob the
    target does not support unless ``drop_params=True`` is set. Streaming is
    unsupported.

    Structured-output schema policy
    -------------------------------
    ``output_structure`` is wrapped in a strict ``json_schema``
    ``response_format`` envelope (``strict`` is fixed ``True``) and forwarded
    unmodified; litellm does any per-provider schema transformation and the
    destination provider rejects what it does not accept natively. There is
    no capability gate.
    """

    _RESERVED_RUNTIME_KEYS = frozenset({"model", "messages", "response_format", "stream"})

    def __init__(
        self,
        model: str,
        name: str | None = None,
        description: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        model:
            litellm's own model string (``"openai/gpt-4o-mini"``,
            ``"ollama/llama3"``, ``"litellm_proxy/alias"``).
        name:
            Defaults to the class name.
        description:
            Defaults to ``"LiteLLM provider-agnostic language model engine."``.
        **kwargs:
            Per-call litellm settings merged into every call: ``api_key``,
            ``base_url``, ``api_version``, ``timeout``, ``num_retries``, ...
            Kept private; ``to_config`` leaves out ``api_key``, ``base_url``,
            ``api_base`` and secret-looking ones. The
            engine-owned keys (``model``, ``messages``, ``response_format``,
            ``stream``) are rejected. Credentials belong here,
            not in runtime parameters; ``to_config`` leaves out
            a secret-named runtime parameter.

        1. SDK presence check.
        2. ``client`` in ``kwargs`` raises, as do the engine-owned keys.
        3. Base init, then store the kwargs and model.
        """
        # 1. SDK presence check
        if litellm is None:
            raise ImportError(
                "LiteLLMEngine "
                + format_missing_dependency("litellm", "litellm", _SDK_IMPORT_ERROR)
            ) from _SDK_IMPORT_ERROR

        # 2. A Router (or any client object) is not supported
        if "client" in kwargs:
            raise ValueError("LiteLLMEngine: 'client' is not supported; pass call kwargs.")

        # Engine-owned keys (and unsupported streaming) cannot be call kwargs
        reserved = sorted(set(kwargs) & self._RESERVED_RUNTIME_KEYS)
        if reserved:
            raise ValueError(
                f"LiteLLMEngine: {reserved} are managed by the engine and cannot be "
                "passed as call kwargs (streaming is unsupported)."
            )

        # 4. Base init and state
        super().__init__(
            model=model, name=name,
            description=description or "LiteLLM provider-agnostic language model engine.",
        )
        self._kwargs = dict(kwargs)
        self._provider_cache: tuple[str, str] | None = None

    # ------------------------------------------------------------------ #
    # Provider call
    # ------------------------------------------------------------------ #

    def _call_provider(self, payload: Any) -> Any:
        """Synchronous ``litellm.completion``."""
        return litellm.completion(**payload)

    async def _call_provider_async(self, payload: Any) -> Any:
        """Native async ``litellm.acompletion``."""
        return await litellm.acompletion(**payload)

    # ------------------------------------------------------------------ #
    # Payload construction
    # ------------------------------------------------------------------ #

    def _build_provider_payload(
        self,
        messages: List[Dict[str, Any]],
        output_structure: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        The exact ``completion``/``acompletion`` kwargs, layered so the later
        layer wins.

        1. Per-call ``kwargs``, then the runtime-parameter snapshot over them.
        2. Engine-owned ``model`` and ``messages`` over both.
        3. Structured call: the strict ``json_schema`` ``response_format``
           envelope around the caller's schema, forwarded unmodified (no
           capability gate).
        """
        payload: dict[str, Any] = dict(self._kwargs)
        payload.update(self._runtime_parameters)
        payload.update(
            model=self.model,
            messages=list(messages),
        )
        if output_structure is not None:
            payload.update(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "schema": output_structure,
                        "name": "output_structure",
                        "strict": True,
                    },
                }
            )
        return payload

    # ------------------------------------------------------------------ #
    # Response extraction
    # ------------------------------------------------------------------ #

    def _extract_result(
        self, response: Any, requested_structured: bool
    ) -> str | int | float | bool | list[Any] | dict[str, Any] | None:
        """
        Return the first choice's message content (``""`` if empty); on a
        structured call, its ``json.loads`` value (raw text on a parse failure).
        """
        text = response.choices[0].message.content or ""
        if not requested_structured:
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def _extract_token_usage(self, response: Any) -> LiteLLMTokenUsage | None:
        """
        Map ``response.usage`` (litellm's normalized ``Usage``) to
        ``LiteLLMTokenUsage``. ``total_tokens`` is derived as
        ``input_tokens + generated_tokens``; the prompt and completion detail
        objects are optional. A response with no ``usage`` gives ``None``.
        """
        u = getattr(response, "usage", None)
        if u is None:
            return None
        inp = u.prompt_tokens
        gen = u.completion_tokens

        # litellm's `PromptTokensDetailsWrapper` deletes `cache_creation_tokens`
        # when it is `None`, so read it with `getattr`; `cached_tokens` is
        # always present.
        prompt_details = u.prompt_tokens_details
        cached_tokens = (
            prompt_details.cached_tokens if prompt_details is not None else None
        )
        cache_creation_tokens = (
            getattr(prompt_details, "cache_creation_tokens", None)
            if prompt_details is not None
            else None
        )

        completion_details = u.completion_tokens_details
        reasoning_tokens = (
            completion_details.reasoning_tokens
            if completion_details is not None
            else None
        )

        # Plain subtraction: litellm's `completion_tokens_details.text_tokens`
        # is rarely populated.
        response_tokens = gen - (reasoning_tokens or 0)

        return LiteLLMTokenUsage(
            input_tokens=inp,
            generated_tokens=gen,
            total_tokens=inp + gen,
            response_tokens=response_tokens,
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def _get_model_data(self) -> RemoteLLMModelData:
        """Provider derived from ``model`` by litellm (``"unknown"`` when unresolvable).

        The lookup is cached per ``model`` value; a changed ``model`` recomputes.
        """
        cache = self._provider_cache
        if cache is not None and cache[0] == self.model:
            return RemoteLLMModelData(provider=cache[1], model_name=self.model)
        # litellm prints a "Provider List" banner on failure unless this
        # process-wide flag is on; the lock keeps concurrent lookups from
        # restoring a stale value.
        with _PROVIDER_LOOKUP_LOCK:
            previous = litellm.suppress_debug_info
            litellm.suppress_debug_info = True
            try:
                provider = litellm.get_llm_provider(self.model)[1]
            except Exception:
                provider = "unknown"
            finally:
                litellm.suppress_debug_info = previous
        self._provider_cache = (self.model, provider)
        return RemoteLLMModelData(provider=provider, model_name=self.model)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> Dict[str, Any]:
        """
        The base entry, with the call ``kwargs`` merged under
        ``runtime_parameters`` as they are on a call.

        ``api_key``, ``base_url``, ``api_base`` and anything secret-looking or
        not JSON are left out and named in ``needs``.
        """
        d = super()._to_entry(ref)
        runtime = d["runtime_parameters"]
        needs = d.get("needs", [])
        for key in ("base_url", "api_base"):
            if key in runtime:
                del runtime[key]
                needs.append(f"runtime_parameters.{key}")
        for key, value in self._kwargs.items():
            if value is None or key in self._runtime_parameters:
                continue
            if (
                key not in ("api_key", "base_url", "api_base")
                and is_json_value(value)
                and _redact_secrets(copy.deepcopy({key: value})) == {key: value}
            ):
                runtime[key] = copy.deepcopy(value)
            else:
                needs.append(key)
        if needs:
            d["needs"] = needs
        return d
