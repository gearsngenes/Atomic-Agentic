from __future__ import annotations

import ast
import asyncio
import copy
import keyword
import logging
import math
import sys
import threading
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Iterator, Mapping
from dataclasses import fields
from importlib import metadata
from types import MappingProxyType
from typing import Any

from ..constants.core import HeaderValue, T

logger = logging.getLogger(__name__)

__all__ = [
    "apply_name_filter",
    "best_effort_copy",
    "check_text",
    "check_text_list",
    "dataclass_record_to_dict",
    "find_callable",
    "find_non_data",
    "format_missing_dependency",
    "is_json_value",
    "is_reserved_name",
    "normalize_headers",
    "normalize_name_key",
    "normalize_timeout_seconds",
    "render_value",
    "run_coro_async",
    "run_coro_sync",
    "start_background_loop",
    "stop_background_loop",
    "validate_name",
    "validate_name_filter",
]


def find_callable(function: Callable[..., Any]) -> tuple[str, Any] | None:
    """
    The ``"module:qualname"`` path of ``function`` and the object it leads to.

    The lookup reads modules already imported and imports nothing. A function
    of ``__main__`` is written under the name Python ran it as. Returns
    ``None`` when there is no such path; the caller checks that the object
    found is the one it wants.
    """
    module_name = getattr(function, "__module__", None)
    qualname = getattr(function, "__qualname__", None)
    if not isinstance(module_name, str) or not isinstance(qualname, str):
        return None
    module = sys.modules.get(module_name)
    public_name = module_name
    if module_name in ("__main__", "__mp_main__"):
        public_name = getattr(getattr(module, "__spec__", None), "name", None)
        if public_name is None or public_name.split(".")[-1] == "__main__":
            return None
    if module is None:
        return None
    found: Any = module
    missing = object()
    for part in qualname.split("."):
        found = getattr(found, part, missing)
        if found is missing:
            return None
    return f"{public_name}:{qualname}", found


def is_json_value(value: Any) -> bool:
    """Whether ``value`` comes back from JSON unchanged, types included."""
    if type(value) in (str, int, bool, type(None)):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(is_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and is_json_value(item) for key, item in value.items())
    return False


def render_value(value: Any) -> Any:
    """``ast.unparse`` of an ``ast.expr``; any other value unchanged."""
    return ast.unparse(value) if isinstance(value, ast.expr) else value


_SCALAR_TYPES = frozenset({str, bytes, int, float, bool, complex, type(None)})


def find_non_data(value: Any) -> str | None:
    """
    What keeps ``value`` from being data, as a short phrase; ``None`` if it is data.

    Data is anything but a callable, a class, a coroutine, or an iterator or
    async iterator that is not a collection, also when one sits in a list,
    tuple, set, frozenset or dict. Attributes of other objects are not
    walked. Containers are read through the base type's own methods, so an
    override never runs.
    """
    stack: list[Any] = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if type(item) in _SCALAR_TYPES:  # the bulk of any large payload
            continue
        if isinstance(item, type):
            return f"a class ({item.__name__})"
        kind = type(item).__name__
        if callable(item):
            return f"a function or other callable ({kind})"
        if isinstance(item, Coroutine):
            return "a coroutine"
        if not isinstance(item, Collection):
            if isinstance(item, Iterator):
                return f"a one-shot iterator ({kind}); wrap it in list()"
            if isinstance(item, AsyncIterator):
                return f"an async iterator ({kind})"
        for base in (dict, list, tuple, set, frozenset):
            if isinstance(item, base) and id(item) not in seen:
                seen.add(id(item))  # a self-containing container ends here
                if base is dict:
                    for pair in dict.items(item):
                        stack.extend(pair)
                else:
                    stack.extend(base.__iter__(item))
                break
    return None


def dataclass_record_to_dict(record: Any) -> dict[str, Any]:
    """
    Serialize a dataclass record into a plain dict, tagged with its concrete
    class name.

    Generic leaf serializer for frozen dataclass records across the package
    (e.g. token-usage and model-identity records). Assumes ``record`` is a
    dataclass instance; this is not a validation boundary.
    """
    data = {field.name: getattr(record, field.name) for field in fields(record)}
    return {"type": type(record).__name__, **data}


def format_missing_dependency(
    package: str,
    extra: str,
    cause: BaseException | None = None,
) -> str:
    """
    Text for an optional dependency that cannot be used: absent, or present but
    unimportable. ``package`` is the distribution name (``google-genai``) and
    ``extra`` the atomic-agentic extra that installs it. Callers prefix the
    owning class name; the helper raises nothing.
    """
    hint = f"pip install atomic-agentic[{extra}]"
    try:
        metadata.version(package)
        installed = True
    except metadata.PackageNotFoundError:
        installed = False

    if installed and cause is not None:
        return (
            f"the `{package}` package is installed but could not be imported "
            f"({type(cause).__name__}: {cause}); this atomic-agentic version may "
            f"not support it, see `{hint}` for the supported range."
        )
    return f"requires the `{package}` package; install it with `{hint}`."


def is_reserved_name(name: str) -> bool:
    """
    Whether ``name`` is a reserved ``task_result_`` name.

    The single place the prefix test lives; callers raise their own exception
    types. Pure name rule, so ``ContextVariable`` itself stays name-neutral.
    """
    # Deferred: constants.agents builds a Param, whose door imports this module.
    from ..constants.agents import TASK_RESULT_PREFIX

    return name.startswith(TASK_RESULT_PREFIX)


def validate_name(name: str, what: str = "name") -> str:
    """
    Check ``name`` against the package name rule and return its NFKC form.

    The rule is Python's own: ``name`` must be a valid identifier
    (``str.isidentifier``; Unicode letters are allowed, a leading digit is not)
    and must not be a keyword (``keyword.iskeyword``) or ``__debug__``. Soft
    keywords (``match``, ``case``, ``type``, ``_``) are legal. The name is
    NFKC-normalized, as Python does when it parses an identifier, and the
    normalized form is returned: callers store the return value. NFKC only
    unifies encodings (combining marks, ligatures, fullwidth forms); it never
    transliterates. The name is never stripped, so surrounding whitespace
    raises.

    ``what`` labels the value in messages (``"name"``, ``"parameter name"``).
    A non-``str`` raises ``TypeError``; every other failure raises
    ``ValueError``. Optionality is the caller's: a ``None`` name is a
    ``TypeError`` here.
    """
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string; got {type(name).__name__}.")
    normalized = unicodedata.normalize("NFKC", name)
    if not name.isidentifier() or not normalized.isidentifier():
        raise ValueError(f"{what} must be a valid Python identifier; got {name!r}.")
    if keyword.iskeyword(normalized) or normalized == "__debug__":
        raise ValueError(f"{what} must not be a Python keyword; got {name!r}.")
    return normalized


def normalize_name_key(name: str) -> str:
    """NFKC form of ``name`` for comparing or keying names that need not be identifiers."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a string; got {type(name).__name__}.")
    return unicodedata.normalize("NFKC", name)


def normalize_timeout_seconds(value: Any, param_name: str) -> float:
    """Return ``value`` as a float; it must be a real number (not a bool) above zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{param_name} must be a number.")
    if not value > 0:
        raise ValueError(f"{param_name} must be a positive number.")
    return float(value)


async def _await_value(awaitable: Awaitable[T]) -> T:
    """Await an arbitrary awaitable through a coroutine wrapper."""
    return await awaitable


def run_coro_sync(awaitable: Awaitable[T], loop: asyncio.AbstractEventLoop | None = None) -> T:
    """
    Run an awaitable to completion from synchronous code.

    Contract
    --------
    - If ``loop`` is given, dispatch the awaitable onto it via
      ``asyncio.run_coroutine_threadsafe`` and block the calling thread
      until it completes. Intended for a loop started by
      ``start_background_loop`` and kept alive across multiple calls (e.g.
      the persistent mode of MCPClientHub and A2AClientHub) -- some asyncio-native resources
      (a grpc.aio.Channel in particular) break when reused across
      independently-created event loops, so anything meant to outlive one
      call must always dispatch onto the *same* loop.
    - If ``loop`` is ``None`` (default): if no event loop is running in the
      current thread, run the awaitable with ``asyncio.run(...)``. If one
      is already running, run it inside a temporary event loop on a worker
      thread.
    - Propagate exceptions raised by the awaitable.
    - Return the awaitable's result.

    Notes
    -----
    This helper is intended for sync public APIs that need to bridge into async
    implementation code, such as Tool execution or remote client/session calls.

    The awaitable should not be an ``asyncio.Task`` or ``asyncio.Future`` already
    bound to another running event loop. Passing raw coroutine objects is the
    expected use case.
    """
    if loop is not None:
        return asyncio.run_coroutine_threadsafe(_await_value(awaitable), loop).result()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        running = False
    else:
        running = True
    if not running:
        return asyncio.run(_await_value(awaitable))

    result_box: list[T] = []
    error_box: list[BaseException] = []

    def runner() -> None:
        worker_loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(worker_loop)
            result_box.append(worker_loop.run_until_complete(_await_value(awaitable)))
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)
        finally:
            asyncio.set_event_loop(None)
            worker_loop.close()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()

    if error_box:
        raise error_box[0]

    return result_box[0]


async def run_coro_async(awaitable: Awaitable[T], loop: asyncio.AbstractEventLoop) -> T:
    """
    Dispatch a coroutine onto a specific other loop from async code, without
    blocking the caller's own currently-running loop.

    ``loop`` is required, not optional: this exists specifically to target a
    *different* loop than the one the caller is currently running on (e.g.
    the persistent mode of MCPClientHub or A2AClientHub, whose dedicated
    background loop). A caller with
    no other loop to target should just await the awaitable directly --
    there is nothing to bridge cross-thread in that case.

    ``asyncio.wrap_future`` integrates the cross-thread
    ``concurrent.futures.Future`` into the caller's own running event loop;
    the real work still runs on ``loop``, a different loop entirely.
    """
    return await asyncio.wrap_future(
        asyncio.run_coroutine_threadsafe(_await_value(awaitable), loop)
    )


def normalize_headers(
    value: Mapping[str, HeaderValue] | None,
) -> Mapping[str, str] | None:
    """
    Normalize optional transport headers into an immutable string mapping.

    Contract
    --------
    - ``None`` returns ``None``.
    - Non-mapping inputs raise ``TypeError``.
    - Header names must be strings.
    - Header names must be non-empty after stripping.
    - Header values may be strings, ints, floats, bools, bytes, or bytearrays.
    - Bytes and bytearray values must be ASCII-decodable.
    - ``None``, mappings, collections, and arbitrary objects are rejected as values.
    - Header names and normalized values may not contain CR, LF, or NUL characters.
    - Returned headers are copied into a read-only ``MappingProxyType``.

    Notes
    -----
    This helper performs limited, explicit scalar normalization. It does not
    serialize cookies, auth objects, structured headers, nested dictionaries,
    collections, or arbitrary custom objects. Those should be serialized by the
    caller before entering this header-normalization boundary.
    """
    if value is None:
        return None

    if not isinstance(value, Mapping):
        raise TypeError("headers must be a mapping.")

    normalized: dict[str, str] = {}

    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str):
            raise ValueError("header names must be strings.")

        if _contains_forbidden_header_char(raw_key):
            raise ValueError(
                f"header name {raw_key!r} contains a forbidden character."
            )

        key = raw_key.strip()
        if not key:
            raise ValueError("header names must be non-empty strings.")

        header_value = _normalize_header_value(raw_value, key=key)

        if _contains_forbidden_header_char(header_value):
            raise ValueError(f"header value for {key!r} contains a forbidden character.")

        normalized[key] = header_value

    return MappingProxyType(normalized)


def _normalize_header_value(value: Any, *, key: str) -> str:
    """Normalize one explicitly supported scalar header value to a string."""
    if isinstance(value, str):
        return value

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)

    if isinstance(value, float):
        return str(value)

    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"header value for {key!r} must be ASCII-decodable bytes."
            ) from exc

    if value is None:
        raise ValueError(f"header value for {key!r} must not be None.")

    if isinstance(value, Mapping):
        raise ValueError(
            f"header value for {key!r} must not be a mapping; serialize structured "
            "headers, cookies, or auth config before passing headers."
        )

    if isinstance(value, (list, tuple, set, frozenset)):
        raise ValueError(
            f"header value for {key!r} must not be a collection; serialize it before "
            "passing headers."
        )

    raise ValueError(
        f"header value for {key!r} must be str, int, float, bool, bytes, or bytearray; "
        f"got {type(value).__name__!r}."
    )


def _contains_forbidden_header_char(value: str) -> bool:
    """Return whether a header name/value contains CR, LF, or NUL."""
    return "\r" in value or "\n" in value or "\x00" in value


def validate_name_filter(
    include_names: list[str] | None,
    exclude_names: list[str] | None,
) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    """
    Validate and normalize a construction-time include/exclude name filter
    pair, shared by MCPClientHub and A2AClientHub.

    ``None`` disables that side of the filter. A non-``None`` list must be
    non-empty and contain only non-empty strings without surrounding whitespace (names are never stripped) -- an
    explicit empty list is rejected rather than silently treated as "match/
    exclude nothing", since that's almost certainly a caller mistake. The
    two resolved sides may not share a name.
    """
    resolved_include = _validate_name_list(include_names, param_name="include_names")
    resolved_exclude = _validate_name_list(exclude_names, param_name="exclude_names")

    if resolved_include is not None and resolved_exclude is not None:
        overlap = resolved_include & resolved_exclude
        if overlap:
            raise ValueError(
                f"include_names and exclude_names overlap on: {sorted(overlap)!r}."
            )

    return resolved_include, resolved_exclude


def _validate_name_list(
    value: list[str] | None,
    *,
    param_name: str,
) -> frozenset[str] | None:
    """Validate and normalize one side of a name filter list; see validate_name_filter."""
    if value is None:
        return None

    if not isinstance(value, list):
        raise TypeError(f"{param_name} must be a list of strings when provided.")

    if len(value) == 0:
        raise ValueError(
            f"{param_name} must not be an empty list; omit it (None) to "
            "disable this side of the filter."
        )

    for item in value:
        if not isinstance(item, str) or not item or item != item.strip():
            raise ValueError(
                f"{param_name} entries must be non-empty strings without surrounding whitespace; got {item!r}."
            )

    return frozenset(normalize_name_key(item) for item in value)


def apply_name_filter(
    available: Mapping[str, T],
    include_names: frozenset[str] | None,
    exclude_names: frozenset[str] | None,
) -> dict[str, T]:
    """
    Apply an already-validated include/exclude filter to a name-keyed
    mapping (a hub's live "what's available" result).

    Discovery-only: a configured name absent from ``available`` is simply
    never added to the result -- no error, no signal, on any call.
    """
    result = dict(available)

    if include_names is not None:
        result = {name: value for name, value in result.items() if normalize_name_key(name) in include_names}

    if exclude_names is not None:
        result = {name: value for name, value in result.items() if normalize_name_key(name) not in exclude_names}

    return result


def start_background_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    """
    Start a fresh asyncio event loop on its own daemon thread.

    The loop is running and ready to accept coroutines dispatched via
    run_coro_sync/run_coro_async's ``loop`` param by the time this returns.
    Daemon so a caller that never calls stop_background_loop doesn't hang
    process exit -- it only leaks the thread/loop/whatever was dispatched
    onto it for the rest of the process's life. Used by MCPClientHub and
    A2AClientHub in persistent mode; needed by anything holding
    an asyncio-native resource that must stay bound to the same loop for
    its whole lifetime -- confirmed necessary because grpc.aio.Channel
    breaks when reused across independently-created event loops (a channel
    built and used inside one asyncio.run() call raises "attached to a
    different loop" on the very next call from a separate asyncio.run() --
    reproduced directly).
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def stop_background_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Stop a loop started by start_background_loop and join its thread."""
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


def best_effort_copy(name: str, value: Any, memo: dict[int, Any]) -> Any:
    """
    A copy of a context value for a task to work on, so the original is never
    changed in place. Never raises (a value nested too deeply to copy is
    shallow-copied, with a warning).

    1. ``copy.deepcopy(value, memo)``; the ``memo`` is shared across a task's
       variables, so two names holding one object still share it in the task.
    2. On any ``Exception``: the entries the failed attempt added to ``memo``
       are removed (a half-built object is never reused by a later variable)
       and the containers are rebuilt around the uncopyable object
       (``_rebuild``); only that object is shared, with a warning naming
       ``name``. The rebuilt copy is entered in ``memo``.
    """
    before = len(memo)
    try:
        return copy.deepcopy(value, memo)
    except Exception as error:
        for key in list(memo)[before:]:
            del memo[key]
        logger.debug(
            f"context variable {name!r} could not be deep-copied "
            f"({type(error).__name__}); rebuilding its containers"
        )
    try:
        rebuilt = _rebuild(name, value, {}, {})
    except RecursionError:
        logger.warning(
            f"context variable {name!r} is nested too deeply to copy; "
            "the task works on a shallow copy"
        )
        try:
            rebuilt = copy.copy(value)
        except Exception:
            rebuilt = value
    memo[id(value)] = rebuilt
    return rebuilt


def _rebuild(name: str, value: Any, local: dict[int, Any], cycles: dict[int, Any]) -> Any:
    """
    The fallback copy of ``best_effort_copy``, applied recursively. ``local`` is
    the deep-copy memo of this rebuild; ``cycles`` maps ``id(container)`` to its
    new shell so a container that holds itself ends.

    1. ``copy.deepcopy(value, local)``; returned when it works (a copyable
       sibling of an uncopyable object is still deep-copied).
    2. A tuple is rebuilt from its rebuilt items (a named tuple stays one); a
       dict, list or set is shallow-copied and refilled with rebuilt items.
    3. Anything else is ``copy.copy``-ed; if that fails too it is shared, with
       a warning.
    """
    before = len(local)
    try:
        return copy.deepcopy(value, local)
    except Exception:
        for key in list(local)[before:]:
            del local[key]
    if id(value) in cycles:
        return cycles[id(value)]
    if isinstance(value, tuple):
        make = getattr(type(value), "_make", tuple)
        return make([_rebuild(name, item, local, cycles) for item in value])
    if isinstance(value, (dict, list, set)):
        try:
            shell = copy.copy(value)
        except Exception:
            shell = None
        if shell is not None:
            cycles[id(value)] = shell
            if isinstance(value, dict):
                for key, item in list(dict.items(shell)):
                    shell[key] = _rebuild(name, item, local, cycles)
            elif isinstance(value, list):
                shell[:] = [_rebuild(name, item, local, cycles) for item in shell]
            return shell
    try:
        return copy.copy(value)
    except Exception as error:
        logger.warning(
            f"context variable {name!r} could not be copied "
            f"({type(error).__name__}); the task works on the original"
        )
    return value


def check_text(value: Any, label: str) -> str:
    """
    Check one question, answer or response text and return it stripped.

    A non-``str`` raises ``TypeError``; text that is empty after ``.strip()``
    raises ``ValueError``. ``label`` names the value in the message.
    """
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}.")
    text = value.strip()
    if not text:
        raise ValueError(f"{label} must not be blank.")
    return text


def check_text_list(value: Any, label: str) -> tuple[str, ...]:
    """
    Check a list or tuple of texts and return them stripped, as a tuple.

    Anything else (a bare ``str`` included) raises ``TypeError``; the first bad
    item raises through ``check_text`` with its position in the label. An empty
    list is allowed: the caller decides what empty means.
    """
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple of str, got {type(value).__name__}.")
    return tuple(check_text(item, f"{label}[{i}]") for i, item in enumerate(value))
