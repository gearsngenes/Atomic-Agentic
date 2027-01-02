from __future__ import annotations

from typing import Any, Mapping

from a2a.helpers import get_data_parts, get_text_parts, new_data_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentExtension, AgentInterface, AgentSkill

from ..constants.a2a_sdk import ATOMIC_RESULT_KEY, PARAM_SCHEMA_EXT_URI, SKILL_ROUTING_KEY, VALID_TRANSPORT_MODES
from ..invokables.atomic_invokable import AtomicInvokable
from ..models.a2a_sdk import A2AtomicSkillMetadata
from ..models.parameters import OptionalParam, Param
from ..utils.core import normalize_name_key, validate_name

__all__ = ["A2AtomicExecutor"]


class A2AtomicExecutor(AgentExecutor):
    """
    Server-side a2a-sdk AgentExecutor dispatching to a fixed registry of
    registered AtomicInvokables, routed via Message.metadata[SKILL_ROUTING_KEY].

    Fixed at construction -- no register()/remove(). A running server's own
    blocking execution model leaves no live call site to mutate the registry
    from once serving starts, so post-construction mutation would only add
    complexity (agent-card invalidation, concurrent-access guards) with no
    reachable caller ever benefiting from it.

    Input is one DataPart, or plain text when the skill has exactly one
    required str parameter (the text binds to it). Deliberately
    routed-calls-only: a message arriving without a valid
    SKILL_ROUTING_KEY entry fails the task the same way an unknown skill id
    does. There is no natural-language/generic fallback here -- reachability
    for a foreign, non-AA-aware caller is a registration-time choice (wrap
    the capability in an Agent instead of a bare Tool), not new
    executor logic.
    """

    def __init__(self, invokables: list[AtomicInvokable] | Mapping[str, AtomicInvokable]) -> None:
        self._invokables: dict[str, AtomicInvokable] = self._normalize_invokables(invokables)
        # Single source of truth for both to_agent_card()'s AgentSkill
        # fields and its extension payload -- built once, since the
        # registry itself never changes post-construction.
        self._skill_metadata: dict[str, A2AtomicSkillMetadata] = {
            remote_name: self._build_skill_metadata(remote_name, invokable)
            for remote_name, invokable in self._invokables.items()
        }

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_invokables(
        invokables: list[AtomicInvokable] | Mapping[str, AtomicInvokable],
    ) -> dict[str, AtomicInvokable]:
        """
        Normalize either construction form into a remote_name -> invokable
        registry. Mapping keys are authoritative remote names (identifier-
        validated); list items default their key to `.name`. There is no
        reserved-name check: skill discovery happens via the AgentCard/
        extension, not a callable-dispatch namespace.
        """
        registry: dict[str, AtomicInvokable] = {}

        if isinstance(invokables, Mapping):
            for remote_name, invokable in invokables.items():
                if not isinstance(invokable, AtomicInvokable):
                    raise TypeError(
                        f"invokables[{remote_name!r}] must be an AtomicInvokable, "
                        f"got {type(invokable).__name__!r}."
                    )
                key = validate_name(remote_name, "remote_name")
                if key in registry:
                    raise ValueError(f"Duplicate remote_name {key!r} is not allowed.")
                registry[key] = invokable
            return registry

        if isinstance(invokables, list):
            for index, invokable in enumerate(invokables):
                if not isinstance(invokable, AtomicInvokable):
                    raise TypeError(
                        f"invokables[{index}] must be an AtomicInvokable, "
                        f"got {type(invokable).__name__!r}."
                    )
                key = invokable.name
                if key in registry:
                    raise ValueError(f"Duplicate invokable name {key!r} is not allowed.")
                registry[key] = invokable
            return registry

        raise TypeError("invokables must be a list[AtomicInvokable] or Mapping[str, AtomicInvokable].")

    @staticmethod
    def _build_skill_metadata(remote_name: str, invokable: AtomicInvokable) -> A2AtomicSkillMetadata:
        """
        The one place AtomicInvokable-awareness meets A2AtomicSkillMetadata --
        raw `_description` (not the rendered getter), so the receiving side
        builds its own parameter-bullet block from `params` without
        duplicating it.
        """
        return A2AtomicSkillMetadata(
            remote_name=remote_name,
            description=invokable._description,
            params=tuple(A2AtomicExecutor._card_parameters(invokable)),
            return_type=invokable.return_type,
        )

    @staticmethod
    def _card_parameters(invokable: AtomicInvokable) -> list[Param]:
        """
        The parameters as a card carries them: each optional one with ``default=None``
        and ``"NoneType"`` in its type, so no default value is published.
        """
        return [
            OptionalParam(
                name=spec.name, index=spec.index, kind=spec.kind, description=spec.description,
                type=spec.type if "NoneType" in spec.type else (*spec.type, "NoneType"), default=None,
            ) if spec.has_default else spec
            for spec in invokable.parameters
        ]

    # ------------------------------------------------------------------ #
    # Card production
    # ------------------------------------------------------------------ #
    def to_agent_card(
        self,
        base_url: str,
        *,
        name: str,
        description: str,
        version: str = "1.0.0",
        transport_mode: str,
    ) -> AgentCard:
        """
        Builds a fresh AgentCard on every call -- name/description/version/
        transport_mode are call-time, not fixed executor identity, so
        caching by base_url alone would risk serving a stale card. Building
        one is pure local protobuf construction (no I/O; self._skill_metadata
        is already resolved), so there's nothing expensive to cache anyway.

        Single transport_mode, not a sequence: base_url is one shared URL
        for whatever's advertised, and only REST/gRPC are safely reachable
        at a shared base_url in practice -- JSON-RPC's own mount path
        (create_jsonrpc_routes' rpc_url) is a separate, caller-chosen
        deployment detail with no fixed default, so a card advertising
        JSON-RPC off-root at the same base_url as another transport
        silently 404s (confirmed directly running test_code/a2atomic/).
        Multi-transport-off-one-card was never exercised or validated by
        anything in this pass; if it's ever a real need, the actual fix is
        per-transport URL overrides, not re-widening this back to a sequence.
        """
        if not isinstance(base_url, str):
            raise TypeError("base_url must be a string.")
        if not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not isinstance(name, str):
            raise TypeError("name must be a string.")
        if not name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(description, str):
            raise TypeError("description must be a string.")
        if not description.strip():
            raise ValueError("description must be a non-empty string.")
        if not isinstance(version, str):
            raise TypeError("version must be a string.")
        if not version.strip():
            raise ValueError("version must be a non-empty string.")
        if transport_mode not in VALID_TRANSPORT_MODES:
            raise ValueError(
                f"transport_mode must be one of {VALID_TRANSPORT_MODES!r}; got {transport_mode!r}."
            )

        skills = [
            AgentSkill(
                id=remote_name,
                name=remote_name,
                description=metadata.description or "",
            )
            for remote_name, metadata in self._skill_metadata.items()
        ]

        interfaces = [AgentInterface(url=base_url.strip(), protocol_binding=transport_mode)]

        # required=False so a non-AA client that doesn't understand this
        # extension can still interact with the card's other advertised
        # surface, degrading gracefully rather than being refused outright.
        extension = AgentExtension(
            uri=PARAM_SCHEMA_EXT_URI,
            description="Atomic-Agentic per-skill parameter schema.",
            required=False,
            params={remote_name: metadata.to_dict() for remote_name, metadata in self._skill_metadata.items()},
        )

        return AgentCard(
            name=name.strip(),
            description=description.strip(),
            version=version.strip(),
            supported_interfaces=interfaces,
            capabilities=AgentCapabilities(extensions=[extension]),
            skills=skills,
        )

    # ------------------------------------------------------------------ #
    # AgentExecutor interface
    # ------------------------------------------------------------------ #
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # A Task must exist before any TaskStatusUpdateEvent/
        # TaskArtifactUpdateEvent can be published -- confirmed against the
        # a2a-sdk's own EventConsumer._handle_task_modification_event, which
        # raises InvalidAgentResponseError for a TaskStatusUpdateEvent
        # arriving before any Task was created. Every response path below
        # goes through TaskUpdater (even the earliest failure checks), so
        # this has to run first, unconditionally.
        task = new_task_from_user_message(context.message)
        await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        remote_name = context.metadata.get(SKILL_ROUTING_KEY)
        key = normalize_name_key(remote_name) if isinstance(remote_name, str) else None
        if key not in self._invokables:
            await updater.failed(
                updater.new_agent_message(
                    [new_text_part(f"Unknown or missing {SKILL_ROUTING_KEY!r} metadata: {remote_name!r}.")]
                )
            )
            return

        invokable = self._invokables[key]
        data_parts = get_data_parts(context.message.parts)
        failure: str | None = None
        if len(data_parts) > 1:
            failure = f"Expected one DataPart input; got {len(data_parts)}."
        elif data_parts:
            inputs = data_parts[0]
        else:
            text = "\n".join(get_text_parts(context.message.parts))
            if not text:
                failure = "No DataPart or text inputs supplied."
            else:
                inputs = self._bind_text(invokable, text)
                if inputs is None:
                    failure = "Text input needs a skill with exactly one required str parameter."
        if failure is not None:
            await updater.failed(updater.new_agent_message([new_text_part(failure)]))
            return

        inputs = self._drop_unset(invokable, inputs)

        # Must be async_invoke, not a sync call -- that's what gives
        # cancel() below a real await point to interrupt.
        try:
            result = (await invokable.async_invoke(inputs)).result
            response_part = new_data_part({ATOMIC_RESULT_KEY: result})
        except Exception as exc:
            await updater.failed(
                updater.new_agent_message([new_text_part(f"{type(exc).__name__}: {exc}")])
            )
            return

        await updater.add_artifact([response_part])
        await updater.complete()

    @staticmethod
    def _drop_unset(invokable: AtomicInvokable, inputs: Any) -> Any:
        """
        ``inputs`` without the ``None`` a caller sends for an optional parameter (the
        card shows every default as ``None``), so the invokable's own default applies.
        """
        if not isinstance(inputs, Mapping):
            return inputs
        optional = {p.name for p in invokable.parameters if p.has_default}
        return {
            key: value for key, value in inputs.items()
            if not (value is None and normalize_name_key(key) in optional)
        }

    @staticmethod
    def _bind_text(invokable: AtomicInvokable, text: str) -> dict[str, str] | None:
        """Bind text to the one required str parameter; None when there is not exactly one."""
        required = [
            p for p in invokable.parameters
            if not p.has_default and p.kind not in (Param.VAR_POSITIONAL, Param.VAR_KEYWORD)
        ]
        if len(required) != 1 or "str" not in required[0].type:
            return None
        return {required[0].name: text}

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """
        Publishes TASK_STATE_CANCELED. The actual interrupt already happened
        via the framework's own asyncio.Task.cancel() on the producer task
        running execute() -- this method's only job is the status
        publication the framework doesn't emit automatically. Effectiveness
        of that underlying interrupt depends on whether the invoked engine
        call is natively async (real abort) or still asyncio.to_thread-backed
        (abandons the wait only -- the background thread runs to completion
        regardless).
        """
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()
