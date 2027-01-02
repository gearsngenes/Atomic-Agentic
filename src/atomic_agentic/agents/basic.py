from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Callable, Mapping, Optional


from ..constants.prompts import DEFAULT_INSTRUCTIONS, DEFAULT_PRE_INVOKE
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..models.agents.records import LLMRecord
from ..models.agents.tasks import AgentTask
from ..utils.core import is_json_value
from .base import Agent


class BasicAgent(Agent):
    """
    Concrete single-turn LLM agent with instructions.

    ``BasicAgent`` is the simplest ``Agent`` subclass: one instructions
    parameter, one LLM call per invocation. The instructions are a string, a callable or any
    ``AtomicInvokable`` (an agent included), coerced by the agent's slot rule;
    a string becomes a ``PromptTemplate`` and its ``{placeholder}``s are
    auto-discovered. The instructions' parameters join the agent's flat parameter
    schema through the parameter-source hook -- callers supply them as
    ordinary top-level ``inputs`` keys, exactly like ``pre_invoke``/
    ``post_invoke`` parameters. Recursion (an agent as the instructions) is allowed and
    unguarded.

    The instructions are rendered once per invoke, as the last step of ``pre_process``,
    into ``task.instructions`` (they are invoked with only their own parameters);
    the system message is that text, unframed. The instructions are fixed at
    construction -- there is no mutation API for it, matching the
    fixed-topology invariant every other ``AtomicInvokable`` in this codebase
    follows.

    The single user message each call sends is a task block: the current
    prompt wrapped in the task markers, preceded by a runtime-context block
    when the call's context has any variable (see ``_render_task_block``).
    History stays raw. When a ``response_schema`` is set, the agent's default
    conversations use render mode ``"j"`` so structured replies replay in
    history as JSON, not as a Python repr.
    """

    _TASK_CLS = AgentTask

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        instructions: str | Callable[..., Any] | AtomicInvokable = DEFAULT_INSTRUCTIONS,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
        *,
        response_schema: dict[str, Any] | None = None,
        hide_defaults: bool = False,
    ) -> None:
        # 1. Coerce the instructions. Set before the base init because
        # _extra_parameter_sources reads it there.
        self._instructions = self._slot(
            instructions,
            f"{name}_instructions",
            f"Instructions of agent {name}",
        )

        # 2. Validate and store response_schema -- no deeper validation
        # (no JSON-Schema key checks), matching LLMEngine's own
        # output_structure contract. Stored before the base init because
        # Agent.__init__ builds the default conversation through
        # _new_conversation(), which reads it.
        if response_schema is not None and not isinstance(response_schema, Mapping):
            raise TypeError(
                f"{type(self).__name__}.response_schema must be a dict/Mapping "
                f"or None, got {type(response_schema).__name__}."
            )
        self._response_schema = response_schema

        # 3. Delegate to Agent base.
        super().__init__(
            hide_defaults=hide_defaults,
            name=name,
            description=description,
            llm_engine=llm_engine,
            record_enabled=record_enabled,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            context_map=context_map,
            response_to_post=response_to_post,
            records_window=records_window,
            read_summaries=read_summaries,
            summary_instructions=summary_instructions,
        )

    # ------------------------------------------------------------------ #
    # Response -> context
    # ------------------------------------------------------------------ #
    @staticmethod
    def _write_response(task: AgentTask) -> None:
        """Write the response keys the call's ``context_map`` names.

        1. A response that is not a ``Mapping`` or a ``Sequence`` (``str``,
           ``bytes`` and ``bytearray`` excluded) writes nothing.
        2. Each ``(source, destination)`` of ``task.context_map`` in order is
           looked up in the response; a ``KeyError``, ``IndexError`` or
           ``TypeError`` (a wrong selector kind) skips the entry. A present
           ``None`` is kept. A later entry wins a shared destination.
        3. The pieces replace or create ``task.context`` variables
           (``_write_context``, readonly skipped), over any seeded input.
        """
        response = task.generated_response
        if isinstance(response, (str, bytes, bytearray)) or not isinstance(
            response, (Mapping, Sequence)
        ):
            return
        pieces: dict[str, Any] = {}
        for source, destination in task.context_map.items():
            try:
                pieces[destination] = response[source]
            except (KeyError, IndexError, TypeError):
                continue
        Agent._write_context(task, pieces, create=True)

    # ------------------------------------------------------------------ #
    # Instructions API
    # ------------------------------------------------------------------ #
    @property
    def instructions(self) -> AtomicInvokable:
        """The instructions invokable (a ``PromptTemplate`` for a ``str``)."""
        return self._instructions

    @property
    def response_schema(self) -> dict[str, Any] | None:
        """Structured-output schema applied to this agent's replies;
        ``None`` requests plain text. Frozen at construction -- no setter."""
        return self._response_schema

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        """The instructions join the agent's signature."""
        return [*super()._extra_parameter_sources(), self._instructions]

    # ------------------------------------------------------------------ #
    # Conversation defaults
    # ------------------------------------------------------------------ #
    def _new_conversation(self):
        """Build one fresh default conversation for this agent.

        1. no ``response_schema``: the base default.
        2. otherwise ``Conversation(render_mode="j")``, so structured
           (dict/list) replies replay in history as JSON, not as a Python
           repr.

        Applies to every default conversation this agent builds, including
        those after ``clear_memory()`` and ``remove_conversation("default")``.
        A conversation built by hand and imported keeps its own settings.
        """
        new_convo = super()._new_conversation()
        if self._response_schema is not None:
            new_convo.render_mode = "j"
        return new_convo

    # ------------------------------------------------------------------ #
    # Task-lifecycle hooks
    # ------------------------------------------------------------------ #
    def _render_slots(self, task: AgentTask) -> None:
        """Render the instructions into ``task.instructions``.

        1. Invoke the instructions once over ``task.inputs`` (it filters them
           itself); errors from it propagate unwrapped.
        2. A non-``str`` result raises ``TypeError`` naming the instructions.
        """
        instructions = self._instructions
        text = instructions.invoke(task.inputs).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: instructions ({instructions.name!r}) returned "
                f"{type(text).__name__}; instructions must render to a str."
            )
        task.instructions = text

    async def _async_render_slots(self, task: AgentTask) -> None:
        """Async twin of ``_render_slots``; awaits the instructions' ``async_invoke``
        so an agent used as the instructions never has its sync ``invoke`` called."""
        instructions = self._instructions
        text = (await instructions.async_invoke(task.inputs)).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: instructions ({instructions.name!r}) returned "
                f"{type(text).__name__}; instructions must render to a str."
            )
        task.instructions = text

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        """The rendered instructions as the single, unframed system message;
        ``[]`` when they render blank (engines reject a blank message).
        A synchronous read of ``task.instructions``; valid after ``pre_process``."""
        if not task.instructions.strip():
            return []
        return [{"role": "system", "content": task.instructions}]

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        """Build this invocation's single task message.

        1. if ``task.task_messages`` is non-empty, return it (build-once
           contract; ``BasicAgent`` never retries, so this holds once set).
        2. otherwise store one user message holding ``_render_task_block``.
        3. return ``task.task_messages``.

        The message is the wrapped prompt, preceded by the context block when
        ``task.context`` is non-empty. ``task.user_prompt`` is not modified;
        the sent message is what the ``LLMRecord`` stores.
        """
        if not task.task_messages:
            task.task_messages = [
                {"role": "user", "content": self._render_task_block(task)}
            ]
        return task.task_messages

    def act(self, task: AgentTask) -> AgentTask:
        """Advance (and complete) a single-turn BasicAgent invocation.

        ``BasicAgent`` always finishes in exactly one ``act`` call: render
        the task, call the engine, write the mapped response keys into
        ``task.context`` (``_write_response``), and mark the task complete.
        """
        messages = self.render_task(task)
        engine_result = self._llm_engine.invoke({
            "messages": messages,
            "output_structure": self._response_schema,
        })
        text = engine_result.result
        llm_record = LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        )
        task.llm_records.append(llm_record)
        task.generated_response = text
        self._write_response(task)
        task.complete = True
        return task

    async def async_act(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``act``, awaiting the engine's native async path."""
        messages = self.render_task(task)
        engine_result = await self._llm_engine.async_invoke({
            "messages": messages,
            "output_structure": self._response_schema,
        })
        text = engine_result.result
        llm_record = LLMRecord(
            messages=list(task.task_messages),
            llm_result=engine_result,
        )
        task.llm_records.append(llm_record)
        task.generated_response = text
        self._write_response(task)
        task.complete = True
        return task

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """The base entry plus ``instructions`` and ``response_schema`` (``ValueError`` if not JSON)."""
        d = super()._to_entry(ref)
        d["instructions"] = ref(self.instructions)
        schema = None if self.response_schema is None else dict(self.response_schema)
        if not is_json_value(schema):
            raise ValueError(f"{self.full_name}: response_schema cannot be written as JSON.")
        d["response_schema"] = schema
        return d
