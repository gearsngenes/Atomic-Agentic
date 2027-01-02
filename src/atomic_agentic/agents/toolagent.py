"""
ToolAgent: shared ancestor for every tool-registering Agent family.

Owns the surface that ``PlanActAgent``, ``ReActAgent`` and ``CodeActAgent`` share: the tool
registry and level settings (a ``Sandbox`` on ``agent.sandbox``), the optional user-defined
``instructions``, the one execution knob common to every grammar
(``regeneration_limit``; each family owns its own budget), the
lifecycle helper every family uses (``_reject_draft``), the
sandbox rendering, the record built from the task's attempts, and the
context-native task frame. The statement family (``PlanActAgent``,
``ReActAgent``) has its own ancestor, ``ToolStatementAgent``, which owns what
is specific to Python-style statements: ``_run_statement``, ``_commit``, the
shared steps block and ``failed_call_count`` (``CodeActAgent`` has its own ``_commit``). There are no registered constants: a value the
model may reference lives in ``task.context`` (conversation variables, runtime
and input-bound values, and the ``task_result_i`` entries ``_seed_task`` adds),
shown in the runtime context block like any other variable.

The task-message frame is concrete here (``_render_task_messages``): the
wrapped task block, then -- only when the family has steps to show -- an
assistant message framed as ``STEPS``, then a closing user directive. The
family supplies only the two string hooks (``_render_steps``,
``_render_directive``); the ``think``/``act`` (+ async mirror) hooks stay
``@abstractmethod``, since each family's generation and dispatch logic
genuinely differs.

Failure policy and the draft loops stay in the subclasses: each family owns its
budget (``rewrite_limit`` on ``CodeActAgent``, ``statements_limit`` on the
statement family, ``replanning_limit`` on ``PlanActAgent``) and the checks and recovery
steps around it (``_vet``, ``_recover`` and ``_conclude`` where a family has them).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    ClassVar,
    Mapping,
    Optional,
)
from collections.abc import Iterable

from .base import Agent
from ..models.agents.records import AgentRecord, ToolAgentRecord
from ..models.agents.context import WorkingVariable
from ..models.agents.tasks import AgentTask, ToolAgentTask
from ..exceptions import RegenerationBudgetError
from ..constants.agents import TASK_RESULT_PREFIX
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
    EMPTY_MESSAGE,
    INSTRUCTIONS_PRECEDENCE,
    TOOL_CONTEXT_PREAMBLE,
)
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..a2a import A2AClientHub
from ..models.results.agents import ToolAgentResult
from ..utils.agents import build_usage_report
from ..utils.codeact import script_context_clashes, script_reserved_context_names
from ..utils.core import best_effort_copy, find_non_data
from ..utils.rendering import frame_content, render_context_entries, render_task_block
from .sandbox import Sandbox


class ToolAgent(Agent, ABC):
    """
    Abstract base shared by every tool-registering Agent family: tool
    registry, optional user-defined instructions, the context-native task
    frame, and execution knobs. See module docstring for the full rationale.

    What this class owns:

    - The tools and the limits on what a script may do: a ``Sandbox``
      (``agents/sandbox.py``), built from the ``sandbox`` argument (a
      ``Sandbox``, or a tool list that builds a default one for the family's
      ``_IS_CODEACT`` flag) and exposed as the ``sandbox`` property, which has
      a setter that refuses a non-``Sandbox`` or a flag mismatch. Every
      registry call goes through it (``agent.sandbox.register_tool(...)``,
      ``name in agent.sandbox``). Tools are keyed by ``name``, never the dotted
      ``full_name``. One ``Sandbox`` may be given to several agents; they then
      share its tools and settings.
    - ``instructions`` (construction-time only, read-only property returning
      the instructions invokable or ``None``): standing user guidance rendered once per
      invoke into ``task.instructions`` and placed after the tools frame inside
      a ``USER-DEFINED INSTRUCTIONS`` frame, only when instructions are set.
    - ``regeneration_limit`` and ``trace_tool_calls`` (the usage-report switch),
      the shared knobs, and the shared lifecycle
      helper ``_reject_draft`` (count a rejected draft, queue the family's
      ``_REJECTION_NOTICE`` as feedback, raise ``RegenerationBudgetError`` once
      the budget is spent).
    - ``_seed_task``: one read-only ``task_result_i`` context entry per
      visible prior turn (``render_turn`` labels the history with the same
      names), then the context-name checks (no name the sandbox binds, no reserved name).
    - ``_build_record_from_task``: the record (``_RECORD_CLS``) from the
      task's ``attempts`` and ``regenerations_used``, plus whatever the
      family's ``_extra_record_fields`` adds.
    - ``result_payload_from_task``: the base payload plus
      ``regenerations_used`` and ``usage_report``; each family fills only its
      own counters (``failed_call_count``, ``rewrites_used``,
      ``repair_rounds_used``).
    - The concrete ``_render_task_messages`` frame and the shared
      ``_render_system_message``: framed ``TOOL-CALLING INSTRUCTIONS``
      (the family's ``TOOL_INSTRUCTIONS``), framed ``PYTHON SANDBOX``
      (``_render_tools()``: generated from the sandbox's settings and
      tool list by ``Sandbox.render``), then the framed user instructions.
    - ``to_config()`` diagnostics for the above.

    What it does not own: any ``think``/``act`` body or any draft loop --
    every concrete family owns those itself (``ToolStatementAgent`` shares
    its run-and-commit step between PlanAct and ReAct).

    Round contract (what each hook does):

    - ``think``: every model call of the round, including validation and
      regeneration retries; ends with the staged statements or script; no
      tool effects.
    - ``act``: run the staged statements through the statement core, commit
      them (``ToolStatementAgent._commit``; CodeAct commits through its own
      ``_commit``), then recover (``_recover``) or conclude
      (``_conclude``), which sets ``task.generated_response`` and
      ``task.complete`` on a ``__result__`` assignment.
    - Every assignment target (except ``__result__``, the answer) is written
      to ``task.context``; nothing is stored twice.
    - Build-once: a phase's messages are built on its first ``render_task``
      call and reused by its retries; the family clears ``task.task_messages``
      at the end of each round (a forgotten clear shows a stale frame).
    """

    #: The family's static tool-calling instructions (plain text, no fields).
    #: A concrete family must set it; there is no default, so an omission
    #: surfaces as an ``AttributeError`` when the system message is rendered.
    TOOL_INSTRUCTIONS: ClassVar[str]
    _CONTEXT_PREAMBLE: ClassVar[str] = TOOL_CONTEXT_PREAMBLE
    #: What the model is told when a draft is rejected; each family sets it
    #: from ``constants/prompts.py``. ``{issues}`` is filled by ``_reject_draft``.
    _REJECTION_NOTICE: ClassVar[str]
    #: Which constant tables the agent's sandbox reads (``Sandbox.is_codeact``).
    #: A concrete family must set it; there is no default, so an omission
    #: surfaces as an ``AttributeError`` when the sandbox is built.
    _IS_CODEACT: ClassVar[bool]
    result_cls: ClassVar[type[ToolAgentResult]] = ToolAgentResult
    #: The record class ``_build_record_from_task`` builds; a family sets its own.
    _RECORD_CLS: ClassVar[type[ToolAgentRecord]] = ToolAgentRecord

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        instructions: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        sandbox: Optional[Sandbox | list[AtomicInvokable | Callable | MCPClientHub | A2AClientHub]] = None,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
        *,
        regeneration_limit: int = 5,
        trace_tool_calls: bool = True,
        hide_defaults: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        name, description, llm_engine
            Forwarded to ``Agent.__init__`` unchanged.
        instructions : str | Callable | AtomicInvokable | None
            Optional standing user guidance (e.g. "always call the outliner
            first"), rendered after the family prompt inside a
            ``USER-DEFINED INSTRUCTIONS`` frame, only when set. A string,
            callable or invokable (an agent included; recursion is allowed
            and unguarded), coerced by the agent's slot rule. Its parameters
            (a string's ``{name}`` fields) become declared parameters of this
            agent -- validated/defaulted by the normal ``invoke(inputs)``
            pipeline. ``None`` means no user instructions; ``""`` or a
            whitespace-only string raises ``ValueError``. Rendered once per
            invoke in the pre stage. Frozen at construction -- read-only via
            the ``instructions`` property.
        sandbox : Sandbox | list | None
            A ``Sandbox`` is used as is (its ``is_codeact`` must match the
            family's, else ``ValueError``; sharing one between agents shares its
            tools and settings). A tool list builds a default sandbox for the
            family and registers the tools (a duplicate name raises); ``None``
            builds an empty one.
        pre_invoke, post_invoke, context_map,
            response_to_post, record_enabled,
            records_window, read_summaries
            Forwarded to ``Agent.__init__`` unchanged (``record_enabled``
            defaults to ``True``).
        regeneration_limit : int
            Bounded-attempts ceiling for regenerating one generation's
            malformed/invalid draft before raising. Always a plain ``int``,
            never ``None``. Defaults to ``5``.
        trace_tool_calls : bool
            Whether the registered-tool calls are recorded for the result's
            ``usage_report`` (``None`` when ``False``; no family records them
            then). Budgets do not read it. Defaults to ``True``.
        """
        # Set before super().__init__(): _extra_parameter_sources reads it there.
        self._instructions: Optional[AtomicInvokable] = (
            None if instructions is None
            else self._slot(
                instructions,
                f"{name}_instructions",
                f"Instructions of agent {name}",
            )
        )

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

        self.sandbox = sandbox if isinstance(sandbox, Sandbox) else Sandbox(sandbox, is_codeact=self._IS_CODEACT)

        if type(regeneration_limit) is not int:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: regeneration_limit must be "
                f"an int; got {regeneration_limit!r}."
            )
        if regeneration_limit < 0:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: regeneration_limit must be "
                f">= 0; got {regeneration_limit!r}."
            )
        self._regeneration_limit = regeneration_limit
        self.trace_tool_calls = trace_tool_calls

    # ------------------------------------------------------------------ #
    # ToolAgent Properties
    # ------------------------------------------------------------------ #
    @property
    def regeneration_limit(self) -> int:
        """Bounded-attempts ceiling for regenerating one generation's
        malformed/invalid draft before raising -- always a plain ``int``,
        never ``None``. Read-only."""
        return self._regeneration_limit

    @property
    def trace_tool_calls(self) -> bool:
        """Whether registered-tool calls are recorded for ``usage_report``."""
        return self._trace_tool_calls

    @trace_tool_calls.setter
    def trace_tool_calls(self, value: bool) -> None:
        if type(value) is not bool:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: trace_tool_calls must be a "
                f"bool; got {value!r}."
            )
        self._trace_tool_calls = value

    @property
    def sandbox(self) -> Sandbox:
        """The agent's sandbox: register, remove and look up tools here
        (``agent.sandbox.register_tool(...)``, ``name in agent.sandbox``) and
        set the levels. Shared if one object is given to several agents."""
        return self._sandbox

    @sandbox.setter
    def sandbox(self, value: Sandbox) -> None:
        """Swap the sandbox: not a ``Sandbox`` is a ``TypeError``, an
        ``is_codeact`` that differs from the family's a ``ValueError``. Every step
        reads the sandbox in force, so a swap (or a change to a shared sandbox's
        settings) applies from the next round of a run already in progress."""
        if not isinstance(value, Sandbox):
            raise TypeError(f"{type(self).__name__}.{self.name}: sandbox must be a Sandbox, got {type(value).__name__}.")
        if value.is_codeact != self._IS_CODEACT:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: sandbox.is_codeact is {value.is_codeact}, "
                f"but this agent needs {self._IS_CODEACT}."
            )
        self._sandbox = value

    @property
    def instructions(self) -> Optional[AtomicInvokable]:
        """The user instructions, or ``None``. Read-only."""
        return self._instructions

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        """The instructions join the signature when there are any."""
        sources = super()._extra_parameter_sources()
        if self._instructions is not None:
            sources.append(self._instructions)
        return sources

    def _render_slots(self, task: AgentTask) -> None:
        """Render the user instructions into ``task.instructions``.

        1. No instructions: return.
        2. Invoke it once over ``task.inputs`` (it filters them itself); a
           non-``str`` result raises ``TypeError``.
        """
        instructions = self._instructions
        if instructions is None:
            return
        text = instructions.invoke(task.inputs).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: instructions ({instructions.name!r}) returned "
                f"{type(text).__name__}; instructions must render to a str."
            )
        task.instructions = text

    async def _async_render_slots(self, task: AgentTask) -> None:
        """Async twin of ``_render_slots`` (awaits ``async_invoke``)."""
        instructions = self._instructions
        if instructions is None:
            return
        text = (await instructions.async_invoke(task.inputs)).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: instructions ({instructions.name!r}) returned "
                f"{type(text).__name__}; instructions must render to a str."
            )
        task.instructions = text

    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #
    def _reject_draft(
        self, task: ToolAgentTask, raw_output: str, issues: str, rejections: int,
    ) -> None:
        """
        Count a rejected draft and queue the feedback pair for the retry.

        1. RULE: ``rejections`` has reached ``regeneration_limit`` -> raise.
        2. STATE: ``task.regenerations_used`` += 1.
        3. STATE: the assistant draft (``EMPTY_MESSAGE`` when the model sent
           nothing: engines reject a blank message) and the family's
           ``_REJECTION_NOTICE`` (with ``issues`` filled in) join
           ``task.task_messages``; the next render sends them.
        """
        # RULE: the regeneration budget is spent -> raise
        if rejections >= self._regeneration_limit:
            raise RegenerationBudgetError(
                f"{type(self).__name__}.{self.name}: failed after "
                f"{self._regeneration_limit} regeneration(s). "
                f"Last feedback: {issues}",
                limit=self._regeneration_limit,
            )
        task.regenerations_used += 1  # STATE
        # STATE: the pair joins the frame; the next render sends it
        task.task_messages.extend([
            {"role": "assistant", "content": raw_output if raw_output.strip() else EMPTY_MESSAGE},
            {"role": "user", "content": self._REJECTION_NOTICE.format(issues=issues)},
        ])

    def render_turn(self, turn: AgentRecord, **kwargs: Any) -> list[dict[str, str]]:
        """
        Labels a historic turn with its ``task_result_i`` address so a model
        can reference it by name -- base ``Agent.render_turn`` renders the raw
        value with no such label.

        1. ``index = kwargs["index"]`` (plain ``KeyError`` if missing: this is
           framework-internal plumbing from ``summarize``, not a validated
           boundary). It is the turn's 0-based position within *this
           invocation's* ``task.turns``, matching ``_seed_task``.
        2. ``messages = super().render_turn(turn, **kwargs)``
        3. Prepend ``task_result_{index}: <type> = `` to
           the last message's content. A result that is not data has no
           ``task_result`` variable, so it gets no label.
        """
        index = kwargs["index"]
        messages = super().render_turn(turn, **kwargs)
        if find_non_data(turn.generated_response) is not None:
            return messages
        label = (
            f"{TASK_RESULT_PREFIX}{index}: "
            f"{type(turn.generated_response).__name__} = "
        )
        messages[-1]["content"] = label + messages[-1]["content"]
        return messages

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _render_tools(self) -> str:
        """
        The ``PYTHON SANDBOX`` body, regenerated on every call from the sandbox,
        so a setting change shows in the next prompt.
        """
        return self._sandbox.render()

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        """
        Render the system message as up to three framed sections.

        1. ``TOOL-CALLING INSTRUCTIONS``: the family's ``TOOL_INSTRUCTIONS``.
        2. ``PYTHON SANDBOX``: ``_render_tools()``.
        3. With instructions: ``INSTRUCTIONS_PRECEDENCE``, then
           ``task.instructions`` (rendered by ``pre_process``) in its
           ``USER-DEFINED INSTRUCTIONS`` frame.

        Sections are joined by a blank line. Carries no budget text: per-call
        facts belong in the directive.
        """
        sections = [
            frame_content(self.TOOL_INSTRUCTIONS, "TOOL-CALLING INSTRUCTIONS"),
            frame_content(self._render_tools(), "PYTHON SANDBOX"),
        ]

        if self._instructions is not None:
            sections.append(
                f"{INSTRUCTIONS_PRECEDENCE}\n"
                f"{frame_content(task.instructions, 'USER-DEFINED INSTRUCTIONS')}"
            )

        return [{"role": "system", "content": "\n\n".join(sections)}]

    def _render_task_block(self, task: AgentTask) -> str:
        """
        The base block without the ``task_result_`` entries: the history already shows
        each one under the same name, and a script reads them from ``task.context``,
        which is not changed.

        1. ``limit`` is the bound conversation's ``context_preview_limit``, read now.
        2. ``render_context_entries`` over the entries whose name does not start
           with ``TASK_RESULT_PREFIX``; with none left there is no context frame.
        3. ``render_task_block`` wraps ``task.user_prompt`` as the base does.
        """
        limit = self._conversations[task.conversation].context_preview_limit
        visible = {n: v for n, v in task.context.items() if not n.startswith(TASK_RESULT_PREFIX)}
        entries = render_context_entries(visible, limit=limit)
        return render_task_block(task.user_prompt, entries, self._CONTEXT_PREAMBLE)

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        """
        Build-once per phase (the family clears ``task.task_messages`` at
        round end).

        1. If ``task.task_messages`` is set, return it as-is.
        2. ``block = self._render_task_block(task)``; ``steps`` and
           ``directive`` from the two family hooks.
        3. No steps: one user message ``f"{block}\\n\\n{directive}"``. Steps:
           user ``block``, assistant ``frame_content(steps, "STEPS")``, user
           ``directive``.
        4. Store on ``task.task_messages`` and return that same list.

        No guard for an empty directive: it must be a non-empty string (with
        steps an empty one would end the list on an assistant message).
        """
        if task.task_messages:
            return task.task_messages
        block = self._render_task_block(task)
        steps = self._render_steps(task)
        directive = self._render_directive(task)
        if not steps:
            messages = [{"role": "user", "content": f"{block}\n\n{directive}"}]
        else:
            messages = [
                {"role": "user", "content": block},
                {"role": "assistant", "content": frame_content(steps, "STEPS")},
                {"role": "user", "content": directive},
            ]
        task.task_messages = messages
        return messages

    @abstractmethod
    def _render_steps(self, task: AgentTask) -> str:
        """Interior of the steps block: what has run so far this call
        (completed statements, failure notes). ``""`` means nothing to show,
        so no block. Pure function of the task."""
        ...

    @abstractmethod
    def _render_directive(self, task: AgentTask) -> str:
        """Closing instruction for this phase, including per-call facts
        (budget line, failure/repair wording). Non-empty ``str``. Pure
        function of the task."""
        ...

    # ------------------------------------------------------------------ #
    # Task seeding and lifecycle hooks
    # ------------------------------------------------------------------ #
    def _seed_task(self, task: ToolAgentTask, memo: dict[int, Any]) -> None:
        """
        Add one read-only ``task_result_i`` entry per visible prior turn, then
        check that every context name is usable in a script.

        Runs after ``create_task`` copied the context: ``task.context`` already
        holds the task's own copies of the conversation's variables and the
        caller's values; ``memo`` is that copy's memo.

        1. For ``i, turn in enumerate(task.turns)`` (the enumeration
           ``summarize`` uses, so ``i`` matches the history labels): the
           turn's ``generated_response``, copied with the same ``memo`` (aliased objects stay aliased), becomes a
           ``readonly`` variable named ``task_result_{i}`` with
           ``preview_limit=0`` and no description. A result that is not data is
           skipped (its index stays unused).
        2. Written straight into ``task.context`` as ``readonly`` entries, so
           ``record`` never writes them back. The RUNTIME CONTEXT block does not
           list them (``_render_task_block``); the history labels them.
        3. RULE: no context name is also a tool id or an
           import-bound name of the sandbox, and none is a framework name or a Python builtin. Either raises
           ``ValueError`` before any model call.
        """
        for i, turn in enumerate(task.turns):
            value = turn.generated_response
            # RULE: context is data only, so no task result carries a function, a
            # class or other capability into a later turn; that turn gets no entry
            if find_non_data(value) is not None:
                continue
            name = f"{TASK_RESULT_PREFIX}{i}"
            task.context[name] = WorkingVariable(
                name=name, value=best_effort_copy(name, value, memo), readonly=True, preview_limit=0
            )
        clashes = script_context_clashes(task.context, self._sandbox)
        if clashes:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: context variable name(s) "
                f"unusable in a script: {clashes!r} are also a tool id or an import in the sandbox. "
                "Rename or forget the variable, or give the tool another name where it is "
                "built (its constructor, its hub's name, or Tool(t.function, name=...))."
            )
        reserved = script_reserved_context_names(task.context)
        if reserved:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: context variable name(s) "
                f"unusable in a script: {reserved!r} are reserved (a framework name, "
                "or a Python builtin). Rename or forget the "
                "variable."
            )

    def _extra_record_fields(self, task: ToolAgentTask) -> dict[str, Any]:
        """Fields a family adds to its record; none by default."""
        return {}

    def _build_record_from_task(self, task: ToolAgentTask) -> ToolAgentRecord:
        """Assemble the completed record (``_RECORD_CLS``) from a finished task."""
        return self._RECORD_CLS(
            **self._record_base_fields(task),
            attempts=tuple(task.attempts),
            regenerations_used=task.regenerations_used,
            **self._extra_record_fields(task),
        )

    def result_payload_from_task(self, task: ToolAgentTask, result: Any) -> dict[str, Any]:
        """Base payload plus ``regenerations_used`` and ``usage_report`` (over
        every attempt's traced calls; ``None`` when ``trace_tool_calls`` is off)."""
        payload = super().result_payload_from_task(task, result)
        report = None
        if self._trace_tool_calls:
            report = build_usage_report(step for attempt in task.attempts for step in attempt.calls)
        payload.update(regenerations_used=task.regenerations_used, usage_report=report)
        return payload

    @abstractmethod
    def think(self, task: AgentTask) -> AgentTask:
        """Every model call of the round, including validation/regeneration
        retries; ends with staged work for ``act``; no tool effects.
        Hard-abstract -- every family has genuine generation work here."""
        ...

    @abstractmethod
    async def async_think(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``think``. No default — real I/O of its own."""
        ...

    @abstractmethod
    def act(self, task: AgentTask) -> AgentTask:
        """Effects: run what ``think`` staged, bind results into ``task.context`` via
        ``Agent._write_context(task, {...}, create=True)``, and set
        ``task.generated_response`` and ``task.complete``. Hard-abstract --
        each family's dispatch shape genuinely differs."""
        ...

    @abstractmethod
    async def async_act(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``act``."""
        ...

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """The base entry plus ``instructions``, ``sandbox`` (each a ref), ``regeneration_limit``
        and ``trace_tool_calls``."""
        d = super()._to_entry(ref)
        d["instructions"] = None if self._instructions is None else ref(self._instructions)
        d["sandbox"] = ref(self._sandbox)
        d["regeneration_limit"] = self._regeneration_limit
        d["trace_tool_calls"] = self._trace_tool_calls
        return d
