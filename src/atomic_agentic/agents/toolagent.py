"""
ToolAgent: shared ancestor for every tool-registering Agent family.

Owns the surface that ``PlanActAgent`` and ``ReActAgent`` share: the tool
registry and level settings (a ``Sandbox`` on ``agent.sandbox``), the optional user-defined
``instructions``, the one execution knob common to every grammar
(``regeneration_limit``; each family owns its own budget), the
lifecycle helper every family uses (``_reject_draft``, with the
``_exhaustion_detail`` hook a family overrides to show its failure state), the
sandbox rendering, and the context-native task frame. The statement family
(``PlanActAgent``, ``ReActAgent``) has its own ancestor,
``ToolStatementAgent``, which owns what is specific to Python-style
statements: ``_commit``, ``_namespace`` and the statement fields of the
result. There are no registered constants: a value the
model may reference lives in ``task.context`` (conversation variables, runtime
and input-bound values, and the ``task_result_i`` entries ``_seed_task`` adds),
shown in the runtime context block like any other variable.

The task-message frame is concrete here (``_render_task_messages``): the
wrapped task block, then -- only when the family has steps to show -- an
assistant message framed as ``STEPS``, then a closing user directive. The
family supplies only the two string hooks (``_render_steps``,
``_render_directive``); the ``think``/``prepare``/``act`` (+ async mirror)
hooks stay ``@abstractmethod``, since each family's generation and dispatch
logic genuinely differs.

Failure policy and the draft loops stay in the subclasses: each family owns its
budget (``tool_calls_limit`` on ``PlanActAgent``, ``statements_limit`` on
``ReActAgent``), its ``_vet`` and its ``_recover``/``_conclude``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import (
    Any,
    Callable,
    ClassVar,
    Mapping,
    Optional,
)
from collections.abc import Iterable

from .base import Agent
from ..models.agents.records import AgentRecord
from ..models.agents.context import ContextVariable
from ..models.agents.tasks import AgentTask, ToolAgentTask
from ..exceptions import AgentInvocationError, ToolAgentError
from ..constants.agents import TASK_RESULT_PREFIX
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
    INSTRUCTIONS_PRECEDENCE,
    TOOL_CONTEXT_PREAMBLE,
)
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..a2a import A2AClientHub
from ..models.results.agents import ToolAgentResult
from ..utils.agents import best_effort_copy
from ..utils.core import find_non_data
from ..utils.rendering import frame_content
from ..utils.script import script_context_clashes, script_reserved_context_names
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
      ``_REJECTION_NOTICE`` as feedback, raise once the budget is spent, with
      the family's ``_exhaustion_detail`` appended to that error; ``""`` here).
    - ``_seed_task``: one read-only ``task_result_i`` context entry per
      visible prior turn (``render_turn`` labels the history with the same
      names), then the context-name checks (no tool id, no reserved name).
    - ``result_payload_from_task``: the base payload plus
      ``regenerations_used``; the other ``ToolAgentResult`` fields belong to
      the family ancestor (``ToolStatementAgent`` fills ``usage_report`` and
      ``failed_call_count``).
    - The concrete ``_render_task_messages`` frame and the shared
      ``_render_system_message``: framed ``TOOL-CALLING INSTRUCTIONS``
      (the family's ``TOOL_INSTRUCTIONS``), framed ``PYTHON SANDBOX``
      (``_render_tools()``: generated from the sandbox's settings and
      tool list by ``Sandbox.render``), then the framed user instructions.
    - ``to_dict()`` diagnostics for the above.

    What it does not own: any ``think``/``act`` body, any draft loop, or
    record/result construction -- every concrete family owns all of that
    itself.

    Round contract (what each hook does):

    - ``think``: every model call of the round, including validation and
      regeneration retries; ends with the staged statements; no tool effects.
    - ``prepare``: a no-op in both families (arguments resolve inside
      ``run_statement``, so a resolution failure is a failed step).
    - ``act``: run the staged statements through the statement core, commit
      them (``ToolStatementAgent._commit``), then recover (``_recover``) or conclude
      (``_conclude``), which sets ``task.generated_response`` and
      ``task.complete`` on a ``return``.
    - Every assignment target is written to ``task.context``; nothing is
      stored twice.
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

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        instructions: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        sandbox: Optional[Sandbox | list[AtomicInvokable | Callable | MCPClientHub | A2AClientHub]] = None,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        inputs_to_context: Iterable[str] | Mapping[str, str] = (),
        response_to_context: str | Iterable[str] | Mapping[Any, str] = (),
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        use_runtime_context: bool = False,
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        *,
        regeneration_limit: int = 5,
        trace_tool_calls: bool = True,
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
        pre_invoke, post_invoke, inputs_to_context, response_to_context,
            response_to_post, use_runtime_context, record_enabled,
            records_window
            Forwarded to ``Agent.__init__`` unchanged (``record_enabled``
            defaults to ``True``).
        regeneration_limit : int
            Bounded-attempts ceiling for regenerating one generation's
            malformed/invalid draft before raising. Always a plain ``int``,
            never ``None``. Defaults to ``5``.
        trace_tool_calls : bool
            Whether the registered-tool calls are recorded for the result's
            ``usage_report`` (``None`` when ``False``; CodeAct also stops
            recording them). Budgets do not read it. Defaults to ``True``.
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
            name=name,
            description=description,
            llm_engine=llm_engine,
            record_enabled=record_enabled,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            inputs_to_context=inputs_to_context,
            response_to_context=response_to_context,
            response_to_post=response_to_post,
            use_runtime_context=use_runtime_context,
            records_window=records_window,
        )

        self.sandbox = sandbox if isinstance(sandbox, Sandbox) else Sandbox(sandbox, is_codeact=self._IS_CODEACT)

        if type(regeneration_limit) is not int or regeneration_limit < 0:
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: regeneration_limit must "
                f"be an int >= 0; got {regeneration_limit!r}."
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
            raise ToolAgentError(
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

    def _render_instructions(self, task: AgentTask) -> None:
        """Render the user instructions into ``task.instructions``.

        1. No instructions: return.
        2. Invoke it once with only its own parameter names from
           ``task.agentic_inputs``; a non-``str`` result raises ``TypeError``.
        """
        instructions = self._instructions
        if instructions is None:
            return
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in instructions.parameters if p.name in task.agentic_inputs
        }
        text = instructions.invoke(inputs).result
        if not isinstance(text, str):
            raise TypeError(
                f"{self.full_name}: instructions ({instructions.name!r}) returned "
                f"{type(text).__name__}; instructions must render to a str."
            )
        task.instructions = text

    async def _async_render_instructions(self, task: AgentTask) -> None:
        """Async twin of ``_render_instructions`` (awaits ``async_invoke``)."""
        instructions = self._instructions
        if instructions is None:
            return
        inputs = {
            p.name: task.agentic_inputs[p.name]
            for p in instructions.parameters if p.name in task.agentic_inputs
        }
        text = (await instructions.async_invoke(inputs)).result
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
        3. STATE: the assistant draft and the family's ``_REJECTION_NOTICE``
           (with ``issues`` filled in) join ``task.task_messages``; the next
           render sends them.
        """
        # RULE: the regeneration budget is spent -> raise
        if rejections >= self._regeneration_limit:
            detail = self._exhaustion_detail(task)
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: regeneration budget "
                f"exhausted after {rejections + 1} attempt(s). "
                f"Last feedback: {issues}"
                + (f"\n\n{detail}" if detail else "")
            )
        task.regenerations_used += 1  # STATE
        # STATE: the pair joins the frame; the next render sends it
        task.task_messages.extend([
            {"role": "assistant", "content": raw_output},
            {"role": "user", "content": self._REJECTION_NOTICE.format(issues=issues)},
        ])

    def _exhaustion_detail(self, task: ToolAgentTask) -> str:
        """Extra text for the budget-exhausted error of ``_reject_draft``; ``""``
        here. A family with failure state to show overrides it."""
        return ""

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
    # Task seeding and lifecycle hooks (abstract, no shared body)
    # ------------------------------------------------------------------ #
    def _seed_task(self, task: ToolAgentTask) -> None:
        """
        Copy the context values, add one read-only ``task_result_i`` entry per
        visible prior turn, then check that every context name is usable in a
        script.

        Runs after ``_seed_context``; ``task.context`` already holds the
        conversation's variables, runtime and input-bound values.

        1. Every value in ``task.context`` is replaced by ``best_effort_copy``
           (one memo for the whole task), so the task never works on the
           caller's or the conversation's objects: they change only through
           ``_write_context`` after the task.
        2. For ``i, turn in enumerate(task.turns)`` (the enumeration
           ``summarize`` uses, so ``i`` matches the history labels): the
           turn's ``generated_response``, copied the same way, becomes a
           ``readonly`` variable named ``task_result_{i}`` with
           ``preview_limit=0`` and no description. A result that is not data is
           skipped (its index stays unused).
        3. Written straight into ``task.context``, not through
           ``_write_context``: the copies and entries stay out of
           ``task.changed_context`` and are never persisted.
        4. RULE: no context name is also a registered tool id, and none is a
           framework name, a Python builtin or a ``_SUB_`` name. Either raises
           ``AgentInvocationError`` before any model call.
        """
        memo: dict[int, Any] = {}
        for name, variable in list(task.context.items()):
            task.context[name] = replace(variable, value=best_effort_copy(name, variable.value, memo))
        for i, turn in enumerate(task.turns):
            value = turn.generated_response
            # RULE: context is data only, so no later turn or agent receives a
            # function or other capability this way; that turn gets no entry
            if find_non_data(value) is not None:
                continue
            name = f"{TASK_RESULT_PREFIX}{i}"
            task.context[name] = ContextVariable(
                name=name, value=best_effort_copy(name, value, memo), readonly=True, preview_limit=0
            )
        clashes = script_context_clashes(task.context, self._sandbox)
        if clashes:
            raise AgentInvocationError(
                f"{type(self).__name__}.{self.name}: context variable name(s) "
                f"unusable in a script: {clashes!r} are also registered tool ids. "
                "Rename or forget the variable, or rename the tool with to_tool."
            )
        reserved = script_reserved_context_names(task.context)
        if reserved:
            raise AgentInvocationError(
                f"{type(self).__name__}.{self.name}: context variable name(s) "
                f"unusable in a script: {reserved!r} are reserved (a framework name, "
                "a Python builtin or a `_SUB_` name). Rename or forget the "
                "variable; a runtime-context key is renamed at the call."
            )

    def result_payload_from_task(self, task: ToolAgentTask, result: Any) -> dict[str, Any]:
        """Base payload plus ``regenerations_used``."""
        payload = super().result_payload_from_task(task, result)
        payload.update(regenerations_used=task.regenerations_used)
        return payload

    @abstractmethod
    def think(self, task: AgentTask) -> AgentTask:
        """Every model call of the round, including validation/regeneration
        retries; ends with staged work for ``prepare``; no tool effects.
        Hard-abstract -- every family has genuine generation work here."""
        ...

    @abstractmethod
    async def async_think(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``think``. No default — real I/O of its own."""
        ...

    @abstractmethod
    def prepare(self, task: AgentTask) -> AgentTask:
        """A no-op in both families: arguments resolve inside
        ``run_statement``. Left abstract so a future family decides."""
        ...

    @abstractmethod
    async def async_prepare(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``prepare``."""
        ...

    @abstractmethod
    def act(self, task: AgentTask) -> AgentTask:
        """Effects: dispatch tools, bind results into ``task.context`` via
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
    def to_dict(self) -> dict[str, Any]:
        """Return a diagnostic snapshot of this ToolAgent.

        Extends the base Agent snapshot with tool/knob diagnostics.
        """
        d = super().to_dict()
        d.update({
            "regeneration_limit": self.regeneration_limit,
            "trace_tool_calls": self._trace_tool_calls,
            "instructions": (
                None if self._instructions is None else self._instructions.to_dict()
            ),
            "sandbox": self._sandbox.to_dict(),
        })
        return d
