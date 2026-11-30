"""
ToolAgent: shared ancestor for every tool-registering Agent family.

Owns the surface that ``PlanActAgent`` and ``ReActAgent`` share: the tool
registry (a ``ToolBox``, keyed by tool name), the optional user-defined ``instructions``, the one execution knob common to
every grammar (``regeneration_limit``; each family owns its own budget), the
two lifecycle helpers both families use (``_reject_draft``, ``_commit``), the
Python-grammar hooks both families share (the builtins preamble, tool-name and
context-name checks, the dispatch-tool lookup), and the context-native task
frame. There are no registered constants: a value the model may reference lives in
``task.context`` (conversation variables, runtime and input-bound values, and
the ``task_result_i`` entries ``_seed_task`` adds), shown in the runtime
context block like any other variable.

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

import copy
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    ClassVar,
    Literal,
    Mapping,
    Optional,
)
from collections.abc import Iterable, Sequence

from .base import Agent
from ..models.agents.statement_models import Statement
from ..models.agents.records import AgentRecord
from ..models.agents.context import ContextVariable
from ..models.agents.tasks import AgentTask, ToolAgentTask
from ..exceptions import (
    AgentInvocationError,
    ToolAgentError,
)
from ..constants.agents import ATTR_CALL_ALIAS, PY_BUILTIN_ALIAS, TASK_RESULT_PREFIX
from ..constants.prompts import (
    BUILTINS_PREAMBLE,
    DEFAULT_PRE_INVOKE,
    INSTRUCTIONS_PRECEDENCE,
    TOOLS_PREAMBLE,
)
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..a2a import A2AClientHub
from ..models.results.agents import ToolAgentResult
from ..utils.agents import build_usage_report
from ..utils.rendering import frame_content
from ..utils.script import script_context_clashes
from ..utils.statements import render_statements
from .tools import attr_call_tool, builtin_call_tool
from .toolbox import ToolBox


class ToolAgent(Agent, ABC):
    """
    Abstract base shared by every tool-registering Agent family: tool
    registry, optional user-defined instructions, the context-native task
    frame, and execution knobs. See module docstring for the full rationale.

    What this class owns:

    - The tool registry: a ``ToolBox`` (``agents/toolbox.py``) seeded from
      ``tools`` at construction, with the public ``register_tool``/
      ``register_tools``/``list_tools``/``has_tool``/``get_tool``/
      ``remove_tool``/``clear_tools``/``tools_context`` delegating to it. Tools
      are keyed by ``name``, never the dotted ``full_name``; the box rejects
      names a statement could never reach.
    - ``instructions`` (construction-time only, read-only property returning
      the instructions invokable or ``None``): standing user guidance rendered once per
      invoke into ``task.instructions`` and placed after the tools frame inside
      a ``USER-DEFINED INSTRUCTIONS`` frame, only when instructions are set.
    - ``regeneration_limit``, the only shared knob, and the two shared
      lifecycle helpers: ``_reject_draft`` (count a rejected draft, queue the
      family's ``_REJECTION_NOTICE`` as feedback, raise once the budget is
      spent) and ``_commit`` (file executed statements, bind their targets).
    - ``_seed_task``: one read-only ``task_result_i`` context entry per
      visible prior turn (``render_turn`` labels the history with the same
      names), then a check that no context name is one a statement could not
      use.
    - ``_dispatch_tools`` (the toolbox plus the builtin and method dispatchers
      under their reserved names) and ``_namespace`` (the context's current
      values): what a statement runs against.
    - The concrete ``_render_task_messages`` frame and the shared
      ``_render_system_message``: framed ``TOOL-CALLING INSTRUCTIONS``
      (the family's ``TOOL_INSTRUCTIONS``), framed ``AVAILABLE TOOLS``
      (``_render_tools()``: ``TOOLS_PREAMBLE``, the tool list, then
      ``BUILTINS_PREAMBLE``), then the framed user instructions.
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
      them (``_commit``), then recover (``_recover``) or conclude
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
    #: What the model is told when a draft is rejected; each family sets it
    #: from ``constants/prompts.py``. ``{issues}`` is filled by ``_reject_draft``.
    _REJECTION_NOTICE: ClassVar[str]
    result_cls: ClassVar[type[ToolAgentResult]] = ToolAgentResult

    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        instructions: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        tools: Optional[list[AtomicInvokable | Callable | MCPClientHub | A2AClientHub]] = None,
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
        tools : list | None
            Construction-time convenience: registered via ``register_tools()``
            if given.
        pre_invoke, post_invoke, inputs_to_context, response_to_context,
            response_to_post, use_runtime_context, record_enabled,
            records_window
            Forwarded to ``Agent.__init__`` unchanged (``record_enabled``
            defaults to ``True``).
        regeneration_limit : int
            Bounded-attempts ceiling for regenerating one generation's
            malformed/invalid draft before raising. Always a plain ``int``,
            never ``None``. Defaults to ``5``.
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

        self._toolbox = ToolBox(tools)  # a duplicate name in the seed batch raises

        if type(regeneration_limit) is not int or regeneration_limit < 0:
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: regeneration_limit must "
                f"be an int >= 0; got {regeneration_limit!r}."
            )
        self._regeneration_limit = regeneration_limit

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
    @property
    def _dispatch_tools(self) -> dict[str, AtomicInvokable]:
        """The tools a statement step can dispatch to: the registered toolbox plus
        the builtin and method dispatchers under their reserved names."""
        return {**self._toolbox, PY_BUILTIN_ALIAS: builtin_call_tool, ATTR_CALL_ALIAS: attr_call_tool}

    @staticmethod
    def _namespace(task: ToolAgentTask) -> dict[str, Any]:
        """The context's current values, the snapshot a statement runs against."""
        return {name: variable.value for name, variable in task.context.items()}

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
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: regeneration budget "
                f"exhausted after {rejections + 1} attempt(s). "
                f"Last feedback: {issues}"
                + (
                    f"\n\nFailures this round:\n{render_statements(task.round_failures)}"
                    if task.round_failures
                    else ""
                )
            )
        task.regenerations_used += 1  # STATE
        # STATE: the pair joins the frame; the next render sends it
        task.task_messages.extend([
            {"role": "assistant", "content": raw_output},
            {"role": "user", "content": self._REJECTION_NOTICE.format(issues=issues)},
        ])

    def _commit(self, task: ToolAgentTask, results: Sequence[Statement]) -> list[Statement]:
        """
        File the executed statements, bind their targets, return the failed ones.

        A failed statement joins ``failed_statements``; a done one joins
        ``completed`` and, when it has a target, is collected for one
        ``_write_context`` that binds every success even when others failed. A
        bare call has no target, so its value is discarded.
        """
        failed: list[Statement] = []
        bound: dict[str, Any] = {}
        for statement in results:
            if statement.status == "failed":
                failed.append(statement)
                task.failed_statements.append(statement)  # STATE
                continue
            task.completed.append(statement)  # STATE
            if statement.target is not None:
                bound[statement.target] = statement.value
        # STATE: one write binds every success, even when others failed
        self._write_context(task, bound, create=True)
        return failed

    # ------------------------------------------------------------------ #
    # Tool registry (delegates to the ToolBox)
    # ------------------------------------------------------------------ #
    def register_tool(
        self,
        tool: AtomicInvokable | Callable | MCPClientHub | A2AClientHub,
        name: str | None = None,
        description: str | None = None,
        *,
        name_collision_policy: Literal["raise", "skip", "replace"] = "raise",
    ) -> bool:
        """Register one tool under its own ``name`` (see ``ToolBox.register_tool``);
        returns whether it was newly registered."""
        return self._toolbox.register_tool(
            tool, name, description, name_collision_policy=name_collision_policy
        )

    def register_tools(
        self,
        tools: list[AtomicInvokable | Callable | MCPClientHub | A2AClientHub],
        *,
        name_collision_policy: Literal["raise", "skip", "replace"] = "raise",
    ) -> bool:
        """Register a mixed batch (see ``ToolBox.register_tools``); returns
        ``True`` iff every item was newly registered."""
        return self._toolbox.register_tools(tools, name_collision_policy=name_collision_policy)

    def tools_context(self) -> str:
        """Every registered tool rendered for the prompt (``ToolBox.render``)."""
        return self._toolbox.render()

    def list_tools(self) -> dict[str, AtomicInvokable]:
        """Shallow copy of the toolbox, keyed by tool name."""
        return dict(self._toolbox)

    def has_tool(self, tool_id: str) -> bool:
        """Return ``True`` if ``tool_id`` (a tool name) is registered."""
        return tool_id in self._toolbox

    def get_tool(self, tool_id: str) -> AtomicInvokable:
        """Return the registered invokable for ``tool_id``.

        Raises
        ------
        ToolAgentError
            If ``tool_id`` is not registered.
        """
        if tool_id not in self._toolbox:
            raise ToolAgentError(f"{type(self).__name__}.{self.name}: unknown tool {tool_id!r}.")
        return self._toolbox[tool_id]

    def remove_tool(self, tool_id: str) -> bool:
        """Remove the tool stored under ``tool_id``; ``False`` if it was not registered."""
        return self._toolbox.remove_tool(tool_id)

    def clear_tools(self) -> None:
        """Remove every registered tool."""
        self._toolbox.clear_tools()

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
           the last message's content.
        """
        index = kwargs["index"]
        messages = super().render_turn(turn, **kwargs)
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
        The ``AVAILABLE TOOLS`` body: ``TOOLS_PREAMBLE``, ``tools_context()``
        (an empty tool list drops its part), then the permitted Python builtins
        text.
        """
        parts = (TOOLS_PREAMBLE, self.tools_context(), BUILTINS_PREAMBLE)
        return "\n\n".join(part for part in parts if part)

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        """
        Render the system message as up to three framed sections.

        1. ``TOOL-CALLING INSTRUCTIONS``: the family's ``TOOL_INSTRUCTIONS``.
        2. ``AVAILABLE TOOLS``: ``_render_tools()``.
        3. With instructions: ``INSTRUCTIONS_PRECEDENCE``, then
           ``task.instructions`` (rendered by ``pre_process``) in its
           ``USER-DEFINED INSTRUCTIONS`` frame.

        Sections are joined by a blank line. Carries no budget text: per-call
        facts belong in the directive.
        """
        sections = [
            frame_content(self.TOOL_INSTRUCTIONS, "TOOL-CALLING INSTRUCTIONS"),
            frame_content(self._render_tools(), "AVAILABLE TOOLS"),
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
        Add one read-only ``task_result_i`` entry per visible prior turn.

        Runs after ``_seed_context``; ``task.context`` already holds the
        conversation's variables, runtime and input-bound values.

        1. For ``i, turn in enumerate(task.turns)`` (the enumeration
           ``summarize`` uses, so ``i`` matches the history labels): the
           turn's ``generated_response``, deep-copied (an uncopyable result is
           used as-is, never an error), becomes a ``readonly`` variable named
           ``task_result_{i}`` with ``preview_limit=0`` and no description.
        2. Written straight into ``task.context``, not through
           ``_write_context``: the entries stay out of ``task.changed_context``
           and are never persisted.
        3. Any context name a statement could not use unambiguously (a Python
           keyword, or a registered tool id) raises ``AgentInvocationError``
           before any model call.
        """
        for i, turn in enumerate(task.turns):
            value = turn.generated_response
            try:
                value = copy.deepcopy(value)
            except Exception:
                pass
            name = f"{TASK_RESULT_PREFIX}{i}"
            task.context[name] = ContextVariable(
                name=name, value=value, readonly=True, preview_limit=0
            )
        clashes = script_context_clashes(task.context, self._toolbox)
        if clashes:
            detail = "; ".join(f"{n!r} is {why}" for n, why in clashes.items())
            raise AgentInvocationError(
                f"{type(self).__name__}.{self.name}: context variable name(s) "
                f"unusable in a script: {detail}. Rename or forget the "
                "variable, or rename the tool with to_tool."
            )

    def result_payload_from_task(self, task: ToolAgentTask, result: Any) -> dict[str, Any]:
        """Base payload plus the tool-agent fields (usage report, failed-call
        count, regenerations)."""
        payload = super().result_payload_from_task(task, result)
        payload.update(
            usage_report=build_usage_report((*task.completed, *task.failed_statements)),
            failed_call_count=len(task.failed_statements),
            regenerations_used=task.regenerations_used,
        )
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
            "instructions": (
                None if self._instructions is None else self._instructions.to_dict()
            ),
            "tools": {
                name: tool.to_dict()
                for name, tool in self._toolbox.items()
            },
        })
        return d
