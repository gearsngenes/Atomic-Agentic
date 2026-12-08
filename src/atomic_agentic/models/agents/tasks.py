from __future__ import annotations

from dataclasses import dataclass, field
from types import CodeType
from typing import Any, Optional

from ...constants.core import NO_VAL
from .script_models import ScriptAttempt
from .statement_models import Statement
from .context import ContextVariable
from .records import AgentRecord, LLMRecord

__all__ = [
    "AgentTask",
    "ToolAgentTask",
    "ToolStatementTask",
    "PlanActTask",
    "ReActTask",
    "CodeActTask",
    "ThinkingTask",
    "ScratchpadTask",
    "PlanAskTask",
    "SelfAskTask",
]


@dataclass(slots=True)
class AgentTask:
    """
    Base run-task contract for one Agent invocation.

    Drives an invocation through ``create_task`` then
    ``think``/``prepare``/``act`` each round. ``BasicAgent`` uses this base
    class directly; it needs nothing beyond these fields.

    Fields
    ------
    turns : list[AgentRecord]
        The selected conversation turns for this invocation (same list
        ``create_task`` pinned). Used for ``prev`` linkage when
        building the completed record (``turns[-1]``, if any).

    inputs : dict[str, Any]
        The full, untouched ``inputs`` mapping from the base ``Agent``
        invocation lifecycle.

    user_prompt : str
        The fully-resolved prompt string produced by ``pre_invoke`` for this
        invocation (matches ``AgentRecord.user_prompt`` 1:1). Defaults to
        ``""`` so a task can exist before ``pre_process`` runs; ``pre_process``
        always overwrites it.

    thinking_complete : bool
        ``True`` when the task needs no further thinking before ``act``.
        Defaults to ``True`` (a single-phase agent has nothing to think
        about). ``ThinkingTask`` defaults it to ``False`` and
        ``ThinkingAgent.think`` is its only writer. Tool families do not use
        it.

    instructions : str
        The main instructions rendered once per invoke by the agent's
        ``_render_instructions`` hook (the last step of ``pre_process``).
        Empty until then, and empty for an agent with no instructions.
        The system message reads it; nothing else writes it.

    llm_records : list[LLMRecord]
        Accumulator for every LLM generation made while producing this
        invocation's result. Read exactly once, at loop-close, to populate
        the completed record's ``llm_records`` tuple.

    complete : bool
        Loop termination flag. The base lifecycle loop is
        ``while not task.complete: task = think(task); task = prepare(task);
        task = act(task)``.

    generated_response : Any
        The record's produced-response equivalent — raw LLM text for
        ``BasicAgent``, the executed return-tool value for ``ToolAgent``
        and its subclasses. ``NO_VAL`` until ``act`` sets it on the round
        that completes the task.

    historic_messages : list[dict[str, str]]
        Rendered ``turns``, built lazily once per invoke by
        ``Agent.summarize`` and reused for the rest of it.
        Never rebuilt mid-invoke — turn-rendering is phase-invariant,
        governed only by the bound conversation's preview limits, read from
        the conversation (``task.conversation``) when it is built.

    task_messages : list[dict[str, str]]
        The task-message list most recently built by ``_render_task_messages``
        (what ``LLMRecord`` copies right after a render). A family that retries
        within a phase builds it once per phase and grows it with
        ``additional_messages``, clearing it at its own phase boundary (e.g.
        ``PlanActAgent`` once planning finishes). A family that never retries
        (``ThinkingAgent``) rebuilds it on every call.

    conversation : str | None
        Registry key of the conversation this invocation is bound to. ``None``
        until ``create_task`` populates it.

    context : dict[str, ContextVariable]
        Per-call working copy of the bound conversation's context, seeded by
        ``create_task`` (a shallow copy; the variables are shared frozen
        objects). ``Agent._write_context`` is its only writer: ``create_task``
        replaces or creates variables from the call's ``runtime_context`` dict
        (when the agent's ``use_runtime_context`` is on) and then from
        ``inputs_to_context``, and ``post_process`` replaces or creates
        variables from ``response_to_context``. Any other writer (subclass loop
        steps) must call ``_write_context``, or skip or raise on a ``readonly``
        variable itself. This dict is not guarded. Persistence beyond the call
        is ``record``'s: see ``changed_context``.

    changed_context : set[str]
        Names ``_write_context`` wrote during this call (created or replaced).
        ``record`` offers only these to the conversation, so a name the call
        never wrote is never persisted and never overwrites a newer value.
        Empty until a write happens.

    pre_inputs, post_inputs, agentic_inputs : dict[str, Any]
        Views of ``inputs`` sliced by consumer (pre-invoke, post-invoke,
        agent-specific -- the names the agent's parameter sources declare,
        i.e. the instructions). ``agentic_inputs`` is the union over all
        sources; each source takes only its own names from it. A name
        consumed by more than one goes into every
        bucket that declares it. ``post_process`` then overlays the response
        pieces bound by ``response_to_post`` onto ``post_inputs`` (always names
        the post stage declares), so afterwards it is exactly what
        ``post_invoke`` received.

    run_id : str | None
        Identity shared by the result and the record built from this task.
        ``None`` when the agent does not record (``record_enabled`` False).
        Set by ``create_task``.
    """
    turns: list[AgentRecord]
    inputs: dict[str, Any]

    user_prompt: str = ""
    llm_records: list[LLMRecord] = field(default_factory=list)
    complete: bool = False
    generated_response: Any = NO_VAL
    historic_messages: list[dict[str, str]] = field(default_factory=list)
    task_messages: list[dict[str, str]] = field(default_factory=list)

    conversation: str | None = None
    context: dict[str, ContextVariable] = field(default_factory=dict)
    changed_context: set[str] = field(default_factory=set)
    pre_inputs: dict[str, Any] = field(default_factory=dict)
    post_inputs: dict[str, Any] = field(default_factory=dict)
    agentic_inputs: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None
    thinking_complete: bool = True
    instructions: str = ""


@dataclass(slots=True)
class ToolAgentTask(AgentTask):
    """
    Base task shape shared by every concrete ``ToolAgent`` family. Carries
    only what is not tied to a grammar; the statement families add their
    fields in ``ToolStatementTask``.

    Fields
    ------
    regenerations_used : int
        Cumulative regeneration attempts consumed across every generation
        call this run -- irreducible; a rejected/regenerated draft leaves
        no artifact anywhere else to derive this from (contrast
        ``PlanActTask.tool_calls_used``, fully derivable from the statements).

    Result bindings and referenceable prior results live in ``task.context``
    (``task_result_i`` entries seeded by ``ToolAgent._seed_task``; run-local
    bindings written through ``Agent._write_context``), not on this task.
    """
    regenerations_used: int = 0


@dataclass(slots=True)
class ToolStatementTask(ToolAgentTask):
    """
    The statement family's task (``PlanActAgent``/``ReActAgent``): the
    statements that ran or failed this run and the latest failed round.

    Fields
    ------
    completed : list[Statement]
        Every statement that ran to the end this run (status ``done``), in
        commit order. Becomes the owning record's ``statements`` tuple
        verbatim at commit time.

    failed_statements : list[Statement]
        Every statement that failed this run (status ``failed``), in the order
        observed. A failed statement keeps the steps that ran and the failing
        step's ``error``. A statement that never ran is held by the family
        (``PlanActTask.pending``) and is never recorded.

    round_failures : list[Statement]
        The latest round's failed statements: set by ``ToolAgent._commit``/
        ``_recover`` on a failure, cleared by the family after an accepted
        draft and kept through an invalid-draft regeneration. Non-empty means
        "the last round failed" (a repair round for ``PlanActAgent``, a
        redirected round for ``ReActAgent``).
    """
    completed: list[Statement] = field(default_factory=list)
    failed_statements: list[Statement] = field(default_factory=list)
    round_failures: list[Statement] = field(default_factory=list)


@dataclass(slots=True)
class PlanActTask(ToolStatementTask):
    """
    PlanActAgent-flavored task, a ``ToolStatementTask`` subclass. Adds the
    scheduled ``pending`` batches, the repair counter and the calls-only
    ``tool_calls_used``.

    No __post_init__ -- matches AgentTask's own family-wide convention of
    zero constructor-time validation (an in-flight, internal-only object,
    not a real boundary, per 01-overview.md Section 4).

    Fields
    ------
    pending : list[list[Statement]]
        The scheduled batches of the accepted plan that have not run yet, in
        run order (``pending[0]`` runs next). A failure clears it; a repair
        plan refills it.

    repair_rounds_used : int
        Framework-granted repair rounds so far this invoke; never counts the
        free initial plan. Checked against ``replanning_limit`` before another
        is granted.
    """
    pending: list[list[Statement]] = field(default_factory=list)
    repair_rounds_used: int = 0

    @property
    def tool_calls_used(self) -> int:
        """
        Tool calls spent this run, derived: ``calls_used`` over ``completed``
        and ``failed_statements`` (steps of kind "tool" that ran or failed). A
        plain assignment or a bare return spends nothing; a failed call counts.
        """
        from ...utils.statements import calls_used
        return calls_used([*self.completed, *self.failed_statements])


@dataclass(slots=True)
class ReActTask(ToolStatementTask):
    """
    ReActAgent-flavored task: one Python statement generated, validated and
    run per round -- the per-step sibling to ``PlanActTask``'s one-shot plan.
    ``completed``/``failed_statements``/``round_failures`` are inherited from
    ``ToolStatementTask``; only the field and property below are
    ``ReActAgent``-specific.
    Result bindings live in ``task.context`` (written through
    ``Agent._write_context``).

    No fixed-size preallocated board and no observability-decay window --
    every round renders the sources of ``completed`` (plus ``round_failures``)
    as the steps block, and the bound values through the context block. No
    ``__post_init__`` -- an in-flight, internal-only object, not a real
    construction-time boundary.

    Fields
    ------
    statement : Statement | None
        The statement this round compiled (``compile_statements(limit=1)``).
        ``think()`` sets it; ``act()`` runs it, files the result under
        ``completed`` or ``failed_statements`` and clears it. ``None``
        between rounds.

    statements_used : int
        Rounds spent, derived: ``len(completed) + len(failed_statements)``. A
        statement that ran or failed costs one round; a regeneration is free.
    """
    statement: Optional[Statement] = None

    @property
    def statements_used(self) -> int:
        return len(self.completed) + len(self.failed_statements)


@dataclass(slots=True)
class CodeActTask(ToolAgentTask):
    """
    CodeActAgent task: one whole script generated, vetted and run per attempt.

    Fields
    ------
    script : str
        The accepted draft staged for ``act``; ``""`` when none is staged.
        ``think`` sets it, ``act`` clears it.

    code : CodeType | None
        That draft rewritten and compiled; set and cleared with ``script``.

    attempts : list[ScriptAttempt]
        Every script run this invoke, failed ones included; ``act`` appends.
    """
    script: str = ""
    code: Optional[CodeType] = None
    attempts: list[ScriptAttempt] = field(default_factory=list)

    @property
    def rewrites_used(self) -> int:
        """Attempts after the first."""
        return max(len(self.attempts) - 1, 0)


@dataclass(slots=True)
class ThinkingTask(AgentTask):
    """
    ThinkingAgent-family task.

    Thinking is in progress while ``thinking_complete`` is ``False`` (this task's
    default, unlike the base task's). The base ``ThinkingAgent.think`` sets it
    from its ``_thinking_done`` hook at the start of every pass; nothing else
    writes it. Once true, ``act`` makes the reply call.

    Fields
    ------
    thoughts : list[Any]
        Task-local list of thoughts, appended by the strategy's
        ``_generate_thoughts``. Each element may be any type, including nested
        structures; how they are rendered and interpreted is the strategy's
        (``_render_thoughts``). Persisted onto the completed
        ``ThinkingAgentRecord.thoughts`` tuple verbatim by
        ``_build_record_from_task``. There is no round counter or budget here:
        those, if any, belong to the strategy.
    """
    thinking_complete: bool = False
    thoughts: list[Any] = field(default_factory=list)


@dataclass(slots=True)
class ScratchpadTask(ThinkingTask):
    """
    ScratchpadAgent task.

    Fields
    ------
    more_thinking_required : bool
        The model's latest "keep thinking" decision under ``stop_early``.
        ``True`` (the default) means the model has not ended thinking;
        ``ScratchpadAgent._generate_thoughts`` overwrites it after every
        thinking call when ``stop_early`` is on and never touches it
        otherwise.

    thinking_instructions : str
        The thinking instructions rendered once per invoke by the agent's
        ``_render_instructions`` hook (the last step of ``pre_process``).
        Empty until then, and empty when ``thinking_rounds`` is 0 at
        pre-process time. The system message reads it; nothing else writes it.
    """
    more_thinking_required: bool = True
    thinking_instructions: str = ""


@dataclass(slots=True)
class PlanAskTask(ThinkingTask):
    """
    PlanAskAgent task.

    Fields
    ------
    questions : tuple[str, ...]
        The question plan: resolved once per invoke by the agent's plan step
        (the instructions render hook, the last step of ``pre_process``) and
        never changed afterwards. A tuple snapshot, so a later edit to the
        agent's list or generator cannot change a run. Empty until the plan
        step runs, and empty when the plan is empty. The thinking round index
        is ``len(thoughts)``; nothing else writes this field.

    thinking_instructions : str
        The user's thinking instructions, rendered once per invoke by the
        agent's render hook after the plan step. Empty until then, and empty when
        the plan is empty (thinking never runs). The thinking system message
        reads it; nothing else writes it.
    """
    questions: tuple[str, ...] = ()
    thinking_instructions: str = ""


@dataclass(slots=True)
class SelfAskTask(ThinkingTask):
    """
    SelfAskAgent task.

    Fields
    ------
    next_question : str
        The question the next thinking round answers; ``""`` means no question
        is pending. ``pre_process`` seeds it from the agent's opening question
        before the first ``think``; each round replaces it with the model's
        followup, or ``""`` when thinking ends (a null or blank followup under
        ``stop_early``, or the last round). Empty by default, and empty when
        ``thinking_rounds`` is 0 at pre-process time.

    thinking_instructions : str
        The user's thinking instructions, rendered once per invoke by the
        agent's render hook. Empty until then, and empty when ``thinking_rounds``
        is 0 at pre-process time. The thinking system message reads it; nothing
        else writes it.
    """
    next_question: str = ""
    thinking_instructions: str = ""
