"""
PlanActAgent: one generated plan, scheduled into batches and run a batch at a time.

The model writes a whole plan in one reply (a single fenced ``python`` block).
The agent compiles it to ``Statement``s on the shared statement core
(``utils/statements.py``: compile, check, run, count, render), vets the whole
plan, and schedules it with ``plan_batches``. The grammar is ReAct's:
``<tool>(...)``, ``<var> = <expr>``, a bare call, ``return`` and
``return <expr>``; calls nest and run innermost first; there are no
conditionals, loops or comprehensions.

Scheduling: statements are packed contiguously in source order into batches of
statements that may run at once (no read/write overlap; a method call writes
its receiver). A bare call is an ordinary statement; a ``return`` always runs
alone. ``statement_concurrency_limit`` caps a batch (``1``, the default, is
sequential). Arguments are resolved inside ``run_statement`` against a snapshot
of the context, so a resolution failure is a failed step like a tool failure.
Each batch is committed as a unit: done statements go to ``completed`` and their
targets are written once to the context; failed ones go to ``failed_statements``
with the steps that ran. Hoisted values stay in the statement and the record,
never the context.

Failure: the batch finishes, nothing new launches, and the rest of the plan is
dropped (it is neither shown to the model nor recorded). With the repair budget
spent (``replanning_limit``, default ``0``) the failure is raised as a
``ToolAgentError`` chained from the first failed step's error. Otherwise a repair
round shows the model the work completed so far and this round's failures, and
asks for a new plan for what is left. A plan with no ``return``, or an empty
plan, finishes as ``None`` once it drains cleanly.

Cost: ``tool_calls_limit`` counts registered-tool calls only. A builtin or
method call, a plain assignment and a bare return spend nothing; a failed tool
call counts. The limit is checked against the
whole plan at generation. An invalid plan is regenerated as its own exchange
under ``regeneration_limit``.

Sync and async: ``act`` runs a batch of one statement inline on the caller's
thread through ``run_statement``; a larger batch (only possible when
``statement_concurrency_limit`` > 1) runs on a ``ThreadPoolExecutor`` with one
worker per statement. ``async_act`` runs the batch under ``asyncio.gather``.
Statements of a batch are independent by construction, and every statement of
the batch runs even after another one failed, so both modes reach the same
outcome. Worker threads do not carry thread-local state or ContextVars, and
tools must be thread-safe, as on the async path. A bare call's value is
discarded; assign it to keep it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, ClassVar, Mapping, Optional

from ..mcp.mcp_client_hub import MCPClientHub
from ..a2a.a2a_client_hub import A2AClientHub

from .sandbox import Sandbox
from .toolstatementagent import ToolStatementAgent
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
    NOTHING_COMPLETED,
    ONESHOT_PLANNER_PROMPT,
    PLAN_COMPLETED_HEADING,
    PLAN_DIRECTIVE,
    PLAN_LIMIT_LINE,
    PLAN_REJECTION_NOTICE,
    PLAN_REPAIR_DIRECTIVE,
    PLAN_REPAIR_REMAINING,
    PLAN_ROUND_HEADING,
)
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..models.agents.statement_models import Statement
from ..models.agents.records import LLMRecord, PlanActAgentRecord
from ..models.agents.tasks import PlanActTask
from ..models.results.agents import PlanActAgentResult
from ..exceptions import BlackboardParseError, ToolAgentError
from ..utils.statements import (
    async_run_statement,
    check_statements,
    compile_statements,
    plan_batches,
    render_statements,
    run_statement,
)


class PlanActAgent(ToolStatementAgent):
    """
    One-shot-planning tool-invoking agent, a ``ToolStatementAgent`` sibling of
    ``ReActAgent``: one generated plan of Python-style statements, scheduled
    into conflict-free batches (see the module docstring for the grammar,
    scheduling, failure and cost rules).

    There is no voluntary continuation: a second round starts only when a
    statement fails. A failure grants up to ``replanning_limit`` repair rounds
    (always an ``int`` >= 0, default ``0``; the free initial plan never counts)
    and raises once that budget is spent. ``regeneration_limit`` bounds how
    often one round's invalid draft may be regenerated, and
    ``tool_calls_limit`` (default ``None``, no cap) the tool calls across the
    run.

    Values live in ``task.context``: a plan may reference any context variable
    by name (conversation, runtime and input-bound values, a prior turn's
    result as the read-only ``task_result_i``, and every name an earlier
    statement of this invoke bound). A writable name is updated in place, and
    only declared destinations persist (see ``Agent.record``).

    Tool registration, ``instructions``, shared rendering and ``_reject_draft``
    are inherited from ``ToolAgent``, ``_commit`` from ``ToolStatementAgent``;
    this class owns the plan
    lifecycle (its ``_vet``, ``_recover`` and ``_conclude`` steps) and the
    ``tool_calls_limit``, ``replanning_limit`` and
    ``statement_concurrency_limit`` knobs. ``statement_concurrency_limit`` caps
    a batch in both modes: the sync ``act`` runs a multi-statement batch on
    worker threads (no thread-local state or ContextVars carried over; tools
    must be thread-safe), the async ``async_act`` under ``gather``.
    """

    _TASK_CLS = PlanActTask
    result_cls: ClassVar[type[PlanActAgentResult]] = PlanActAgentResult
    TOOL_INSTRUCTIONS = ONESHOT_PLANNER_PROMPT
    _REJECTION_NOTICE = PLAN_REJECTION_NOTICE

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
        tool_calls_limit: Optional[int] = None,
        regeneration_limit: int = 5,
        trace_tool_calls: bool = True,
        statement_concurrency_limit: Optional[int] = 1,
        replanning_limit: int = 0,
    ) -> None:
        """
        ``super().__init__`` reaches ``ToolAgent`` (sandbox construction,
        ``instructions``, regeneration_limit validation+storage all happen there) -- this
        ``__init__`` only handles what's genuinely local to this class:
        ``tool_calls_limit`` (``None`` or an int >= 0, no cap by default),
        ``statement_concurrency_limit`` and ``replanning_limit`` (the planning
        prompt is the class attribute ``TOOL_INSTRUCTIONS``).
        ``statement_concurrency_limit`` is how many independent statements may
        run at once: ``1`` (default) is sequential, ``None`` unlimited.
        ``replanning_limit`` defaults to ``0`` (one-shot, raise on failure); it
        counts repair rounds only, never the free initial plan.
        """
        super().__init__(
            name=name,
            description=description,
            llm_engine=llm_engine,
            record_enabled=record_enabled,
            regeneration_limit=regeneration_limit,
            trace_tool_calls=trace_tool_calls,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            inputs_to_context=inputs_to_context,
            response_to_context=response_to_context,
            response_to_post=response_to_post,
            use_runtime_context=use_runtime_context,
            records_window=records_window,
            sandbox=sandbox,
            instructions=instructions,
        )

        self.tool_calls_limit = tool_calls_limit
        self.replanning_limit = replanning_limit
        self.statement_concurrency_limit = statement_concurrency_limit

    # ------------------------------------------------------------------ #
    # Construction-time / mutable knobs
    # ------------------------------------------------------------------ #
    @property
    def tool_calls_limit(self) -> Optional[int]:
        """Cap on the tool calls spent per invoke() run (the whole plan is
        checked against what remains at generation). ``None`` means unlimited.
        Mutable."""
        return self._tool_calls_limit

    @tool_calls_limit.setter
    def tool_calls_limit(self, value: Optional[int]) -> None:
        if value is not None and (type(value) is not int or value < 0):
            raise ToolAgentError("tool_calls_limit must be None or an int >= 0.")
        self._tool_calls_limit = value

    @property
    def replanning_limit(self) -> int:
        """Max number of framework-granted repair rounds after the free
        initial plan -- always a plain ``int``, never ``None``: an
        unbounded repair budget on a failure that's already proven itself
        unrecoverable once is a runaway-cost risk, not a legitimate use
        case, now that continuation is never voluntary. Minimum ``0`` --
        a real, legal value meaning "one-shot only, zero tolerance for
        failure," not an edge case to special-case around. Mutable, like
        ``tool_calls_limit``."""
        return self._replanning_limit

    @replanning_limit.setter
    def replanning_limit(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: replanning_limit "
                f"must be an int >= 0; got {value!r}."
            )
        self._replanning_limit = value

    @property
    def statement_concurrency_limit(self) -> Optional[int]:
        """Max statements that may run at once in one batch. ``1`` is
        sequential; ``None`` means unlimited."""
        return self._statement_concurrency_limit

    @statement_concurrency_limit.setter
    def statement_concurrency_limit(self, value: Optional[int]) -> None:
        if value is not None and (type(value) is not int or value < 1):
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: statement_concurrency_limit "
                f"must be None or an int >= 1; got {value!r}."
            )
        self._statement_concurrency_limit = value

    def to_dict(self) -> dict[str, Any]:
        """Extends ``ToolAgent.to_dict()`` with ``tool_calls_limit``,
        ``statement_concurrency_limit`` and ``replanning_limit``."""
        d = super().to_dict()
        d["tool_calls_limit"] = self._tool_calls_limit
        d["statement_concurrency_limit"] = self._statement_concurrency_limit
        d["replanning_limit"] = self._replanning_limit
        return d

    # ------------------------------------------------------------------ #
    # Record construction
    # ------------------------------------------------------------------ #
    def _build_record_from_task(self, task: PlanActTask) -> PlanActAgentRecord:
        """
        Assemble a completed ``PlanActAgentRecord`` from a finished
        ``PlanActTask``: a direct field copy.
        """
        return PlanActAgentRecord(
            **self._record_base_fields(task),
            statements=tuple(task.completed),
            failed_statements=tuple(task.failed_statements),
            regenerations_used=task.regenerations_used,
            repair_rounds_used=task.repair_rounds_used,
        )

    def result_payload_from_task(self, task: PlanActTask, result: Any) -> dict[str, Any]:
        """ToolStatementAgent payload plus ``repair_rounds_used``."""
        payload = super().result_payload_from_task(task, result)
        payload["repair_rounds_used"] = task.repair_rounds_used
        return payload

    # ------------------------------------------------------------------ #
    # Render hooks
    # ------------------------------------------------------------------ #
    def _render_steps(self, task: PlanActTask) -> str:
        """Round one has no steps block; a repair round shows the completed
        statements and this round's failures."""
        if not task.round_failures:
            return ""
        completed = render_statements(task.completed) or NOTHING_COMPLETED
        failures = render_statements(task.round_failures)
        return f"{PLAN_COMPLETED_HEADING}\n{completed}\n\n{PLAN_ROUND_HEADING}\n{failures}"

    def _render_directive(self, task: PlanActTask) -> str:
        """Round one asks for a plan (with the limit when set); a repair round
        asks for the rest (with the remaining count when a limit is set)."""
        limit = self.tool_calls_limit
        if not task.round_failures:
            directive = PLAN_DIRECTIVE
            if limit is not None:
                directive += "\n\n" + PLAN_LIMIT_LINE.format(limit=limit)
            return directive
        directive = PLAN_REPAIR_DIRECTIVE
        if limit is not None:
            remaining = max(limit - task.tool_calls_used, 0)
            directive += PLAN_REPAIR_REMAINING.format(remaining=remaining, limit=limit)
        return directive

    # ------------------------------------------------------------------ #
    # Think: plan
    # ------------------------------------------------------------------ #
    def think(self, task: PlanActTask) -> PlanActTask:
        """
        Plan (the first plan, or the repair plan after a granted repair); a
        no-op while batches are pending or the task is complete.

        1. Draft, vet and schedule into ``pending``.
        2. Clear ``round_failures`` (after planning: rendering reads it).
        3. Clear ``task_messages`` for the next round.
        """
        if task.pending or task.complete:
            return task

        task.pending = self._plan(task)  # STATE: the scheduled plan
        task.round_failures = []  # STATE: after planning, because rendering reads it
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: PlanActTask) -> PlanActTask:
        """Async mirror of ``think``."""
        if task.pending or task.complete:
            return task

        task.pending = await self._aplan(task)  # STATE: the scheduled plan
        task.round_failures = []  # STATE: after planning, because rendering reads it
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _plan(self, task: PlanActTask) -> list[list[Statement]]:
        """Draft, vet, regenerate on rejection, then schedule into batches."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, list):
                return plan_batches(outcome, self._statement_concurrency_limit)
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    async def _aplan(self, task: PlanActTask) -> list[list[Statement]]:
        """Async mirror of ``_plan``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, list):
                return plan_batches(outcome, self._statement_concurrency_limit)
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    def _vet(self, raw_text: str, task: PlanActTask) -> list[Statement] | str:
        """Compile and check a plan: its statements, or numbered issue text on rejection."""
        # RULE: a parse error rejects the draft
        try:
            statements, _ = compile_statements(
                raw_text, self._sandbox, limit=None,
                start_ordinal=len(task.completed) + len(task.failed_statements),
            )
        except BlackboardParseError as e:
            return str(e)

        limit = self._tool_calls_limit
        remaining = None if limit is None else max(limit - task.tool_calls_used, 0)
        readonly = frozenset(n for n, v in task.context.items() if v.readonly)
        # RULE: unknown names, bad bindings, readonly writes and an over-budget plan reject the draft
        issues = check_statements(
            statements, self._sandbox, frozenset(task.context), readonly,
            self._sandbox.mutators, remaining,
        )
        if issues:
            return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues))
        return statements

    def prepare(self, task: PlanActTask) -> PlanActTask:
        """No-op: arguments are resolved inside ``run_statement``."""
        return task

    async def async_prepare(self, task: PlanActTask) -> PlanActTask:
        """Direct passthrough to ``prepare``."""
        return self.prepare(task)

    # ------------------------------------------------------------------ #
    # Act: run one batch
    # ------------------------------------------------------------------ #
    def act(self, task: PlanActTask) -> PlanActTask:
        """
        Run the next batch, commit it, then recover or conclude.

        1. Nothing pending (an empty or drained plan): finish with ``None``.
        2. Pop the next batch and run it against one snapshot of the context:
           a batch of one inline on the caller's thread, a larger batch on a
           thread pool (one worker per statement, results in batch order);
           every statement of the batch runs even after a failure.
        3. Commit the results; a failure recovers, a clean batch concludes.
        """
        if not task.pending:
            self._finish(task)
            return task

        batch = task.pending.pop(0)  # STATE
        namespace = self._namespace(task)
        tools = self._sandbox.dispatch_tools
        # RULE: every statement of the batch runs even if one fails (a step's
        # Exception is already a failed step); results stay in batch order
        if len(batch) == 1:
            results = [run_statement(batch[0], namespace, tools)]
        else:
            # NOTE: one worker per statement, so the pool is never smaller than the batch
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                results = list(pool.map(lambda s: run_statement(s, namespace, tools), batch))

        failed = self._commit(task, results)
        if failed:
            self._recover(task, failed)
        else:
            self._conclude(task, results)
        return task

    async def async_act(self, task: PlanActTask) -> PlanActTask:
        """Same as ``act``, but the batch runs concurrently under ``gather``."""
        if not task.pending:
            self._finish(task)
            return task

        batch = task.pending.pop(0)  # STATE
        namespace = self._namespace(task)
        tools = self._sandbox.dispatch_tools
        results = list(await asyncio.gather(
            *(async_run_statement(statement, namespace, tools) for statement in batch)
        ))

        failed = self._commit(task, results)
        if failed:
            self._recover(task, failed)
        else:
            self._conclude(task, results)
        return task

    def _recover(self, task: PlanActTask, failed: list[Statement]) -> None:
        """A batch failed: drop the rest of the plan, then raise or grant a repair round."""
        task.pending.clear()  # STATE: the rest of the plan is never shown or recorded
        task.round_failures = list(failed)  # STATE
        # RULE: repairs spent -> raise, chained from the first failed step's error
        if task.repair_rounds_used >= self._replanning_limit:
            error = next(s for s in failed[0].steps if s.status == "failed").error
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: statement failed and no "
                f"repair is available (replanning_limit={self._replanning_limit}): "
                f"{render_statements(failed)}"
            ) from error
        task.repair_rounds_used += 1  # STATE; NEXT: think plans again

    def _conclude(self, task: PlanActTask, results: Sequence[Statement]) -> None:
        """A clean batch: a ``return`` finishes with its value, a drained plan with ``None``."""
        for statement in results:
            if statement.kind == "return":
                self._finish(task, statement.value)
                return
        if not task.pending:
            self._finish(task)
        # NEXT: otherwise the next act runs the next batch

    def _finish(self, task: PlanActTask, value: Any = None) -> None:
        """Set the response (``None`` when no ``return`` ran) and complete the task."""
        task.generated_response = value  # STATE
        task.complete = True  # STATE
