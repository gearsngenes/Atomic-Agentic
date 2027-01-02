"""
PlanActAgent: one generated plan, vetted as a whole and run one statement at a time.

The model writes a whole plan in one reply (a single fenced ``python`` block).
The agent vets the whole text once with ``Sandbox.vet`` (the statement grammar:
names bound earlier in the plan count as bound), splits it with ``ast`` into
top-level statements (``statement_sources``; bare-string notes are dropped) and
queues each statement's source in ``task.pending``. A plan with no statement is
rejected like any invalid draft, as is a plan with more statements than
``statements_limit`` leaves.

Each ``act`` runs the next statement through ``Sandbox.run`` against the
context's current values and files one ``ScriptAttempt``; what the statement
left in its namespace is committed to ``task.context`` (``ToolStatementAgent``'s
``_commit``). A clean statement that
leaves ``__result__`` ends the run with that value and the rest of the plan is
dropped unrun; a plan that drains without one ends with ``None``.

Failure: the first failed statement stops the plan and the rest is dropped (it
is neither shown to the model nor recorded). With the repair budget spent
(``replanning_limit``, default ``0``) or no statement left under
``statements_limit``, the failure is raised as a ``ReplanningBudgetError``
chained from the statement's error. Otherwise a repair round shows the model
the sources of the statements completed so far and the failure, and asks for a
plan for what is left. The repair plan is vetted against the current context,
so every name a completed statement bound counts as bound; completed work is
never re-run.

Budget: ``statements_limit`` (default ``None``, no cap) counts attempts across
repairs, failed ones included. An invalid plan is regenerated as its own
exchange under ``regeneration_limit``.

Sync and async: ``act`` runs on the caller's thread; ``async_act`` runs the
same ``act`` in a worker thread (a statement calls every tool as a plain
function). Nothing else differs.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, Callable, ClassVar, Mapping, Optional

from ..mcp.mcp_client_hub import MCPClientHub
from ..a2a.a2a_client_hub import A2AClientHub

from .sandbox import Sandbox
from .toolstatementagent import ToolStatementAgent
from ..constants.agents import SCRIPT_RESULT_NAME
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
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
from ..models.agents.records import LLMRecord, PlanActAgentRecord
from ..models.agents.script_models import ScriptAttempt
from ..models.agents.tasks import PlanActTask
from ..models.results.agents import PlanActAgentResult
from ..exceptions import ReplanningBudgetError
from ..utils.agents import statement_sources


class PlanActAgent(ToolStatementAgent):
    """
    One-shot-planning tool-invoking agent, a ``ToolStatementAgent`` sibling of
    ``ReActAgent``: one generated plan of Python-style statements, vetted as a
    whole and run one statement at a time (see the module docstring for the
    grammar, failure and budget rules).

    There is no voluntary continuation: a second round starts only when a
    statement fails. A failure grants up to ``replanning_limit`` repair rounds
    (always an ``int`` >= 0, default ``0``; the free initial plan never counts)
    and raises once that budget is spent. ``regeneration_limit`` bounds how
    often one round's invalid draft may be regenerated, and
    ``statements_limit`` (default ``None``, no cap, held by
    ``ToolStatementAgent``) the statements run across the whole invoke.

    Values live in ``task.context``: a plan may reference any context variable
    by name (conversation and input-bound values, a prior turn's
    result as the read-only ``task_result_i``, and every name an earlier
    statement of this invoke bound). A writable name is updated in place, and
    only declared destinations persist (see ``Agent.record``).

    Tool registration, ``instructions``, shared rendering and ``_reject_draft``
    are inherited from ``ToolAgent``, ``_run_statement`` and ``_commit`` from
    ``ToolStatementAgent``; this class owns the plan lifecycle (its ``_vet``,
    ``_recover`` and ``_conclude`` steps) and the ``replanning_limit`` knob.
    """

    _TASK_CLS = PlanActTask
    _RECORD_CLS = PlanActAgentRecord
    _COMPLETED_HEADING = PLAN_COMPLETED_HEADING
    _FAILED_HEADING = PLAN_ROUND_HEADING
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
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
        *,
        regeneration_limit: int = 5,
        trace_tool_calls: bool = True,
        statements_limit: Optional[int] = None,
        replanning_limit: int = 0,
        hide_defaults: bool = False,
    ) -> None:
        """
        ``super().__init__`` reaches ``ToolAgent`` (sandbox construction,
        ``instructions``, regeneration_limit validation+storage all happen there) -- this
        ``__init__`` only handles what's genuinely local to this class:
        ``statements_limit`` (``None`` or an int >= 1, no cap by default;
        validated by the ``ToolStatementAgent`` setter) and ``replanning_limit``
        (the planning prompt is the class attribute ``TOOL_INSTRUCTIONS``).
        ``replanning_limit`` defaults to ``0`` (one-shot, raise on failure); it
        counts repair rounds only, never the free initial plan.
        """
        super().__init__(
            hide_defaults=hide_defaults,
            name=name,
            description=description,
            llm_engine=llm_engine,
            record_enabled=record_enabled,
            regeneration_limit=regeneration_limit,
            trace_tool_calls=trace_tool_calls,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            context_map=context_map,
            response_to_post=response_to_post,
            records_window=records_window,
            read_summaries=read_summaries,
            summary_instructions=summary_instructions,
            sandbox=sandbox,
            instructions=instructions,
        )

        self.statements_limit = statements_limit
        self.replanning_limit = replanning_limit

    # ------------------------------------------------------------------ #
    # Construction-time / mutable knobs
    # ------------------------------------------------------------------ #
    @property
    def replanning_limit(self) -> int:
        """Max number of framework-granted repair rounds after the free
        initial plan -- always a plain ``int``, never ``None``: an
        unbounded repair budget on a failure that's already proven itself
        unrecoverable once is a runaway-cost risk, not a legitimate use
        case. Minimum ``0`` --
        a real, legal value meaning "one-shot only, zero tolerance for
        failure," not an edge case to special-case around. Mutable, like
        ``statements_limit``."""
        return self._replanning_limit

    @replanning_limit.setter
    def replanning_limit(self, value: int) -> None:
        if type(value) is not int:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: replanning_limit must be "
                f"an int; got {value!r}."
            )
        if value < 0:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: replanning_limit must be "
                f">= 0; got {value!r}."
            )
        self._replanning_limit = value

    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """``ToolStatementAgent``'s entry plus ``replanning_limit``."""
        d = super()._to_entry(ref)
        d["replanning_limit"] = self._replanning_limit
        return d

    # ------------------------------------------------------------------ #
    # Record construction
    # ------------------------------------------------------------------ #
    def _extra_record_fields(self, task: PlanActTask) -> dict[str, Any]:
        """``repair_rounds_used`` on top of the statement record's fields."""
        return {"repair_rounds_used": task.repair_rounds_used}

    def result_payload_from_task(self, task: PlanActTask, result: Any) -> dict[str, Any]:
        """ToolStatementAgent payload plus ``repair_rounds_used``."""
        payload = super().result_payload_from_task(task, result)
        payload["repair_rounds_used"] = task.repair_rounds_used
        return payload

    # ------------------------------------------------------------------ #
    # Render hooks
    # ------------------------------------------------------------------ #
    def _render_directive(self, task: PlanActTask) -> str:
        """
        No failure: ``PLAN_DIRECTIVE`` plus ``PLAN_LIMIT_LINE`` when
        ``statements_limit`` is set. After a failure: ``PLAN_REPAIR_DIRECTIVE``
        plus ``PLAN_REPAIR_REMAINING`` when a limit is set.
        """
        limit = self._statements_limit
        if task.last_failure is None:
            directive = PLAN_DIRECTIVE
            if limit is not None:
                directive += "\n\n" + PLAN_LIMIT_LINE.format(limit=limit)
            return directive
        directive = PLAN_REPAIR_DIRECTIVE
        if limit is not None:
            remaining = max(limit - len(task.attempts), 0)
            directive += PLAN_REPAIR_REMAINING.format(remaining=remaining, limit=limit)
        return directive

    # ------------------------------------------------------------------ #
    # Think: plan
    # ------------------------------------------------------------------ #
    def think(self, task: PlanActTask) -> PlanActTask:
        """
        Plan (the first plan, or the repair plan after a granted repair); a
        no-op while statements are pending or the task is complete.

        1. Draft, vet and split into ``pending``.
        2. Clear ``task_messages`` for the next round.
        """
        if task.pending or task.complete:
            return task

        task.pending = self._plan(task)  # STATE: the accepted plan's statements
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: PlanActTask) -> PlanActTask:
        """Async mirror of ``think``."""
        if task.pending or task.complete:
            return task

        task.pending = await self._aplan(task)  # STATE: the accepted plan's statements
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _plan(self, task: PlanActTask) -> list[str]:
        """Draft, vet, regenerate on rejection, return the accepted statement sources."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            sources, issues = self._vet(engine_result.result, task)
            if issues is None:
                return sources
            self._reject_draft(task, engine_result.result, issues, rejections)
            rejections += 1

    async def _aplan(self, task: PlanActTask) -> list[str]:
        """Async mirror of ``_plan``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            sources, issues = self._vet(engine_result.result, task)
            if issues is None:
                return sources
            self._reject_draft(task, engine_result.result, issues, rejections)
            rejections += 1

    def _vet(self, raw_text: str, task: PlanActTask) -> tuple[list[str], str | None]:
        """
        ``(sources, None)`` when the plan is accepted, ``([], issues)`` when rejected.

        1. ``statement_sources(raw_text)``; a ``ValueError`` is the issue text.
        2. ``Sandbox.vet`` over the whole text against ``task.context``: its issues.
        3. With ``statements_limit`` set and more statements than remain, add the
           issue that the plan is too long.
        4. Any issue rejects the draft; they are numbered one per line.
        """
        try:
            text, sources = statement_sources(raw_text)
        except ValueError as e:
            return [], str(e)
        issues = self._sandbox.vet(text, task.context)
        limit = self._statements_limit
        if limit is not None:
            remaining = max(limit - len(task.attempts), 0)
            if len(sources) > remaining:
                issues.append(
                    f"the plan has {len(sources)} statements but only {remaining} remain "
                    f"(statements_limit={limit})"
                )
        if issues:
            return [], "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues))
        return sources, None

    # ------------------------------------------------------------------ #
    # Act: run one statement
    # ------------------------------------------------------------------ #
    def act(self, task: PlanActTask) -> PlanActTask:
        """
        Run the next statement, then recover or conclude.

        1. Pop the next source from ``pending``.
        2. ``_run_statement`` it (runs it, files the attempt, commits the namespace).
        3. A failed attempt recovers; a clean one concludes.
        """
        source = task.pending.pop(0)  # STATE
        attempt, namespace = self._run_statement(task, source)
        if attempt.error is not None:
            self._recover(task, attempt)
        else:
            self._conclude(task, namespace)
        return task

    async def async_act(self, task: PlanActTask) -> PlanActTask:
        """``act`` in a worker thread."""
        return await asyncio.to_thread(self.act, task)

    def _recover(self, task: PlanActTask, attempt: ScriptAttempt) -> None:
        """
        A statement failed: drop the rest of the plan, then raise or grant a repair round.

        1. Clear ``pending``: the rest of the plan is never shown or recorded.
        2. Repairs spent, or no statement left under ``statements_limit``: raise
           ``ReplanningBudgetError`` chained from the attempt's error.
        3. Otherwise count a repair round; the next ``think`` plans again.
        """
        task.pending.clear()  # STATE
        limit = self._statements_limit
        # RULE: repairs spent -> raise, chained from the statement's error
        if task.repair_rounds_used >= self._replanning_limit:
            raise ReplanningBudgetError(
                f"{type(self).__name__}.{self.name}: failed after "
                f"{self._replanning_limit} replan(s).",
                limit=self._replanning_limit,
            ) from attempt.error
        # RULE: no statement left to run a repair plan -> raise
        if limit is not None and len(task.attempts) >= limit:
            raise ReplanningBudgetError(
                f"{type(self).__name__}.{self.name}: failed with no statements left "
                f"(statements_limit={limit}).",
                limit=limit,
            ) from attempt.error
        task.repair_rounds_used += 1  # STATE; NEXT: think plans again

    def _conclude(self, task: PlanActTask, namespace: Mapping[str, Any]) -> None:
        """A namespace holding ``__result__`` finishes with its value (the rest of
        the plan is dropped); a drained plan finishes with ``None``; otherwise the
        next ``act`` runs the next statement."""
        if SCRIPT_RESULT_NAME in namespace:
            self._finish(task, namespace[SCRIPT_RESULT_NAME])
        elif not task.pending:
            self._finish(task)
        # NEXT: otherwise the next act runs the next statement

    def _finish(self, task: PlanActTask, value: Any = None) -> None:
        """Set the response (``None`` when no ``__result__`` was assigned) and complete the task."""
        task.generated_response = value  # STATE
        task.complete = True  # STATE
