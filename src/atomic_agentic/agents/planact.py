"""
PlanActAgent: one generated plan, run in conflict-free concurrent batches.

The model writes a whole plan in one reply (a single fenced ``python`` block).
The agent compiles it to ``Statement``s on the shared statement core
(``utils/statements.py``: compile, check, run, cost, render), validates the
whole plan, and runs it a batch at a time. The grammar is ReAct's: ``<tool>(...)``,
``<var> = <expr>``, a bare call, ``return`` and ``return <expr>``; calls nest and
run innermost first; there are no conditionals, loops or comprehensions.

Batching: ``plan_batches`` groups statements that may run at once (unique
targets, no read/write overlap; a method call writes its receiver). A bare call
or a ``return`` always runs alone. ``statement_concurrency_limit`` caps a batch
(``1``, the default, is sequential). Arguments are resolved inside
``run_statement`` against a snapshot of the context, so a resolution failure is
a failed step like a tool failure. Each batch is committed as a unit: done
statements go to ``completed`` and their targets are written once to the
context; failed ones go to ``failed_statements`` with the steps that ran.
Hoisted values stay in the statement and the record, never the context.

Failure: the batch finishes, nothing new launches, and the rest of the plan is
not run. With ``fail_fast`` or the repair budget spent, the failure is recorded
and raised (a lone ``ToolInvocationError`` as is, otherwise ``ToolAgentError``).
Otherwise a repair round (up to ``replanning_limit``) shows the model the work
completed so far and this round's failures, with the abandoned statements marked
``# NOT RUN``, and asks for a new plan for what is left. A plan with no
``return``, or an empty plan, finishes as ``None`` once it drains cleanly.

Cost: ``tool_calls_limit`` counts actions. Every statement costs at least one
action except a ``return`` with no call; nested calls add one each; a failed
call counts. The limit is checked against the whole plan at generation, and a
resolution failure costs one action like any failed step. An invalid plan is
regenerated as its own exchange under ``regeneration_limit``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, Callable, ClassVar, Mapping, Optional

from ..mcp.mcp_client_hub import MCPClientHub
from ..a2a.a2a_client_hub import A2AClientHub

from .toolagent import ToolAgent
from ..constants.prompts import DEFAULT_PRE_INVOKE, ONESHOT_PLANNER_PROMPT
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..models.agents.blackboard_models import Statement
from ..models.agents.records import LLMRecord, PlanActAgentRecord
from ..models.agents.tasks import PlanActTask
from ..models.results.agents import PlanActAgentResult
from ..constants.core import NO_VAL
from ..exceptions import (
    BlackboardParseError,
    ToolAgentError,
    ToolInvocationError,
)
from ..utils.core import run_coro_sync
from ..utils.statements import (
    async_run_statement,
    check_statements,
    compile_statements,
    plan_batches,
    render_statements,
)


class PlanActAgent(ToolAgent):
    """
    One-shot-planning tool-invoking agent, a ``ToolAgent`` sibling of
    ``ReActAgent``: one generated plan of Python-style statements, run in
    conflict-free batches (see the module docstring for the grammar, batching,
    failure and cost rules).

    There is no voluntary continuation: a second round starts only when a
    statement fails. ``fail_fast=True`` raises at once; ``fail_fast=False``
    (default) grants up to ``replanning_limit`` repair rounds first (always an
    ``int`` >= 0, default ``2``; the free initial plan never counts) and only
    raises, the same way, once that budget is spent. ``regeneration_limit``
    bounds how often one round's invalid draft may be regenerated, and
    ``tool_calls_limit`` (default ``None``, no cap) the actions across the run.

    Values live in ``task.context``: a plan may reference any context variable
    by name (conversation, runtime and input-bound values, a prior turn's
    result as the read-only ``task_result_i``, and every name an earlier
    statement of this invoke bound). A writable name is updated in place, and
    only declared destinations persist (see ``Agent.record``).

    Tool registration, ``instructions``, shared rendering and the shared knobs
    are inherited from ``ToolAgent``; this class owns the plan lifecycle and the
    ``replanning_limit`` and ``statement_concurrency_limit`` knobs.
    """

    _TASK_CLS = PlanActTask
    result_cls: ClassVar[type[PlanActAgentResult]] = PlanActAgentResult
    TOOL_INSTRUCTIONS = ONESHOT_PLANNER_PROMPT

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
        tool_calls_limit: Optional[int] = None,
        regeneration_limit: int = 5,
        statement_concurrency_limit: Optional[int] = 1,
        replanning_limit: int = 2,
        fail_fast: bool = False,
    ) -> None:
        """
        ``super().__init__`` reaches ``ToolAgent`` (tool registry init,
        ``instructions``, regeneration_limit/tool_calls_limit/fail_fast
        validation+storage, construction-time tools registration all happen
        there) -- this ``__init__`` only handles what's genuinely local to this
        class: ``statement_concurrency_limit`` and ``replanning_limit`` (the
        planning prompt is the class attribute ``TOOL_INSTRUCTIONS``).
        ``statement_concurrency_limit`` is how many independent statements may
        run at once: ``1`` (default) is sequential, ``None`` unlimited.
        ``replanning_limit`` defaults to ``2`` -- a repairs-only budget never
        has to cover the free initial plan, so it doesn't need a large ceiling.
        ``fail_fast`` (on ``ToolAgent``) defaults to ``False`` -- repair is the
        normal path this class exists to offer; ``True`` is the opt-out for
        strict one-shot-or-die behavior.
        """
        super().__init__(
            name=name,
            description=description,
            llm_engine=llm_engine,
            record_enabled=record_enabled,
            tool_calls_limit=tool_calls_limit,
            regeneration_limit=regeneration_limit,
            fail_fast=fail_fast,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            inputs_to_context=inputs_to_context,
            response_to_context=response_to_context,
            response_to_post=response_to_post,
            use_runtime_context=use_runtime_context,
            records_window=records_window,
            tools=tools,
            instructions=instructions,
        )

        self.replanning_limit = replanning_limit
        self.statement_concurrency_limit = statement_concurrency_limit

    # ------------------------------------------------------------------ #
    # Construction-time / mutable knobs
    # ------------------------------------------------------------------ #
    @property
    def replanning_limit(self) -> int:
        """Max number of framework-granted repair rounds after the free
        initial plan -- always a plain ``int``, never ``None``: an
        unbounded repair budget on a failure that's already proven itself
        unrecoverable once is a runaway-cost risk, not a legitimate use
        case, now that continuation is never voluntary. Minimum ``0`` --
        a real, legal value meaning "one-shot only, zero tolerance for
        failure," not an edge case to special-case around. Mutable, like
        ``tool_calls_limit`` on ``ToolAgent``."""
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
        """Extends ``ToolAgent.to_dict()`` with this class's own
        ``statement_concurrency_limit``/``replanning_limit``."""
        d = super().to_dict()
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
        """ToolAgent payload plus ``repair_rounds_used``."""
        payload = super().result_payload_from_task(task, result)
        payload["repair_rounds_used"] = task.repair_rounds_used
        return payload


    # ------------------------------------------------------------------ #
    # Task-lifecycle hooks
    # ------------------------------------------------------------------ #
    def _render_steps(self, task: PlanActTask) -> str:
        """Round one has no steps block. A repair round shows the completed
        statements, then this round's failures and the abandoned statements
        (``# NOT RUN``), never the whole failure history."""
        if not task.needs_repair:
            return ""
        completed = render_statements(task.completed) or "(nothing completed yet)"
        this_round = render_statements(
            [*task.failed_statements[task.repair_batch_start:], *task.not_run]
        )
        return f"# WORK COMPLETED SO FAR:\n{completed}\n\n# THIS ROUND:\n{this_round}"

    def _render_directive(self, task: PlanActTask) -> str:
        """Round one asks for a plan (with the action limit when set); a repair
        round asks for the rest (with the actions remaining when a limit is set)."""
        limit = self.tool_calls_limit
        if not task.needs_repair:
            directive = "Write a plan to accomplish this task now."
            if limit is not None:
                directive += f"\n\nYou may spend at most {limit} actions in total."
            return directive
        directive = (
            "Continue planning the rest of this task, fixing what failed "
            "above. Use the existing work done to guide you on what the "
            "next steps should be."
        )
        if limit is not None:
            remaining = max(limit - task.tool_calls_used, 0)
            directive += f" Actions remaining: {remaining} of {limit}."
        return directive

    # ------------------------------------------------------------------ #
    # Generation (think())
    # ------------------------------------------------------------------ #
    def _process_generation_output(
        self, raw_text: str, task: PlanActTask,
    ) -> list[Statement] | str:
        """
        Validate callback for the planning retry loop: the compiled
        statements (possibly none), or a feedback string for regeneration.

        1. Compile the whole reply (a parse error becomes feedback).
        2. Check references and bindings and, with a limit, that the plan's
           cost fits the remaining actions (``check_statements``).
        """
        try:
            statements, _ = compile_statements(
                raw_text, limit=None,
                start_ordinal=len(task.completed) + len(task.failed_statements),
            )
        except BlackboardParseError as e:
            return str(e)

        limit = self._tool_calls_limit
        remaining = None if limit is None else max(limit - task.tool_calls_used, 0)
        readonly_names = frozenset(n for n, v in task.context.items() if v.readonly)
        issues = check_statements(
            statements, self._toolbox, frozenset(task.context), readonly_names, remaining,
        )
        if issues:
            return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues))
        return statements

    def _feedback_messages(self, raw_output: str, feedback: str) -> list[dict[str, str]]:
        """The assistant/user pair that asks for a corrected plan."""
        return [
            {"role": "assistant", "content": raw_output},
            {"role": "user", "content": (
                f"Your plan could not be used:\n\n{feedback}\n\n"
                "Produce a corrected plan."
            )},
        ]

    def _run_planning_retry_loop(self, *, task: PlanActTask) -> list[Statement]:
        """
        Render, call the engine, record the attempt, validate via
        ``_process_generation_output``, and retry with injected feedback until
        success or the regeneration budget (``self._regeneration_limit``,
        counted per generation; ``task.regenerations_used`` keeps the run
        total) is exhausted.
        """
        additional_messages: list[dict[str, str]] = []
        rejections = 0

        while True:
            messages = self.render_task(task, additional_messages=additional_messages)
            engine_result = self._llm_engine.invoke({"messages": messages})
            raw_output: str = engine_result.result

            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages),
                llm_result=engine_result,
            ))

            result = self._process_generation_output(raw_output, task)
            if isinstance(result, str):
                if rejections >= self._regeneration_limit:
                    raise ToolAgentError(
                        f"{type(self).__name__}.{self.name}: regeneration budget "
                        f"exhausted after {rejections + 1} attempt(s). "
                        f"Last feedback: {result}"
                    )
                additional_messages = self._feedback_messages(raw_output, result)
                rejections += 1
                task.regenerations_used += 1
                continue

            return result

    async def _arun_planning_retry_loop(self, *, task: PlanActTask) -> list[Statement]:
        """Async mirror of ``_run_planning_retry_loop``: ``async_invoke`` for
        the engine call, otherwise identical."""
        additional_messages: list[dict[str, str]] = []
        rejections = 0

        while True:
            messages = self.render_task(task, additional_messages=additional_messages)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            raw_output: str = engine_result.result

            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages),
                llm_result=engine_result,
            ))

            result = self._process_generation_output(raw_output, task)
            if isinstance(result, str):
                if rejections >= self._regeneration_limit:
                    raise ToolAgentError(
                        f"{type(self).__name__}.{self.name}: regeneration budget "
                        f"exhausted after {rejections + 1} attempt(s). "
                        f"Last feedback: {result}"
                    )
                additional_messages = self._feedback_messages(raw_output, result)
                rejections += 1
                task.regenerations_used += 1
                continue

            return result

    def think(self, task: PlanActTask) -> PlanActTask:
        """
        Generate and validate the plan (the first one, or the repair plan after
        a granted repair); a no-op while statements are pending or the task is
        complete. ``needs_repair`` is cleared after generation, not before,
        because rendering reads it.
        """
        if task.pending or task.complete:
            return task

        task.pending = self._run_planning_retry_loop(task=task)
        task.not_run = []
        task.needs_repair = False
        task.task_messages.clear()
        return task

    async def async_think(self, task: PlanActTask) -> PlanActTask:
        """Async mirror of ``think``."""
        if task.pending or task.complete:
            return task

        task.pending = await self._arun_planning_retry_loop(task=task)
        task.not_run = []
        task.needs_repair = False
        task.task_messages.clear()
        return task

    def prepare(self, task: PlanActTask) -> PlanActTask:
        """No-op: arguments are resolved inside ``run_statement``."""
        return task

    async def async_prepare(self, task: PlanActTask) -> PlanActTask:
        """Direct passthrough to ``prepare``."""
        return self.prepare(task)

    # ------------------------------------------------------------------ #
    # Execute (act())
    # ------------------------------------------------------------------ #
    def _finalize(self, task: PlanActTask) -> PlanActTask:
        """A clean drain with no ``return``: the response is ``None`` and the
        task is complete."""
        if task.generated_response is NO_VAL:
            task.generated_response = None
        task.complete = True
        return task

    async def _run_batch(
        self, batch: list[Statement], namespace: dict[str, Any],
    ) -> list[Statement]:
        """Run a batch concurrently. Errors are recorded on the steps inside
        ``async_run_statement``; a ``BaseException`` propagates."""
        tools = self._dispatch_tools
        return list(await asyncio.gather(
            *(async_run_statement(statement, namespace, tools) for statement in batch)
        ))

    def _commit_batch(
        self, task: PlanActTask, batch: list[Statement], results: list[Statement],
    ) -> PlanActTask:
        """
        Commit one executed batch (sync and async share it).

        1. Remove the batch from ``pending`` (it is always a prefix).
        2. Sort the results, in source order, into done (to ``completed``,
           their targets collected) and failed.
        3. Write the targets once, before the failure branch, so a partly
           failed batch's successes stay bound.
        4. A failure grants a repair or raises.
        5. A done ``return`` sets the response and completes the task.
        6. A drained plan with no ``return`` finalizes.
        """
        del task.pending[:len(batch)]

        failed: list[Statement] = []
        bound: dict[str, Any] = {}
        for statement in results:
            if statement.status == "failed":
                failed.append(statement)
                continue
            task.completed.append(statement)
            if statement.target is not None:
                bound[statement.target] = statement.value
        self._write_context(task, bound, create=True)

        if failed:
            return self._grant_repair_or_raise(task, failed)

        for statement in results:
            if statement.kind == "return":
                task.generated_response = statement.value
                task.complete = True
                return task

        if not task.pending:
            return self._finalize(task)
        return task

    def _grant_repair_or_raise(
        self, task: PlanActTask, failed: list[Statement],
    ) -> PlanActTask:
        """
        Record ``failed``, then raise (``fail_fast`` or the repair budget
        spent: a lone ``ToolInvocationError`` as is, otherwise a
        ``ToolAgentError``) or grant a repair round: the abandoned pending
        statements move to ``not_run`` and ``needs_repair`` is set for
        ``think`` to regenerate.
        """
        start = len(task.failed_statements)
        task.failed_statements.extend(failed)
        if self._fail_fast or task.repair_rounds_used >= self._replanning_limit:
            error = next(s for s in failed[0].steps if s.status == "failed").error
            if len(failed) == 1 and isinstance(error, ToolInvocationError):
                raise error
            reason = "fail_fast=True" if self._fail_fast else "repair budget exhausted"
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: statement failed and no "
                f"repair is available ({reason}): {render_statements(failed)}"
            ) from error
        task.repair_rounds_used += 1
        task.repair_batch_start = start
        task.not_run = list(task.pending)
        task.pending.clear()
        task.needs_repair = True
        return task

    def act(self, task: PlanActTask) -> PlanActTask:
        """
        Run the first batch of the pending plan and commit it. A just-granted
        repair is a no-op (``think`` regenerates next); nothing pending means an
        empty plan, which finalizes with ``None``.
        """
        if task.needs_repair:
            return task
        if not task.pending:
            return self._finalize(task)

        batch = plan_batches(task.pending, self._statement_concurrency_limit)[0]
        results = run_coro_sync(self._run_batch(batch, self._namespace(task)))
        return self._commit_batch(task, batch, results)

    async def async_act(self, task: PlanActTask) -> PlanActTask:
        """Async mirror of ``act``: awaits ``_run_batch`` directly."""
        if task.needs_repair:
            return task
        if not task.pending:
            return self._finalize(task)

        batch = plan_batches(task.pending, self._statement_concurrency_limit)[0]
        results = await self._run_batch(batch, self._namespace(task))
        return self._commit_batch(task, batch, results)
