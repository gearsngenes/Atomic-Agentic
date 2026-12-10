"""
ReActAgent: one Python statement per round.

Each round the model writes a statement in a fenced ``python`` block; only the
first statement is used (later ones are dropped and logged, never
regenerated). The agent vets it, runs it, commits it and shows the outcome next
round (the statements completed so far, and the last statement's failure if it
failed); the run ends when a ``return`` runs. A cousin of ``PlanActAgent`` (one
generated plan, many statements) that shares the statement core
(``utils/statements.py``), ``ToolAgent``'s ``_reject_draft`` and
``ToolStatementAgent``'s ``_commit``, collapsed to one statement per round: ``think`` drafts and vets, ``act`` runs,
commits, then recovers or concludes.

Statement forms: a bare ``call(...)``, ``x = <expression>``, ``return`` and
``return <expression>``. An expression may contain calls (a registered tool,
an allowed builtin, a method on any value) anywhere, including inside other
calls, alongside literals, names, subscripts, attribute reads, container
literals, f-strings, binary and unary operators, ``not`` and comparisons.
``and``/``or``; conditional expressions, comprehensions, lambdas, ``await`` and
control flow are rejected.

A statement's calls are steps that run in order within the round, innermost
first and left to right; every call runs, nothing short-circuits. Hoisted
results live in a per-statement scratch namespace and never reach the context.
A bare call's value is discarded (assign it to keep it). A failure stops the
statement: the steps already run keep their results in the recorded failed
statement, the rest stay not run.

Budget: ``statements_limit`` (default ``20``; ``None`` is unbounded) counts
rounds. A statement that ran or failed costs one round; a regeneration is free.
The last available statement must be a ``return`` (any ``return``, calls inside
it allowed): anything else on the last round is rejected and regenerated, up to
``regeneration_limit``, then raised. With ``statements_limit=None`` there is no
forced return and no exhaustion check.

Failure: a draft that does not parse, check or fit the last-round rule costs a
regeneration before anything runs. A statement that fails at run time is
recorded and shown to the model next round; with no round left the run raises a
``ToolAgentError`` chained from the failed step's error (so the only way to run
out of rounds without an answer is the last ``return`` failing).

Sync and async: ``act`` runs the statement natively on the caller's thread
(``run_statement``); ``async_act`` awaits ``async_run_statement``. Nothing else
differs.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any, Callable, Mapping, Optional

from .sandbox import Sandbox
from .toolstatementagent import ToolStatementAgent
from ..a2a import A2AClientHub
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
    LAST_STATEMENT_ISSUE,
    LAST_STATEMENT_NOTICE,
    NOTHING_COMPLETED,
    REACTOR_PROMPT,
    STATEMENT_COMPLETED_HEADING,
    STATEMENT_DIRECTIVE,
    STATEMENT_FAILED_HEADING,
    STATEMENT_REJECTION_NOTICE,
    STATEMENT_RETRY_DIRECTIVE,
    STATEMENTS_REMAINING_LINE,
)
from ..exceptions import BlackboardParseError, ToolAgentError
from ..invokables import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..models.agents.statement_models import Statement
from ..models.agents.records import LLMRecord, ToolStatementAgentRecord
from ..models.agents.tasks import ReActTask
from ..utils.statements import (
    async_run_statement,
    check_statements,
    compile_statements,
    render_statement_failure,
    render_statements,
    run_statement,
)

logger = logging.getLogger(__name__)


class ReActAgent(ToolStatementAgent):
    """
    Iterative agent that runs one Python statement per round (see the module
    docstring for the grammar, the rounds budget and the failure rules).

    ``statements_limit`` is this family's budget (``None`` or an int >= 1,
    mutable); ``regeneration_limit`` bounds how often one round's invalid draft
    may be regenerated. Tool registration, ``instructions``, shared rendering
    and ``_reject_draft`` are inherited from ``ToolAgent``, ``_commit`` from
    ``ToolStatementAgent``.
    """

    _TASK_CLS = ReActTask
    TOOL_INSTRUCTIONS = REACTOR_PROMPT
    _REJECTION_NOTICE = STATEMENT_REJECTION_NOTICE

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
        statements_limit: Optional[int] = 20,
        regeneration_limit: int = 5,
        trace_tool_calls: bool = True,
    ) -> None:
        """
        Everything forwards to ``ToolAgent.__init__`` (one statement runs per
        round, so there is no concurrency knob); ``statements_limit`` is
        validated through its setter. There is no ``fail_fast``,
        ``tool_calls_limit`` or ``replanning_limit``.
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

        self.statements_limit = statements_limit

    # ------------------------------------------------------------------ #
    # Mutable knob
    # ------------------------------------------------------------------ #
    @property
    def statements_limit(self) -> Optional[int]:
        """Rounds one invoke may spend: a statement that ran or failed costs
        one, a regeneration is free. ``None`` is unbounded (no forced return,
        no exhaustion check). Mutable."""
        return self._statements_limit

    @statements_limit.setter
    def statements_limit(self, value: Optional[int]) -> None:
        if value is not None and (type(value) is not int or value < 1):
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: statements_limit "
                f"must be None or an int >= 1; got {value!r}."
            )
        self._statements_limit = value

    def to_dict(self) -> dict[str, Any]:
        """Extends ``ToolAgent.to_dict()`` with ``statements_limit``."""
        d = super().to_dict()
        d["statements_limit"] = self._statements_limit
        return d

    # ------------------------------------------------------------------ #
    # Render hooks
    # ------------------------------------------------------------------ #
    def _render_steps(self, task: ReActTask) -> str:
        """Round one has no steps block; later rounds show the completed
        statements' sources and, after a failure, that failure. Values are in
        the runtime-context block, not here."""
        if not task.completed and not task.round_failures:
            return ""
        completed = "\n".join(statement.source for statement in task.completed)
        steps = f"{STATEMENT_COMPLETED_HEADING}\n{completed or NOTHING_COMPLETED}"
        if task.round_failures:
            steps += (
                f"\n\n{STATEMENT_FAILED_HEADING}\n"
                f"{render_statement_failure(task.round_failures[0])}"
            )
        return steps

    def _render_directive(self, task: ReActTask) -> str:
        """The next-statement request (failure wording after a failure), then
        the live statements-remaining line when a limit is set."""
        directive = (
            STATEMENT_RETRY_DIRECTIVE.format(directive=STATEMENT_DIRECTIVE)
            if task.round_failures
            else STATEMENT_DIRECTIVE
        )
        remaining = self._statements_remaining(task)
        if remaining is not None:
            directive += "\n\n" + STATEMENTS_REMAINING_LINE.format(
                remaining=remaining, limit=self._statements_limit
            )
            if remaining == 1:
                directive += LAST_STATEMENT_NOTICE
        return directive

    # ------------------------------------------------------------------ #
    # Think: draft one statement
    # ------------------------------------------------------------------ #
    def think(self, task: ReActTask) -> ReActTask:
        """
        Produce this round's validated statement without running it.

        1. Draft, vet and regenerate until a statement is accepted.
        2. Clear ``round_failures`` (after acceptance: rendering reads it).
        3. Clear ``task_messages`` for the next round.
        """
        task.statement = self._next_statement(task)  # STATE: the accepted statement
        task.round_failures = []  # STATE: after acceptance, because rendering reads it
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: ReActTask) -> ReActTask:
        """Async mirror of ``think``."""
        task.statement = await self._anext_statement(task)  # STATE: the accepted statement
        task.round_failures = []  # STATE: after acceptance, because rendering reads it
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _next_statement(self, task: ReActTask) -> Statement:
        """Draft, vet, regenerate on rejection, return the accepted statement."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, Statement):
                return outcome
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    async def _anext_statement(self, task: ReActTask) -> Statement:
        """Async mirror of ``_next_statement``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, Statement):
                return outcome
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    def _statements_remaining(self, task: ReActTask) -> Optional[int]:
        """Rounds left, or ``None`` when ``statements_limit`` is ``None``."""
        if self._statements_limit is None:
            return None
        return max(self._statements_limit - task.statements_used, 0)

    def _vet(self, raw_text: str, task: ReActTask) -> Statement | str:
        """Compile and check one statement: it, or issue text on rejection."""
        # RULE: a parse error rejects the draft
        try:
            statements, dropped = compile_statements(
                raw_text, self._sandbox, limit=1, start_ordinal=task.statements_used,
            )
        except BlackboardParseError as e:
            return str(e)
        statement = statements[0]
        if dropped:
            logger.debug(
                f"ReActAgent.{self.name}: ignored {dropped} statement(s) after the first"
            )

        # RULE: the last available statement must be a return
        if self._statements_remaining(task) == 1 and statement.kind != "return":
            return LAST_STATEMENT_ISSUE

        readonly = frozenset(n for n, v in task.context.items() if v.readonly)
        # RULE: unknown names, bad bindings and readonly writes reject the draft
        issues = check_statements(
            [statement], self._sandbox, frozenset(task.context), readonly,
            self._sandbox.mutators, None,
        )
        if issues:
            return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues))
        return statement

    def prepare(self, task: ReActTask) -> ReActTask:
        """No-op: arguments are resolved inside ``run_statement``."""
        return task

    async def async_prepare(self, task: ReActTask) -> ReActTask:
        """Direct passthrough to ``prepare``."""
        return self.prepare(task)

    # ------------------------------------------------------------------ #
    # Act: run the statement
    # ------------------------------------------------------------------ #
    def act(self, task: ReActTask) -> ReActTask:
        """
        Run this round's statement, commit it, then recover or conclude.

        1. Run it against a snapshot of the context.
        2. Clear ``task.statement``.
        3. Commit the result (a batch of one); a failure recovers, a ``return``
           concludes, anything else leaves the loop to think again.
        """
        statement = run_statement(task.statement, self._namespace(task), self._sandbox.dispatch_tools)
        task.statement = None  # STATE

        failed = self._commit(task, [statement])
        if failed:
            self._recover(task, failed)
        elif statement.kind == "return":
            self._conclude(task, statement)
        return task

    async def async_act(self, task: ReActTask) -> ReActTask:
        """Same as ``act``, awaiting ``async_run_statement``."""
        statement = await async_run_statement(
            task.statement, self._namespace(task), self._sandbox.dispatch_tools,
        )
        task.statement = None  # STATE

        failed = self._commit(task, [statement])
        if failed:
            self._recover(task, failed)
        elif statement.kind == "return":
            self._conclude(task, statement)
        return task

    def _recover(self, task: ReActTask, failed: list[Statement]) -> None:
        """The statement failed: show it next round, or raise if no round is left."""
        task.round_failures = list(failed)  # STATE
        # RULE: no rounds left -> raise, chained from the failed step's error
        if self._statements_remaining(task) == 0:
            error = next(s for s in failed[0].steps if s.status == "failed").error
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: statement failed and no "
                f"statements remain (statements_limit={self._statements_limit}): "
                f"{render_statements(failed)}"
            ) from error
        # NEXT: think plans again and shows round_failures

    def _conclude(self, task: ReActTask, statement: Statement) -> None:
        """A ``return`` ran: its value is the response."""
        task.generated_response = statement.value  # STATE
        task.complete = True  # STATE

    # ------------------------------------------------------------------ #
    # Record construction
    # ------------------------------------------------------------------ #
    def _build_record_from_task(self, task: ReActTask) -> ToolStatementAgentRecord:
        """Assemble the completed ``ToolStatementAgentRecord`` from a finished task."""
        return ToolStatementAgentRecord(
            **self._record_base_fields(task),
            statements=tuple(task.completed),
            failed_statements=tuple(task.failed_statements),
            regenerations_used=task.regenerations_used,
        )
