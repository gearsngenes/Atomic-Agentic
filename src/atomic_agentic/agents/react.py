"""
ReActAgent: one Python statement per round.

Each round the model writes a statement in a fenced ``python`` block; only the
first statement is used, as the model wrote it (later ones are dropped and
logged, never regenerated). The agent vets it with ``Sandbox.vet``, runs it
with ``Sandbox.run``, files the run as one ``ScriptAttempt`` and writes what it
left in its namespace back to the task context, then shows the outcome next
round (the statements that ran so far, and the last statement's failure if it
failed). The run ends when a statement that ran cleanly leaves ``__result__``
in its namespace, or with ``None`` when ``statements_limit`` is spent first. A
cousin of ``PlanActAgent`` (one generated plan, many statements) that shares
``ToolAgent``'s ``_reject_draft`` and ``ToolStatementAgent``'s ``_commit``,
collapsed to one statement per round: ``think`` drafts and vets, ``act`` runs,
commits, then concludes or thinks again.

The statement grammar is ``Sandbox.vet``'s statement grammar (see the sandbox
for what a statement may contain). The statement runs against the context's
current values (shared, not copied; ``task.context`` already holds per-call
copies), with no per-statement timeout, and the model never sees printed output.

Namespace commit: after every run, success or failure, each name the statement
left in its namespace is written to ``task.context`` except dunders (so
``__result__`` is never a variable), names the sandbox binds itself (tools,
defined classes, import-bound names) and callable values. An existing writable
variable has its value replaced, an existing readonly one is skipped, a new
name is created. Nothing is restored after a failure.

Budget: ``statements_limit`` (default ``20``; ``None`` is unbounded) counts
rounds. A statement that ran or failed costs one round; a regeneration is free.
The last round carries a hint to assign ``__result__``, but it is not enforced: a
run that spends its last round without one ends with ``None`` and a logged
warning. ``__result__`` is an early stop, not a required end. With
``statements_limit=None`` there is no cap.

Failure: a draft that does not parse or vet costs a regeneration before
anything runs. A statement that fails at run time is recorded and shown to the
model next round; if it was the last round the run ends with ``None`` (the
failure stays on the record).

Sync and async: ``act`` runs on the caller's thread; ``async_act`` runs the
same ``act`` in a worker thread (a statement calls every tool as a plain
function; native async tool awaiting is not supported). Nothing else differs.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from typing import Any, Callable, Mapping, Optional

from .sandbox import Sandbox
from .toolstatementagent import ToolStatementAgent
from ..a2a import A2AClientHub
from ..constants.agents import SCRIPT_RESULT_NAME
from ..constants.prompts import (
    DEFAULT_PRE_INVOKE,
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
from ..invokables import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..models.agents.records import LLMRecord
from ..models.agents.script_models import ScriptAttempt
from ..models.agents.tasks import ReActTask
from ..utils.agents import first_statement_source, render_attempt_failure

logger = logging.getLogger(__name__)


class ReActAgent(ToolStatementAgent):
    """
    Iterative agent that runs one Python statement per round (see the module
    docstring for the grammar, the rounds budget and the failure rules).

    ``statements_limit`` is this family's budget (``None`` or an int >= 1,
    mutable, held by ``ToolStatementAgent``); ``regeneration_limit`` bounds how
    often one round's invalid draft may be regenerated. Tool registration,
    ``instructions``, shared rendering and ``_reject_draft`` are inherited from
    ``ToolAgent``, ``_commit`` from ``ToolStatementAgent``.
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
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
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
            context_map=context_map,
            response_to_post=response_to_post,
            records_window=records_window,
            read_summaries=read_summaries,
            summary_instructions=summary_instructions,
            sandbox=sandbox,
            instructions=instructions,
        )

        self.statements_limit = statements_limit

    # ------------------------------------------------------------------ #
    # Render hooks
    # ------------------------------------------------------------------ #
    def _render_steps(self, task: ReActTask) -> str:
        """Round one has no steps block; later rounds show the sources of the
        statements that ran and, after a failure, that failure. Values are in
        the runtime-context block, not here."""
        if not task.attempts:
            return ""
        ran = "\n".join(attempt.source for attempt in task.attempts if attempt.error is None)
        steps = f"{STATEMENT_COMPLETED_HEADING}\n{ran or NOTHING_COMPLETED}"
        failure = task.last_failure
        if failure is not None:
            steps += f"\n\n{STATEMENT_FAILED_HEADING}\n{render_attempt_failure(failure)}"
        return steps

    def _render_directive(self, task: ReActTask) -> str:
        """The next-statement request (failure wording after a failure), then
        the live statements-remaining line when a limit is set."""
        directive = (
            STATEMENT_RETRY_DIRECTIVE.format(directive=STATEMENT_DIRECTIVE)
            if task.last_failure is not None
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
        Produce this round's vetted statement without running it.

        1. Draft, vet and regenerate until a statement is accepted.
        2. Clear ``task_messages`` for the next round.
        """
        task.statement = self._next_statement(task)  # STATE: the accepted statement
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: ReActTask) -> ReActTask:
        """Async mirror of ``think``."""
        task.statement = await self._anext_statement(task)  # STATE: the accepted statement
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _next_statement(self, task: ReActTask) -> str:
        """Draft, vet, regenerate on rejection, return the accepted source."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            source, issues = self._vet(engine_result.result, task)
            if issues is None:
                return source
            self._reject_draft(task, engine_result.result, issues, rejections)
            rejections += 1

    async def _anext_statement(self, task: ReActTask) -> str:
        """Async mirror of ``_next_statement``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            source, issues = self._vet(engine_result.result, task)
            if issues is None:
                return source
            self._reject_draft(task, engine_result.result, issues, rejections)
            rejections += 1

    def _vet(self, raw_text: str, task: ReActTask) -> tuple[str, str | None]:
        """
        ``(source, None)`` when the draft is accepted, ``("", issues)`` when rejected.

        1. The first statement's source; a ``ValueError`` is the issue text.
           Later statements dropped are logged at debug.
        2. The sandbox's numbered issues for it reject the draft.
        """
        try:
            source, dropped = first_statement_source(raw_text)
        except ValueError as e:
            return "", str(e)
        if dropped:
            logger.debug(
                f"ReActAgent.{self.name}: ignored {dropped} statement(s) after the first"
            )
        issues = self._issues(source, task)
        return ("", issues) if issues else (source, None)

    # ------------------------------------------------------------------ #
    # Act: run the statement
    # ------------------------------------------------------------------ #
    def act(self, task: ReActTask) -> ReActTask:
        """
        Run this round's statement, commit its namespace, then conclude or think again.

        1. ``Sandbox.run`` the staged statement against the context's current values
           (no printed output kept).
        2. File the attempt and clear the staged statement.
        3. ``_commit`` the namespace to the context.
        4. ``_conclude``: a ``__result__`` or a spent budget finishes, anything
           else thinks again.
        """
        namespace, attempt = self._sandbox.run(
            task.statement, self._namespace(task),
            stdout_limit=0, trace=self._trace_tool_calls,
        )
        task.attempts.append(attempt)  # STATE
        task.statement = ""  # STATE: nothing stays staged

        self._commit(task, namespace)
        self._conclude(task, attempt, namespace)
        return task

    async def async_act(self, task: ReActTask) -> ReActTask:
        """``act`` in a worker thread."""
        return await asyncio.to_thread(self.act, task)

    def _conclude(self, task: ReActTask, attempt: ScriptAttempt, namespace: Mapping[str, Any]) -> None:
        """
        The round's outcome: a clean run that left ``__result__`` finishes with
        its value; with no round left the run finishes with ``None``; otherwise
        the loop thinks again.

        1. A run with no error whose namespace holds ``__result__``: finish with its value.
        2. No round left: log a warning, finish with ``None``.
        """
        if attempt.error is None and SCRIPT_RESULT_NAME in namespace:
            self._finish(task, namespace[SCRIPT_RESULT_NAME])
        elif self._statements_remaining(task) == 0:
            logger.warning(
                f"ReActAgent.{self.name}: reached statements_limit="
                f"{self._statements_limit} without a __result__; returning None."
            )
            self._finish(task)
        # NEXT: otherwise think drafts again and shows the last failure

    def _finish(self, task: ReActTask, value: Any = None) -> None:
        """Set the response (``None`` when no ``__result__`` was assigned) and complete the task."""
        task.generated_response = value  # STATE
        task.complete = True  # STATE
