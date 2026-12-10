"""
ToolStatementAgent: the statement family's shared ancestor.

``PlanActAgent`` and ``ReActAgent`` both have the model write Python-style
statements that run against the sandbox. This class owns what is specific to
that grammar and nothing else: ``_commit`` (file executed statements, bind
their targets), ``_namespace`` (the context's current values, the snapshot a
statement runs against), the failure text of an exhausted regeneration budget
(``_exhaustion_detail``), and the statement fields of the result
(``usage_report``, ``failed_call_count``). Everything generic (the sandbox, the
instructions, the context-name checks, ``_reject_draft``, the task frame) stays
on ``ToolAgent``.

The draft loops, the budgets (``tool_calls_limit``, ``statements_limit``) and
each family's ``_vet``/``_recover``/``_conclude`` stay in the concrete
families. The class adds no constructor parameters and no class variables, and
it inherits the abstract hooks, so it cannot be instantiated itself.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Optional

from .toolagent import ToolAgent
from ..constants.core import NO_VAL
from ..models.agents.statement_models import Statement
from ..models.agents.tasks import ToolStatementTask
from ..utils.agents import build_usage_report
from ..utils.core import find_non_data
from ..utils.statements import check_statements, render_statements


class ToolStatementAgent(ToolAgent, ABC):
    """
    Abstract base of ``PlanActAgent`` and ``ReActAgent``: a ``ToolAgent`` whose
    work is Python-style statements run against the sandbox. See the module
    docstring for what it owns.

    - ``_namespace`` and ``_commit``: what a statement runs against, and how
      its outcome is filed (``task.completed``/``failed_statements``) and bound
      into ``task.context``.
    - ``_issues``: the shared vet check (names, bindings, readonly, budget).
    - ``prepare`` / ``async_prepare``: no-ops (arguments resolve in ``run_statement``).
    - ``_exhaustion_detail``: the round's failed statements for the
      budget-exhausted error.
    - ``result_payload_from_task``: ``usage_report`` and ``failed_call_count``
      on top of ``ToolAgent``'s payload.
    """

    _IS_CODEACT = False

    @staticmethod
    def _namespace(task: ToolStatementTask) -> dict[str, Any]:
        """The context's current values, the snapshot a statement runs against."""
        return {name: variable.value for name, variable in task.context.items()}

    @staticmethod
    def _refuse_non_data(statement: Statement) -> Statement:
        """A done bind whose value is not data, rebuilt as failed on its own step."""
        if statement.status != "done" or statement.target is None:
            return statement
        problem = find_non_data(statement.value)
        if problem is None:
            return statement
        error = TypeError(f"the result is not data and cannot be kept; it is or holds {problem}.")
        failed = replace(statement.steps[-1], status="failed", output=NO_VAL, error=error)
        return replace(statement, steps=(*statement.steps[:-1], failed))

    def _commit(self, task: ToolStatementTask, results: Sequence[Statement]) -> list[Statement]:
        """
        File the executed statements, bind their targets, return the failed ones.

        A failed statement joins ``failed_statements``; a done one joins
        ``completed`` and, when it has a target, is collected for one
        ``_write_context`` that binds every success even when others failed. A
        bare call has no target, so its value is discarded. A statement that
        would bind a non-data value into the context is filed as failed instead
        (``_refuse_non_data``); the call itself already ran. A ``return`` may
        answer with anything: only the context is data only.
        """
        failed: list[Statement] = []
        bound: dict[str, Any] = {}
        for statement in map(self._refuse_non_data, results):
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

    def _issues(
        self,
        statements: Sequence[Statement],
        task: ToolStatementTask,
        remaining_budget: Optional[int] = None,
    ) -> str | None:
        """The numbered issues that reject ``statements`` (unknown names, bad
        bindings, readonly writes, and an over-budget plan when
        ``remaining_budget`` is given), or ``None`` when they are clean."""
        readonly = frozenset(name for name, variable in task.context.items() if variable.readonly)
        issues = check_statements(
            statements, self._sandbox, frozenset(task.context), readonly, remaining_budget,
        )
        return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues)) if issues else None

    def prepare(self, task: ToolStatementTask) -> ToolStatementTask:
        """No-op: arguments are resolved inside ``run_statement``."""
        return task

    async def async_prepare(self, task: ToolStatementTask) -> ToolStatementTask:
        """Direct passthrough to ``prepare``."""
        return self.prepare(task)

    def _exhaustion_detail(self, task: ToolStatementTask) -> str:
        """The failed round's statements for the budget-exhausted error."""
        if not task.round_failures:
            return ""
        return f"Failures this round:\n{render_statements(task.round_failures)}"

    def result_payload_from_task(self, task: ToolStatementTask, result: Any) -> dict[str, Any]:
        """``ToolAgent`` payload plus ``usage_report`` (``None`` when
        ``trace_tool_calls`` is off) and ``failed_call_count``."""
        payload = super().result_payload_from_task(task, result)
        report = None
        if self._trace_tool_calls:
            report = build_usage_report(
                step for statement in (*task.completed, *task.failed_statements) for step in statement.steps
            )
        payload.update(
            usage_report=report,
            failed_call_count=len(task.failed_statements),
        )
        return payload
