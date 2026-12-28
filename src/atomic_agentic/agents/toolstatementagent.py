"""
ToolStatementAgent: the statement family's shared ancestor.

``PlanActAgent`` and ``ReActAgent`` both have the model write Python-style
statements that run against the sandbox. This class owns what is specific to
that family and nothing else: ``statements_limit`` (the rounds budget),
``_namespace`` (the context's current values, the snapshot a statement runs
against), ``_commit`` (what a run left in its namespace, written back to the
task context), ``_issues`` (the sandbox's vet of a statement) and the statement
fields of the result (``usage_report``, ``failed_call_count``). Everything
generic (the sandbox, the instructions, the context-name checks,
``_reject_draft``, the task frame) stays on ``ToolAgent``.

Every statement run files one ``ScriptAttempt`` on ``task.attempts``, failed
ones included; the record keeps them as ``attempts``. The draft loops, the
other budgets and each family's ``_vet``/``_recover``/``_conclude`` stay in the
concrete families. The class adds no constructor parameters; its only class
attribute is the ``_statements_limit`` default, and it inherits the abstract
hooks, so it cannot be instantiated itself.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from typing import Any, ClassVar, Optional

from .toolagent import ToolAgent
from ..models.agents.records import ToolStatementAgentRecord
from ..models.agents.tasks import ToolStatementTask
from ..models.results.agents import ToolStatementAgentResult
from ..utils.agents import build_usage_report


class ToolStatementAgent(ToolAgent, ABC):
    """
    Abstract base of ``PlanActAgent`` and ``ReActAgent``: a ``ToolAgent`` whose
    work is Python-style statements run against the sandbox. See the module
    docstring for what it owns.

    - ``statements_limit``: rounds one invoke may spend (``None`` or an int
      >= 1, mutable); it counts ``task.attempts``. ``None`` until a family sets it.
    - ``_namespace`` and ``_commit``: what a statement runs against, and how
      what it leaves behind is bound into ``task.context``.
    - ``_issues``: the sandbox's vet of a statement, as numbered issues.
    - ``_build_record_from_task``: the statement record (``_RECORD_CLS``, with
      ``_extra_record_fields`` for a family's own fields).
    - ``result_payload_from_task``: ``usage_report`` and ``failed_call_count``
      on top of ``ToolAgent``'s payload.
    """

    _IS_CODEACT = False
    _RECORD_CLS: type[ToolStatementAgentRecord] = ToolStatementAgentRecord
    result_cls: ClassVar[type[ToolStatementAgentResult]] = ToolStatementAgentResult
    _statements_limit: Optional[int] = None

    @property
    def statements_limit(self) -> Optional[int]:
        """Rounds one invoke may spend: a statement that ran or failed costs
        one, a regeneration is free. ``None`` is unbounded (no forced return,
        no exhaustion check). Mutable."""
        return self._statements_limit

    @statements_limit.setter
    def statements_limit(self, value: Optional[int]) -> None:
        if value is not None and type(value) is not int:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: statements_limit must be "
                f"None or an int; got {value!r}."
            )
        if value is not None and value < 1:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: statements_limit must be "
                f">= 1; got {value!r}."
            )
        self._statements_limit = value

    def to_dict(self) -> dict[str, Any]:
        """Extends ``ToolAgent.to_dict()`` with ``statements_limit``."""
        d = super().to_dict()
        d["statements_limit"] = self._statements_limit
        return d

    def _statements_remaining(self, task: ToolStatementTask) -> Optional[int]:
        """Rounds left, or ``None`` when ``statements_limit`` is ``None``."""
        if self._statements_limit is None:
            return None
        return max(self._statements_limit - len(task.attempts), 0)

    def _extra_record_fields(self, task: ToolStatementTask) -> dict[str, Any]:
        """Fields a family adds to its record; none by default."""
        return {}

    def _build_record_from_task(self, task: ToolStatementTask) -> ToolStatementAgentRecord:
        """Assemble the completed statement record from a finished task."""
        return self._RECORD_CLS(
            **self._record_base_fields(task),
            attempts=tuple(task.attempts),
            regenerations_used=task.regenerations_used,
            **self._extra_record_fields(task),
        )

    @staticmethod
    def _namespace(task: ToolStatementTask) -> dict[str, Any]:
        """The context's current values, the snapshot a statement runs against."""
        return {name: variable.value for name, variable in task.context.items()}

    def _commit(self, task: ToolStatementTask, namespace: Mapping[str, Any]) -> None:
        """
        Write what a statement left in its namespace to ``task.context``.

        1. Skip dunders (``__builtins__``, ``__name__``, ``__result__``), every name the
           sandbox itself binds (tools, defined classes, import-bound names) and every
           callable value.
        2. ``_write_context`` the rest with ``create=True``: an existing writable
           variable has its value replaced, an existing readonly one is skipped, a new
           name is created. A value that is not data binds like any other (every
           agent's task context holds ``WorkingVariable``s); the end-of-task save
           leaves it out.
        """
        sandbox_names = {n for clause in self._sandbox.imports for n in clause.bound_names}
        bound = {
            name: value
            for name, value in namespace.items()
            if not (name.startswith("__") and name.endswith("__"))
            and name not in self._sandbox
            and name not in self._sandbox.defined
            and name not in sandbox_names
            and not callable(value)
        }
        self._write_context(task, bound, create=True)  # STATE

    def _issues(self, source: str, task: ToolStatementTask) -> str | None:
        """The sandbox's vet of ``source`` against the task context, numbered
        one per line, or ``None`` when it is clean."""
        issues = self._sandbox.vet(source, task.context)
        return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(issues)) if issues else None

    def result_payload_from_task(self, task: ToolStatementTask, result: Any) -> dict[str, Any]:
        """``ToolAgent`` payload plus ``usage_report`` (``None`` when
        ``trace_tool_calls`` is off) and ``failed_call_count`` (attempts with an error)."""
        payload = super().result_payload_from_task(task, result)
        report = None
        if self._trace_tool_calls:
            report = build_usage_report(step for attempt in task.attempts for step in attempt.calls)
        payload.update(
            usage_report=report,
            failed_call_count=sum(attempt.error is not None for attempt in task.attempts),
        )
        return payload
