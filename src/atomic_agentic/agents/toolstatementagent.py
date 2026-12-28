"""
ToolStatementAgent: the statement family's shared ancestor.

``PlanActAgent`` and ``ReActAgent`` both have the model write Python-style
statements that run against the sandbox. This class owns what is specific to
that family and nothing else: ``statements_limit`` (the statements budget),
``_run_statement`` (run one vetted statement through ``Sandbox.run``, file its
attempt and commit what it left behind), ``_commit`` (what a run left in its
namespace, written back to the task context), the shared steps block
(``_render_steps``, headed by each family's two heading class attributes) and
``failed_call_count`` in the result. Everything generic (the sandbox, the
instructions, the context-name checks, ``_reject_draft``, the task frame, the
record and ``usage_report``) stays on ``ToolAgent``.

Every statement run files one ``ScriptAttempt`` on ``task.attempts``, failed
ones included; the record keeps them as ``attempts``. The draft loops, the
other budgets and each family's ``_vet``/``_recover``/``_conclude`` stay in the
concrete families. The class adds no constructor parameters; its only class
attribute with a value is the ``_statements_limit`` default, and it inherits
the abstract hooks, so it cannot be instantiated itself.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from typing import Any, ClassVar, Optional

from .toolagent import ToolAgent
from ..constants.prompts import NOTHING_COMPLETED
from ..models.agents.records import ToolStatementAgentRecord
from ..models.agents.script_models import ScriptAttempt
from ..models.agents.tasks import ToolAgentTask
from ..models.results.agents import ToolStatementAgentResult
from ..utils.agents import render_attempt_failure


class ToolStatementAgent(ToolAgent, ABC):
    """
    Abstract base of ``PlanActAgent`` and ``ReActAgent``: a ``ToolAgent`` whose
    work is Python-style statements run against the sandbox. See the module
    docstring for what it owns.

    - ``statements_limit``: statements one invoke may spend (``None`` or an int
      >= 1, mutable); it counts ``task.attempts``. ``None`` until a family sets it.
    - ``_run_statement`` and ``_commit``: run one statement against the context's
      values, and bind what it leaves behind into ``task.context``.
    - ``_render_steps``: the completed statements and the last failure, under
      the family's ``_COMPLETED_HEADING`` and ``_FAILED_HEADING``.
    - ``result_payload_from_task``: ``failed_call_count`` on top of
      ``ToolAgent``'s payload.
    """

    _IS_CODEACT = False
    _RECORD_CLS = ToolStatementAgentRecord
    #: Headings of the steps block; each family sets both from ``constants/prompts.py``.
    _COMPLETED_HEADING: ClassVar[str]
    _FAILED_HEADING: ClassVar[str]
    result_cls: ClassVar[type[ToolStatementAgentResult]] = ToolStatementAgentResult
    _statements_limit: Optional[int] = None

    @property
    def statements_limit(self) -> Optional[int]:
        """Statements one invoke may spend: a statement that ran or failed costs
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

    def _render_steps(self, task: ToolAgentTask) -> str:
        """
        No attempts: ``""``. Otherwise ``_COMPLETED_HEADING`` and the sources of
        the attempts that ran (``NOTHING_COMPLETED`` when none), then, when
        ``task.last_failure`` is set, ``_FAILED_HEADING`` and its failure note.
        Values are in the runtime-context block, not here.
        """
        if not task.attempts:
            return ""
        ran = "\n".join(attempt.source for attempt in task.attempts if attempt.error is None)
        steps = f"{self._COMPLETED_HEADING}\n{ran or NOTHING_COMPLETED}"
        failure = task.last_failure
        if failure is not None:
            steps += f"\n\n{self._FAILED_HEADING}\n{render_attempt_failure(failure)}"
        return steps

    def _run_statement(
        self, task: ToolAgentTask, source: str,
    ) -> tuple[ScriptAttempt, dict[str, Any]]:
        """
        Run one vetted statement and commit what it left behind.

        1. ``Sandbox.run`` it against the context's current values (no printed
           output kept).
        2. File the attempt on ``task.attempts``.
        3. ``_commit`` the namespace to the context.
        4. Return ``(attempt, namespace)``.
        """
        namespace, attempt = self._sandbox.run(
            source, {name: variable.value for name, variable in task.context.items()},
            stdout_limit=0, trace=self._trace_tool_calls,
        )
        task.attempts.append(attempt)  # STATE
        self._commit(task, namespace)
        return attempt, namespace

    def _commit(self, task: ToolAgentTask, namespace: Mapping[str, Any]) -> None:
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

    def result_payload_from_task(self, task: ToolAgentTask, result: Any) -> dict[str, Any]:
        """``ToolAgent`` payload plus ``failed_call_count`` (attempts with an error)."""
        payload = super().result_payload_from_task(task, result)
        payload.update(
            failed_call_count=sum(attempt.error is not None for attempt in task.attempts),
        )
        return payload
