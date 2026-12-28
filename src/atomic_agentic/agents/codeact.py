"""
CodeActAgent: the model writes one whole Python script, which runs in the
sandbox with the registered tools as plain functions.

The sandbox vets it and runs it in a restricted namespace (``Sandbox.vet``
and ``Sandbox.run``, over ``utils/codeact.py`` and ``utils/codeact_runtime.py``).
This is in-process execution with default-deny guards, not OS-level isolation.
A failed script is discarded whole and, within ``rewrite_limit``, written again.

``think`` drafts one script, vets it (regenerating under ``regeneration_limit``)
and stages it. ``act`` runs it in a fresh namespace. On success the answer is the
script's ``__result__`` and its variables are written to the context; on failure
nothing is written, and the model is shown that run (the script, its traceback
and what it printed) to write a new one. Tool side effects are never undone.
``async_act`` runs the same ``act`` in a worker thread, so a script calls every
tool as a plain function; cancelling the call does not stop a running script.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Iterable
from typing import Any, Callable, ClassVar, Mapping, Optional

from .sandbox import Sandbox
from .toolagent import ToolAgent
from ..a2a import A2AClientHub
from ..constants.agents import SCRIPT_RESULT_NAME
from ..constants.prompts import (
    CODEACT_DIRECTIVE,
    CODEACT_PROMPT,
    CODEACT_REJECTION_NOTICE,
    CODEACT_REWRITE_DIRECTIVE,
    DEFAULT_PRE_INVOKE,
)
from ..exceptions import RewriteBudgetError
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..models.agents.records import CodeActAgentRecord, LLMRecord
from ..models.agents.tasks import CodeActTask
from ..models.results.agents import CodeActAgentResult
from ..utils.agents import build_usage_report, strip_code_fence
from ..utils.core import best_effort_copy, find_non_data
from ..utils.codeact import render_script_failure
from ..utils.script import script_reserved_context_names

logger = logging.getLogger(__name__)


class CodeActAgent(ToolAgent):
    """
    Tool-invoking agent that acts by writing and running one Python script per
    attempt (see the module docstring).

    Beyond ``ToolAgent`` it owns three settings, all mutable and read live:

    - ``rewrite_limit``: scripts rewritten after a failed run.
    - ``timeout``: seconds one script may run; ``None`` is no limit.
    - ``stdout_hint_limit``: characters of ``print`` output kept per attempt;
      ``None`` keeps all.

    ``trace_tool_calls`` (on ``ToolAgent``) also decides whether the registered
    tools a script calls are recorded for the attempts and the usage report.
    There is no tool-call budget: a script may loop over a tool.

    Safety limits: the script runs in this process behind an allowlist, not in
    OS-level isolation. Memory is not capped and the timeout cannot interrupt
    every call (``finally: continue`` can outlast it). A saved class or returned function
    keeps the tools of its run.
    """

    _TASK_CLS = CodeActTask
    result_cls: ClassVar[type[CodeActAgentResult]] = CodeActAgentResult
    _IS_CODEACT = True
    TOOL_INSTRUCTIONS = CODEACT_PROMPT
    _REJECTION_NOTICE = CODEACT_REJECTION_NOTICE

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
        rewrite_limit: int = 0,
        timeout: Optional[float] = 30,
        stdout_hint_limit: Optional[int] = 2000,
        trace_tool_calls: bool = True,
    ) -> None:
        """The ``ToolAgent`` parameters, then the three settings (class docstring)."""
        super().__init__(
            name=name,
            description=description,
            llm_engine=llm_engine,
            instructions=instructions,
            sandbox=sandbox,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            context_map=context_map,
            response_to_post=response_to_post,
            record_enabled=record_enabled,
            records_window=records_window,
            read_summaries=read_summaries,
            summary_instructions=summary_instructions,
            regeneration_limit=regeneration_limit,
            trace_tool_calls=trace_tool_calls,
        )

        self.rewrite_limit = rewrite_limit
        self.timeout = timeout
        self.stdout_hint_limit = stdout_hint_limit

    # ------------------------------------------------------------------ #
    # Mutable settings
    # ------------------------------------------------------------------ #
    @property
    def rewrite_limit(self) -> int:
        """Scripts rewritten after a failed run; ``0`` means one attempt."""
        return self._rewrite_limit

    @rewrite_limit.setter
    def rewrite_limit(self, value: int) -> None:
        if type(value) is not int:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: rewrite_limit must be an "
                f"int; got {value!r}."
            )
        if value < 0:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: rewrite_limit must be "
                f">= 0; got {value!r}."
            )
        self._rewrite_limit = value

    @property
    def timeout(self) -> Optional[float]:
        """Seconds one script may run; ``None`` means no limit."""
        return self._timeout

    @timeout.setter
    def timeout(self, value: Optional[float]) -> None:
        if value is not None and type(value) not in (int, float):
            raise TypeError(
                f"{type(self).__name__}.{self.name}: timeout must be None or a "
                f"number; got {value!r}."
            )
        # "not value > 0" also refuses NaN
        if value is not None and not value > 0:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: timeout must be > 0; "
                f"got {value!r}."
            )
        self._timeout = value

    @property
    def stdout_hint_limit(self) -> Optional[int]:
        """Characters of ``print`` output kept per attempt; ``None`` keeps all."""
        return self._stdout_hint_limit

    @stdout_hint_limit.setter
    def stdout_hint_limit(self, value: Optional[int]) -> None:
        if value is not None and type(value) is not int:
            raise TypeError(
                f"{type(self).__name__}.{self.name}: stdout_hint_limit must be "
                f"None or an int; got {value!r}."
            )
        if value is not None and value < 0:
            raise ValueError(
                f"{type(self).__name__}.{self.name}: stdout_hint_limit must be "
                f">= 0; got {value!r}."
            )
        self._stdout_hint_limit = value

    def to_dict(self) -> dict[str, Any]:
        """``ToolAgent.to_dict()`` plus the three settings."""
        d = super().to_dict()
        d["rewrite_limit"] = self._rewrite_limit
        d["timeout"] = self._timeout
        d["stdout_hint_limit"] = self._stdout_hint_limit
        return d

    # ------------------------------------------------------------------ #
    # Render hooks
    # ------------------------------------------------------------------ #
    def _render_steps(self, task: CodeActTask) -> str:
        """The last failed run; nothing before the first. (A successful run
        completes the task, so an attempt seen here has failed.)"""
        if not task.attempts:
            return ""
        return render_script_failure(task.attempts[-1], self._stdout_hint_limit)

    def _render_directive(self, task: CodeActTask) -> str:
        """Ask for a script, or for a new one after a failed run."""
        return CODEACT_REWRITE_DIRECTIVE if task.attempts else CODEACT_DIRECTIVE

    # ------------------------------------------------------------------ #
    # Think: draft one script
    # ------------------------------------------------------------------ #
    def think(self, task: CodeActTask) -> CodeActTask:
        """
        Draft the script (the first, or a rewrite after a failed run); a no-op
        while one is staged or the task is complete.

        1. Draft, vet and stage ``script``.
        2. Clear ``task_messages`` for the next round.
        """
        if task.script or task.complete:
            return task

        task.script = self._draft(task)  # STATE
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: CodeActTask) -> CodeActTask:
        """Async mirror of ``think``."""
        if task.script or task.complete:
            return task

        task.script = await self._adraft(task)  # STATE
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _draft(self, task: CodeActTask) -> str:
        """Generate and vet, regenerating on rejection; returns the accepted source."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            source = strip_code_fence(engine_result.result)  # not stripped further: indentation matters
            issues = self._sandbox.vet(source, task.context)
            if not issues:
                return source
            self._reject_draft(task, engine_result.result, "\n".join(issues), rejections)
            rejections += 1

    async def _adraft(self, task: CodeActTask) -> str:
        """Async mirror of ``_draft``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            source = strip_code_fence(engine_result.result)
            issues = self._sandbox.vet(source, task.context)
            if not issues:
                return source
            self._reject_draft(task, engine_result.result, "\n".join(issues), rejections)
            rejections += 1

    # ------------------------------------------------------------------ #
    # Act: run the staged script
    # ------------------------------------------------------------------ #
    def act(self, task: CodeActTask) -> CodeActTask:
        """
        Run the staged script once, then conclude or recover.

        1. Copy the context values (``best_effort_copy``, one memo) so a failed
           script leaves ``task.context`` as it was; ``Sandbox.run`` runs the
           staged script on the copies under ``timeout``.
        2. File the attempt and clear the staged script.
        3. Success: write the script's data variables and finish with
           ``__result__``, whatever it is (the answer need not be data; only
           the context is).
        4. Failure: clear the namespace (it can hold the script's closures),
           then ``_recover``.
        """
        memo: dict[int, Any] = {}
        namespace, attempt = self._sandbox.run(
            task.script,
            {name: best_effort_copy(name, variable.value, memo) for name, variable in task.context.items()},
            timeout=self._timeout,
            stdout_limit=self._stdout_hint_limit,
            trace=self._trace_tool_calls,
        )
        task.attempts.append(attempt)  # STATE
        task.script = ""  # STATE: nothing stays staged

        if attempt.error is None:
            self._commit(task, namespace)
            task.generated_response = namespace.get(SCRIPT_RESULT_NAME)  # STATE
            task.complete = True  # STATE
            return task

        namespace.clear()
        self._recover(task)
        return task

    async def async_act(self, task: CodeActTask) -> CodeActTask:
        """``act`` in a worker thread."""
        return await asyncio.to_thread(self.act, task)

    def _commit(self, task: CodeActTask, namespace: dict[str, Any]) -> None:
        """Write the script's data variables, leaving out the sandbox's own
        names (dunders, tools, reserved names); readonly ones are skipped by
        the write.

        Each value is copied (``copy.deepcopy``, one memo) before it is
        written, so the context never holds an object the namespace can still
        reach (a saved class instance, a returned function's closure). A value
        that cannot be copied is not saved: a warning names it and nothing is
        shared. A class or function is not data and is left out. The
        ``timeout`` covers running the script only: this copy has no deadline,
        so a script class's own ``__getattr__``, ``__new__`` or ``__hash__``
        can run during it (a documented limit)."""
        reserved = set(script_reserved_context_names(namespace))
        bound = {
            name: value
            for name, value in namespace.items()
            if not (name.startswith("__") and name.endswith("__"))
            and name not in reserved
            and name not in self._sandbox
            and find_non_data(value) is None
        }
        memo: dict[int, Any] = {}
        copies: dict[str, Any] = {}
        for name, value in bound.items():
            before = len(memo)
            try:
                copies[name] = copy.deepcopy(value, memo)
            except Exception as error:
                for key in list(memo)[before:]:  # a half-built object is never reused
                    del memo[key]
                logger.warning(
                    f"{type(self).__name__}.{self.name}: variable {name!r} was not saved: "
                    f"it could not be copied ({type(error).__name__})."
                )
        self._write_context(task, copies, create=True)

    def _recover(self, task: CodeActTask) -> None:
        """Raise once the rewrites are spent; otherwise the next ``think``
        writes a new script."""
        if task.rewrites_used < self._rewrite_limit:
            return
        attempt = task.attempts[-1]
        raise RewriteBudgetError(
            f"{type(self).__name__}.{self.name}: failed after "
            f"{self._rewrite_limit} rewrite(s).",
            limit=self._rewrite_limit,
        ) from attempt.error

    # ------------------------------------------------------------------ #
    # Record and result construction
    # ------------------------------------------------------------------ #
    def _build_record_from_task(self, task: CodeActTask) -> CodeActAgentRecord:
        """A direct field copy from a finished ``CodeActTask``."""
        return CodeActAgentRecord(
            **self._record_base_fields(task),
            attempts=tuple(task.attempts),
            regenerations_used=task.regenerations_used,
        )

    def result_payload_from_task(self, task: CodeActTask, result: Any) -> dict[str, Any]:
        """``ToolAgent`` payload plus ``rewrites_used`` and ``usage_report``
        (``None`` when tool calls are not traced)."""
        payload = super().result_payload_from_task(task, result)
        report = None
        if self._trace_tool_calls:
            report = build_usage_report(
                step for attempt in task.attempts for step in attempt.calls
            )
        payload.update(rewrites_used=task.rewrites_used, usage_report=report)
        return payload
