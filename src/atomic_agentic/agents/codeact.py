"""
CodeActAgent: the model writes one whole Python script, which runs in the
sandbox with the registered tools as plain functions.

The script is vetted and rewritten (``utils/codeact.py``) and run in a
restricted namespace (``utils/codeact_runtime.py``). This is in-process
execution with default-deny guards, not OS-level isolation. A failed script is
discarded whole and, within ``rewrite_limit``, written again.

``think`` drafts one script, vets it (regenerating under ``regeneration_limit``)
and stages it. After a failed run the model is shown that run: the script, its
traceback and what it printed.

The class stays abstract until it has its ``act``.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import CodeType
from typing import Any, Callable, ClassVar, Mapping, Optional

from .toolagent import ToolAgent
from ..a2a import A2AClientHub
from ..constants.prompts import (
    CODEACT_DIRECTIVE,
    CODEACT_PROMPT,
    CODEACT_REJECTION_NOTICE,
    CODEACT_REWRITE_DIRECTIVE,
    CODEACT_SANDBOX_PREAMBLE,
    DEFAULT_PRE_INVOKE,
)
from ..exceptions import BlackboardParseError, ToolAgentError
from ..invokables.atomic_invokable import AtomicInvokable
from ..llm.base import LLMEngine
from ..mcp import MCPClientHub
from ..models.agents.records import CodeActAgentRecord, LLMRecord
from ..models.agents.sandbox import CODE_STRICT
from ..models.agents.tasks import CodeActTask
from ..models.results.agents import CodeActAgentResult
from ..utils.agents import build_usage_report, strip_code_fence
from ..utils.codeact import render_script_failure, rewrite_script, vet_script


class CodeActAgent(ToolAgent):
    """
    Tool-invoking agent that acts by writing and running one Python script per
    attempt (see the module docstring).

    Beyond ``ToolAgent`` it owns four settings, all mutable and read live:

    - ``rewrite_limit``: scripts rewritten after a failed run.
    - ``timeout``: seconds one script may run; ``None`` is no limit.
    - ``stdout_hint_limit``: characters of ``print`` output kept per attempt;
      ``None`` keeps all.
    - ``trace_tool_calls``: record the tool calls a script makes, for the
      attempts and the usage report.

    There is no tool-call budget: a script may loop over a tool.
    """

    _TASK_CLS = CodeActTask
    result_cls: ClassVar[type[CodeActAgentResult]] = CodeActAgentResult
    SANDBOX_PROFILE = CODE_STRICT
    TOOL_INSTRUCTIONS = CODEACT_PROMPT
    _REJECTION_NOTICE = CODEACT_REJECTION_NOTICE
    _SANDBOX_PREAMBLE = CODEACT_SANDBOX_PREAMBLE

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
        regeneration_limit: int = 5,
        rewrite_limit: int = 0,
        timeout: Optional[float] = 30,
        stdout_hint_limit: Optional[int] = 2000,
        trace_tool_calls: bool = True,
    ) -> None:
        """The ``ToolAgent`` parameters, then the four settings (class docstring)."""
        super().__init__(
            name=name,
            description=description,
            llm_engine=llm_engine,
            instructions=instructions,
            tools=tools,
            pre_invoke=pre_invoke,
            post_invoke=post_invoke,
            inputs_to_context=inputs_to_context,
            response_to_context=response_to_context,
            response_to_post=response_to_post,
            use_runtime_context=use_runtime_context,
            record_enabled=record_enabled,
            records_window=records_window,
            regeneration_limit=regeneration_limit,
        )

        self.rewrite_limit = rewrite_limit
        self.timeout = timeout
        self.stdout_hint_limit = stdout_hint_limit
        self.trace_tool_calls = trace_tool_calls

    # ------------------------------------------------------------------ #
    # Mutable settings
    # ------------------------------------------------------------------ #
    @property
    def rewrite_limit(self) -> int:
        """Scripts rewritten after a failed run; ``0`` means one attempt."""
        return self._rewrite_limit

    @rewrite_limit.setter
    def rewrite_limit(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: rewrite_limit must be an "
                f"int >= 0; got {value!r}."
            )
        self._rewrite_limit = value

    @property
    def timeout(self) -> Optional[float]:
        """Seconds one script may run; ``None`` means no limit."""
        return self._timeout

    @timeout.setter
    def timeout(self, value: Optional[float]) -> None:
        # "not value > 0" also refuses NaN
        if value is not None and (type(value) not in (int, float) or not value > 0):
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: timeout must be None or a "
                f"number > 0; got {value!r}."
            )
        self._timeout = value

    @property
    def stdout_hint_limit(self) -> Optional[int]:
        """Characters of ``print`` output kept per attempt; ``None`` keeps all."""
        return self._stdout_hint_limit

    @stdout_hint_limit.setter
    def stdout_hint_limit(self, value: Optional[int]) -> None:
        if value is not None and (type(value) is not int or value < 0):
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: stdout_hint_limit must be "
                f"None or an int >= 0; got {value!r}."
            )
        self._stdout_hint_limit = value

    @property
    def trace_tool_calls(self) -> bool:
        """Whether the tool calls a script makes are recorded."""
        return self._trace_tool_calls

    @trace_tool_calls.setter
    def trace_tool_calls(self, value: bool) -> None:
        if type(value) is not bool:
            raise ToolAgentError(
                f"{type(self).__name__}.{self.name}: trace_tool_calls must be a "
                f"bool; got {value!r}."
            )
        self._trace_tool_calls = value

    def to_dict(self) -> dict[str, Any]:
        """``ToolAgent.to_dict()`` plus the four settings."""
        d = super().to_dict()
        d["rewrite_limit"] = self._rewrite_limit
        d["timeout"] = self._timeout
        d["stdout_hint_limit"] = self._stdout_hint_limit
        d["trace_tool_calls"] = self._trace_tool_calls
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

    def _exhaustion_detail(self, task: CodeActTask) -> str:
        """The failed run being rewritten, for the budget-exhausted error."""
        return self._render_steps(task)

    # ------------------------------------------------------------------ #
    # Think: draft one script
    # ------------------------------------------------------------------ #
    def think(self, task: CodeActTask) -> CodeActTask:
        """
        Draft the script (the first, or a rewrite after a failed run); a no-op
        while one is staged or the task is complete.

        1. Draft, vet and stage ``script`` and ``code``.
        2. Clear ``task_messages`` for the next round.
        """
        if task.script or task.complete:
            return task

        task.script, task.code = self._draft(task)  # STATE
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    async def async_think(self, task: CodeActTask) -> CodeActTask:
        """Async mirror of ``think``."""
        if task.script or task.complete:
            return task

        task.script, task.code = await self._adraft(task)  # STATE
        task.task_messages.clear()  # STATE: the next round builds its own frame
        return task

    def _draft(self, task: CodeActTask) -> tuple[str, CodeType]:
        """Generate and vet, regenerating on rejection."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = self._llm_engine.invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, tuple):
                return outcome
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    async def _adraft(self, task: CodeActTask) -> tuple[str, CodeType]:
        """Async mirror of ``_draft``."""
        rejections = 0
        while True:
            messages = self.render_task(task)
            engine_result = await self._llm_engine.async_invoke({"messages": messages})
            task.llm_records.append(LLMRecord(
                messages=list(task.task_messages), llm_result=engine_result,
            ))

            outcome = self._vet(engine_result.result, task)
            if isinstance(outcome, tuple):
                return outcome
            self._reject_draft(task, engine_result.result, outcome, rejections)
            rejections += 1

    def _vet(self, raw_text: str, task: CodeActTask) -> tuple[str, CodeType] | str:
        """The script and its compiled rewrite, or the issue text on rejection."""
        source = strip_code_fence(raw_text)  # not stripped further: indentation matters
        try:
            tree = vet_script(
                source, self._toolbox.sandbox_profile,
                tool_names=self._toolbox, context_names=task.context,
            )
        except BlackboardParseError as e:
            return str(e)
        return source, rewrite_script(tree)

    # ------------------------------------------------------------------ #
    # Prepare: nothing to resolve, a script runs as written
    # ------------------------------------------------------------------ #
    def prepare(self, task: CodeActTask) -> CodeActTask:
        """Nothing to prepare."""
        return task

    async def async_prepare(self, task: CodeActTask) -> CodeActTask:
        """Async mirror of ``prepare``."""
        return task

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
