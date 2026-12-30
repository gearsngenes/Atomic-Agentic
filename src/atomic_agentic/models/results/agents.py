from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from .atomic import AtomicResult
from .llm import LLMModelData, TokenUsage

__all__ = [
    "ToolUsageRecord",
    "ToolUsageReport",
    "AgentResult",
    "ToolAgentResult",
    "ToolStatementAgentResult",
    "PlanActAgentResult",
    "CodeActAgentResult",
    "ThinkingAgentResult",
]


@dataclass(frozen=True, slots=True)
class ToolUsageRecord:
    """
    Aggregate usage record for one tool across one ToolAgent invocation.

    Fields
    ------
    tool_name:
        The registered tool id (e.g. ``"add"``).
    call_count:
        Number of calls to this tool during the invocation.
        Always >= 1 for any entry present in a ToolAgentResult.
    """

    tool_name: str
    call_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise TypeError(
                "ToolUsageRecord.tool_name must be a non-empty str, "
                f"got {self.tool_name!r}."
            )
        if isinstance(self.call_count, bool) or not isinstance(self.call_count, int):
            raise TypeError(
                f"ToolUsageRecord.call_count must be an int, got {self.call_count!r}."
            )
        if self.call_count < 1:
            raise ValueError(
                "ToolUsageRecord.call_count must be a positive int (>= 1), "
                f"got {self.call_count!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        return {
            "tool_name": self.tool_name,
            "call_count": self.call_count,
        }


@dataclass(frozen=True, slots=True)
class ToolUsageReport:
    """
    Per-invocation tool-usage report, shared identically by every concrete
    ToolAgent (PlanActAgent, ReActAgent and CodeActAgent).

    Fields
    ------
    by_tool:
        One entry per distinct real tool identity actually dispatched,
        ordered by first-call order, ``call_count >= 1`` each.

    total_dispatched:
        Sum of every ``by_tool`` entry's ``call_count`` -- every dispatched
        call this run, successful or failed, across every tool identity.

    total_failed:
        Count of dispatched calls that actually raised this run (the subset
        of ``total_dispatched`` that failed). ``total_dispatched -
        total_failed`` is the successful-dispatch count.
    """

    by_tool: tuple[ToolUsageRecord, ...]
    total_dispatched: int
    total_failed: int

    def __post_init__(self) -> None:
        if not isinstance(self.by_tool, Sequence) or isinstance(self.by_tool, (str, bytes, bytearray)):
            raise TypeError(
                "ToolUsageReport.by_tool must be a sequence of ToolUsageRecord "
                f"instances, got {type(self.by_tool).__name__}."
            )

        normalized = tuple(self.by_tool)

        for index, record in enumerate(normalized):
            if not isinstance(record, ToolUsageRecord):
                raise TypeError(
                    "ToolUsageReport.by_tool must contain only ToolUsageRecord "
                    f"instances; item {index} is {type(record).__name__}."
                )

        object.__setattr__(self, "by_tool", normalized)

        if isinstance(self.total_dispatched, bool) or not isinstance(self.total_dispatched, int):
            raise TypeError(
                f"ToolUsageReport.total_dispatched must be an int, got {self.total_dispatched!r}."
            )
        if self.total_dispatched < 0:
            raise ValueError(
                "ToolUsageReport.total_dispatched must be a non-negative int, "
                f"got {self.total_dispatched!r}."
            )
        if isinstance(self.total_failed, bool) or not isinstance(self.total_failed, int):
            raise TypeError(
                f"ToolUsageReport.total_failed must be an int, got {self.total_failed!r}."
            )
        if self.total_failed < 0:
            raise ValueError(
                "ToolUsageReport.total_failed must be a non-negative int, "
                f"got {self.total_failed!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        return {
            "by_tool": [r.to_dict() for r in self.by_tool],
            "total_dispatched": self.total_dispatched,
            "total_failed": self.total_failed,
        }


@dataclass(frozen=True, slots=True)
class AgentResult(AtomicResult):
    """
    Successful Agent invocation result.

    ``AgentResult.result`` is the final caller-facing payload produced by the
    Agent after post-invoke processing has completed.

    Fields
    ------
    run_id:
        Identifier of this invocation, minted by the agent when it seeds the
        task; ``None`` when the agent's ``record_enabled`` is False (nothing to
        look up). Key for ``Conversation.get_record(run_id=...)``. Not re-validated
        here.

    llm_token_usage:
        Per-call token usage for every LLM generation that contributed to this
        invocation, ordered by call order. Entries where the provider did not
        report usage are omitted. Empty tuple is valid.

    llm_model_data:
        Model identity of the engine that served this invocation, read from
        the engine's configuration when the result is built.
    """

    llm_token_usage: tuple[TokenUsage | None, ...]
    llm_model_data: LLMModelData
    run_id: str | None = field(kw_only=True)

    def __post_init__(self) -> None:
        normalized = self._normalize_llm_token_usage(self.llm_token_usage)
        object.__setattr__(self, "llm_token_usage", normalized)

        if not isinstance(self.llm_model_data, LLMModelData):
            raise TypeError(
                "AgentResult.llm_model_data must be an LLMModelData instance, "
                f"got {type(self.llm_model_data).__name__}."
            )

        AtomicResult.__post_init__(self)

    @staticmethod
    def _normalize_llm_token_usage(value: Any) -> tuple[TokenUsage | None, ...]:
        """Validate and normalize the invocation's per-call token usage records."""
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
            raise TypeError(
                "AgentResult.llm_token_usage must be a sequence of TokenUsage "
                f"instances, got {type(value).__name__}."
            )
        normalized = tuple(value)
        for index, entry in enumerate(normalized):
            if not isinstance(entry, (TokenUsage, type(None))):
                raise TypeError(
                    "AgentResult.llm_token_usage must contain only TokenUsage instances or None; "
                    f"item {index} is {type(entry).__name__}."
                )
        return normalized

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        data = AtomicResult.to_dict(self)
        data.update(
            {
                "run_id": self.run_id,
                "llm_token_usage": [None if u is None else u.to_dict() for u in self.llm_token_usage],
                "llm_model_data": self.llm_model_data.to_dict(),
            }
        )
        return data


@dataclass(frozen=True, slots=True)
class ToolAgentResult(AgentResult):
    """
    Successful ToolAgent invocation result: the fields every tool agent has.
    The statement family's ``ToolStatementAgentResult`` and
    ``CodeActAgentResult`` extend it.

    Fields
    ------
    usage_report:
        ``ToolUsageReport`` summarizing per-tool call counts plus
        ``total_dispatched``/``total_failed`` for the invocation (built by
        ``utils.agents.build_usage_report``); ``None`` when the agent did not
        trace tool usage.
    regenerations_used:
        Threaded from ``record.regenerations_used`` verbatim.
    """

    usage_report: Optional[ToolUsageReport] = None
    regenerations_used: int = 0

    def __post_init__(self) -> None:
        if self.usage_report is not None and not isinstance(self.usage_report, ToolUsageReport):
            raise TypeError(
                "ToolAgentResult.usage_report must be a ToolUsageReport instance, "
                f"got {type(self.usage_report).__name__}."
            )
        AgentResult.__post_init__(self)

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        data = AgentResult.to_dict(self)
        data["usage_report"] = None if self.usage_report is None else self.usage_report.to_dict()
        data["regenerations_used"] = self.regenerations_used
        return data


@dataclass(frozen=True, slots=True)
class ToolStatementAgentResult(ToolAgentResult):
    """
    Successful statement-family result (``ReActAgent`` uses it directly;
    ``PlanActAgentResult`` extends it).

    Fields
    ------
    failed_call_count:
        Count of statements that failed this run -- a cheap "did anything
        fail, how much" summary; the per-failure detail (the steps and the
        actual exception) lives on the failed entries of ``record.attempts``. ``0`` when
        nothing failed.
    """

    failed_call_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """``ToolAgentResult.to_dict()`` plus ``failed_call_count``."""
        # Explicit two-argument super() -- slotted-dataclass gotcha, see
        # PlanActAgentResult.to_dict.
        data = super(ToolStatementAgentResult, self).to_dict()
        data["failed_call_count"] = self.failed_call_count
        return data


@dataclass(frozen=True, slots=True)
class PlanActAgentResult(ToolStatementAgentResult):
    """
    Successful PlanActAgent invocation result, a ``ToolStatementAgentResult``
    subclass; ``usage_report``, ``failed_call_count`` and
    ``regenerations_used`` are inherited. Only ``repair_rounds_used`` is
    ``PlanActAgent``-specific.

    Fields
    ------
    repair_rounds_used:
        Threaded from ``record.repair_rounds_used`` verbatim -- framework-
        granted repair rounds actually consumed after a resolution or
        execution failure (see ``PlanActAgent``'s ``replanning_limit``).
        ``0`` means the plan finished without ever needing one.
    """

    repair_rounds_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation --
        extends the inherited ``ToolAgentResult.to_dict()`` (already
        includes ``usage_report``/``failed_call_count``/``regenerations_used``)
        with just ``repair_rounds_used``."""
        # Explicit two-argument super() -- @dataclass(slots=True) rebuilds
        # the class object to add __slots__, which invalidates the
        # zero-arg super()'s implicit __class__ closure cell (the same
        # slotted-dataclass-subclass gotcha records.py's own __post_init__
        # methods already document and work around).
        data = super(PlanActAgentResult, self).to_dict()
        data["repair_rounds_used"] = self.repair_rounds_used
        return data


@dataclass(frozen=True, slots=True)
class CodeActAgentResult(ToolAgentResult):
    """
    Successful CodeActAgent invocation result, a ``ToolAgentResult`` subclass.

    Fields
    ------
    rewrites_used:
        Scripts rewritten after a failed execution; ``0`` when the first ran.
    """

    rewrites_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        """``ToolAgentResult.to_dict()`` plus ``rewrites_used``."""
        data = ToolAgentResult.to_dict(self)
        data["rewrites_used"] = self.rewrites_used
        return data


@dataclass(frozen=True, slots=True)
class ThinkingAgentResult(AgentResult):
    """
    Successful thinking-agent invocation result (every ``ThinkingAgent``
    subclass), built by ``ThinkingAgent.result_payload_from_task``.

    Extends ``AgentResult`` with the count of thoughts the invocation
    produced -- a derived reduction like ``llm_token_usage``, not a duplicate
    of the record. A caller needing the thought content reads it off the
    record
    (``agent.get_conversation().get_record(run_id=result.run_id).thoughts``);
    with ``record_enabled=False`` this count is the only trace of the thinking.

    No ``__post_init__`` override needed -- plain ``int`` field, no
    cross-field validation, matching this class's existing precedent (the
    value is always internally computed as ``len(task.thoughts)``, never
    caller-supplied at a real boundary).

    Fields
    ------
    thoughts_produced:
        ``len(task.thoughts)`` at the end of the invocation.
    """

    thoughts_produced: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        data = AgentResult.to_dict(self)
        data["thoughts_produced"] = self.thoughts_produced
        return data
