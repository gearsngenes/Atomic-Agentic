"""
The unit of execution of all three tool-agent families: a ``ScriptAttempt`` is one
run of a script (CodeAct) or of one statement (PlanAct, ReAct).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ...utils.core import render_value
from ..results import AtomicResult

__all__ = ["ScriptAttempt", "Step"]


@dataclass(frozen=True, slots=True)
class Step:
    """
    One traced call of a registered tool, filed on a ``ScriptAttempt``. Frozen.

    Fields
    ------
    tool : str
        The registered tool id.
    args : tuple
        The call's positional arguments, as passed.
    kwargs : dict
        The call's keyword arguments, as passed.
    output : Any
        The tool's full ``AtomicResult`` envelope; ``None`` when the call failed.
    error : Exception | None
        The live exception of a failed call.
    status : str
        ``"ran"`` or ``"failed"``.
    """

    tool: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    error: Optional[Exception] = None
    status: str = "ran"

    @property
    def result(self) -> Optional[AtomicResult]:
        """The full result envelope of a call that ran; else ``None``."""
        return self.output if self.status == "ran" else None

    @property
    def value(self) -> Any:
        """The plain value (``result.result``) of a call that ran; else ``None``."""
        return self.output.result if self.status == "ran" else None

    def to_dict(self) -> dict[str, Any]:
        """Debugging/observability snapshot; never used to rebuild a step."""
        return {
            "tool": self.tool,
            "args": [render_value(v) for v in self.args],
            "kwargs": {k: render_value(v) for k, v in self.kwargs.items()},
            "result": None if self.result is None else self.result.to_dict(),
            "value": self.value,
            "error": None if self.error is None else repr(self.error),
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ScriptAttempt:
    """
    One script or statement a tool agent ran, and what came of it. Plain data, no
    validation (the agent is its only writer).

    Fields
    ------
    source : str
        The script as written, code fences stripped.
    calls : tuple[Step, ...]
        The AA tool calls it made, in call order; empty when tracing is off.
    stdout : str
        The captured ``print`` output, kept when the script fails.
    error : BaseException | None
        What stopped the script (``BaseException``: a deadline is not an
        ``Exception``); ``None`` when it ran to the end.
    error_line : int | None
        The line of ``source`` the error came from, when known.
    """

    source: str
    calls: tuple[Step, ...] = ()
    stdout: str = ""
    error: Optional[BaseException] = None
    error_line: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "calls", tuple(self.calls))

    @property
    def status(self) -> str:
        """``"failed"`` when there is an error, else ``"done"``."""
        return "done" if self.error is None else "failed"

    def to_dict(self) -> dict[str, Any]:
        """Debugging/observability snapshot; never used to rebuild an attempt."""
        return {
            "source": self.source,
            "calls": [step.to_dict() for step in self.calls],
            "stdout": self.stdout,
            "error": None if self.error is None else repr(self.error),
            "error_line": self.error_line,
            "status": self.status,
        }
