"""
The CodeAct unit of execution: one whole script per attempt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .statement_models import Step

__all__ = ["ScriptAttempt"]


@dataclass(frozen=True, slots=True)
class ScriptAttempt:
    """
    One script a ``CodeActAgent`` ran, and what came of it. Plain data, no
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
