"""
Thought models for the question-driven ``ThinkingAgent`` subclasses.

A thought is whatever a ``ThinkingAgent`` strategy appends to ``task.thoughts``
(any type); this module holds the structured ones. ``QAThought`` is shared by
``PlanAskAgent`` and ``SelfAskAgent``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["QAThought"]


@dataclass(frozen=True, slots=True)
class QAThought:
    """One question and the model's answer to it.

    No validation: the agent checks the text where model output enters. The
    fields are positional in this order (``question``, ``answer``).
    """

    question: str
    answer: str

    def to_dict(self) -> dict[str, str]:
        """Debugging/observability snapshot; never used to rebuild a thought."""
        return {"question": self.question, "answer": self.answer}
