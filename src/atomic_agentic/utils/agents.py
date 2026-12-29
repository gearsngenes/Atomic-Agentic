from __future__ import annotations

import ast
from collections.abc import Iterable

from ..constants.agents import (
    CODE_FENCE_PATTERN,
    EMBEDDED_CODE_FENCE_PATTERN,
    LEADING_CODE_FENCE_PATTERN,
    TRAILING_CODE_FENCE_PATTERN,
)
from ..constants.prompts import FAILED_STATEMENT_NOTE
from ..models.agents.script_models import ScriptAttempt, Step
from ..models.results.agents import ToolUsageRecord, ToolUsageReport

__all__ = [
    "strip_code_fence",
    "statement_sources",
    "first_statement_source",
    "render_attempt_failure",
    "render_attempts",
    "build_usage_report",
]


def strip_code_fence(raw_text: str) -> str:
    """
    Extract the code from a markdown code fence around generated text, if
    present. ``CodeActAgent`` (its draft) and the statement families (through
    ``statement_sources``) ask for a single fenced
    block; this also tolerates a missing or one-sided fence and prose around
    the block. Generic to any language tag (or none) on the opening fence line.

    1. A fully matched pair wrapping the whole text (``CODE_FENCE_PATTERN``)
       -- its inner text is used as-is.
    2. Exactly one fenced block elsewhere in the text, e.g. with a sentence
       before or after it (``EMBEDDED_CODE_FENCE_PATTERN``) -- its inner text;
       the prose outside is dropped. Two or more blocks are ambiguous and fall
       through to step 3 unchanged, so ``ast.parse`` rejects them.
    3. Otherwise a leading and/or trailing fence line is stripped
       independently (a model emitting only one side). A fence appearing only
       mid-text is left alone (``ast.parse`` will reject that on its own
       terms, as a real structural problem).
    """
    full_match = CODE_FENCE_PATTERN.match(raw_text)
    if full_match:
        return full_match.group(1)
    embedded = EMBEDDED_CODE_FENCE_PATTERN.findall(raw_text)
    if len(embedded) == 1:
        return embedded[0]
    text = LEADING_CODE_FENCE_PATTERN.sub("", raw_text, count=1)
    text = TRAILING_CODE_FENCE_PATTERN.sub("", text, count=1)
    return text


def statement_sources(raw_text: str) -> tuple[str, list[str]]:
    """
    The fence-stripped script text and the source of each top-level statement
    in it. Raises ``ValueError`` for every rejection.

    1. ``strip_code_fence``, ``ast.parse`` (a ``SyntaxError`` becomes a
       ``ValueError``: ``line N: msg``).
    2. Drop every bare-string statement (inert notes).
    3. No statement left: ``ValueError``.
    4. Return the text and each statement's source (``ast.get_source_segment``).
    """
    text = strip_code_fence(raw_text)
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as e:
        raise ValueError(f"line {e.lineno}: {e.msg}") from e

    body = [
        node for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    if not body:
        raise ValueError("no statement found in the reply; reply with one ```python block.")
    return text, [ast.get_source_segment(text, node) for node in body]


def first_statement_source(raw_text: str) -> tuple[str, int]:
    """``statement_sources``; the first source and ``len(sources) - 1``."""
    _, sources = statement_sources(raw_text)
    return sources[0], len(sources) - 1


def render_attempt_failure(attempt: ScriptAttempt) -> str:
    """A failed attempt as a one-line note: its source and ``repr`` of its error."""
    return FAILED_STATEMENT_NOTE.format(source=attempt.source, error=repr(attempt.error))


def render_attempts(attempts: Iterable[ScriptAttempt]) -> str:
    """One block per attempt, in order: its source when it ran, its failure
    note otherwise."""
    return "\n".join(
        attempt.source if attempt.error is None else render_attempt_failure(attempt)
        for attempt in attempts
    )


def build_usage_report(steps: Iterable[Step]) -> ToolUsageReport:
    """
    One ``ToolUsageRecord`` per distinct tool among ``steps``, in first-seen order;
    ``total_dispatched`` counts the steps and ``total_failed`` the failed ones. Every
    traced step ran or failed, and every one is a registered-tool call. A caller
    flattens ``attempt.calls``; any trace of ``Step``s feeds it the same way. Shared by
    ``ToolAgentRecord.usage_report()`` and the statement agents'
    ``result_payload_from_task``.
    """
    counts: dict[str, int] = {}
    total_failed = 0
    for step in steps:
        counts[step.tool] = counts.get(step.tool, 0) + 1
        total_failed += step.status == "failed"
    by_tool = tuple(ToolUsageRecord(tool_name=name, call_count=n) for name, n in counts.items())
    return ToolUsageReport(
        by_tool=by_tool,
        total_dispatched=sum(counts.values()),
        total_failed=total_failed,
    )
