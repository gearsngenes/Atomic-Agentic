from __future__ import annotations

import pytest

from atomic_agentic.models.agents.script_models import ScriptAttempt, Step
from atomic_agentic.utils.agents import (
    build_usage_report,
    first_statement_source,
    render_attempt_failure,
    render_attempts,
    statement_sources,
)


class TestBuildUsageReport:
    def test_counts_every_traced_step_ran_or_failed(self) -> None:
        steps = [
            Step(tool="add", status="ran"),
            Step(tool="mul", status="ran"),
            Step(tool="add", status="failed"),
            Step(tool="add"),
        ]

        report = build_usage_report(steps)

        assert [(r.tool_name, r.call_count) for r in report.by_tool] == [("add", 3), ("mul", 1)]
        assert report.total_dispatched == 4
        assert report.total_failed == 1

    def test_empty_is_an_empty_report(self) -> None:
        report = build_usage_report([])

        assert report.by_tool == () and report.total_dispatched == 0 and report.total_failed == 0


class TestStatementSources:
    def test_every_top_level_statement_is_returned_as_written(self) -> None:
        text, sources = statement_sources("a   = 1\nb = add(a,\n    2)\n__result__ = b")

        assert text == "a   = 1\nb = add(a,\n    2)\n__result__ = b"
        assert sources == ["a   = 1", "b = add(a,\n    2)", "__result__ = b"]

    def test_the_fence_is_stripped_from_the_returned_text(self) -> None:
        text, sources = statement_sources("```python\nx = 1\ny = 2\n```")

        assert text == "x = 1\ny = 2"
        assert sources == ["x = 1", "y = 2"]

    def test_bare_strings_are_dropped_wherever_they_sit(self) -> None:
        _, sources = statement_sources('"plan"\nx = 1\n"note"\ny = 2\n"end"')

        assert sources == ["x = 1", "y = 2"]

    def test_a_syntax_error_is_a_value_error_with_its_line(self) -> None:
        with pytest.raises(ValueError, match=r"^line 2: "):
            statement_sources("x = 1\ny = (")

    @pytest.mark.parametrize("text", ["", "# only a comment", '"only a note"'])
    def test_no_statement_is_a_value_error(self, text: str) -> None:
        with pytest.raises(ValueError, match="no statement found in the reply"):
            statement_sources(text)


class TestFirstStatementSource:
    def test_the_first_statement_is_returned_as_written(self) -> None:
        assert first_statement_source("x   =   add(1,2)") == ("x   =   add(1,2)", 0)

    def test_a_fence_is_stripped(self) -> None:
        assert first_statement_source("```python\nx = 1\n```") == ("x = 1", 0)

    def test_later_statements_are_counted_not_returned(self) -> None:
        assert first_statement_source("a = 1\nb = 2\nc = 3") == ("a = 1", 2)

    def test_a_multiline_statement_keeps_its_own_lines(self) -> None:
        assert first_statement_source("x = add(1,\n    2)\ny = 3") == ("x = add(1,\n    2)", 1)

    def test_leading_bare_strings_are_inert_notes(self) -> None:
        assert first_statement_source('"thinking"\n"more"\n__result__ = 9') == ("__result__ = 9", 0)

    def test_comment_lines_are_inert(self) -> None:
        assert first_statement_source("# note\nx = 1") == ("x = 1", 0)

    def test_a_bare_string_after_the_first_statement_is_not_counted(self) -> None:
        assert first_statement_source('x = 1\n"note"\ny = 2') == ("x = 1", 1)

    def test_a_syntax_error_is_a_value_error_with_its_line(self) -> None:
        with pytest.raises(ValueError, match=r"^line 2: "):
            first_statement_source("x = 1\ny = (")

    @pytest.mark.parametrize("text", ["", "# only a comment", '"only a note"'])
    def test_no_statement_is_a_value_error(self, text: str) -> None:
        with pytest.raises(ValueError, match="no statement found in the reply"):
            first_statement_source(text)


class TestRenderAttempts:
    def test_failure_note_is_the_source_and_the_repr_of_the_error(self) -> None:
        attempt = ScriptAttempt(source="boom()", error=RuntimeError("no"))
        assert render_attempt_failure(attempt) == "boom()  # FAILED: RuntimeError('no')"

    def test_attempts_render_one_per_line_in_order(self) -> None:
        attempts = [
            ScriptAttempt(source="a = 1"),
            ScriptAttempt(source="boom()", error=RuntimeError("no")),
            ScriptAttempt(source="b = 2"),
        ]
        assert render_attempts(attempts) == "a = 1\nboom()  # FAILED: RuntimeError('no')\nb = 2"

    def test_no_attempts_render_empty(self) -> None:
        assert render_attempts([]) == ""
