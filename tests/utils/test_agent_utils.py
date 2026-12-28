from __future__ import annotations

import ast

import pytest

from atomic_agentic.constants.agents import ATTR_ALIAS, KWARGS_UNPACK_KEY, PY_BUILTIN_ALIAS
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.models.agents.statement_models import Statement, Step
from atomic_agentic.tools import Tool
from atomic_agentic.utils.agents import (
    build_usage_report,
    counts_as_call,
    check_call_bindings,
    evaluate_expr,
    first_statement_source,
    is_attr_read,
    render_attempt_failure,
    render_attempts,
    reject_unsupported_forms,
    resolve_statement_args,
    statement_sources,
    step_source,
)


def _name(identifier: str) -> ast.Name:
    return ast.Name(id=identifier, ctx=ast.Load())


def _const(value: object) -> ast.Constant:
    return ast.Constant(value=value)


def _add(a: int, b: int = 0) -> int:
    return a + b


_TOOLBOX = {"add": Tool(function=_add, name="add", description="Adds.")}


def _tool_step(tool: str, *args, name=None, **kwargs) -> Step:
    return Step(kind="tool", tool=tool, name=name, args=tuple(args), kwargs=kwargs)


def _statement(step: Step, target=None, ordinal=0) -> Statement:
    return Statement(
        ordinal=ordinal, source="",
        target=target, steps=(step,),
    )


class TestCheckCallBindings:
    def test_clean_call_returns_empty(self) -> None:
        st = _statement(_tool_step("add", _const(1), b=_const(2)), "y")

        assert check_call_bindings([st], _TOOLBOX) == []

    def test_too_many_positionals(self) -> None:
        st = _statement(_tool_step("add", _const(1), _const(2), _const(3)), "y")

        issues = check_call_bindings([st], _TOOLBOX)

        assert len(issues) == 1
        assert "'add'" in issues[0] and "do not fit its signature" in issues[0]
        assert issues[0].startswith("statement producing y ")

    def test_unknown_keyword(self) -> None:
        st = _statement(_tool_step("add", zzz=_const(1)))

        issues = check_call_bindings([st], _TOOLBOX)

        assert len(issues) == 1
        assert "(unassigned)" in issues[0]

    def test_duplicate_argument_via_position_and_keyword(self) -> None:
        st = _statement(_tool_step("add", _const(1), a=_const(2)), "y")

        assert len(check_call_bindings([st], _TOOLBOX)) == 1

    def test_star_unpack_is_skipped(self) -> None:
        starred = ast.Starred(value=_name("xs"), ctx=ast.Load())
        st = _statement(_tool_step("add", starred, _const(1), _const(2), _const(3)), "y")

        assert check_call_bindings([st], _TOOLBOX) == []

    def test_kwargs_unpack_is_skipped(self) -> None:
        step = _tool_step("add", _const(1), _const(2), _const(3), **{KWARGS_UNPACK_KEY: _name("kw")})

        assert check_call_bindings([_statement(step, "y")], _TOOLBOX) == []

    def test_builtin_method_eval_and_unregistered_steps_are_skipped(self) -> None:
        statements = [
            _statement(_tool_step(PY_BUILTIN_ALIAS, "len", _const(1), _const(2)), "a"),
            _statement(_tool_step(ATTR_ALIAS, _name("x"), "m", _const(1)), "b"),
            _statement(Step(kind="eval", args=(_const(1),)), "c"),
            _statement(_tool_step("not_registered", _const(1)), "d"),
        ]

        assert check_call_bindings(statements, _TOOLBOX) == []

    def test_hoisted_step_is_labelled_by_its_source(self) -> None:
        hoisted = _tool_step("add", _const(1), _const(2), _const(3), name="_SUB_0")
        own = _tool_step("add", _name("_SUB_0"))
        st = Statement(ordinal=0, source="", target="y", steps=(hoisted, own))

        issues = check_call_bindings([st], _TOOLBOX)

        assert len(issues) == 1 and issues[0].startswith("statement producing sub-step `add(1, 2, 3)` ")


class TestRejectUnsupportedForms:
    @pytest.mark.parametrize("source", ["1 if a else 2", "f() if a else 2", "g(1 if a else 2)"])
    def test_every_conditional_expression_is_rejected(self, source: str) -> None:
        with pytest.raises(ValueError, match="conditional expressions are not supported"):
            reject_unsupported_forms(ast.parse(source, mode="eval").body)

    def test_and_or_pass(self) -> None:
        reject_unsupported_forms(ast.parse("a and b or c", mode="eval").body)


class TestStepSource:
    @staticmethod
    def _parsed(source: str) -> Statement:
        from atomic_agentic.agents.sandbox import Sandbox
        from atomic_agentic.utils.script import parse_statement

        return parse_statement(source, Sandbox())

    def test_nested_scratch_names_expand_recursively(self) -> None:
        st = self._parsed("y = add(mul(2, 3), 4)")

        assert [step_source(st, step) for step in st.steps] == ["mul(2, 3)", "add(mul(2, 3), 4)"]

    def test_the_own_step_renders_as_itself_not_the_target(self) -> None:
        st = self._parsed("y = f(g(h(1)))")

        assert step_source(st, st.steps[-1]) == "f(g(h(1)))"

    def test_read_chains_expand(self) -> None:
        st = self._parsed("y = x.items.keys()")

        assert [step_source(st, step) for step in st.steps] == ["x.items", "x.items.keys()"]

    def test_operator_precedence_is_kept(self) -> None:
        st = self._parsed("y = (a.items + b.keys).count(1)")

        assert step_source(st, st.steps[-1]) == "(a.items + b.keys).count(1)"


def _read_step() -> Step:
    return Step(kind="tool", tool=ATTR_ALIAS, args=(_name("x"), "y"), kwargs=None)


class TestIsAttrRead:
    def test_only_an_attr_step_with_no_kwargs_is_a_read(self) -> None:
        assert is_attr_read(_read_step())
        assert not is_attr_read(_tool_step(ATTR_ALIAS, _name("x"), "upper"))
        assert not is_attr_read(_tool_step("add"))


class TestCountsAsCall:
    def test_only_registered_tool_steps_count(self) -> None:
        assert counts_as_call(_tool_step("add"))
        assert not counts_as_call(_tool_step(PY_BUILTIN_ALIAS, "len", _const(1)))
        assert not counts_as_call(_tool_step(ATTR_ALIAS, _name("x"), "upper"))
        assert not counts_as_call(_read_step())
        assert not counts_as_call(Step(kind="eval", args=(_const(1),)))


def _ran(step: Step, status: str = "ran") -> Step:
    from dataclasses import replace
    return replace(step, status=status)


class TestBuildUsageReport:
    def test_counts_ran_and_failed_registered_tool_steps_only(self) -> None:
        sts = [
            _statement(_ran(_tool_step("add")), "a", 0),
            _statement(_ran(_tool_step(PY_BUILTIN_ALIAS, "len", _const(1))), "b", 1),
            _statement(_ran(_tool_step(ATTR_ALIAS, _name("x"), "upper")), "m", 5),
            _statement(_ran(_tool_step("add"), "failed"), "c", 2),
            _statement(Step(kind="eval", args=(_const(1),), status="ran"), "d", 3),
            _statement(_tool_step("add"), "e", 4),
        ]

        report = build_usage_report([step for st in sts for step in st.steps])

        assert [(r.tool_name, r.call_count) for r in report.by_tool] == [("add", 2)]
        assert report.total_dispatched == 2
        assert report.total_failed == 1

    def test_a_read_step_is_ignored(self) -> None:
        steps = [_ran(_tool_step("add")), _ran(_read_step()), _ran(_read_step(), "failed")]

        report = build_usage_report(steps)

        assert [(r.tool_name, r.call_count) for r in report.by_tool] == [("add", 1)]
        assert report.total_dispatched == 1 and report.total_failed == 0

    def test_empty_is_an_empty_report(self) -> None:
        report = build_usage_report([])

        assert report.by_tool == () and report.total_dispatched == 0 and report.total_failed == 0

    def test_bare_step_list_needs_no_statement(self) -> None:
        steps = [
            _ran(_tool_step("add")),
            _ran(_tool_step(PY_BUILTIN_ALIAS, "len", _const(1))),
            _ran(_tool_step("add"), "failed"),
            Step(kind="eval", args=(_const(1),), status="ran"),
            _tool_step("add"),
        ]

        report = build_usage_report(steps)

        assert [(r.tool_name, r.call_count) for r in report.by_tool] == [("add", 2)]
        assert report.total_dispatched == 2
        assert report.total_failed == 1


class TestResolveStatementArgs:
    def test_resolves_names_and_unpacks(self) -> None:
        step = _tool_step(
            "add", _name("x"), ast.Starred(value=_name("xs"), ctx=ast.Load()),
            b=_name("y"), **{KWARGS_UNPACK_KEY: _name("kw")},
        )

        positional, keyword = resolve_statement_args(
            step, {"x": 1, "xs": [2, 3], "y": 4, "kw": {"c": 5}},
        )

        assert positional == [1, 2, 3] and keyword == {"b": 4, "c": 5}

    def test_eval_step_resolves_to_its_expression_value(self) -> None:
        step = Step(kind="eval", args=(ast.parse("a + 1", mode="eval").body,))

        positional, keyword = resolve_statement_args(step, {"a": 2})

        assert positional == [3] and keyword == {}

    def test_plain_values_pass_through(self) -> None:
        positional, _ = resolve_statement_args(_tool_step(PY_BUILTIN_ALIAS, "len", _const(1)), {})

        assert positional == ["len", 1]

    def test_starred_positional_resolving_to_non_iterable_raises(self) -> None:
        step = _tool_step("add", ast.Starred(value=_const(5), ctx=ast.Load()))

        with pytest.raises(TypeError):
            resolve_statement_args(step, {})

    def test_overlapping_unpacked_keyword_raises(self) -> None:
        step = _tool_step("add", a=_const(1), **{KWARGS_UNPACK_KEY: _name("kw")})

        with pytest.raises(TypeError):
            resolve_statement_args(step, {"kw": {"a": 2}})


class TestEvaluateExprAttributeError:
    def test_attribute_error_names_the_types_of_the_referenced_values(self) -> None:
        node = ast.parse("answer.value + 1", mode="eval").body

        with pytest.raises(AttributeError, match=r"no attribute 'value'.*\(answer is str\)"):
            evaluate_expr(node, {"answer": "text", "other": 3})

    def test_a_successful_evaluation_is_unchanged(self) -> None:
        assert evaluate_expr(ast.parse("a + 1", mode="eval").body, {"a": 2}) == 3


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
