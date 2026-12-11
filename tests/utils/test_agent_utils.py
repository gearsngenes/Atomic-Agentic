from __future__ import annotations

import ast

import pytest

from atomic_agentic.exceptions import BlackboardParseError
from atomic_agentic.constants.agents import ATTR_ALIAS, KWARGS_UNPACK_KEY, PY_BUILTIN_ALIAS
from atomic_agentic.models.agents.statement_models import Statement, Step
from atomic_agentic.tools import Tool
from atomic_agentic.utils.agents import (
    best_effort_copy,
    build_usage_report,
    counts_as_call,
    check_call_bindings,
    check_text,
    check_text_list,
    evaluate_expr,
    is_attr_read,
    reject_unsupported_forms,
    resolve_statement_args,
    step_source,
    tool_identity,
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
        ordinal=ordinal, source="", kind="assign" if target else "call",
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
        st = Statement(ordinal=0, source="", kind="assign", target="y", steps=(hoisted, own))

        issues = check_call_bindings([st], _TOOLBOX)

        assert len(issues) == 1 and issues[0].startswith("statement producing sub-step `add(1, 2, 3)` ")


class TestRejectUnsupportedForms:
    @pytest.mark.parametrize("source", ["1 if a else 2", "f() if a else 2", "g(1 if a else 2)"])
    def test_every_conditional_expression_is_rejected(self, source: str) -> None:
        with pytest.raises(BlackboardParseError, match="conditional expressions are not supported"):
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


class TestToolIdentity:
    def test_a_counted_step_is_its_registered_tool_name(self) -> None:
        assert tool_identity(_tool_step("add")) == "add"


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


class TestCheckText:
    def test_returns_the_stripped_text(self) -> None:
        assert check_text("  hi \n", "label") == "hi"

    @pytest.mark.parametrize("bad", [None, 5, b"x", ["a"]])
    def test_a_non_str_raises_type_error_with_the_label_and_type(self, bad: object) -> None:
        with pytest.raises(TypeError, match=rf"my label.*{type(bad).__name__}"):
            check_text(bad, "my label")

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_blank_text_raises_value_error_with_the_label(self, bad: str) -> None:
        with pytest.raises(ValueError, match="my label"):
            check_text(bad, "my label")


class TestCheckTextList:
    def test_returns_a_tuple_of_stripped_texts(self) -> None:
        assert check_text_list([" a ", "b"], "label") == ("a", "b")
        assert check_text_list((" a ", "b"), "label") == ("a", "b")

    @pytest.mark.parametrize("empty", [[], ()])
    def test_an_empty_list_or_tuple_is_allowed(self, empty: object) -> None:
        assert check_text_list(empty, "label") == ()

    @pytest.mark.parametrize("bad", ["abc", None, 5, {"a"}, {"a": 1}])
    def test_anything_but_a_list_or_tuple_raises_type_error(self, bad: object) -> None:
        with pytest.raises(TypeError, match="my label"):
            check_text_list(bad, "my label")

    def test_a_non_str_item_raises_type_error_with_its_position(self) -> None:
        with pytest.raises(TypeError, match=r"my label\[1\]"):
            check_text_list(["ok", 5], "my label")

    def test_a_blank_item_raises_value_error_with_its_position(self) -> None:
        with pytest.raises(ValueError, match=r"my label\[1\]"):
            check_text_list(["ok", " "], "my label")


class _NoDeepCopy:
    def __deepcopy__(self, memo):
        raise RuntimeError("no deep copy")


class _NoCopy(_NoDeepCopy):
    def __copy__(self):
        raise RuntimeError("no copy")


class TestBestEffortCopy:
    def test_deep_copy_is_equal_and_independent(self) -> None:
        original = {"a": [1, [2]]}

        copied = best_effort_copy("v", original, {})

        assert copied == original and copied is not original
        assert copied["a"][1] is not original["a"][1]

    def test_a_shared_memo_keeps_two_names_on_one_object(self) -> None:
        shared, memo = [1], {}

        assert best_effort_copy("a", shared, memo) is best_effort_copy("b", shared, memo)

    def test_an_uncopyable_object_is_shared_without_a_warning_when_it_copies_shallow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        original = _NoDeepCopy()

        with caplog.at_level("DEBUG", logger="atomic_agentic.utils.agents"):
            copied = best_effort_copy("v", original, {})

        assert isinstance(copied, _NoDeepCopy) and copied is not original
        assert [r.levelname for r in caplog.records] == ["DEBUG"]

    def test_containers_are_rebuilt_around_an_uncopyable_leaf(self) -> None:
        leaf = _NoCopy()
        original = {"items": [1, [2], leaf], "pair": (leaf, [3])}

        copied = best_effort_copy("v", original, {})

        assert copied is not original and copied["items"] is not original["items"]
        assert copied["items"][1] is not original["items"][1]
        assert copied["items"][2] is leaf and copied["pair"][0] is leaf
        assert copied["pair"][1] is not original["pair"][1]

    def test_a_named_tuple_stays_one(self) -> None:
        from collections import namedtuple

        point = namedtuple("point", "x y")
        original = point(_NoCopy(), [1])

        copied = best_effort_copy("v", original, {})

        assert type(copied) is point and copied.y is not original.y

    def test_a_self_containing_list_ends(self) -> None:
        original: list = [_NoCopy()]
        original.append(original)

        copied = best_effort_copy("v", original, {})

        assert copied is not original and copied[1] is copied

    def test_a_failed_copy_leaves_nothing_half_built_in_the_memo(self) -> None:
        memo: dict = {}
        leaf = _NoCopy()
        holder = [[1], leaf]

        best_effort_copy("a", holder, memo)

        assert id(holder) in memo and memo[id(holder)] is not holder
        assert all(value is not leaf or key == id(leaf) for key, value in memo.items())

    def test_two_names_on_one_object_share_the_copy_after_a_fallback(self) -> None:
        holder, memo = [_NoCopy()], {}

        assert best_effort_copy("a", holder, memo) is best_effort_copy("b", holder, memo)

    def test_the_original_with_a_warning_when_both_fail(self, caplog: pytest.LogCaptureFixture) -> None:
        original = _NoCopy()

        with caplog.at_level("DEBUG", logger="atomic_agentic.utils.agents"):
            copied = best_effort_copy("v", original, {})

        assert copied is original
        assert [r.levelname for r in caplog.records] == ["DEBUG", "WARNING"]
        assert "'v'" in caplog.records[-1].message
