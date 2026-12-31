"""``utils/statement_vet.py``: the statement grammar, cases A1 to A11 of the Pass 2 proposal."""

from __future__ import annotations

import dataclasses
import datetime
from typing import Any

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.sandbox import CODE_NODES, STATEMENT_NODES
from atomic_agentic.utils.statement_vet import check_statement_script

from ..sandbox_helpers import import_class


def add(x: int, y: int) -> int:
    """Add."""
    return x + y


def greet(name: str, *, loud: bool = False) -> str:
    """Greet."""
    return name


class Box:
    """An imported class."""

    def __init__(self, size: int = 0) -> None:
        self.size = size

    def grow(self, by: int) -> int:
        """Grow."""
        return self.size + by


@dataclasses.dataclass
class Flag:
    readonly: bool


def box(*, imports: str | None = None) -> Sandbox:
    sandbox = Sandbox([add, greet])
    import_class(sandbox, Box)
    if imports:
        sandbox.add_import(imports)
    return sandbox


def vet(script: str, context: Any = (), sandbox: Sandbox | None = None) -> list[str]:
    sandbox = box() if sandbox is None else sandbox
    return check_statement_script(script, sandbox, tool_names=sandbox, context=context)[1]


class TestShapes:
    """A1, A2."""

    def test_assignments_bare_calls_and_bare_strings_are_clean(self) -> None:
        script = "'a note'\ntotal = add(1, 2)\nprint(total)\nlabel = greet('x', loud=True)\n__result__ = [total, label]"

        assert vet(script) == []

    def test_the_tree_comes_back_with_the_issues(self) -> None:
        tree, issues = check_statement_script("x = 1\nif x:\n    pass", box(), tool_names=box(), context=())

        assert tree is not None and len(issues) == 1

    @pytest.mark.parametrize(
        ("script", "kind"),
        [
            ("if True:\n    x = 1", "if"),
            ("for i in [1]:\n    x = i", "for"),
            ("while False:\n    pass", "while"),
            ("def f():\n    return 1", "def"),
            ("class C:\n    pass", "class"),
            ("try:\n    x = 1\nexcept Exception:\n    pass", "try"),
            ("with open('f') as h:\n    pass", "with"),
            ("raise ValueError('x')", "raise"),
            ("assert True", "assert"),
            ("global x", "global"),
            ("x = 1\ndel x", "del"),
            ("match 1:\n    case 1:\n        pass", "match"),
            ("x = 1\nx += 1", "augmented assignment"),
            ("x: int = 1", "annotated assignment"),
            ("pass", "pass"),
        ],
    )
    def test_any_other_statement_is_one_targeted_issue(self, script: str, kind: str) -> None:
        issues = vet(script)

        assert len(issues) == 1 and f"{kind}" in issues[0]
        assert "statements are not available: one assignment or one call per statement." in issues[0]

    def test_return_outside_a_function_is_a_compile_error_reported_alone(self) -> None:
        # a syntax or compile error stands alone, whatever else the script holds
        assert len(vet("return 1")) == 1

    def test_a_nested_body_is_one_issue_not_one_per_line(self) -> None:
        issues = vet("if True:\n    x = nope\n    y = also_nope")

        assert len(issues) == 1 and issues[0].startswith("line 1: if statements")

    @pytest.mark.parametrize(
        ("script", "message"),
        [
            ("a = b = 1", "chained assignment"),
            ("a, b = 1, 2", "tuple unpacking"),
            ("[a, b] = [1, 2]", "tuple unpacking"),
            ("items = [1]\nitems[0] = 2", "assigning to a subscript"),
            ("b = Box()\nb.size = 2", "assigning to an attribute"),
        ],
    )
    def test_a_target_that_is_not_one_name_is_an_issue(self, script: str, message: str) -> None:
        issues = vet(script)

        assert len(issues) == 1 and message in issues[0]

    @pytest.mark.parametrize("script", ["x = 1\nx", "x = 1\nx + 1", "[1, 2]", "'a' 'b'.upper"])
    def test_a_bare_expression_that_is_not_a_call_or_a_string_is_an_issue(self, script: str) -> None:
        assert any("bare expression" in issue for issue in vet(script))

    def test_an_unregistered_import_is_an_issue_and_a_registered_one_is_dropped(self) -> None:
        assert "import statements are not available" in vet("import math", sandbox=Sandbox([add]))[0]
        sandbox = box(imports="import math\nfrom datetime import date")

        assert vet("import math\nfrom datetime import date\nx = math.sqrt(4)", sandbox=sandbox) == []
        issues = vet("import os\nx = 1", sandbox=sandbox)
        assert len(issues) == 1 and "Already imported: Box, date, math. Do not write imports." in issues[0]

    def test_an_empty_script_or_only_registered_imports_is_the_no_code_issue(self) -> None:
        assert vet("")[0].startswith("no code found")
        assert vet("import math", sandbox=box(imports="import math"))[0].startswith("no code found")

    def test_a_syntax_error_is_reported_alone_without_a_tree(self) -> None:
        tree, issues = check_statement_script("x = (1\nif y:", box(), tool_names=box(), context=())

        assert tree is None and len(issues) == 1 and issues[0].startswith("line ")

    def test_a_script_nested_too_deeply_is_reported_alone(self) -> None:
        tree, issues = check_statement_script("x = " + "(" * 400 + "1" + ")" * 400, box(), tool_names=box(), context=())

        assert tree is None and len(issues) == 1


class TestExpressions:
    """A3."""

    @pytest.mark.parametrize(
        "value",
        [
            "add(1, 2)", "[1, 2, 3]", "(1, 2)", "{1: 'a'}", "{1, 2}", "'a' + 'b'", "-5", "not True", "1 < 2 < 3",
            "True and False", "'abc'[1]", "[1, 2, 3][1:]", "f'{1 + 1} items'", "add(*[1, 2])",
            "greet(**{'name': 'x'})", "'a b'.split()", "None",
        ],
    )
    def test_the_allowed_expression_forms_are_clean(self, value: str) -> None:
        assert vet(f"x = {value}") == []

    @pytest.mark.parametrize(
        ("value", "label"),
        [
            ("lambda: 1", "lambda"),
            ("[i for i in [1]]", "comprehension"),
            ("{i for i in [1]}", "comprehension"),
            ("{i: i for i in [1]}", "comprehension"),
            ("(i for i in [1])", "generator"),
            ("1 if True else 2", "conditional"),
            ("(y := 1)", "walrus"),
        ],
    )
    def test_the_refused_expressions_are_one_issue_each(self, value: str, label: str) -> None:
        issues = vet(f"x = {value}")

        if label == "conditional":
            assert issues == [
                "line 1: conditional expressions are not available: use `and`/`or`, "
                "or choose the branch yourself once you can see the value."
            ]
            return
        assert len(issues) == 1 and issues[0] == f"line 1: {label if label != 'walrus' else 'walrus (:=)'} expressions are not available."

    def test_a_try_statement_is_told_to_write_no_handler(self) -> None:
        issues = vet("try:\n    x = 1\nexcept Exception:\n    x = 2")

        assert issues == [
            "line 1: try statements are not available: one assignment or one call per statement. "
            "A failed statement is returned to you with its error, so write no handler."
        ]

    def test_a_refused_expression_is_not_looked_into(self) -> None:
        assert len(vet("x = [nope for i in [1]]")) == 1

    def test_the_node_set_is_the_codeact_set_minus_the_refused_forms(self) -> None:
        assert STATEMENT_NODES <= CODE_NODES
        assert not STATEMENT_NODES & {"If", "For", "Lambda", "IfExp", "NamedExpr", "ListComp", "Await", "Yield", "FunctionDef"}
        assert {"Module", "Expr", "Assign", "Call", "Attribute", "Subscript", "Slice", "JoinedStr", "Starred"} <= STATEMENT_NODES

    def test_await_is_refused(self) -> None:
        assert any("await" in issue for issue in vet("x = await add(1, 2)"))

    def test_the_expression_issues_come_in_line_order(self) -> None:
        issues = vet("a = lambda: 1\nb = 1\nc = (y := 2)")

        assert [issue.split(":")[0] for issue in issues] == ["line 1", "line 3"]


class TestCallees:
    """A4, A5."""

    @pytest.mark.parametrize(
        "script",
        ["x = len([1])", "x = add(1, 2)", "b = Box(2)", "x = 'a'.upper()", "items = [1]\nitems.append(2)", "print(1)"],
    )
    def test_a_builtin_a_tool_a_defined_class_or_an_attribute_member_is_callable(self, script: str) -> None:
        assert vet(script) == []

    def test_an_imported_name_is_callable_but_a_module_facade_or_constant_is_not(self) -> None:
        sandbox = box(imports="import math\nfrom math import pi, sqrt")

        assert vet("x = sqrt(4)\ny = math.sqrt(4)", sandbox=sandbox) == []
        assert "calls 'math'" in vet("x = math(4)", sandbox=sandbox)[0]
        assert "calls 'pi'" in vet("x = pi(4)", sandbox=sandbox)[0]

    def test_a_name_bound_to_a_callable_value_is_clean_until_it_is_called(self) -> None:
        assert vet("a = len\nb = add\nc = Box") == []
        issues = vet("a = len\nb = a([1])")

        assert len(issues) == 1 and issues[0].startswith("line 2: calls 'a', which is not a builtin")

    def test_a_context_name_and_a_script_name_cannot_be_called(self) -> None:
        assert "calls 'ctx'" in vet("x = ctx(1)", context={"ctx": 1})[0]
        assert "calls 'n'" in vet("n = 3\nx = n()")[0]

    def test_an_unknown_callee_is_reported_once_as_undefined(self) -> None:
        issues = vet("x = nope(1)")

        assert issues == ["line 1: name 'nope' is not defined."]

    @pytest.mark.parametrize("script", ["x = add(1, 2)(3)", "items = [len]\nx = items[0]([1])", "x = (add)(1, 2)(3)"])
    def test_a_call_through_another_call_or_a_subscript_is_an_issue(self, script: str) -> None:
        assert any("calls a value that is not" in issue for issue in vet(script))

    def test_a_tool_as_a_value_is_clean(self) -> None:
        assert vet("handler = add\nother = [add, greet]") == []


class TestNames:
    """A6, A7."""

    def test_a_name_read_before_it_is_bound_is_an_issue_and_after_it_is_clean(self) -> None:
        assert vet("x = y\ny = 1") == ["line 1: name 'y' is not defined."]
        assert vet("y = 1\nx = y + 1") == []

    def test_a_value_reads_the_name_as_it_stood_before_its_own_assignment(self) -> None:
        assert vet("x = x + 1") == ["line 1: name 'x' is not defined."]
        assert vet("x = x + 1", context=["x"]) == []

    def test_context_names_from_a_mapping_a_list_or_a_generator_are_known(self) -> None:
        assert vet("y = x", context={"x": 1}) == []
        assert vet("y = x", context=["x"]) == []
        assert vet("y = x", context=(n for n in ["x"])) == []

    def test_a_refused_builtin_gets_the_sandbox_wording_and_an_unknown_name_does_not(self) -> None:
        assert vet("x = eval('1')") == ["line 1: 'eval' is not in the currently available sandbox, try a different strategy."]
        assert vet("x = zzz") == ["line 1: name 'zzz' is not defined."]

    def test_a_framework_name_is_reserved_to_read_and_to_write(self) -> None:
        assert "reserved by the framework" in vet("x = __attr__")[0]
        assert "reserved by the framework" in vet("__attr__ = 1")[0]

    @pytest.mark.parametrize(
        ("script", "reason"),
        [
            ("add = 1", "a registered tool"),
            ("len = 1", "a builtin"),
            ("Box = 1", "an imported name"),
            ("task_result_1 = 1", "a readonly variable"),
            ("task_result_12 = 1", "a readonly variable"),
            ("__builtins__ = 1", "reserved by the framework"),
        ],
    )
    def test_a_target_that_is_a_tool_a_builtin_a_class_or_reserved_is_refused(self, script: str, reason: str) -> None:
        issues = vet(script)

        assert issues == [f"line 1: cannot assign to {script.split(' = ')[0]!r}: it is {reason}."]

    def test_an_import_bound_name_is_refused_as_a_target(self) -> None:
        sandbox = box(imports="import math\nfrom datetime import date as d, time")

        for name in ("math", "d", "time"):
            assert vet(f"{name} = 1", sandbox=sandbox) == [f"line 1: cannot assign to {name!r}: it is an imported name."]

    def test_a_builtin_the_level_refuses_is_still_not_a_target(self) -> None:
        assert "a builtin" in vet("eval = 1")[0]

    def test_a_readonly_context_variable_is_refused_and_a_writable_one_is_not(self) -> None:
        context = {"fixed": Flag(True), "free": Flag(False), "plain": 3}

        assert vet("free = 1\nplain = 2\nnew = 3", context=context) == []
        assert vet("fixed = 1", context=context) == ["line 1: cannot assign to 'fixed': it is a readonly variable."]

    def test_a_plain_iterable_of_names_has_no_readonly_names(self) -> None:
        assert vet("fixed = 1", context=["fixed"]) == []

    def test_dunder_result_is_legal_anywhere_any_number_of_times(self) -> None:
        assert vet("__result__ = 1\nx = 2\n__result__ = x\n__result__ = 3") == []
        assert vet("__result__ = 1", context={"__result__": Flag(True)}) == []

    def test_a_rebound_name_is_known_afterwards(self) -> None:
        assert vet("x = 1\nx = x + 1\ny = x") == []

    def test_a_failed_assignment_still_binds_its_name_so_the_issue_is_not_repeated(self) -> None:
        issues = vet("a, b = 1, 2\nc = a + b")

        assert len(issues) == 1 and "tuple unpacking" in issues[0]


class TestAttributes:
    """A8."""

    def test_a_listed_name_is_clean_and_a_dunder_or_an_unlisted_name_is_refused(self) -> None:
        assert vet("x = 'a'.upper()") == []
        assert vet("x = 'a'.__class__") == ["line 1: attribute '__class__' is not in the currently available sandbox, try a different strategy."]
        assert "attribute 'nope'" in vet("x = 'a'.nope")[0]

    def test_a_imported_classs_attribute_names_join_the_preflight(self) -> None:
        assert vet("b = Box(1)\nx = b.size\ny = b.grow(2)") == []
        assert "attribute 'missing'" in vet("b = Box(1)\nx = b.missing")[0]

    def test_an_import_grants_its_names_to_the_preflight(self) -> None:
        sandbox = box(imports="import math\nfrom datetime import date")

        assert vet("x = math.sqrt(4)\ny = date(2026, 1, 1).isoformat()\nz = date.fromordinal(5)", sandbox=sandbox) == []
        assert "attribute 'sqrt'" in vet("x = math.sqrt(4)")[0]

    def test_a_private_name_of_an_imported_module_is_refused(self) -> None:
        assert "attribute '_os'" in vet("x = random._os", sandbox=box(imports="import random"))[0]


class TestDryBind:
    """A9."""

    def test_a_tool_called_with_the_right_shape_is_clean(self) -> None:
        assert vet("a = add(1, 2)\nb = add(1, y=2)\nc = greet('x', loud=True)") == []

    @pytest.mark.parametrize(
        ("script", "fragment"),
        [
            ("x = add(1, 2, 3)", "at most 2 positional"),
            ("x = add(1, z=2)", "unexpected keyword"),
            ("x = add(1, x=2)", "multiple values"),
            ("x = greet('a', 'b')", "at most 1 positional"),
        ],
    )
    def test_a_tool_called_with_a_wrong_shape_is_an_issue(self, script: str, fragment: str) -> None:
        issues = vet(script)

        assert len(issues) == 1 and "calls" in issues[0] and "do not fit its signature" in issues[0] and fragment in issues[0]

    def test_a_missing_required_argument_is_not_reported(self) -> None:
        assert vet("x = add(1)\ny = add()\nz = Box()") == []

    @pytest.mark.parametrize("script", ["x = add(1, 2, 3, 4, *[5])", "x = add(1, **{'z': 2})", "x = add(*[1, 2, 3])"])
    def test_unpacking_skips_the_check(self, script: str) -> None:
        assert vet(script) == []

    def test_a_defined_class_constructor_is_bound_against_its_signature(self) -> None:
        issues = vet("b = Box(1, 2)")
        assert len(issues) == 1 and "'Box'" in issues[0] and "too many positional" in issues[0]
        assert "unexpected keyword" in vet("b = Box(nope=1)")[0]
        assert vet("b = Box(size=1)") == []

    def test_an_imported_callable_is_bound_when_it_has_a_readable_signature(self) -> None:
        sandbox = box(imports="from datetime import timedelta\nfrom json import dumps\nimport math")

        assert vet("x = timedelta(days=1)\ny = dumps([1], indent=2)", sandbox=sandbox) == []
        issues = vet("x = dumps([1], 2)", sandbox=sandbox)
        assert len(issues) == 1 and "'dumps'" in issues[0]
        assert vet("x = math.sqrt(1, 2, 3)", sandbox=sandbox) == []  # an attribute callee is not bound

    def test_a_builtin_and_a_callable_without_a_signature_are_not_bound(self) -> None:
        assert vet("x = len(1, 2, 3)\ny = max()") == []
        assert vet("d = datetime(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)", sandbox=box(imports="from datetime import datetime")) == []


class TestIssuesTogether:
    """A11."""

    def test_every_problem_is_reported_in_line_order(self) -> None:
        script = "x = nope\nif x:\n    pass\ny = add(1, 2, 3)\nlen = 3\nz = lambda: 1"

        issues = vet(script)

        assert [issue.split(":")[0] for issue in issues] == ["line 1", "line 2", "line 4", "line 5", "line 6"]

    def test_the_same_problem_twice_on_a_line_is_one_issue(self) -> None:
        assert vet("x = nope + nope") == ["line 1: name 'nope' is not defined."]

    def test_a_clean_script_is_an_empty_list(self) -> None:
        assert vet("x = add(1, 2)\n__result__ = x") == []


class TestThroughTheSandbox:
    """A10, A11 through ``Sandbox.vet`` and ``Sandbox.run``."""

    def test_vet_takes_a_mapping_context_and_reads_the_flags(self) -> None:
        sandbox = box()
        context = {"fixed": Flag(True), "free": 1}

        assert sandbox.vet("free = fixed", context) == []
        assert sandbox.vet("fixed = 1", context) == ["line 1: cannot assign to 'fixed': it is a readonly variable."]

    def test_a_codeact_sandbox_ignores_the_flags(self) -> None:
        sandbox = Sandbox([add], is_codeact=True)

        assert sandbox.vet("fixed = 1", {"fixed": Flag(True)}) == []

    def test_run_raises_with_the_issues_joined_and_never_runs_an_unvetted_script(self) -> None:
        sandbox = box()

        with pytest.raises(ValueError) as caught:
            sandbox.run("x = nope\nif x:\n    pass")

        assert str(caught.value).splitlines() == [
            "line 1: name 'nope' is not defined.",
            "line 2: if statements are not available: one assignment or one call per statement.",
        ]

    def test_a_clean_script_runs_with_the_defined_class_and_the_imports(self) -> None:
        sandbox = box(imports="import math\nfrom datetime import date")
        script = (
            "b = Box(2)\n'a note'\ngrown = b.grow(3)\nroot = math.sqrt(grown + 11)\n"
            "when = date(2026, 1, 2).isoformat()\n__result__ = [grown, root, when]"
        )

        namespace, attempt = sandbox.run(script, {})

        assert attempt.error is None and namespace["__result__"] == [5, 4.0, "2026-01-02"]

    def test_run_shares_context_values_and_rebinds_by_assignment(self) -> None:
        sandbox = box()
        items = [1]

        namespace, attempt = sandbox.run("items.append(2)\ncount = len(items)", {"items": items})

        assert attempt.error is None and items == [1, 2] and namespace["count"] == 2
