"""``utils/codeact.py``: the static check, the AST gate and the failed-run view."""

from __future__ import annotations

import ast
import io
import math
import sys

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.agents import ATTR_ALIAS, SCRIPT_RESULT_NAME
from atomic_agentic.constants.sandbox import CODE_NODES
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.models.agents.sandbox import ImportClause
from atomic_agentic.utils.codeact import (
    _importable_kind,
    _registered_import,
    check_script,
    check_script_tool_name,
    class_attribute_names,
    class_source_text,
    gate_script,
    render_script_failure,
    resolve_import,
    script_context_clashes,
    script_reserved_context_names,
    type_attribute_names,
)
from atomic_agentic.utils.codeact_runtime import build_namespace, execute_script

from ..sandbox_helpers import import_class


class _BadStr(Exception):
    def __str__(self) -> str:
        raise Exception()


def vet(source: str, *, tools=(), context=()) -> ast.Module:
    """The tree of a clean script; any problem raises ``ValueError`` (the problems joined by newlines)."""
    tree, issues = check_script(source, Sandbox(is_codeact=True), tool_names=tools, context_names=context)
    if issues:
        raise ValueError("\n".join(issues))
    return tree


def failed_attempt(source: str, *, timeout: float | None = 2, limit: int | None = 2000) -> ScriptAttempt:
    """Run ``source`` for real, so the attempt carries a genuine traceback."""
    out = io.StringIO()
    namespace = build_namespace(
        Sandbox(is_codeact=True), tools={}, context={}, stdout=out, stdout_limit=limit, calls=None,
    )
    error, line = execute_script(gate_script(vet(source)), namespace, timeout)
    assert error is not None
    return ScriptAttempt(source, (), out.getvalue(), error, line)


class TestVetRejects:
    @pytest.mark.parametrize(
        ("source", "message"),
        [
            ("", "no code found"),
            ("x = (", "line 1"),
            ("return 1", "'return' outside function"),
            ("import os", "Import syntax is not available"),
            ("from os import path", "ImportFrom syntax is not available"),
            ("x = __builtins__", "reserved by the framework"),
            ("__attr__ = 1", "reserved by the framework"),
            ("x = __import__", "reserved by the framework"),
            ("def __build_class__():\n    pass", "reserved by the framework"),
            ("match 1:\n    case int(real=0):\n        pass", "line 2: MatchClass syntax"),
            ("match 1:\n    case a.b:\n        pass", "dotted-name patterns"),
            ("match {}:\n    case {a.b: 1}:\n        pass", "dotted-name patterns"),
            ("class A:\n    def __del__(self):\n        pass", "defining '__del__' in a class"),
            ("class A:\n    __slots__ = ()", "defining '__slots__' in a class"),
            ("class A:\n    __doc__ = 1", "defining '__doc__' in a class"),
            ("class A:\n    def __getattribute__(self, n):\n        pass", "defining '__getattribute__'"),
            ("class A:\n    def __init_subclass__(cls):\n        pass", "defining '__init_subclass__'"),
            ("class A:\n    def __set_name__(self, o, n):\n        pass", "defining '__set_name__'"),
            ("class A:\n    for __x__ in ():\n        pass", "defining '__x__'"),
            ("class A:\n    with open as __x__:\n        pass", "defining '__x__'"),
            ("class A:\n    try:\n        pass\n    except Exception as __x__:\n        pass", "defining '__x__'"),
            ("class A:\n    __made_up__ = 1", "defining '__made_up__'"),
            ("class B:\n    def __mro_entries__(self, bases):\n        return ()", "defining '__mro_entries__'"),
            ("class A:\n    __attr__ = 1", "reserved by the framework"),
            ("x = nope", "name 'nope' is not defined"),
            ("x = open", "not in the currently available sandbox"),
            ("x = getattr", "not in the currently available sandbox"),
            ("x = 'a'.format", "attribute 'format'"),
            ("x = (1).__class__", "attribute '__class__'"),
        ],
    )
    def test_rejection(self, source: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            vet(source)

    def test_every_problem_is_reported_with_its_line(self) -> None:
        with pytest.raises(ValueError) as caught:
            vet("import os\nx = nope\ny = open")

        lines = str(caught.value).splitlines()
        assert [line.split(":")[0] for line in lines] == ["line 1", "line 2", "line 3"]


class TestCheckScript:
    def check(self, source: str, **kwargs):
        return check_script(source, Sandbox(is_codeact=True), tool_names=(), context_names=(), **kwargs)

    def test_a_clean_script_returns_its_tree_and_no_issues(self) -> None:
        tree, issues = self.check("x = 1")

        assert isinstance(tree, ast.Module)
        assert issues == []

    def test_problems_come_back_with_the_tree_in_line_order(self) -> None:
        tree, issues = self.check("y = open\nimport os\nx = nope")

        assert isinstance(tree, ast.Module)
        assert [issue.split(":")[0] for issue in issues] == ["line 1", "line 2", "line 3"]

    def test_a_syntax_error_has_no_tree_and_one_issue(self) -> None:
        tree, issues = self.check("x = (")

        assert tree is None
        assert len(issues) == 1 and issues[0].startswith("line 1")

    def test_an_empty_script_has_no_tree_and_one_issue(self) -> None:
        tree, issues = self.check("")

        assert tree is None
        assert issues == ["no code found in the reply; reply with one ```python block."]

    def test_a_script_nested_past_the_recursion_limit_is_one_issue(self) -> None:
        tree, issues = self.check("x = " + "+".join(["1"] * 1500))

        assert tree is None
        assert issues and "nested too deeply" in issues[0]

    def test_gating_a_tree_nested_past_the_recursion_limit_raises_value_error(self) -> None:
        tree = ast.parse("x = " + "+".join(["1"] * 800))

        with pytest.raises(ValueError, match="nested too deeply"):
            gate_script(tree)


class Stock:
    """Counts items."""

    count: int
    label = "stock"

    def __init__(self, count):
        self.count = count
        self.note = "n"

    def restock(self, n):
        """Add n."""
        self.count += n


class TestImportedClassNames:
    def box(self) -> Sandbox:
        box = Sandbox(is_codeact=True)
        import_class(box, Stock)
        return box

    def test_imported_names_and_attributes_are_known(self) -> None:
        _, issues = check_script(
            "s = Stock(1)\ns.restock(2)\nx = (s.count, s.note, s.label)",
            self.box(), tool_names=(), context_names=(),
        )

        assert issues == []

    def test_an_attribute_no_imported_class_has_is_still_refused(self) -> None:
        _, issues = check_script("x = Stock(1).nope", self.box(), tool_names=(), context_names=())

        assert issues == ["line 1: attribute 'nope' is not in the currently available sandbox, try a different strategy."]

    def test_an_exception_base_is_reported_with_its_line(self) -> None:
        _, issues = check_script(
            "x = 1\nclass E(ValueError):\n    pass", Sandbox(is_codeact=True), tool_names=(), context_names=(),
        )

        assert issues == ["line 2: a base of class 'E' that is an exception class is not in the currently available sandbox, try a different strategy."]

    def test_attribute_names_come_from_vars_annotations_and_self_stores(self) -> None:
        names = class_attribute_names(Stock, class_source_text(Stock))

        assert names == {"count", "label", "note", "restock"}

    def test_source_text_is_the_source_as_written(self) -> None:
        import inspect

        assert class_source_text(Stock) == inspect.getsource(Stock).rstrip("\n")
        assert class_source_text(Stock).startswith("class Stock:\n    \"\"\"Counts items.\"\"\"")

    def test_a_class_with_no_source_gets_a_stub(self) -> None:
        namespace: dict = {}
        exec("class Dyn:\n    \"\"\"Dynamic.\"\"\"\n    def go(self, x: int) -> int:\n        \"\"\"Goes.\"\"\"\n        return x\n", namespace)

        text = class_source_text(namespace["Dyn"])

        assert text.splitlines()[0] == "class Dyn:" and '"""Dynamic."""' in text
        assert "def __init__(self):" in text and "def go(self, x: int) -> int:" in text and '"""Goes."""' in text
        assert class_attribute_names(namespace["Dyn"], text) == {"go"}


class TestVetClassDunders:
    @pytest.mark.parametrize(
        "name",
        ["__init__", "__eq__", "__len__", "__iter__", "__enter__", "__add__", "__radd__", "__iadd__",
         "__get__", "__set__", "__call__", "__hash__", "__getitem__"],
    )
    def test_protocol_dunders_are_accepted_in_a_class(self, name: str) -> None:
        vet(f"class A:\n    def {name}(self, *a):\n        pass")

    @pytest.mark.parametrize("name", ["__getattr__", "__setattr__", "__delattr__"])
    def test_attribute_hooks_are_refused_in_a_class(self, name: str) -> None:
        with pytest.raises(ValueError, match=f"defining '{name}'"):
            vet(f"class A:\n    def {name}(self, *a):\n        pass")

    def test_dunder_shaped_names_outside_a_class_body_are_not_checked(self) -> None:
        vet("__result__ = 1\ndef f():\n    __x__ = 1\nclass A:\n    def go(self):\n        __y__ = 1\n        return __y__")

    def test_a_class_nested_in_a_function_is_still_a_class(self) -> None:
        with pytest.raises(ValueError, match="defining '__del__'"):
            vet("def f():\n    class A:\n        def __del__(self):\n            pass")

    def test_the_node_list_names_exist_and_exclude_imports(self) -> None:
        assert all(isinstance(getattr(ast, name), type) for name in CODE_NODES)
        assert not {"Import", "ImportFrom", "alias", "MatchClass"} & CODE_NODES


class TestVetResultScope:
    def test_a_user_function_named_like_a_comprehension_scope_is_still_checked(self) -> None:
        with pytest.raises(ValueError, match="never assign it at top level"):
            vet("def genexpr():\n    __result__ = 1\ngenexpr()")

    @pytest.mark.parametrize(
        "source",
        [
            "def main():\n    __result__ = 1\nmain()",
            "class A:\n    def go(self):\n        __result__ = 1\nA().go()",
            "class A:\n    __result__ = 1",
                        "def outer():\n    def inner():\n        __result__ = 1\n    inner()",
        ],
    )
    def test_a_local_result_assignment_is_rejected(self, source: str) -> None:
        with pytest.raises(ValueError, match="never assign it at top level"):
            vet(source)

    def test_the_message_names_the_line_of_the_scope(self) -> None:
        with pytest.raises(ValueError, match="line 2: you define __result__ locally"):
            vet("x = 1\ndef main():\n    __result__ = x\nmain()")

    @pytest.mark.parametrize(
        "source",
        [
            "def main():\n    global __result__\n    __result__ = 1\nmain()",
            "def main():\n    return 1\n__result__ = main()",
            "def main():\n    return __result__\n__result__ = 1\nmain()",
            "def total():\n    __result__ = []\n    return __result__\n__result__ = total()",
            "__result__ = None\ndef main():\n    __result__ = 1\nmain()",
            "if True:\n    __result__ = 1",
            "try:\n    __result__ = 1\nexcept Exception:\n    __result__ = None",
            "__result__ = [n for n in range(3)]",
            "__result__ = [y := n for n in range(3)]",
        ],
    )
    def test_top_level_and_global_assignments_pass(self, source: str) -> None:
        assert isinstance(vet(source), ast.Module)


class TestVetAccepts:
    @pytest.mark.parametrize(
        "source",
        [
            "def f(a, *b, c=1, **d):\n    global g\n    g = a\n__result__ = f(1)",
            "class A(dict):\n    def go(self):\n        return self.get('x')\n__result__ = A().go()",
            "async def f():\n    return 1\n__result__ = await f()",
            "try:\n    x = 1\nexcept Exception as e:\n    x = str(e)\nfinally:\n    pass",
            "for i in range(3):\n    if i:\n        continue\n    break",
            "def outer():\n    n = 0\n    def inner():\n        nonlocal n\n        n += 1\n    inner()\n    return n",
            "match [1, 2]:\n    case [a, *rest]:\n        __result__ = rest",
            "__result__ = [x.upper() for x in 'ab']",
        ],
    )
    def test_ordinary_python_passes(self, source: str) -> None:
        assert isinstance(vet(source), ast.Module)

    def test_tools_and_context_names_are_known(self) -> None:
        assert vet("__result__ = add(basket, 1)", tools=["add"], context=["basket"])


class TestModuleScopeBinds:
    def check(self, source: str) -> list[str]:
        box = Sandbox(is_codeact=True)
        import_class(box, Stock)
        box.add_import("import math")
        return check_script(source, box, tool_names=["add"], context_names=())[1]

    @pytest.mark.parametrize(
        ("source", "name", "reason"),
        [
            ("len = 1", "len", "a builtin"),
            ("add = 1", "add", "a registered tool"),
            ("Stock = 1", "Stock", "an imported name"),
            ("math = 1", "math", "an imported name"),
            ("def add():\n    pass", "add", "a registered tool"),
            ("async def len():\n    pass", "len", "a builtin"),
            ("class len:\n    pass", "len", "a builtin"),
            ("for len in [1]:\n    pass", "len", "a builtin"),
            ("if 1:\n    with open as len:\n        pass", "len", "a builtin"),
            ("x = (len := 1)", "len", "a builtin"),
            ("x = [(len := i) for i in [1]]", "len", "a builtin"),
            ("try:\n    pass\nexcept Exception as len:\n    pass", "len", "a builtin"),
            ("match 1:\n    case len:\n        pass", "len", "a builtin"),
            ("match [1]:\n    case [*len]:\n        pass", "len", "a builtin"),
        ],
    )
    def test_a_module_level_bind_of_a_sandbox_owned_name_is_refused(self, source: str, name: str, reason: str) -> None:
        assert any(f"cannot assign to {name!r}: it is {reason}." in issue for issue in self.check(source))

    def test_the_message_carries_the_line(self) -> None:
        assert self.check("x = 1\nlen = 2") == ["line 2: cannot assign to 'len': it is a builtin."]

    @pytest.mark.parametrize(
        "source",
        [
            "def f(len, add):\n    return len\n__result__ = f(1, 2)",
            "def f():\n    len = 1\n    return len\n__result__ = f()",
            "__result__ = [id for id in [1, 2]]",
            "class A:\n    def max(self):\n        return 1\n__result__ = A().max()",
            "f = lambda len: len\n__result__ = f(1)",
            "__result__ = 1",
        ],
    )
    def test_local_shadows_and_the_result_name_are_allowed(self, source: str) -> None:
        assert self.check(source) == []


class TestRewrite:
    def test_every_attribute_goes_through_the_gate(self) -> None:
        source = "class A:\n    pass\na = A()\na.x = 1\na.x += 1\ny = a.x\ndel a.x"
        tree = vet(source)

        gate_script(tree)

        attributes = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        assert attributes  # writes and deletes keep their statement
        for node in attributes:
            assert isinstance(node.value, ast.Call) and node.value.func.id == "__attr__"
            assert [k.arg for k in node.value.keywords] == ["write"]

    def test_private_names_are_mangled_in_the_gate_call(self) -> None:
        tree = vet("class A:\n    def f(self):\n        return self.__x\n    __x = 1")

        gate_script(tree)

        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        assert "_A__x" in strings

    def test_a_bare_except_cannot_catch_the_timeout(self) -> None:
        tree = vet("try:\n    pass\nexcept:\n    pass")

        gate_script(tree)

        assert tree.body[0].handlers[0].type.id == "Exception"

    def test_line_numbers_are_kept(self) -> None:
        attempt = failed_attempt("x = 1\ny = [x]\nraise Exception(y.count(1))")

        assert attempt.error_line == 3


class TestRenderScriptFailure:
    def test_three_headed_parts_with_the_scripts_own_frames(self) -> None:
        attempt = failed_attempt("def f():\n    print('hi')\n    raise Exception('boom')\nf()")

        text = render_script_failure(attempt, 2000)

        assert text.index("# FAILED SCRIPT") < text.index("# TRACEBACK") < text.index("# PRINTED OUTPUT")
        assert "line 4, in <module>: f()\nline 3, in f: raise Exception('boom')\nException: boom\n```" in text
        assert "codeact_runtime" not in text

    def test_no_output_section_when_nothing_was_printed(self) -> None:
        text = render_script_failure(failed_attempt("raise Exception('x')"), 2000)

        assert "# PRINTED OUTPUT" not in text

    def test_cut_output_is_marked(self) -> None:
        attempt = failed_attempt("print('x' * 50)\nraise Exception()", limit=10)

        assert "xxxxxxxxxx\n(output cut at 10 characters)" in render_script_failure(attempt, 10)

    def test_recursion_collapses_repeated_frames(self) -> None:
        text = render_script_failure(failed_attempt("def f(n):\n    return f(n)\nf(0)"), 2000)

        assert "(repeated " in text and len(text.splitlines()) < 20

    def test_a_long_chain_is_trimmed_in_the_middle(self) -> None:
        source = "def a(n):\n    return b(n)\ndef b(n):\n    return a(n)\na(0)"

        text = render_script_failure(failed_attempt(source), 2000)

        assert "more lines ..." in text and "line 5, in <module>: a(0)" in text
        assert len(text.splitlines()) < 30

    def test_a_failing_str_does_not_break_the_view(self) -> None:
        try:
            raise _BadStr()
        except _BadStr as error:
            attempt = ScriptAttempt("raise E()", (), "", error, 1)

        assert "_BadStr: <its message could not be read>" in render_script_failure(attempt, 2000)

    def test_the_timeout_reads_as_an_error(self) -> None:
        attempt = failed_attempt("while True:\n    pass", timeout=0.2)

        assert "ScriptTimeoutError: the script ran past its 0.2 second limit" in render_script_failure(attempt, 2000)

class TestTypeAttributeNames:
    def test_a_plain_class_gives_class_names_annotations_and_stores(self) -> None:
        class Plain:
            kind = 1
            size: int

            def __init__(self) -> None:
                self.stored = 2

            def go(self) -> None:
                pass

        assert {"kind", "size", "stored", "go"} <= type_attribute_names(Plain)
        assert not any(name.startswith("_") for name in type_attribute_names(Plain))

    def test_names_a_base_gives_are_included_and_a_builtin_base_adds_its_public_names(self) -> None:
        class Base:
            from_base = 1

        class Child(Base, dict):
            own = 2

        names = type_attribute_names(Child)

        assert {"from_base", "own", "get", "items"} <= names

    def test_a_dataclass_gives_its_fields(self) -> None:
        import dataclasses

        @dataclasses.dataclass
        class Row:
            label: str
            count: int = 0

        assert {"label", "count"} <= type_attribute_names(Row)

    def test_a_pydantic_model_gives_its_fields_and_inherited_methods(self) -> None:
        pydantic = pytest.importorskip("pydantic")

        class Item(pydantic.BaseModel):
            name: str

        assert {"name", "model_dump"} <= type_attribute_names(Item)


class TestImportResolution:
    @pytest.mark.parametrize(
        ("obj", "kind"),
        [(math, "module"), (Sandbox, "class"), (math.sqrt, "callable"), (math.pi, "constant"), ("s", "constant"),
         (None, "constant"), ([1], None), ({}, None), (object(), None)],
    )
    def test_importable_kind(self, obj, kind) -> None:
        assert _importable_kind(obj) == kind

    def test_a_module_clause_resolves_to_its_public_bucket(self) -> None:
        resolved = resolve_import(ImportClause("math"))

        assert resolved.values["sqrt"] is math.sqrt and resolved.values["pi"] == math.pi
        assert not any(name.startswith("_") for name in resolved.values)
        assert resolve_import(ImportClause("os")).values.get("path") is None  # a module is not a member

    def test_a_bucket_leaves_out_builtin_classes_and_other_instances(self) -> None:
        values = resolve_import(ImportClause("collections")).values

        assert values["Counter"].__name__ == "Counter" and "abc" not in values

    def test_a_from_clause_binds_each_name_by_its_alias(self) -> None:
        resolved = resolve_import(ImportClause("math", names=(("sqrt", "root"), "pi")))

        assert resolved.values == {"root": math.sqrt, "pi": math.pi}

    def test_a_from_clause_refuses_a_module_with_the_fix_and_an_instance(self) -> None:
        with pytest.raises(ValueError, match="write 'import os.path as p'"):
            resolve_import(ImportClause("os", names=(("path", "p"),)))
        with pytest.raises(ValueError, match="only functions, classes"):
            resolve_import(ImportClause("sys", names=("path",)))
        with pytest.raises(ValueError, match="has no name 'nope'"):
            resolve_import(ImportClause("math", names=("nope",)))

    def test_a_from_clause_falls_back_to_a_submodule_which_is_then_refused_as_a_module(self) -> None:
        with pytest.raises(ValueError, match="import xml.dom as dom"):
            resolve_import(ImportClause("xml", names=(("dom", "dom"),)))

    def test_resolving_leaves_the_declaration_unresolved(self) -> None:
        clause = ImportClause("math")

        resolve_import(clause)

        assert clause.values is None

    def test_a_missing_module_raises_import_error(self) -> None:
        with pytest.raises(ImportError):
            resolve_import(ImportClause("no_such_module_anywhere"))


@pytest.fixture
def write_package(tmp_path, monkeypatch):
    """``write_package(name, {file: source})``: a throwaway package on the path, dropped afterwards."""
    written: list[str] = []
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(name: str, files: dict[str, str]) -> None:
        root = tmp_path / name
        root.mkdir()
        for file, source in {"__init__.py": "", **files}.items():
            (root / file).write_text(source, encoding="utf-8")
        written.append(name)

    yield write
    for module in [m for m in sys.modules if m.split(".")[0] in written]:
        del sys.modules[module]


def _bucket(module: str, import_level: str = "open", builtin_level: str = "standard") -> set[str]:
    return set(resolve_import(ImportClause(module), import_level, builtin_level).values)


class TestWhatAModuleImportGrants:
    def test_names_imported_from_outside_are_left_out(self, write_package) -> None:
        write_package("aa_tools", {"__init__.py": (
            "from os import getenv, system\nfrom os import sep as divider\n"
            "LIMIT = 3\n\ndef lookup():\n    return 1\n\nclass Row:\n    pass\n"
        )})

        assert _bucket("aa_tools") == {"LIMIT", "lookup", "Row"}

    def test_a_packages_imports_from_itself_stay(self, write_package) -> None:
        write_package("aa_shop", {
            "__init__.py": "from .orders import Order\nfrom aa_shop.orders import total\n",
            "orders.py": "class Order:\n    pass\n\ndef total():\n    return 5\n",
        })

        assert _bucket("aa_shop") == {"Order", "total"}

    def test_all_decides_when_declared(self, write_package) -> None:
        write_package("aa_listed", {"__init__.py": (
            "from os import getenv, system\n__all__ = ['lookup', 'getenv']\n\n"
            "def lookup():\n    return 1\n\ndef hidden():\n    return 2\n"
        )})

        assert _bucket("aa_listed") == {"lookup", "getenv"}

    def test_a_guarded_import_counts_and_a_redefined_name_is_the_modules(self, write_package) -> None:
        write_package("aa_guarded", {"__init__.py": (
            "try:\n    from os import getenv\nexcept ImportError:\n    getenv = None\n"
            "from os import getcwd\n\ndef getcwd():\n    return '.'\n"
        )})

        assert _bucket("aa_guarded") == {"getcwd"}

    def test_a_star_import_brings_no_outside_callables(self, write_package) -> None:
        write_package("aa_star", {"__init__.py": "from os.path import *\n\ndef own():\n    return 1\n"})
        bucket = _bucket("aa_star")

        assert "own" in bucket and not bucket & {"join", "exists", "abspath"}

    def test_a_module_without_source_is_unchanged(self) -> None:
        assert _bucket("math") == {name for name in dir(math) if not name.startswith("_")}

    def test_the_from_form_still_grants_an_outside_name(self, write_package) -> None:
        write_package("aa_again", {"__init__.py": "from os import getenv\n"})
        clause = ImportClause("aa_again", names=("getenv",))

        assert set(resolve_import(clause).values) == {"getenv"}

    def test_a_script_cannot_reach_what_was_left_out(self, write_package) -> None:
        write_package("aa_boxed", {"__init__.py": "from os import getenv\n\ndef own():\n    return 1\n"})
        box = Sandbox(is_codeact=True, import_level="open")
        box.add_import("import aa_boxed")

        assert box.vet("x = aa_boxed.own()") == []
        problems = box.vet('x = aa_boxed.getenv("A")')
        assert problems or box.run('x = aa_boxed.getenv("A")', {})[1].error is not None


class TestImportLevels:
    @pytest.mark.parametrize("module", ["gc", "_io", "builtins", "sys", "marshal", "uuid"])
    def test_strict_refuses_a_module_without_all(self, module: str) -> None:
        with pytest.raises(ValueError, match="declares no __all__"):
            resolve_import(ImportClause(module, module_alias="m"))

    def test_strict_grants_a_listed_module_and_a_vetted_one(self) -> None:
        assert "sqrt" in _bucket("math", "strict") and "chain" in _bucket("itertools", "strict")
        assert "dumps" in _bucket("json", "strict")

    @pytest.mark.parametrize("name", ["eval", "exec", "getattr", "vars", "globals"])
    def test_a_banned_builtin_cannot_be_imported_under_another_name(self, name: str) -> None:
        with pytest.raises(ValueError, match=name):
            resolve_import(ImportClause("builtins", names=((name, "alias"),)))

    def test_a_module_bucket_drops_banned_builtins(self) -> None:
        bucket = _bucket("builtins")

        assert "len" in bucket and not bucket & {"eval", "exec", "getattr", "open"}

    def test_open_comes_in_only_at_the_file_level(self) -> None:
        assert "open" not in _bucket("io", "strict") and "open" in _bucket("io", "strict", "file")
        with pytest.raises(ValueError, match="builtin_level='file'"):
            resolve_import(ImportClause("io", names=(("open", "o"),)))
        assert resolve_import(ImportClause("io", names=(("open", "o"),)), builtin_level="file").values["o"] is io.open


class TestRegisteredImport:
    @staticmethod
    def _registered(text: str, *registered: str) -> bool:
        box = Sandbox(is_codeact=True)
        box.add_import(list(registered))
        return _registered_import(ast.parse(text).body[0], box)

    def test_an_import_matches_by_alias_exactly_as_written(self) -> None:
        assert self._registered("import math", "import math")
        assert self._registered("import math as m", "import math as m")
        assert not self._registered("import math as m", "import math")
        assert not self._registered("import math", "import math as m")

    def test_a_from_import_matches_by_target_and_alias_whatever_the_grouping(self) -> None:
        registered = ("from datetime import date, timedelta as td",)

        assert self._registered("from datetime import date", *registered)
        assert self._registered("from datetime import timedelta as td, date", *registered)
        assert not self._registered("from datetime import timedelta", *registered)
        assert not self._registered("from datetime import date as d", *registered)

    def test_one_clause_may_come_from_several_statements(self) -> None:
        box_text = ("import math", "from datetime import date")

        assert self._registered("import math", *box_text) and self._registered("from datetime import date", *box_text)

    @pytest.mark.parametrize("text", ["import os.path", "from math import *", "from . import x", "x = 1"])
    def test_a_dotted_star_relative_or_non_import_statement_is_not_registered(self, text: str) -> None:
        assert not self._registered(text, "import math")


class _Defined:
    """A class the sandbox imports."""


class TestToolNameAndContextChecks:
    def test_registrable_name_passes(self) -> None:
        check_script_tool_name("add")

    @pytest.mark.parametrize("name", [ATTR_ALIAS, SCRIPT_RESULT_NAME, "__builtins__"])
    def test_framework_names_are_rejected_as_tool_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="reserved for the framework"):
            check_script_tool_name(name)

    @pytest.mark.parametrize("name", ["len", "open", "input", "ValueError", "__import__"])
    def test_real_builtins_are_rejected_as_tool_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="real Python builtin"):
            check_script_tool_name(name)

    @pytest.mark.parametrize("name", ["state", "_x", "_tmp", "__x__", "__random_name__", "_SUB_x", "py_builtin"])
    def test_other_names_pass(self, name: str) -> None:
        check_script_tool_name(name)

    def test_context_clashes_name_tool_ids_imported_classes_and_imports(self) -> None:
        def add(x: int, y: int) -> int:
            """Adds."""
            return x + y

        box = Sandbox([add], is_codeact=True)
        import_class(box, _Defined)
        box.add_import("import math\nfrom datetime import date as day")

        assert script_context_clashes(["class", "add", "_Defined", "math", "day", "date", "ok"], box) == [
            "_Defined", "add", "day", "math",
        ]

    def test_reserved_context_names_cover_framework_and_builtin_names(self) -> None:
        names = ["ok", "_x", "attr_call", "__attr__", "len", "id", "_SUB_0", "__x__", "task_result_1"]
        assert script_reserved_context_names(names) == ["__attr__", "id", "len"]
