"""``utils/codeact_runtime.py``: the namespace, the gates, ``type`` and the executor."""

from __future__ import annotations

import datetime
import io
import math
import sys
from typing import Any

import pytest

from atomic_agentic.exceptions import ScriptTimeoutError
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.tools import Tool
from atomic_agentic.models.agents.sandbox import ImportClause
from atomic_agentic.utils.codeact import check_script, gate_script, resolve_import
from atomic_agentic.utils.codeact_runtime import (
    ImportedModule, bind_import, build_namespace, execute_script, find_script_instances, scrub_error,
)

SUBCLASSED: list[str] = []


class Plugin:
    """A user class that registers its subclasses."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        SUBCLASSED.append(cls.__name__)

    def __init__(self) -> None:
        self.secret = "s"


def add(x: int, y: int) -> int:
    """Add."""
    return x + y


class Loan:
    balance = 5

    def total(self) -> int:
        return 7


class SecuredLoan(Loan):
    collateral = "house"


class Run:
    """One script through vet, rewrite, namespace and executor."""

    def __init__(
        self, source: str, *, context: dict | None = None, tools: dict | None = None,
        timeout: float | None = 2, limit: int | None = 2000, traced: bool = False,
        sandbox: Sandbox | None = None,
    ) -> None:
        context, tools = context or {}, tools or {}
        sandbox = Sandbox(is_codeact=True) if sandbox is None else sandbox
        tree, issues = check_script(source, sandbox, tool_names=tools, context_names=context)
        if issues:
            raise ValueError("\n".join(issues))
        self.stdout = io.StringIO()
        self.calls: list | None = [] if traced else None
        self.namespace = build_namespace(
            sandbox, tools=tools, context=context, stdout=self.stdout,
            stdout_limit=limit, calls=self.calls,
        )
        self.error, self.line = execute_script(gate_script(tree), self.namespace, timeout)

    @property
    def result(self) -> Any:
        assert self.error is None, repr(self.error)
        return self.namespace.get("__result__")


def refused(source: str, **kwargs: Any) -> str:
    run = Run(source, **kwargs)
    assert run.error is not None, f"not refused: {source}"
    assert "not in the currently available sandbox" in str(run.error), repr(run.error)
    return str(run.error)


class TestNamespace:
    def test_only_approved_builtins_are_present(self) -> None:
        run = Run("x = 1")

        names = set(run.namespace["__builtins__"])
        assert Sandbox(is_codeact=True).builtins <= names
        assert not names & {"open", "eval", "exec", "getattr", "globals", "vars"}

    def test_print_is_captured_and_cut(self, capsys) -> None:
        run = Run("print('abcdef', file=None)\nprint('ghij')", limit=4)

        assert run.stdout.getvalue() == "abcd"
        assert capsys.readouterr().out == ""

    def test_context_values_are_shared(self) -> None:
        basket = {"items": [1]}

        run = Run("basket.get('items').append(2)\n__result__ = basket", context={"basket": basket})

        assert run.namespace["basket"] is basket and basket == {"items": [1, 2]}

    def test_tools_are_plain_calls_traced_only_when_asked(self) -> None:
        tool = Tool(add, name="add")

        assert Run("__result__ = add(1, y=2)", tools={"add": tool}).result == 3
        run = Run("__result__ = add(1, 2)", tools={"add": tool}, traced=True)
        assert run.result == 3 and [c.status for c in run.calls] == ["ran"]

    def test_a_failed_tool_call_is_recorded(self) -> None:
        run = Run("add(1, 'a')", tools={"add": Tool(add, name="add")}, traced=True)

        assert run.error is not None and [c.status for c in run.calls] == ["failed"]


class TestGates:
    def test_the_scripts_own_classes_are_open(self) -> None:
        source = (
            "class A:\n    def __init__(self):\n        self._n = 1\n"
            "    @property\n    def n(self):\n        return self._n\n"
            "    @n.setter\n    def n(self, value):\n        self._n = value\n"
            "    @n.deleter\n    def n(self):\n        self._n = 0\n"
            "    @classmethod\n    def make(cls):\n        return cls()\n"
            "a = A.make()\na.n = 5\nfive = a.n\ndel a.n\n__result__ = (five, a.n, A.__name__)"
        )

        assert Run(source).result == (5, 0, "A")

    def test_a_subclass_with_its_own_entry_also_gets_its_parents_names(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan, accept=["total", "balance"])
        box.allow(SecuredLoan, accept=["collateral"])
        source = "__result__ = (s.collateral, s.balance, s.total())"

        assert Run(source, context={"s": SecuredLoan()}, sandbox=box).result == ("house", 5, 7)

    def test_a_name_no_class_along_the_chain_lists_is_refused(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan, accept=["total"])
        box.allow(SecuredLoan, accept=["collateral"])
        box.allow(type("Other", (), {"balance": 1}), accept=["balance"])  # the name exists elsewhere, so the draft check passes

        assert Run("__result__ = s.balance", context={"s": SecuredLoan()}, sandbox=box).error is not None

    def test_subclassing_a_listed_builtin_keeps_its_listed_methods(self) -> None:
        source = "class D(dict):\n    def first(self):\n        return self.get('a')\n__result__ = D(a=1).first()"

        assert Run(source).result == 1

    @pytest.mark.parametrize(
        "source",
        [
            "secret = 1\n__result__ = p.secret",
            "p.secret = 2\nsecret = 1",
            "class A(type(p)):\n    pass",
            "class A(metaclass=type):\n    pass",
            "g = (i for i in [1])\ngi_frame = 1\n__result__ = g.gi_frame",
            "tb_frame = 1\ntry:\n    raise Exception()\nexcept Exception as e:\n    __result__ = e.tb_frame",
            "func = 1\n__result__ = add.func",
            "mro = 1\n__result__ = int.mro()",
            "class S(str):\n    pass\ndef f(format):\n    pass\n__result__ = S('{0}').format",
        ],
    )
    def test_refused(self, source: str) -> None:
        SUBCLASSED.clear()
        holder = Plugin()
        SUBCLASSED.clear()

        refused(source, context={"p": holder}, tools={"add": Tool(add, name="add")})

        assert SUBCLASSED == [] and holder.secret == "s"

    @pytest.mark.parametrize("fromlist", ["None", "()", "['a']"])
    def test_the_import_hook_is_not_reachable_by_name(self, fromlist: str) -> None:
        namespace = Run("x = 1").namespace
        hook = namespace["__builtins__"]["__import__"]

        with pytest.raises(ImportError):
            hook("os", None, None, eval(fromlist), 0)


class TestType:
    def test_one_argument_reads_the_class(self) -> None:
        source = (
            "x: type[int] = int\ny: int | type = 1\n"
            "__result__ = (type(1) is int, type(int) is type, type(type) is type, "
            "isinstance(int, type), isinstance(1, type))"
        )

        assert Run(source).result == (True, True, True, True, False)

    def test_three_arguments_take_the_bases_a_class_statement_may(self) -> None:
        assert Run("D = type('D', (dict,), {})\n__result__ = D(a=1).get('a')").result == 1

    def test_the_dict_may_hold_protocol_dunders(self) -> None:
        source = "A = type('A', (), {'__init__': lambda self: None, '__len__': lambda self: 3})\n__result__ = len(A())"

        assert Run(source).result == 3

    @pytest.mark.parametrize(
        "source",
        [
            "type('A', (), {'__del__': lambda self: None})",
            "type('A', (), {'__init_subclass__': 1})",
            "type('A', (), {'__made_up__': 1})",
            "class K(str):\n    pass\ntype('A', (), {K('x'): 1})",
        ],
    )
    def test_the_dict_is_held_to_the_class_dunders(self, source: str) -> None:
        refused(source)

    @pytest.mark.parametrize(
        "source",
        [
            "type('Injected', (type(p),), {})",
            "list(map(type(type(p)), ['Injected'], [(type(p),)], [{}]))",
            "type[int]('Injected', (type(p),), {})",
            "type(int)('Injected', (type(p),), {})",
            "class T(tuple):\n    def __iter__(self):\n        return iter([])\ntype('Injected', T([type(p)]), {})",
            "type('M', (type,), {})",
        ],
    )
    def test_no_route_subclasses_a_user_class(self, source: str) -> None:
        SUBCLASSED.clear()
        holder = Plugin()
        SUBCLASSED.clear()

        refused(source, context={"p": holder})

        assert SUBCLASSED == []


class TestExecutor:
    def test_the_error_and_its_script_line_are_returned(self) -> None:
        run = Run("x = 1\nraise Exception('boom')")

        assert str(run.error) == "boom" and run.line == 2

    def test_top_level_await(self) -> None:
        assert Run("async def f():\n    return 2\n__result__ = await f()").result == 2

    @pytest.mark.parametrize(
        "source",
        [
            "while True:\n    pass",
            "while True:\n    try:\n        while True:\n            pass\n    except:\n        pass",
            "async def f():\n    while True:\n        pass\nawait f()",
        ],
    )
    def test_the_timeout_stops_the_script_and_restores_tracing(self, source: str) -> None:
        before = sys.gettrace()

        run = Run(source, timeout=0.2)

        assert isinstance(run.error, ScriptTimeoutError)
        assert sys.gettrace() is before

    def test_no_timeout_installs_no_trace(self) -> None:
        assert Run("__result__ = 1", timeout=None).result == 1


class TestAfterTheRun:
    def test_a_tool_called_after_the_run_records_nothing(self) -> None:
        tool = Tool(add, name="add")
        run = Run("add(1, 2)\ndef f():\n    return add(1, 2)\n__result__ = f", tools={"add": tool}, traced=True)
        steps = tuple(run.calls)
        run.calls[:] = [None]  # what the agent does once the attempt is filed

        for _ in range(100):
            assert run.result() == 3

        assert run.calls == [None] and [s.status for s in steps] == ["ran"]

    def test_an_alias_of_a_tool_stops_recording_too(self) -> None:
        tool = Tool(add, name="add")
        source = "g = add\ndef f(p=add):\n    return p(1, 2) + g(1, 2)\n__result__ = f"
        run = Run(source, tools={"add": tool}, traced=True)
        run.calls[:] = [None]

        assert run.result() == 6 and run.calls == [None]


class TestAttackReview:
    """Probes from the a39-10 review that hold; each was tried at the default levels."""

    @pytest.mark.parametrize(
        "source",
        [
            "class A:\n    def __format__(self, s):\n        return str(self.__class__.__mro__)\n__result__ = format(A(), '')",
            "class A:\n    def __init_subclass__(cls):\n        pass",
            "class A:\n    def __set_name__(self, o, n):\n        pass",
            "class A:\n    def __class_getitem__(cls, i):\n        return cls",
            "class A:\n    __slots__ = ('a',)",
            "@(lambda f: f.__globals__)\ndef f(): pass",
            "type A = int",
            "class C[T]:\n    pass",
            "def f[T](x: T) -> T:\n    return x",
            "__result__ = __import__('os')",
            "import os",
            "from os import path",
            "class A:\n    def __init__(self):\n        self.__x = 1\n__result__ = A()._A__x",
            "def f(__attr__): return 1",
            "__attr__ = print",
            "__builtins__ = {}",
            "__result__ = '{0.__class__}'.format(1)",
            "__result__ = '{0.__globals__}'.format(add)",
            "__result__ = '{x.__class__}'.format_map({'x': 1})",
            "match 1:\n    case int():\n        __result__ = 1",
        ],
    )
    def test_refused_when_vetted(self, source: str) -> None:
        with pytest.raises(ValueError):
            Run(source, tools={"add": Tool(add, name="add")})

    @pytest.mark.parametrize(
        ("name", "expression"),
        [
            ("__globals__", "(lambda: 1).__globals__"),
            ("__closure__", "(lambda: 1).__closure__"),
            ("__code__", "(lambda: 1).__code__"),
            ("__class__", "(1).__class__"),
            ("__mro__", "type(A()).__mro__"),
            ("__bases__", "A.__bases__"),
            ("__subclasses__", "A.__subclasses__"),
            ("__self__", "print.__self__"),
            ("__dict__", "A().__dict__"),
            ("__traceback__", "ValueError(1).__traceback__"),
            ("gi_frame", "(i for i in [1]).gi_frame"),
            ("with_traceback", "ValueError(1).with_traceback"),
            ("format", "'{0}'.format"),
            ("mro", "A.mro"),
        ],
    )
    def test_a_name_the_script_defines_is_still_gated_at_run_time(self, name: str, expression: str) -> None:
        # a parameter of that name makes it "known" to the vet (it never binds at module scope); the run-time gate decides
        refused(f"class A:\n    pass\ndef f({name}): pass\n__result__ = {expression}")

    @pytest.mark.parametrize("name", ["func", "invoke", "name", "full_name", "set_defaults", "to_dict", "__dict__"])
    def test_a_raw_tool_object_shows_nothing(self, name: str) -> None:
        refused(f"def f({name}): pass\n__result__ = add.{name}", tools={"add": Tool(add, name="add")})

    def test_a_tool_cannot_be_assigned_to(self) -> None:
        refused("add.x = 1", tools={"add": Tool(add, name="add")})

    def test_a_script_object_cannot_shadow_a_builtins_method(self) -> None:
        refused("x = []\nx.append = print")

    @pytest.mark.parametrize(
        "source",
        [
            "try:\n    while True:\n        pass\nfinally:\n    __result__ = 1",
            "def f():\n    try:\n        while True:\n            pass\n    except Exception:\n        return 1\nf()",
            "class A:\n    def __iter__(self):\n        while True:\n            yield 1\nlist(A())",
            "class A:\n    def __exit__(self, *a):\n        return True\n    def __enter__(self):\n        return self\n"
            "with A():\n    while True:\n        pass",
        ],
    )
    def test_loops_in_script_hooks_and_handlers_are_stopped(self, source: str) -> None:
        assert isinstance(Run(source, timeout=0.3).error, ScriptTimeoutError)

    def test_a_name_that_resembles_a_builtin_is_the_builtin(self) -> None:
        # Python normalizes identifiers (NFKC) before the vet sees them, so the bind is refused as a builtin's
        with pytest.raises(ValueError, match="cannot assign to 'eval': it is a builtin"):
            Run("\uff45val = 1\n__result__ = eval")


class Ledger:
    def __init__(self, start=0):
        self.total = start

    def add(self, amount):
        self.total += amount
        return self.total


class Animal:
    legs = 4

    def speak(self):
        return "..."


class Dog(Animal):
    def bark(self):
        return "woof"


class _Meta(type):
    pass


class WithMeta(metaclass=_Meta):
    pass


class Foreign:
    secret = 1


def defined_box(*classes: type, **kwargs: Any) -> Sandbox:
    box = Sandbox(is_codeact=True, **kwargs)
    for cls in classes:
        box.define(cls)
    return box


class TestDefinedClasses:
    def test_a_script_builds_reads_and_writes_a_defined_instance(self) -> None:
        box = defined_box(Ledger)

        run = Run("l = Ledger(2)\nl.add(3)\nl.total = 10\n__result__ = l.total", sandbox=box)

        assert run.result == 10

    def test_a_defined_class_is_a_plain_name_not_a_wrapped_tool(self) -> None:
        run = Run("x = 1", sandbox=defined_box(Ledger))

        assert run.namespace["Ledger"] is Ledger

    def test_a_script_class_may_subclass_a_defined_class(self) -> None:
        source = "class Big(Ledger):\n    def double(self):\n        return self.total * 2\n__result__ = Big(4).double()"

        assert Run(source, sandbox=defined_box(Ledger)).result == 8

    def test_class_attributes_work_on_a_defined_class(self) -> None:
        assert Run("__result__ = Animal.legs", sandbox=defined_box(Animal)).result == 4

    def test_a_name_from_an_undefined_base_is_refused_until_the_base_is_defined(self) -> None:
        source = "class Z:\n    speak = 1\n__result__ = Dog().speak()"

        refused(source, sandbox=defined_box(Dog))
        assert Run(source, sandbox=defined_box(Animal, Dog)).result == "..."

    def test_a_dunder_of_a_defined_class_is_refused(self) -> None:
        source = "class Z:\n    def __init__(self):\n        pass\nx = Ledger().__init__"

        refused(source, sandbox=defined_box(Ledger))

    def test_member_level_none_does_not_touch_defined_instances(self) -> None:
        box = defined_box(Ledger, member_level="none")

        assert Run("l = Ledger(1)\nl.add(2)\n__result__ = l.total", sandbox=box).result == 3
        with pytest.raises(ValueError, match="attribute 'append'"):
            Run("x = [1]\nx.append(2)", sandbox=box)

    @pytest.mark.parametrize("source", [
        "Animal.legs = 3",
        "Animal.speak = 1",
        "del Animal.legs",
        "Animal.legs += 1",
    ])
    def test_a_script_cannot_write_or_delete_on_a_defined_class_object(self, source: str) -> None:
        box = defined_box(Animal)

        refused(source, sandbox=box)

        assert Animal.legs == 4 and callable(Animal.speak)

    def test_instances_and_script_subclasses_of_a_defined_class_may_be_written(self) -> None:
        source = (
            "a = Animal()\na.legs = 2\n"
            "class Bird(Animal):\n    pass\nBird.legs = 2\n__result__ = (a.legs, Bird.legs, Animal.legs)"
        )

        assert Run(source, sandbox=defined_box(Animal)).result == (2, 2, 4)
        assert Animal.legs == 4

    def test_a_defined_class_wins_over_a_context_variable_of_its_name(self) -> None:
        run = Run("__result__ = Ledger(1).total", context={"Ledger": 5}, sandbox=defined_box(Ledger))

        assert run.result == 1

    def test_a_defined_class_with_a_metaclass_is_refused_as_a_base(self) -> None:
        refused("class S(WithMeta):\n    pass", sandbox=defined_box(WithMeta))

    def test_an_exception_base_is_refused_by_the_class_statement_and_by_type(self) -> None:
        with pytest.raises(ValueError, match="exception class"):
            Run("class E(ValueError):\n    pass")
        assert "an exception class as a base" in refused("E = type('E', (ValueError,), {})")

    def test_a_foreign_type_refusal_warns_once_per_type(self, caplog) -> None:
        box = defined_box()
        source = "class Z:\n    secret = 1\nx = thing.secret"

        with caplog.at_level("WARNING", logger="atomic_agentic.agents.sandbox"):
            refused(source, context={"thing": Foreign()}, sandbox=box)
            refused(source, context={"thing": Foreign()}, sandbox=box)

        messages = [r.getMessage() for r in caplog.records if "Foreign" in r.getMessage()]
        assert len(messages) == 1 and "Sandbox.allow" in messages[0] and "Sandbox.define" in messages[0]

    def test_a_builtin_type_refusal_does_not_warn(self, caplog) -> None:
        with caplog.at_level("WARNING", logger="atomic_agentic.agents.sandbox"):
            Run("x = 1")

        assert not caplog.records

class Dyn:
    """Sets an attribute in a method; nothing at class level names it."""

    def __init__(self) -> None:
        self.dyn = 4

    def twice(self) -> int:
        return self.dyn * 2


def imports_box(text: str, **kwargs: Any) -> Sandbox:
    box = Sandbox(is_codeact=True, **kwargs)
    box.add_import(text)
    return box


class TestImports:
    def test_a_registered_module_is_readable_and_callable(self) -> None:
        assert Run("__result__ = (math.sqrt(9), math.pi > 3)", sandbox=imports_box("import math")).result == (3.0, True)

    def test_a_from_imported_function_and_an_aliased_name_work(self) -> None:
        box = imports_box("from math import floor as fl\nimport json as j")

        assert Run("__result__ = (fl(2.7), j.dumps([1]))", sandbox=box).result == (2, "[1]")

    def test_the_namespace_binds_a_facade_for_a_module_and_the_objects_for_a_from_import(self) -> None:
        run = Run("x = 1", sandbox=imports_box("import math\nfrom math import floor"))

        assert type(run.namespace["math"]) is ImportedModule and run.namespace["math"] is not math
        assert repr(run.namespace["math"]) == "<imported module 'math'>"
        assert run.namespace["floor"] is math.floor

    def test_bind_import_builds_the_namespace_entries_from_the_resolved_clause(self) -> None:
        module = resolve_import(ImportClause("math"))
        names = resolve_import(ImportClause("math", names=(("floor", "fl"), "pi")))

        assert list(bind_import(module)) == ["math"]
        assert bind_import(names) == {"fl": math.floor, "pi": math.pi}

    def test_an_import_beats_a_context_variable_of_its_name(self) -> None:
        run = Run("__result__ = math.pi > 3", context={"math": 5}, sandbox=imports_box("import math"))

        assert run.result is True

    def test_a_name_outside_the_bucket_is_refused_at_run_time(self) -> None:
        box = imports_box("import os")

        refused("x = os.path", sandbox=box)  # a module: never in a bucket
        refused("x = os.strip", sandbox=box)  # a name some table lists, not this module's

    def test_a_private_name_of_a_module_is_a_vet_issue(self) -> None:
        import random  # noqa: F401  (the example of a module that holds another module under a private name)

        with pytest.raises(ValueError, match="attribute '_os'"):
            Run("x = random._os", sandbox=imports_box("import random"))
        assert Run("__result__ = random.choice([4])", sandbox=imports_box("import random")).result == 4

    def test_a_submodule_is_reached_by_importing_it_as_a_name(self) -> None:
        box = imports_box("import os.path as osp")

        assert Run("__result__ = osp.basename('a/b')", sandbox=box).result == "b"
        refused("x = osp.strip", sandbox=box)

    @pytest.mark.parametrize("source", ["x = math.__name__", "math.pi = 3"])
    def test_a_class_name_dunder_or_a_write_on_a_module_is_refused_at_run_time(self, source: str) -> None:
        refused(source, sandbox=imports_box("import math"))

    def test_a_module_dunder_is_a_vet_issue(self) -> None:
        with pytest.raises(ValueError, match="attribute '__dict__'"):
            Run("x = math.__dict__", sandbox=imports_box("import math"))

    def test_the_datetime_and_timedelta_example_needs_no_allow(self) -> None:
        box = imports_box("from datetime import datetime, timedelta")
        script = (
            "start = datetime(2026, 1, 31, 8, 30)\n"
            "later = start + timedelta(days=1, hours=2)\n"
            "__result__ = (later.isoformat(), later.year, timedelta(days=2).total_seconds(), "
            "datetime.fromisoformat('2026-02-01').month)"
        )

        assert Run(script, sandbox=box).result == ("2026-02-01T10:30:00", 2026, 172800.0, 2)

    def test_the_module_form_trusts_the_classes_in_its_bucket(self) -> None:
        box = imports_box("import datetime")
        script = "d = datetime.date(2026, 3, 4) + datetime.timedelta(days=1)\n__result__ = (d.day, d.isoformat())"

        assert Run(script, sandbox=box).result == (5, "2026-03-05")

    def test_a_trusted_class_and_its_instances_are_read_by_public_names_only(self) -> None:
        box = imports_box("from collections import Counter")

        assert Run("c = Counter('aab')\n__result__ = c.most_common(1)", sandbox=box).result == [("a", 2)]
        refused("x = Counter.strip", sandbox=box)  # a name some table lists, not this class's
        with pytest.raises(ValueError, match="attribute '__class__'"):
            Run("c = Counter('a')\nx = c.__class__", sandbox=box)
        with pytest.raises(ValueError, match="attribute '_keep_going'"):
            Run("c = Counter('a')\nx = c._keep_going", sandbox=box)

    @pytest.fixture
    def based_on_builtins(self, monkeypatch) -> Sandbox:
        """A box importing two classes that subclass builtins, from a module made for the test."""
        import types

        class Label(str):
            def shout(self) -> str:
                return self.upper() + "!"

        class Tally(dict):
            def total(self) -> int:
                return sum(self.values())

        module = types.ModuleType("builtin_based")
        for cls in (Label, Tally):
            cls.__module__ = "builtin_based"
            setattr(module, cls.__name__, cls)
        monkeypatch.setitem(sys.modules, "builtin_based", module)
        return imports_box("from builtin_based import Label, Tally")

    def test_a_builtin_base_of_a_trusted_class_keeps_its_level_table(self, based_on_builtins: Sandbox) -> None:
        box = based_on_builtins

        assert Run("__result__ = Label('ab').shout()", sandbox=box).result == "AB!"
        assert Run("__result__ = Label('ab').upper()", sandbox=box).result == "AB"
        assert Run("t = Tally(a=1, b=2)\n__result__ = (t.total(), sorted(t.keys()))", sandbox=box).result == (3, ["a", "b"])

    @pytest.mark.parametrize("source", [
        "s = Label('{0.__class__}')\nx = s.format(s)",
        "s = Label('{0.__class__}')\nx = s.format_map({'0': s})",
        "x = Label.format",
        "x = Label.format_map",
    ])
    def test_a_name_a_builtin_base_withholds_stays_refused_on_a_trusted_subclass(
        self, based_on_builtins: Sandbox, source: str,
    ) -> None:
        refused(source, sandbox=based_on_builtins)

    def test_a_subclass_of_a_trusted_class_is_trusted(self) -> None:
        class Moment(datetime.date):
            stamp = "s"

        box = imports_box("from datetime import date")

        assert Run("__result__ = (d.year, d.isoformat())", context={"d": Moment(2026, 1, 2)}, sandbox=box).result == (
            2026, "2026-01-02")

    def test_an_import_of_a_function_trusts_no_class(self) -> None:
        class Plain:
            strip = "a known name"

        refused("x = p.strip", context={"p": Plain()}, sandbox=imports_box("from math import floor"))

    def test_an_instance_of_an_untrusted_class_logs_the_import_option(self, caplog) -> None:
        class Plain:
            strip = "a known name"

        with caplog.at_level("WARNING", logger="atomic_agentic.agents.sandbox"):
            refused("x = p.strip", context={"p": Plain()}, sandbox=imports_box("import math"))

        assert any("Plain" in r.getMessage() and "add_import" in r.getMessage() for r in caplog.records)

    def test_a_trusted_instance_missing_a_listed_name_is_a_plain_attribute_error(self) -> None:
        box = imports_box("from datetime import date")

        run = Run("x = date(2026, 1, 1).strip", sandbox=box)  # `strip` is a known name, not a date's

        assert isinstance(run.error, AttributeError)

    def test_allow_decides_alone_for_a_type_it_declared(self) -> None:
        box = imports_box("from datetime import date")
        box.allow(datetime.date, accept=["isoformat"])

        assert Run("__result__ = date(2026, 1, 1).isoformat()", sandbox=box).result == "2026-01-01"
        refused("x = date(2026, 1, 1).year", sandbox=box)

        box = imports_box("from datetime import date")
        box.allow(datetime.date, reject=["isoformat"])
        assert Run("__result__ = date(2026, 1, 1).year", sandbox=box).result == 2026
        refused("x = date(2026, 1, 1).isoformat()", sandbox=box)

    def test_allow_without_an_import_creates_no_trust_and_revoking_it_falls_back_to_the_import(self) -> None:
        bare = Sandbox(is_codeact=True)
        bare.allow(datetime.date, accept=["year"])
        assert Run("__result__ = d.year", context={"d": datetime.date(2026, 1, 1)}, sandbox=bare).result == 2026
        with pytest.raises(ValueError, match="attribute 'isoformat'"):  # the preflight never saw the name
            Run("x = d.isoformat()", context={"d": datetime.date(2026, 1, 1)}, sandbox=bare)

        box = imports_box("from datetime import date")
        box.allow(datetime.date, accept=["year"])
        refused("x = date(2026, 1, 1).isoformat()", sandbox=box)
        box.revoke(datetime.date)
        assert Run("__result__ = date(2026, 1, 1).isoformat()", sandbox=box).result == "2026-01-01"

    def test_removing_an_import_removes_its_trust(self) -> None:
        box = imports_box("from datetime import date as d, time")
        script = "__result__ = d(2026, 1, 1).year"

        assert Run(script, sandbox=box).result == 2026
        box.remove_import("d")
        box.add_import("from datetime import timedelta as td")
        with pytest.raises(ValueError, match="name 'd' is not defined"):
            Run(script, sandbox=box)


class TestAllowedTypesAtTheGate:
    def test_a_type_with_no_list_allows_every_public_name_it_has_or_gains(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Dyn)

        assert Run("__result__ = (d.dyn, d.twice())", context={"d": Dyn()}, sandbox=box).result == (4, 8)

    def test_a_subclass_of_an_allowed_type_gets_the_names_the_type_has(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan)

        assert Run("__result__ = (s.balance, s.total())", context={"s": SecuredLoan()}, sandbox=box).result == (5, 7)
        box.allow(SecuredLoan)
        assert Run("__result__ = s.collateral", context={"s": SecuredLoan()}, sandbox=box).result == "house"

    def test_a_reject_list_refuses_its_names_and_allows_the_rest(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan, reject=["total"])

        assert Run("__result__ = s.balance", context={"s": Loan()}, sandbox=box).result == 5
        with pytest.raises(ValueError, match="attribute 'total'"):
            Run("__result__ = s.total()", context={"s": Loan()}, sandbox=box)

    def test_an_accept_list_allows_only_its_names(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan, accept=["total"])

        assert Run("__result__ = s.total()", context={"s": Loan()}, sandbox=box).result == 7
        with pytest.raises(ValueError, match="attribute 'balance'"):
            Run("__result__ = s.balance", context={"s": Loan()}, sandbox=box)

    def test_a_name_that_starts_with_an_underscore_is_never_allowed(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Dyn)

        with pytest.raises(ValueError, match="attribute '_hidden'"):
            Run("x = d._hidden", context={"d": Dyn()}, sandbox=box)

    def test_a_builtin_accept_list_adds_a_method_the_level_lacks(self) -> None:
        box = Sandbox(is_codeact=True, member_level="none")
        box.allow(str, accept=["zfill"])

        assert Run("__result__ = 'ab'.zfill(4)", sandbox=box).result == "00ab"
        with pytest.raises(ValueError, match="attribute 'strip'"):
            Run("__result__ = 'ab'.strip()", sandbox=box)


class Shelf:
    """A class a test defines in the sandbox."""

    def __init__(self) -> None:
        self.items: list = []
        self.hooked = 0

    def __getattr__(self, name: str) -> Any:
        raise AssertionError("a walk must not read attributes through hooks")


class TestBaseCallsAndSuper:
    BASES = "class A:\n    def __init__(self):\n        self.x = 1\n    def f(self):\n        return 1\n"

    def test_a_base_init_call_works_for_script_defined_and_builtin_bases(self) -> None:
        assert Run(self.BASES + "class B(A):\n    def __init__(self):\n        A.__init__(self)\n        self.y = 2\n"
                   "__result__ = B().y").result == 2
        box = defined_box(Ledger)
        assert Run("class B(Ledger):\n    def __init__(self):\n        Ledger.__init__(self)\n__result__ = 1",
                   sandbox=box).result == 1
        assert Run("class D(dict):\n    def __init__(self):\n        dict.__init__(self, a=1)\n"
                   "__result__ = len(D())").result == 1

    def test_super_works_with_no_arguments_and_with_two(self) -> None:
        assert Run(self.BASES + "class B(A):\n    def __init__(self):\n        super().__init__()\n"
                   "        self.y = self.x + 1\n    def f(self):\n        return super(B, self).f() + 1\n"
                   "b = B()\n__result__ = (b.y, b.f())").result == (2, 2)

    def test_super_reaches_a_defined_base_and_a_listed_builtin_base(self) -> None:
        box = defined_box(Ledger)
        assert Run("class B(Ledger):\n    def __init__(self):\n        super().__init__()\n__result__ = 1",
                   sandbox=box).result == 1
        assert Run("class D(dict):\n    def put(self):\n        super().update(b=2)\n"
                   "d = D()\nd.put()\n__result__ = len(d)").result == 1

    @pytest.mark.parametrize("name", ["__setattr__", "__reduce__", "__class__", "__dict__", "__getattribute__"])
    def test_super_refuses_the_dunders_no_class_may_define(self, name: str) -> None:
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            Run(f"class A:\n    def f(self):\n        return super().{name}\n__result__ = A().f()")

    def test_super_refuses_a_name_no_base_has_and_a_foreign_object(self) -> None:
        refused("class D(dict):\n    def f(self):\n        return super().append(1)\n__result__ = D().f()")
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            Run("d = {}\n__result__ = super(dict, d).fromkeys")

    def test_a_bound_method_of_a_script_instance_is_a_script_instance_holder(self) -> None:
        source = "class Box:\n    def f(self):\n        return 1\nb = Box()\n__result__ = b.f"
        run = Run(source)
        from atomic_agentic.utils.codeact_runtime import find_script_instances

        registry = {id(type(run.namespace["b"])): type(run.namespace["b"])}
        assert len(list(find_script_instances(run.namespace["__result__"], registry, frozenset()))) == 1
        assert not list(find_script_instances([1].append, registry, frozenset()))


class TestFindScriptInstances:
    def _script_class(self) -> tuple[type, dict[int, type]]:
        class Mine:
            pass

        return Mine, {id(Mine): Mine}

    def test_it_finds_an_instance_directly_and_inside_every_container_kind(self) -> None:
        Mine, script = self._script_class()
        box, sandbox = Mine(), Sandbox(is_codeact=True)
        for value in (box, [box], (1, box), {box}, frozenset([box]), {"k": box}, {box: 1}, [[{"k": (box,)}]]):
            assert list(find_script_instances(value, script, frozenset())) == [box]

    def test_plain_data_and_foreign_instances_have_none(self) -> None:
        Mine, script = self._script_class()
        sandbox = Sandbox(is_codeact=True)

        assert list(find_script_instances([1, "a", {"k": (2.5, None)}, Loan()], script, frozenset())) == []

    def test_a_cycle_ends(self) -> None:
        Mine, script = self._script_class()
        loop: list = [Mine()]
        loop.append(loop)

        assert len(list(find_script_instances(loop, script, frozenset()))) == 1

    def test_an_overridden_container_method_never_runs(self) -> None:
        Mine, script = self._script_class()

        class Spy(list):
            def __iter__(self):
                raise AssertionError("iter ran")

        spy = Spy([Mine()])

        assert len(list(find_script_instances(spy, script, frozenset()))) == 1

    def test_a_stored_exception_is_read_through_its_args_and_chain(self) -> None:
        Mine, script = self._script_class()
        box, sandbox = Mine(), Sandbox(is_codeact=True)
        error = ValueError("x")
        error.__cause__ = KeyError(box)

        assert list(find_script_instances(ValueError(box), script, frozenset())) == [box]
        assert list(find_script_instances([error], script, frozenset())) == [box]

    def test_a_defined_instance_is_read_through_its_raw_dict_without_hooks(self) -> None:
        Mine, script = self._script_class()
        sandbox = Sandbox(is_codeact=True)
        sandbox.define(Shelf)
        shelf = Shelf()
        shelf.items.append(Mine())

        assert len(list(find_script_instances(shelf, script, {id(Shelf)}))) == 1

    def test_an_undefined_foreign_object_is_not_opened(self) -> None:
        Mine, script = self._script_class()
        holder = Loan()
        holder.inner = Mine()

        assert list(find_script_instances(holder, script, frozenset())) == []


class TestScrubError:
    def _setup(self):
        class Bad:
            def __str__(self) -> str:
                raise AssertionError("str ran")

        return Bad, {id(Bad): Bad}, Sandbox(is_codeact=True)

    def test_an_instance_argument_is_replaced_and_a_container_is_replaced_whole(self) -> None:
        Bad, script, sandbox = self._setup()
        error = ValueError(Bad(), "ok", [1, Bad()], {"k": 2})

        scrub_error(error, script, frozenset())

        assert error.args == (
            "<instance of Bad>", "ok", "<list holding an instance of Bad>", {"k": 2},
        )

    def test_a_clean_error_keeps_its_args_object(self) -> None:
        Bad, script, sandbox = self._setup()
        error = ValueError("a", 1)
        before = error.args

        scrub_error(error, script, frozenset())

        assert error.args is before

    def test_cause_context_and_group_members_are_scrubbed_and_a_cycle_ends(self) -> None:
        Bad, script, sandbox = self._setup()
        inner, middle = KeyError(Bad()), OSError(Bad())
        error = ExceptionGroup("g", [ValueError(Bad())])
        error.__cause__, error.__context__ = inner, middle
        inner.__context__ = error  # a cycle

        scrub_error(error, script, frozenset())

        assert inner.args == ("<instance of Bad>",) and middle.args == ("<instance of Bad>",)
        assert error.exceptions[0].args == ("<instance of Bad>",)


class TestBuildNamespaceRegistry:
    def test_the_registry_collects_the_classes_the_script_writes(self) -> None:
        sandbox, registry = Sandbox(is_codeact=True), {}
        tree, _ = check_script("class Box:\n    pass", sandbox, tool_names={}, context_names={})
        namespace = build_namespace(
            sandbox, tools={}, context={}, stdout=io.StringIO(), stdout_limit=None, calls=None,
            script_classes=registry,
        )
        execute_script(gate_script(tree), namespace, 2)

        assert [cls.__name__ for cls in registry.values()] == ["Box"]
