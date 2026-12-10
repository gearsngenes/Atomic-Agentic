"""``utils/codeact_runtime.py``: the namespace, the gates, ``type`` and the executor."""

from __future__ import annotations

import collections
import io
import sys
import threading
from typing import Any

import pytest

from atomic_agentic.exceptions import ScriptTimeoutError
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.tools import Tool
from atomic_agentic.utils.codeact import rewrite_script, vet_script
from atomic_agentic.utils.codeact_runtime import build_namespace, execute_script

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
        tree = vet_script(source, sandbox, tool_names=tools, context_names=context)
        self.stdout = io.StringIO()
        self.calls: list | None = [] if traced else None
        self.namespace = build_namespace(
            sandbox, tools=tools, context=context, stdout=self.stdout,
            stdout_limit=limit, calls=self.calls,
        )
        self.error, self.line = execute_script(rewrite_script(tree), self.namespace, timeout)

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
        assert not names & {"open", "eval", "exec", "getattr", "globals", "vars", "super"}

    def test_print_is_captured_and_cut(self, capsys) -> None:
        run = Run("print('abcdef', file=None)\nprint('ghij')", limit=4)

        assert run.stdout.getvalue() == "abcd"
        assert capsys.readouterr().out == ""

    def test_context_is_copied(self) -> None:
        basket = {"items": [1]}

        run = Run("basket.get('items').append(2)\n__result__ = basket", context={"basket": basket})

        assert run.result == {"items": [1, 2]} and basket == {"items": [1]}

    def test_an_uncopyable_item_does_not_expose_the_callers_containers(self) -> None:
        lock = threading.Lock()
        Pair = collections.namedtuple("Pair", "items lock")
        original = {"inner": [1], "pair": Pair([2], lock), "seen": {3}, "lock": lock}
        source = (
            "leaky.update({'new': 1})\nleaky.get('inner').append(9)\n"
            "leaky.get('pair')[0].append(9)\nleaky.get('seen').add(9)"
        )

        run = Run(source, context={"leaky": original})

        assert run.error is None
        assert original == {"inner": [1], "pair": Pair([2], lock), "seen": {3}, "lock": lock}
        assert run.namespace["leaky"]["lock"] is lock

    def test_a_container_holding_itself_is_rebuilt_once(self) -> None:
        cycle: list = [threading.Lock()]
        cycle.append(cycle)

        copied = Run("x = 1", context={"cycle": cycle}).namespace["cycle"]

        assert copied is not cycle and copied[1] is copied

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
        box.allow(Loan, accessors=["total"], attributes=["balance"])
        box.allow(SecuredLoan, attributes=["collateral"])
        source = "__result__ = (s.collateral, s.balance, s.total())"

        assert Run(source, context={"s": SecuredLoan()}, sandbox=box).result == ("house", 5, 7)

    def test_a_name_no_class_along_the_chain_lists_is_refused(self) -> None:
        box = Sandbox(is_codeact=True)
        box.allow(Loan, accessors=["total"])
        box.allow(SecuredLoan, attributes=["collateral"])
        box.allow(None, attributes=["balance"])  # the unknown box does not apply: the chain has entries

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
            "class S(str):\n    pass\nformat = 1\n__result__ = S('{0}').format",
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
