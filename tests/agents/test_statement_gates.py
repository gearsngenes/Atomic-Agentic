"""Dispatch-level tests of the builtin and method-call tools (``agents/statement_gates.py``),
independent of any agent: what a statement's ``len(...)`` or ``x.get(...)`` is
allowed to reach."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.agents.statement_gates import make_attr_gate, make_builtin_gate
from atomic_agentic.constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.constants.prompts import SANDBOX_REFUSAL


class _Node:
    """A method whose own keyword is named ``obj``: the dispatcher's own
    parameter names must not collide with the target method's."""

    def __init__(self) -> None:
        self.children: list[Any] = []

    def attach(self, obj: Any) -> Any:
        self.children.append(obj)
        return obj


_DEFAULT_ATTR_GATE = make_attr_gate(Sandbox())
_DEFAULT_BUILTIN_GATE = make_builtin_gate(Sandbox())


def _attr_on(gate: Any, target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return gate.invoke({"obj": target, "attr_name": method, "args": args, "kwargs": kwargs}).result


def _builtin_on(gate: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    return gate.invoke({"name": name, "args": args, "kwargs": kwargs}).result


def _attr(target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return _attr_on(_DEFAULT_ATTR_GATE, target, method, *args, **kwargs)


def _builtin(name: str, *args: Any, **kwargs: Any) -> Any:
    return _builtin_on(_DEFAULT_BUILTIN_GATE, name, *args, **kwargs)


class TestBuiltinGatePrint:
    def test_print_ignores_a_file_argument(self, capsys: pytest.CaptureFixture[str]) -> None:
        class Sink:
            def write(self, text: str) -> int:
                raise AssertionError("print reached the file object")

        _builtin("print", "hello", file=Sink())

        assert capsys.readouterr().out == "hello\n"


class TestAttrCallTool:
    @pytest.mark.parametrize(
        "obj, method, args, expected",
        [
            ("  hi ", "strip", (), "hi"),
            ({"a": 1}, "get", ("a",), 1),
            ([1, 2], "count", (1,), 1),
            ((1, 1), "count", (1,), 2),
            ({1, 2}, "union", ({3},), {1, 2, 3}),
            (True, "bit_length", (), 1),
            (5, "bit_length", (), 3),
        ],
    )
    def test_permitted_methods_dispatch(self, obj: Any, method: str, args: tuple, expected: Any) -> None:
        assert _attr(obj, method, *args) == expected

    def test_mutators_are_permitted(self) -> None:
        items: list[int] = [1]
        _attr(items, "append", 2)
        _attr(items, "extend", [3])
        assert items == [1, 2, 3]
        assert _attr(items, "pop") == 3
        d: dict[str, int] = {}
        _attr(d, "update", {"a": 1})
        s: set[int] = set()
        _attr(s, "add", 1)
        assert d == {"a": 1} and s == {1}

    @pytest.mark.parametrize(
        "obj, method",
        [
            ("{0}", "format"),
            ("{a}", "format_map"),
            ("x", "ljust"),
            ([], "__class__"),
            ({}, "fromkeys_missing"),
            (object(), "strip"),
            (len, "strip"),
        ],
    )
    def test_unpermitted_methods_raise(self, obj: Any, method: str) -> None:
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr(obj, method)

    def test_dunder_attribute_call_raises(self) -> None:
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr([1, 2], "__class__")

    def test_str_subclass_is_permitted_and_its_override_is_not_invoked(self) -> None:
        class Loud(str):
            def strip(self, *a: Any) -> str:
                return "OVERRIDDEN"

        assert _attr(Loud(" x "), "strip") == "x"

    def test_callable_argument_passes_through(self) -> None:
        items = [(2, "b"), (1, "a")]
        _attr(items, "sort", key=lambda pair: pair[0])

        assert items == [(1, "a"), (2, "b")]

    def test_method_with_a_keyword_named_obj_dispatches(self) -> None:
        box = Sandbox()
        box.allow(_Node, accept=["attach"])

        assert _attr_on(box.dispatch_tools[ATTR_ALIAS], _Node(), "attach", obj=5) == 5


class TestRefusalSuffix:
    def test_every_gate_message_ends_in_the_shared_refusal(self) -> None:
        cases = [
            lambda: _builtin("eval"),
            lambda: _attr([], "__class__"),
            lambda: _attr(object(), "strip"),
        ]
        for case in cases:
            with pytest.raises(ValueError) as info:
                case()
            assert SANDBOX_REFUSAL in str(info.value)

    def test_type_call_shape_message_is_not_a_refusal(self) -> None:
        with pytest.raises(ValueError) as info:
            _builtin("type", 1, 2)
        assert SANDBOX_REFUSAL not in str(info.value)


class TestBuiltinCallTool:
    @pytest.mark.parametrize("name", ["eval", "__loader__", "__spec__", "__import__", "getattr", "object"])
    def test_disallowed_builtin_name_raises(self, name: str) -> None:
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _builtin(name)

    def test_every_underscore_builtin_is_rejected(self) -> None:
        for name in (n for n in dir(builtins) if n.startswith("_")):
            with pytest.raises(ValueError, match="not in the currently available sandbox"):
                _builtin(name)

    def test_type_is_single_argument_only(self) -> None:
        assert _builtin("type", 1) is int
        with pytest.raises(ValueError):
            _builtin("type", "X", (), {})

    def test_callable_arguments_pass_through(self) -> None:
        assert list(_builtin("map", len, ["ab", "c"])) == [2, 1]
        assert _builtin("sorted", ["bb", "a"], key=len) == ["a", "bb"]

    def test_keyword_arguments_dispatch(self) -> None:
        assert _builtin("sorted", [3, 1, 2], reverse=True) == [3, 2, 1]


class _Plain:
    """A type with no table entry."""

    def state(self) -> str:
        return "class"


class _Proxy:
    """Methods that exist only through ``__getattr__``."""

    def __getattr__(self, name: str) -> Any:
        return lambda: "proxied"


class _MyDict(dict):
    def extra(self) -> str:
        return "extra"


def _attr_gate(box: Sandbox) -> Any:
    return box.dispatch_tools[ATTR_ALIAS]


def _builtin_gate(box: Sandbox) -> Any:
    return box.dispatch_tools[PY_BUILTIN_ALIAS]


class TestGatesFollowTheSandboxSettings:
    def test_a_lowered_builtin_level_is_refused_by_the_gate(self) -> None:
        box = Sandbox()
        assert _builtin_on(_builtin_gate(box), "len", [1]) == 1

        box.builtin_level = "none"

        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _builtin_on(_builtin_gate(box), "len", [1])

    def test_a_raised_builtin_level_works_through_the_gate(self, tmp_path) -> None:
        path = tmp_path / "f.txt"
        path.write_text("hi")
        box = Sandbox()
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _builtin_on(_builtin_gate(box), "open", str(path))

        box.builtin_level = "file"

        with _builtin_on(_builtin_gate(box), "open", str(path)) as handle:
            assert handle.read() == "hi"

    def test_a_method_added_is_per_sandbox(self) -> None:
        box, other = Sandbox(), Sandbox()

        box.allow(_Point, accept=["move"])

        assert _attr_on(_attr_gate(box), _Point(), "move") == "moved"
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(_attr_gate(other), _Point(), "move")

    def test_a_gate_is_a_snapshot_of_the_settings_it_was_built_from(self) -> None:
        box = Sandbox()
        before = _attr_gate(box)

        box.allow(_Point, accept=["move"])

        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(before, _Point(), "move")
        assert _attr_on(_attr_gate(box), _Point(), "move") == "moved"

    def test_the_unknown_box_allows_a_listed_name_off_the_class(self) -> None:
        box = Sandbox()
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(_attr_gate(box), _Plain(), "state")

        box.allow(None, accept=["state"])
        value = _Plain()
        value.state = lambda: "instance"  # type: ignore[method-assign]
        gate = _attr_gate(box)

        assert _attr_on(gate, value, "state") == "class"
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(gate, value, "other")

    def test_a_method_that_exists_only_through_getattr_is_not_found_in_the_box(self) -> None:
        box = Sandbox()
        box.allow(None, accept=["run"])

        with pytest.raises(AttributeError):
            _attr_on(_attr_gate(box), _Proxy(), "run")

    def test_a_subclass_entry_adds_to_its_parents(self) -> None:
        box = Sandbox()
        assert _attr_on(_attr_gate(box), _MyDict(a=1), "get", "a") == 1

        box.allow(_MyDict, accept=["extra"])
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "extra") == "extra"
        assert _attr_on(gate, _MyDict(a=1), "get", "a") == 1

    def test_a_subclass_entry_composed_from_the_parents_keeps_both(self) -> None:
        box = Sandbox()
        box.allow(_MyDict, accept=[*box.members[dict].names, "extra"])
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "get", "a") == 1
        assert _attr_on(gate, _MyDict(a=1), "extra") == "extra"

    def test_revoking_a_subclass_entry_restores_inheritance(self) -> None:
        box = Sandbox()
        box.allow(_MyDict, accept=["extra"])

        box.revoke(_MyDict)
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "get", "a") == 1
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(gate, _MyDict(a=1), "extra")


class _Point:
    """Data attributes are class-level so a profile can list them."""

    x = 3
    shout = None

    def __init__(self) -> None:
        self.shout = lambda: "hi"

    def move(self) -> str:
        return "moved"


class _SubPoint(_Point):
    pass


class _Other:
    shout = None

    def __init__(self) -> None:
        self.shout = lambda: "hi"


def _read_gate(extra: dict | None = None) -> Any:
    box = Sandbox()
    for owner, names in (extra or {}).items():
        box.allow(owner, accept=names)
    return make_attr_gate(box)


def _read(gate: Any, target: Any, name: str) -> Any:
    return gate.invoke({"obj": target, "attr_name": name}).result


class TestAttrGateRead:
    def test_the_gate_carries_the_attr_sentinel_name(self) -> None:
        assert _read_gate().name == ATTR_ALIAS

    def test_a_type_with_no_list_reads_through_its_rule_and_a_reject_list_refuses_its_names(self) -> None:
        box = Sandbox()
        box.allow(_Point)
        gate = make_attr_gate(box)
        assert _read(gate, _Point(), "x") == 3 and _read(gate, _Point(), "move")() == "moved"

        box.allow(_Point, reject=["x"])
        gate = make_attr_gate(box)
        assert _read(gate, _Point(), "move")() == "moved"
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _read(gate, _Point(), "x")
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _read(gate, _Point(), "_private")

    def test_a_listed_data_attribute_reads_its_value(self) -> None:
        gate = _read_gate({_Point: frozenset({"x"})})

        assert _read(gate, _Point(), "x") == 3

    def test_a_name_outside_the_entry_is_refused(self) -> None:
        gate = _read_gate({_Point: frozenset({"x"})})

        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _read(gate, _Point(), "move")

    def test_a_subclass_with_its_own_entry_also_gets_its_parents_names(self) -> None:
        gate = _read_gate({_Point: frozenset({"x"}), _SubPoint: frozenset({"move"})})

        assert _read(gate, _SubPoint(), "x") == 3
        assert _attr_on(gate, _SubPoint(), "move") == "moved"
        # without its own entry a subclass falls to the parent's entry
        assert _read(_read_gate({_Point: frozenset({"x"})}), _SubPoint(), "x") == 3

    def test_a_name_no_class_along_the_chain_lists_is_refused(self) -> None:
        gate = _read_gate({_Point: frozenset({"x"}), _SubPoint: frozenset({"move"})})

        with pytest.raises(ValueError, match="_SubPoint.shout"):
            _read(gate, _SubPoint(), "shout")

    def test_the_unknown_box_applies_only_when_no_class_along_the_chain_has_an_entry(self) -> None:
        gate = _read_gate({_Point: frozenset({"x"}), None: frozenset({"shout"})})

        with pytest.raises(ValueError, match="_Point.shout"):
            _read(gate, _Point(), "shout")
        assert callable(_read(gate, _Other(), "shout"))

    def test_callable_arguments_pass_the_builtin_and_attr_gates(self) -> None:
        assert _builtin("max", [1, 3, 2], key=str) == 3
        assert _builtin("sorted", ["bb", "a"], key=len) == ["a", "bb"]
        assert _attr(["b", "a"], "index", "a") == 1

    def test_a_callable_argument_cannot_reach_a_name_the_tables_refuse(self) -> None:
        # a bound method can only be read through the gate, which refuses an unlisted name
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _attr_on(_DEFAULT_ATTR_GATE, _Point(), "move")

    def test_an_unknown_type_reads_only_a_box_name(self) -> None:
        gate = _read_gate({None: frozenset({"x"})})

        assert _read(gate, _Point(), "x") == 3
        with pytest.raises(ValueError, match="not in the currently available sandbox"):
            _read(gate, _Point(), "move")

    def test_an_unlisted_unknown_type_read_is_refused(self) -> None:
        with pytest.raises(ValueError, match="_Point"):
            _read(_read_gate(), _Point(), "x")

    def test_a_method_read_returns_the_callable(self) -> None:
        gate = _read_gate()

        assert _read(gate, "abc", "upper")() == "ABC"

    def test_a_callable_instance_attribute_is_read(self) -> None:
        gate = _read_gate({_Point: frozenset({"shout"})})

        assert _read(gate, _Point(), "shout")() == "hi"

    def test_an_instance_attribute_shadowing_a_class_name_is_read_as_a_value(self) -> None:
        point = _Point()
        point.move = 5  # type: ignore[method-assign]
        gate = _read_gate({_Point: frozenset({"move"})})

        assert _read(gate, point, "move") == 5


class TestAttrGateCallVersusRead:
    def test_a_call_with_empty_packed_arguments_calls(self) -> None:
        gate = _read_gate()

        assert gate.invoke({"obj": "abc", "attr_name": "upper", "args": (), "kwargs": {}}).result == "ABC"

    def test_a_read_is_both_none_and_a_call_is_anything_else(self) -> None:
        gate = _read_gate()

        assert gate.invoke({"obj": "abc", "attr_name": "upper"}).result() == "ABC"
        assert gate.invoke({"obj": "abc", "attr_name": "upper", "args": (), "kwargs": {}}).result == "ABC"

    def test_a_none_side_of_a_call_is_simply_not_passed(self) -> None:
        gate = _read_gate()

        assert gate.invoke({"obj": "a-b", "attr_name": "split", "args": ("-",), "kwargs": None}).result == ["a", "b"]
        assert gate.invoke({"obj": "abc", "attr_name": "upper", "args": None, "kwargs": {}}).result == "ABC"

    def test_a_call_accepts_a_callable_argument(self) -> None:
        items = [1, 3]
        _attr(items, "sort", key=lambda v: -v)
        assert items == [3, 1]


@pytest.mark.parametrize("cls", [int, str, Exception, type])
def test_type_of_a_class_is_refused(cls: type) -> None:
    with pytest.raises(ValueError, match=r"type\(\) of a class"):
        _DEFAULT_BUILTIN_GATE.invoke(_DEFAULT_BUILTIN_GATE._args_kwargs_to_dict("type", (cls,), {}))


def test_type_of_a_value_still_works() -> None:
    inputs = _DEFAULT_BUILTIN_GATE._args_kwargs_to_dict("type", (1,), {})

    assert _DEFAULT_BUILTIN_GATE.invoke(inputs).result is int
