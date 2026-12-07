"""Dispatch-level tests of the builtin and method-call tools (``agents/tools.py``),
independent of any agent: what a statement's ``len(...)`` or ``x.get(...)`` is
allowed to reach."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from atomic_agentic.agents.toolbox import ToolBox
from atomic_agentic.agents.tools import make_attr_gate, make_builtin_gate
from atomic_agentic.constants.agents import ATTR_CALL_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.constants.prompts import SANDBOX_REFUSAL
from atomic_agentic.exceptions import ToolInvocationError
from atomic_agentic.models.agents.sandbox import STATEMENT_STRICT


class _Node:
    """A method whose own keyword is named ``obj``: the dispatcher's own
    parameter names must not collide with the target method's."""

    def __init__(self) -> None:
        self.children: list[Any] = []

    def attach(self, obj: Any) -> Any:
        self.children.append(obj)
        return obj


_DEFAULT_ATTR_GATE = make_attr_gate(STATEMENT_STRICT)
_DEFAULT_BUILTIN_GATE = make_builtin_gate(STATEMENT_STRICT)


def _attr_on(gate: Any, target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return gate.invoke({"obj": target, "method_name": method, "args": args, "kwargs": kwargs}).result


def _builtin_on(gate: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    return gate.invoke({"name": name, "args": args, "kwargs": kwargs}).result


def _attr(target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return _attr_on(_DEFAULT_ATTR_GATE, target, method, *args, **kwargs)


def _builtin(name: str, *args: Any, **kwargs: Any) -> Any:
    return _builtin_on(_DEFAULT_BUILTIN_GATE, name, *args, **kwargs)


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
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr(obj, method)

    def test_dunder_attribute_call_raises(self) -> None:
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr([1, 2], "__class__")

    def test_str_subclass_is_permitted_and_its_override_is_not_invoked(self) -> None:
        class Loud(str):
            def strip(self, *a: Any) -> str:
                return "OVERRIDDEN"

        assert _attr(Loud(" x "), "strip") == "x"

    def test_callable_argument_is_rejected(self) -> None:
        bound = "{0.__globals__}".format
        with pytest.raises(ToolInvocationError, match="callable arguments"):
            _attr([2, 1], "sort", key=bound)

    def test_method_with_a_keyword_named_obj_dispatches(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(_Node, ["attach"])

        assert _attr_on(box.dispatch_tools[ATTR_CALL_ALIAS], _Node(), "attach", obj=5) == 5


class TestRefusalSuffix:
    def test_every_gate_message_ends_in_the_shared_refusal(self) -> None:
        cases = [
            lambda: _builtin("eval"),
            lambda: _attr([], "__class__"),
            lambda: _attr(object(), "strip"),
            lambda: _attr([2, 1], "sort", key="{0}".format),
        ]
        for case in cases:
            with pytest.raises(ToolInvocationError) as info:
                case()
            assert SANDBOX_REFUSAL in str(info.value)

    def test_type_call_shape_message_is_not_a_refusal(self) -> None:
        with pytest.raises(ToolInvocationError) as info:
            _builtin("type", 1, 2)
        assert SANDBOX_REFUSAL not in str(info.value)


class TestBuiltinCallTool:
    @pytest.mark.parametrize("name", ["eval", "__loader__", "__spec__", "__import__", "getattr", "object"])
    def test_disallowed_builtin_name_raises(self, name: str) -> None:
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _builtin(name)

    def test_every_underscore_builtin_is_rejected(self) -> None:
        for name in (n for n in dir(builtins) if n.startswith("_")):
            with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
                _builtin(name)

    def test_type_is_single_argument_only(self) -> None:
        assert _builtin("type", 1) is int
        with pytest.raises(ToolInvocationError):
            _builtin("type", "X", (), {})

    def test_callable_arguments_are_rejected(self) -> None:
        bound = "{0.__globals__}".format
        with pytest.raises(ToolInvocationError, match="callable arguments"):
            _builtin("map", bound, [len])
        with pytest.raises(ToolInvocationError, match="callable arguments"):
            _builtin("sorted", [1], key=bound)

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


def _attr_gate(box: ToolBox) -> Any:
    return box.dispatch_tools[ATTR_CALL_ALIAS]


def _builtin_gate(box: ToolBox) -> Any:
    return box.dispatch_tools[PY_BUILTIN_ALIAS]


class TestGatesFollowTheToolBoxProfile:
    def test_a_revoked_builtin_is_refused_by_the_toolbox_gate(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        assert _builtin_on(_builtin_gate(box), "len", [1]) == 1

        box.revoke_builtins(["len"])

        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _builtin_on(_builtin_gate(box), "len", [1])

    def test_an_added_builtin_works_through_the_toolbox_gate(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _builtin_on(_builtin_gate(box), "vars", _Plain())

        box.allow_builtins(["vars"])

        assert _builtin_on(_builtin_gate(box), "vars", _Plain()) == {}

    def test_a_method_added_is_per_toolbox(self) -> None:
        box, other = ToolBox(STATEMENT_STRICT), ToolBox(STATEMENT_STRICT)

        box.allow_attrs(str, ["zfill"])

        assert _attr_on(_attr_gate(box), "ab", "zfill", 5) == "000ab"
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(_attr_gate(other), "ab", "zfill", 5)

    def test_a_gate_is_a_snapshot_of_the_profile_it_was_built_from(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        before = _attr_gate(box)

        box.allow_attrs(str, ["zfill"])

        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(before, "ab", "zfill", 5)
        assert _attr_on(_attr_gate(box), "ab", "zfill", 5) == "000ab"

    def test_the_unknown_box_allows_a_listed_name_off_the_class(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(_attr_gate(box), _Plain(), "state")

        box.allow_attrs(None, ["state"])
        value = _Plain()
        value.state = lambda: "instance"  # type: ignore[method-assign]
        gate = _attr_gate(box)

        assert _attr_on(gate, value, "state") == "class"
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(gate, value, "other")

    def test_a_method_that_exists_only_through_getattr_is_not_found_in_the_box(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(None, ["run"])

        with pytest.raises(ToolInvocationError):
            _attr_on(_attr_gate(box), _Proxy(), "run")

    def test_a_subclass_entry_replaces_its_parents(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        assert _attr_on(_attr_gate(box), _MyDict(a=1), "get", "a") == 1

        box.allow_attrs(_MyDict, ["extra"])
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "extra") == "extra"
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(gate, _MyDict(a=1), "get", "a")

    def test_a_subclass_entry_composed_from_the_parents_keeps_both(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(_MyDict, [*box.sandbox_profile.attr_table[dict], "extra"])
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "get", "a") == 1
        assert _attr_on(gate, _MyDict(a=1), "extra") == "extra"

    def test_revoking_a_subclass_entry_restores_inheritance(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(_MyDict, ["extra"])

        box.revoke_attrs(_MyDict)
        gate = _attr_gate(box)

        assert _attr_on(gate, _MyDict(a=1), "get", "a") == 1
        with pytest.raises(ToolInvocationError, match="not in the currently available sandbox"):
            _attr_on(gate, _MyDict(a=1), "extra")
