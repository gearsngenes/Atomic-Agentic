"""Dispatch-level tests of the builtin and method-call tools (``agents/tools.py``),
independent of any agent: what a statement's ``len(...)`` or ``x.get(...)`` is
allowed to reach."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from atomic_agentic.agents.tools import attr_call_tool, builtin_call_tool
from atomic_agentic.constants.agents import ALLOWED_ATTR_METHODS
from atomic_agentic.exceptions import ToolInvocationError


class _Node:
    """A method whose own keyword is named ``obj``: the dispatcher's own
    parameter names must not collide with the target method's."""

    def __init__(self) -> None:
        self.children: list[Any] = []

    def attach(self, obj: Any) -> Any:
        self.children.append(obj)
        return obj


def _attr(target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return attr_call_tool.invoke(
        {"obj": target, "method_name": method, "args": args, "kwargs": kwargs}
    ).result


def _builtin(name: str, *args: Any, **kwargs: Any) -> Any:
    return builtin_call_tool.invoke({"name": name, "args": args, "kwargs": kwargs}).result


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
        with pytest.raises(ToolInvocationError, match="not available here"):
            _attr(obj, method)

    def test_dunder_attribute_call_raises(self) -> None:
        with pytest.raises(ToolInvocationError, match="not available here"):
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

    def test_method_with_a_keyword_named_obj_dispatches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(ALLOWED_ATTR_METHODS, _Node, frozenset({"attach"}))

        assert _attr(_Node(), "attach", obj=5) == 5


class TestBuiltinCallTool:
    @pytest.mark.parametrize("name", ["eval", "__loader__", "__spec__", "__import__", "getattr", "object"])
    def test_disallowed_builtin_name_raises(self, name: str) -> None:
        with pytest.raises(ToolInvocationError, match="not available here"):
            _builtin(name)

    def test_every_underscore_builtin_is_rejected(self) -> None:
        for name in (n for n in dir(builtins) if n.startswith("_")):
            with pytest.raises(ToolInvocationError, match="not available here"):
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
