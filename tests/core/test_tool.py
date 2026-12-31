from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.models.parameters import OptionalParam, Param
from atomic_agentic.models.results.tools import ToolResult
from atomic_agentic import Tool
from atomic_agentic.adapters import to_tool


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def add_no_doc(a: int, b: int) -> int:
    return a + b


add_no_doc.__doc__ = None


def greet(name: str, punctuation: str = "!") -> str:
    """Greet someone."""
    return f"Hello, {name}{punctuation}"


def keyword_only(*, text: str, upper: bool = False) -> str:
    return text.upper() if upper else text


def positional_only(a: int, /, b: int) -> int:
    return a - b


def collect(a: int, *items: int) -> tuple[int, tuple[int, ...]]:
    return a, items


def collect_kwargs(a: int, **extras: Any) -> dict[str, Any]:
    return {"a": a, **extras}


def fail() -> None:
    raise RuntimeError("boom")


def raise_key_error() -> None:
    raise KeyError("deliberate invocation error")


async def async_raise_key_error() -> None:
    raise KeyError("deliberate async invocation error")


async def async_add(a: int, b: int) -> int:
    return a + b


async def async_fail() -> None:
    raise RuntimeError("async boom")


def returns_coroutine(a: int, b: int) -> Any:
    """Plain sync callable that hands the sync path an awaitable to drive."""

    async def _add() -> int:
        return a + b

    return _add()


async def returns_awaitable(a: int, b: int) -> Any:
    """Async callable whose awaited result is itself awaitable."""

    async def _add() -> int:
        return a + b

    return _add()


_REQUIRED = object()


def make_param(
    name: str,
    index: int,
    kind: str = Param.POSITIONAL_OR_KEYWORD,
    *,
    type_: str = "Any",
    default: Any = _REQUIRED,
) -> Param:
    fields = dict(name=name, index=index, kind=kind, type=type_)
    if default is _REQUIRED:
        return Param(**fields)
    return OptionalParam(**fields, default=default)


class TestToolConstruction:
    def test_valid_construction_from_callable(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        assert tool.name == "add"
        assert tool.description == "Add values."
        assert tool.full_name == "Tool.add"
        assert tool.function is add

    def test_inferred_metadata(self) -> None:
        tool = Tool(function=add)

        assert tool.name == "add"
        assert tool.description == "Add two integers."
        assert tool.full_name == "Tool.add"

    def test_callable_without_docstring_uses_fallback_description(self) -> None:
        tool = Tool(function=add_no_doc)

        assert tool.name == "add_no_doc"
        assert tool.description == "No description available."

    def test_callable_without_a_name_raises(self) -> None:
        class NoName:
            def __call__(self, value: str) -> str:
                return value

        with pytest.raises(ValueError, match="cannot infer a name"):
            Tool(function=NoName())

    def test_blank_callable_name_and_description_use_fallbacks(self) -> None:
        tool = Tool(function=add, name="   ", description="")

        assert tool.name == "add"
        assert tool.description == "Add two integers."

    def test_non_callable_function_raises(self) -> None:
        with pytest.raises(TypeError, match="callable"):
            Tool(function=123)  # type: ignore[arg-type]

    def test_parameters_and_return_type_are_extracted(self) -> None:
        tool = Tool(function=greet, description="Greet.")

        assert [(p.name, p.kind, getattr(p, "default", "<required>")) for p in tool.parameters] == [
            ("name", "POSITIONAL_OR_KEYWORD", "<required>"),
            ("punctuation", "POSITIONAL_OR_KEYWORD", "!"),
        ]
        assert tool.return_type == ("str",)

    def test_to_config_includes_tool_metadata(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        data = tool.to_config()

        assert data["type"] == "Tool"
        assert data["name"] == "add"
        assert data["description"] == "Add values."
        assert data["function"] == f"{__name__}:add"
        assert "module" not in data and "qualname" not in data


class TestToolBindingBasic:
    def test_required_arguments_bind_and_execute(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        assert tool.invoke({"a": 2, "b": 3}).result == 5

    def test_default_values_are_applied(self) -> None:
        tool = Tool(
            function=greet,
            name="greet",
            description="Greet.",
        )

        assert tool.invoke({"name": "Ada"}).result == "Hello, Ada!"
        assert tool.invoke({"name": "Ada", "punctuation": "."}).result == "Hello, Ada."

    def test_keyword_only_parameters_bind_correctly(self) -> None:
        tool = Tool(
            function=keyword_only,
            name="keyword_only",
            description="Keyword-only text tool.",
        )

        assert tool.invoke({"text": "hello"}).result == "hello"
        assert tool.invoke({"text": "hello", "upper": True}).result == "HELLO"

    def test_missing_required_parameter_raises(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        with pytest.raises(TypeError, match="missing required"):
            tool.invoke({"a": 1})

    def test_unknown_input_is_filtered(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        assert tool.invoke({"a": 1, "b": 2, "extra": 3}).result == 3

    def test_tool_with_all_defaults_set_callable_with_no_arguments(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        tool.set_defaults({"a": 1, "b": 2})

        assert tool() == 3
        assert tool.invoke({}).result == 3

    def test_async_tool_with_all_defaults_set_callable_with_no_arguments(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        tool.set_defaults({"a": 1, "b": 2})

        assert asyncio.run(tool.async_call()) == 3
        assert asyncio.run(tool.async_invoke({})).result == 3

    def test_remove_defaults_overrides_wrapped_function_default(self) -> None:
        tool = Tool(
            function=greet,
            name="greet",
            description="Greet.",
        )
        assert tool.parameters_map["punctuation"].default == "!"

        tool.remove_defaults(["punctuation"])

        assert not tool.parameters_map["punctuation"].has_default
        with pytest.raises(TypeError, match="missing required"):
            tool.invoke({"name": "Ada"})


class TestToolBindingPositionalKinds:
    def test_positional_only_parameters_bind_as_args(self) -> None:
        tool = Tool(
            function=positional_only,
            name="positional_only",
            description="Positional-only tool.",
        )

        args, kwargs = tool.to_arg_kwarg({"a": 5, "b": 2})

        assert args == (5,)
        assert kwargs == {"b": 2}
        assert tool.invoke({"a": 5, "b": 2}).result == 3

    def test_explicit_varargs_payload_switches_pos_or_kw_to_args(self) -> None:
        tool = Tool(
            function=collect,
            name="collect",
            description="Collect varargs.",
        )

        args, kwargs = tool.to_arg_kwarg({"a": 1, "items": [2, 3, 4]})

        assert args == (1, 2, 3, 4)
        assert kwargs == {}
        assert tool.invoke({"a": 1, "items": [2, 3, 4]}).result == (1, (2, 3, 4))

    @pytest.mark.parametrize("payload", ["abc", b"abc", bytearray(b"abc")])
    def test_explicit_varargs_rejects_string_like_payloads(self, payload: Any) -> None:
        tool = Tool(
            function=collect,
            name="collect",
            description="Collect varargs.",
        )

        with pytest.raises(TypeError, match="must be a list or tuple"):
            tool.invoke({"a": 1, "items": payload})

    @pytest.mark.parametrize("payload", [1, {"x": 1}, None])
    def test_explicit_varargs_rejects_non_sequence_payloads(self, payload: Any) -> None:
        tool = Tool(
            function=collect,
            name="collect",
            description="Collect varargs.",
        )

        with pytest.raises(TypeError, match="must be a list or tuple"):
            tool.invoke({"a": 1, "items": payload})

    def test_explicit_varkwargs_payload_merges_into_kwargs(self) -> None:
        tool = Tool(
            function=collect_kwargs,
            name="collect_kwargs",
            description="Collect kwargs.",
        )

        args, kwargs = tool.to_arg_kwarg({"a": 1, "extras": {"debug": True}})

        assert args == ()
        assert kwargs == {"a": 1, "debug": True}
        assert tool.invoke({"a": 1, "extras": {"debug": True}}).result == {
            "a": 1,
            "debug": True,
        }

    def test_explicit_varkwargs_payload_must_be_mapping(self) -> None:
        tool = Tool(
            function=collect_kwargs,
            name="collect_kwargs",
            description="Collect kwargs.",
        )

        with pytest.raises(TypeError, match="must be a mapping"):
            tool.invoke({"a": 1, "extras": ["bad"]})

    def test_explicit_varkwargs_duplicate_key_raises(self) -> None:
        tool = Tool(
            function=collect_kwargs,
            name="collect_kwargs",
            description="Collect kwargs.",
        )

        with pytest.raises(TypeError, match="would overwrite bound keyword"):
            tool.invoke({"a": 1, "extras": {"a": 99}})

    def test_unknown_inputs_are_collected_into_varkwargs_by_filter_inputs(self) -> None:
        tool = Tool(
            function=collect_kwargs,
            name="collect_kwargs",
            description="Collect kwargs.",
        )

        assert tool.invoke({"a": 1, "debug": True}).result == {
            "a": 1,
            "debug": True,
        }


class TestToolExecution:
    def test_invoke_wraps_callable_exception(self) -> None:
        tool = Tool(
            function=fail,
            name="fail",
            description="Failing tool.",
        )

        with pytest.raises(RuntimeError, match="boom"):
            tool.invoke({})

    def test_async_invoke_works_for_sync_callable(self) -> None:
        tool = Tool(
            function=add,
            name="add",
            description="Add values.",
        )

        result = asyncio.run(tool.async_invoke({"a": 2, "b": 3}))

        assert result.result == 5

    def test_async_invoke_awaits_async_callable(self) -> None:
        tool = Tool(
            function=async_add,
            name="async_add",
            description="Async add values.",
        )

        result = asyncio.run(tool.async_invoke({"a": 2, "b": 3}))

        assert result.result == 5

    def test_async_invoke_wraps_async_callable_exception(self) -> None:
        tool = Tool(
            function=async_fail,
            name="async_fail",
            description="Async failing tool.",
        )

        with pytest.raises(RuntimeError, match="async boom"):
            asyncio.run(tool.async_invoke({}))


class TestToolExecutionEdgeCases:
    def test_sync_execute_runs_awaitable_result_from_sync_callable(self) -> None:
        tool = Tool(
            function=returns_coroutine,
            name="returns_coroutine",
            description="Sync callable returning a coroutine.",
        )

        assert tool.invoke({"a": 2, "b": 3}).result == 5

    def test_sync_execute_propagates_the_callables_own_exception(self) -> None:
        tool = Tool(
            function=raise_key_error,
            name="raise_key_error",
            description="Sync callable that raises KeyError.",
        )

        with pytest.raises(KeyError) as exc_info:
            tool.invoke({})

        assert exc_info.value.args == ("deliberate invocation error",)

    def test_async_execute_awaits_doubly_awaitable_result(self) -> None:
        tool = Tool(
            function=returns_awaitable,
            name="returns_awaitable",
            description="Async callable returning an awaitable.",
        )

        result = asyncio.run(tool.async_invoke({"a": 2, "b": 3}))

        assert result.result == 5

    def test_async_execute_propagates_the_callables_own_exception(self) -> None:
        tool = Tool(
            function=async_raise_key_error,
            name="async_raise_key_error",
            description="Async callable that raises KeyError.",
        )

        with pytest.raises(KeyError) as exc_info:
            asyncio.run(tool.async_invoke({}))

        assert exc_info.value.args == ("deliberate async invocation error",)


class AddInvokable(AtomicInvokable):
    """Small AtomicInvokable test double for the refusal tests."""

    def __init__(self, *, name: str = "add_invokable") -> None:
        super().__init__(
            name=name,
            description="Add invokable.",
            parameters=[
                make_param("a", 0, type_="int"),
                make_param("b", 1, type_="int", default=0),
            ],
            return_type="int",
        )

    def _invoke_impl(self, inputs):
        return {"result": int(inputs["a"]) + int(inputs.get("b", 0))}

    async def _async_invoke_impl(self, inputs):
        return self._invoke_impl(inputs)


class TestToolRefusesInvokables:
    @pytest.mark.parametrize("overrides", [{}, {"name": "custom", "description": "Custom."}])
    def test_an_invokable_raises(self, overrides: dict[str, str]) -> None:
        with pytest.raises(TypeError, match="already invokable"):
            Tool(function=AddInvokable(), **overrides)

    def test_a_tool_raises(self) -> None:
        with pytest.raises(TypeError, match="already invokable"):
            Tool(Tool(add, "add", "Add."), "again")

    def test_a_bound_invoke_method_is_a_plain_callable(self) -> None:
        inner = AddInvokable()

        tool = Tool(function=inner.invoke, name="bound", description="Bound.")

        assert tool.function == inner.invoke


class TestToolInvokeHook:
    def test_invoke_returns_tool_result_with_invoker_id_and_value(self) -> None:
        tool = Tool(function=add, name="add", description="Add.")

        result = tool.invoke({"a": 2, "b": 3})

        assert isinstance(result, ToolResult)
        assert result.invoker_id == tool.full_name
        assert result.result == 5

    def test_callable_receives_bound_args_from_filtered_inputs(self) -> None:
        seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def spy(a: int, *, flag: bool = False) -> int:
            seen.append(((a,), {"flag": flag}))
            return a

        tool = Tool(function=spy, name="spy", description="Spy.")

        tool.invoke({"a": 1, "flag": True, "unknown": 9})

        assert seen == [((1,), {"flag": True})]

    def test_async_invoke_returns_tool_result_for_each_target_kind(self) -> None:
        for fn in (add, async_add):
            tool = Tool(function=fn, name="t", description="T.")
            result = asyncio.run(tool.async_invoke({"a": 2, "b": 3}))
            assert isinstance(result, ToolResult)
            assert result.invoker_id == tool.full_name
            assert result.result == 5

    def test_the_callables_own_exception_surfaces_from_both_paths(self) -> None:
        tool = Tool(function=raise_key_error, name="e", description="E.")
        with pytest.raises(KeyError, match="deliberate invocation error"):
            tool.invoke({})
        with pytest.raises(KeyError, match="deliberate invocation error"):
            asyncio.run(tool.async_invoke({}))

    def test_plain_tool_uses_inherited_template(self) -> None:
        tool = Tool(function=add, name="add", description="Add.")

        assert "invoke" not in Tool.__dict__
        assert "async_invoke" not in Tool.__dict__
        assert not hasattr(tool, "make_result")
        assert Tool.result_cls is ToolResult

    def test_execute_returns_result_payload_dict(self) -> None:
        tool = Tool(function=add, name="add", description="Add.")

        assert tool.execute((2, 3), {}) == {"result": 5}
        assert asyncio.run(tool.async_execute((2, 3), {})) == {"result": 5}

    def test_execute_dict_fields_feed_result_cls(self) -> None:
        @dataclass(frozen=True, slots=True)
        class TaggedResult(ToolResult):
            tag: str = ""

        class TaggedTool(Tool):
            result_cls = TaggedResult

            def execute(self, args, kwargs):
                return {"tag": "t", **super().execute(args, kwargs)}

            async def async_execute(self, args, kwargs):
                return {"tag": "t", **await super().async_execute(args, kwargs)}

        tool = TaggedTool(function=add, name="add", description="Add.")

        for result in (tool.invoke({"a": 2, "b": 3}), asyncio.run(tool.async_invoke({"a": 2, "b": 3}))):
            assert type(result) is TaggedResult
            assert result.tag == "t"
            assert result.result == 5

    def test_no_result_fields_hook(self) -> None:
        assert not hasattr(Tool, "_result_fields")


def test_the_old_tools_package_is_gone() -> None:
    assert importlib.util.find_spec("atomic_agentic.tools") is None


@to_tool
def decorated_add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def with_default(a: int, b: int = 2) -> int:
    """Add two integers."""
    return a + b


def rebound(a: int) -> int:
    """Return a."""
    return a


class Maker:
    def method(self, a: int) -> int:
        """Return a."""
        return a

    @classmethod
    def build(cls, a: int) -> int:
        """Return a."""
        return a


MAKER = Maker()


def _path_of(function) -> str | None:
    return Tool(function, "t", "T.").to_config()["function"]


class TestToolFunctionPath:
    def test_to_tool_decorated_function_gives_its_path(self) -> None:
        data = Tool(decorated_add.function, "t", "T.").to_config()

        assert data["function"] == f"{__name__}:decorated_add"
        assert decorated_add.to_config()["function"] == f"{__name__}:decorated_add"

    def test_classmethod_gives_its_path(self) -> None:
        assert _path_of(Maker.build) == f"{__name__}:Maker.build"
        assert "needs" not in Tool(Maker.build).to_config()

    def test_functions_with_no_path_raise(self) -> None:
        def nested(a: int) -> int:
            return a

        for function in (lambda a: a, nested, MAKER.method):
            with pytest.raises(ValueError, match="no import path"):
                _path_of(function)

    def test_a_rebound_name_raises(self, monkeypatch) -> None:
        original = rebound
        monkeypatch.setattr(sys.modules[__name__], "rebound", with_default)

        with pytest.raises(ValueError, match="no import path"):
            _path_of(original)

    @pytest.mark.parametrize(
        "spec_name, expected",
        [("jobs.report", "jobs.report:script_function"), ("jobs.__main__", None), (None, None)],
    )
    def test_main_module_uses_the_name_it_was_run_as(self, monkeypatch, spec_name, expected) -> None:
        def script_function(a: int) -> int:
            return a

        script_function.__module__ = "__main__"
        script_function.__qualname__ = "script_function"
        main = types.ModuleType("__main__")
        main.__spec__ = None if spec_name is None else types.SimpleNamespace(name=spec_name)
        main.script_function = script_function
        monkeypatch.setitem(sys.modules, "__main__", main)

        if expected is None:
            with pytest.raises(ValueError, match="no import path"):
                _path_of(script_function)
        else:
            assert _path_of(script_function) == expected

    def test_dumping_imports_nothing(self) -> None:
        def orphan(a: int) -> int:
            return a

        orphan.__module__ = "not_imported_module"
        tool = Tool(orphan, "t", "T.")
        before = set(sys.modules)

        with pytest.raises(ValueError, match="no import path"):
            tool.to_config()
        assert set(sys.modules) == before

