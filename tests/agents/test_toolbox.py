"""ToolBox: the tool registry a ToolAgent delegates to."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from atomic_agentic.agents.toolbox import ToolBox
from atomic_agentic.constants.agents import ATTR_CALL_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.exceptions import ToolDefinitionError, ToolRegistrationError
from atomic_agentic.tools import Tool

from .conftest import add, multiply


def _tool(name: str, description: str = "Adds.") -> Tool:
    return Tool(function=add, name=name, description=description)


class TestConstruction:
    def test_no_tools_is_an_empty_box(self) -> None:
        box = ToolBox()

        assert len(box) == 0 and list(box) == []
        assert isinstance(box, Mapping)

    def test_none_and_empty_list_are_both_empty(self) -> None:
        assert len(ToolBox(None)) == 0 and len(ToolBox([])) == 0

    def test_seed_batch_registers_callables_and_tools(self) -> None:
        box = ToolBox([add, _tool("plus")])

        assert list(box) == ["add", "plus"]

    def test_a_duplicate_name_in_the_seed_batch_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
            ToolBox([add, add])

    @pytest.mark.parametrize("name", [PY_BUILTIN_ALIAS, ATTR_CALL_ALIAS, "len", "sorted"])
    def test_a_name_a_statement_could_never_reach_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ToolRegistrationError):
            ToolBox([_tool(name)])

    @pytest.mark.parametrize("name", ["for", "while"])
    def test_a_keyword_name_cannot_even_build_a_tool(self, name: str) -> None:
        with pytest.raises(ValueError, match="keyword"):
            ToolBox([_tool(name)])

    @pytest.mark.parametrize("name", ["state", "_x", "__x__"])
    def test_state_and_underscore_names_register(self, name: str) -> None:
        assert list(ToolBox([_tool(name)])) == [name]

    def test_a_parameter_named_state_builds(self) -> None:
        def f(state: int) -> int:
            """Echo state."""
            return state

        tool = Tool(function=f, name="echo_state", description="Echoes.")

        assert [p.name for p in tool.parameters] == ["state"]


class TestRegistration:
    def test_an_invokable_with_no_overrides_is_stored_as_is(self) -> None:
        tool = _tool("plus")
        box = ToolBox()

        assert box.register_tool(tool) is True
        assert box["plus"] is tool

    def test_a_callable_is_wrapped_under_its_own_name(self) -> None:
        box = ToolBox()
        box.register_tool(multiply)

        assert isinstance(box["multiply"], Tool)

    def test_name_and_description_overrides_build_a_tool(self) -> None:
        box = ToolBox()
        box.register_tool(add, name="plus", description="Sums.")

        assert box["plus"].description == "Sums."

    def test_a_duplicate_raises_by_default(self) -> None:
        box = ToolBox([add])

        with pytest.raises(ToolRegistrationError, match="already registered"):
            box.register_tool(add)

    def test_skip_keeps_the_original_and_reports_false(self) -> None:
        original = _tool("add")
        box = ToolBox([original])

        assert box.register_tool(_tool("add", "Other."), name_collision_policy="skip") is False
        assert box["add"] is original

    def test_replace_overwrites(self) -> None:
        box = ToolBox([add])
        replacement = _tool("add", "Other.")

        assert box.register_tool(replacement, name_collision_policy="replace") is True
        assert box["add"] is replacement

    def test_an_unknown_policy_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="name_collision_policy"):
            ToolBox().register_tool(add, name_collision_policy="merge")  # type: ignore[arg-type]

    def test_a_duplicate_inside_one_batch_raises_whatever_the_policy(self) -> None:
        for policy in ("raise", "skip", "replace"):
            with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
                ToolBox().register_tools([add, add], name_collision_policy=policy)  # type: ignore[arg-type]

    def test_skip_reports_false_when_any_item_collides_and_registers_the_rest(self) -> None:
        box = ToolBox([add])

        assert box.register_tools([add, multiply], name_collision_policy="skip") is False
        assert list(box) == ["add", "multiply"]

    def test_a_failing_batch_changes_nothing(self) -> None:
        box = ToolBox([add])

        with pytest.raises(ToolRegistrationError):
            box.register_tools([multiply, _tool("len")])
        assert list(box) == ["add"]

    def test_a_conversion_failure_surfaces_and_leaves_the_box_alone(self) -> None:
        box = ToolBox([add])

        with pytest.raises(ToolDefinitionError):
            box.register_tools([multiply, 123])  # type: ignore[list-item]
        assert list(box) == ["add"]


class TestMappingAndRemoval:
    def test_mapping_behaviour(self) -> None:
        box = ToolBox([add, multiply])

        assert "add" in box and "nope" not in box
        assert len(box) == 2
        assert list(box.keys()) == ["add", "multiply"]
        assert box.get("nope") is None
        with pytest.raises(KeyError):
            box["nope"]

    def test_remove_tool_returns_true_then_false(self) -> None:
        box = ToolBox([add])

        assert box.remove_tool("add") is True
        assert box.remove_tool("add") is False

    def test_clear_tools_empties_the_box(self) -> None:
        box = ToolBox([add, multiply])
        box.clear_tools()

        assert len(box) == 0


class TestRender:
    def test_an_empty_box_renders_nothing(self) -> None:
        assert ToolBox().render() == ""

    def test_each_tool_is_its_signature_then_an_indented_description_joined_by_a_rule(self) -> None:
        box = ToolBox([_tool("plus", "Adds two numbers."), _tool("times", "Multiplies.")])

        blocks = box.render().split("\n---\n")
        assert len(blocks) == 2
        assert blocks[0] == f'{box["plus"].signature}\n    """Adds two numbers."""'
        assert blocks[1] == f'{box["times"].signature}\n    """Multiplies."""'

    def test_the_rendered_name_is_the_bare_tool_name(self) -> None:
        box = ToolBox([_tool("plus")])

        assert box["plus"].signature in box.render()
        assert "." not in box["plus"].signature.split("(")[0]

    def test_single_line_description_closes_on_the_same_line(self) -> None:
        assert ToolBox._render_docstring_block("hello") == '    """hello"""'

    def test_multi_line_description_indents_continuation(self) -> None:
        assert ToolBox._render_docstring_block("first\nsecond") == '    """first\n    second\n    """'

    def test_blank_continuation_lines_are_left_bare(self) -> None:
        assert ToolBox._render_docstring_block("first\n\nthird") == '    """first\n\n    third\n    """'
