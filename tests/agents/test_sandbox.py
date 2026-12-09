"""Sandbox: the tools, levels and user types that bound a script."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.constants.sandbox import (
    ATTR_LEVELS,
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    FILE_TYPES,
    NEVER_ALLOWED_BUILTINS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
)
from atomic_agentic.exceptions import ToolDefinitionError, ToolRegistrationError
from atomic_agentic.tools import Tool

from atomic_agentic.constants.agents import MUTATING_ATTR_METHODS
from atomic_agentic.models.agents.sandbox import CODE_STRICT, STATEMENT_STRICT

from .conftest import add, multiply


def _tool(name: str, description: str = "Adds.") -> Tool:
    return Tool(function=add, name=name, description=description)


class TestConstruction:
    def test_no_tools_is_an_empty_box(self) -> None:
        box = Sandbox()

        assert len(box) == 0 and list(box) == []
        assert isinstance(box, Mapping)

    def test_none_and_empty_list_are_both_empty(self) -> None:
        assert len(Sandbox(None)) == 0 and len(Sandbox([])) == 0

    def test_seed_batch_registers_callables_and_tools(self) -> None:
        box = Sandbox([add, _tool("plus")])

        assert list(box) == ["add", "plus"]

    def test_a_duplicate_name_in_the_seed_batch_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
            Sandbox([add, add])

    @pytest.mark.parametrize("name", [PY_BUILTIN_ALIAS, ATTR_ALIAS, "len", "sorted"])
    def test_a_name_a_statement_could_never_reach_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ToolRegistrationError):
            Sandbox([_tool(name)])

    def test_attr_call_is_a_legal_tool_name_now(self) -> None:
        assert "attr_call" in Sandbox([_tool("attr_call")])

    @pytest.mark.parametrize("name", ["for", "while"])
    def test_a_keyword_name_cannot_even_build_a_tool(self, name: str) -> None:
        with pytest.raises(ValueError, match="keyword"):
            Sandbox([_tool(name)])

    @pytest.mark.parametrize("name", ["state", "_x", "_hidden", "__x__"])
    def test_state_underscore_and_other_dunder_names_register(self, name: str) -> None:
        assert list(Sandbox([_tool(name)])) == [name]

    @pytest.mark.parametrize("name", ["__attr__", "open", "input"])
    def test_a_framework_or_builtin_name_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ToolRegistrationError):
            Sandbox([_tool(name)])

    def test_a_parameter_named_state_builds(self) -> None:
        def f(state: int) -> int:
            """Echo state."""
            return state

        tool = Tool(function=f, name="echo_state", description="Echoes.")

        assert [p.name for p in tool.parameters] == ["state"]


class TestRegistration:
    def test_an_invokable_with_no_overrides_is_stored_as_is(self) -> None:
        tool = _tool("plus")
        box = Sandbox()

        assert box.register_tool(tool) is True
        assert box["plus"] is tool

    def test_a_callable_is_wrapped_under_its_own_name(self) -> None:
        box = Sandbox()
        box.register_tool(multiply)

        assert isinstance(box["multiply"], Tool)

    def test_name_and_description_overrides_build_a_tool(self) -> None:
        box = Sandbox()
        box.register_tool(add, name="plus", description="Sums.")

        assert box["plus"].description == "Sums."

    def test_a_duplicate_raises_by_default(self) -> None:
        box = Sandbox([add])

        with pytest.raises(ToolRegistrationError, match="already registered"):
            box.register_tool(add)

    def test_skip_keeps_the_original_and_reports_false(self) -> None:
        original = _tool("add")
        box = Sandbox([original])

        assert box.register_tool(_tool("add", "Other."), name_collision_policy="skip") is False
        assert box["add"] is original

    def test_replace_overwrites(self) -> None:
        box = Sandbox([add])
        replacement = _tool("add", "Other.")

        assert box.register_tool(replacement, name_collision_policy="replace") is True
        assert box["add"] is replacement

    def test_an_unknown_policy_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="name_collision_policy"):
            Sandbox().register_tool(add, name_collision_policy="merge")  # type: ignore[arg-type]

    def test_a_duplicate_inside_one_batch_raises_whatever_the_policy(self) -> None:
        for policy in ("raise", "skip", "replace"):
            with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
                Sandbox().register_tools([add, add], name_collision_policy=policy)  # type: ignore[arg-type]

    def test_skip_reports_false_when_any_item_collides_and_registers_the_rest(self) -> None:
        box = Sandbox([add])

        assert box.register_tools([add, multiply], name_collision_policy="skip") is False
        assert list(box) == ["add", "multiply"]

    def test_a_failing_batch_changes_nothing(self) -> None:
        box = Sandbox([add])

        with pytest.raises(ToolRegistrationError):
            box.register_tools([multiply, _tool("len")])
        assert list(box) == ["add"]

    def test_a_conversion_failure_surfaces_and_leaves_the_box_alone(self) -> None:
        box = Sandbox([add])

        with pytest.raises(ToolDefinitionError):
            box.register_tools([multiply, 123])  # type: ignore[list-item]
        assert list(box) == ["add"]


class TestMappingAndRemoval:
    def test_mapping_behaviour(self) -> None:
        box = Sandbox([add, multiply])

        assert "add" in box and "nope" not in box
        assert len(box) == 2
        assert list(box.keys()) == ["add", "multiply"]
        assert box.get("nope") is None
        with pytest.raises(KeyError):
            box["nope"]

    def test_remove_tool_returns_true_then_false(self) -> None:
        box = Sandbox([add])

        assert box.remove_tool("add") is True
        assert box.remove_tool("add") is False

    def test_clear_tools_empties_the_box(self) -> None:
        box = Sandbox([add, multiply])
        box.clear_tools()

        assert len(box) == 0


class TestRender:
    def test_an_empty_box_renders_nothing(self) -> None:
        assert Sandbox().render() == ""

    def test_each_tool_is_its_signature_then_an_indented_description_joined_by_a_rule(self) -> None:
        box = Sandbox([_tool("plus", "Adds two numbers."), _tool("times", "Multiplies.")])

        blocks = box.render().split("\n---\n")
        assert len(blocks) == 2
        assert blocks[0] == f'{box["plus"].signature}\n    """Adds two numbers."""'
        assert blocks[1] == f'{box["times"].signature}\n    """Multiplies."""'

    def test_the_rendered_name_is_the_bare_tool_name(self) -> None:
        box = Sandbox([_tool("plus")])

        assert box["plus"].signature in box.render()
        assert "." not in box["plus"].signature.split("(")[0]

    def test_single_line_description_closes_on_the_same_line(self) -> None:
        assert Sandbox._render_docstring_block("hello") == '    """hello"""'

    def test_multi_line_description_indents_continuation(self) -> None:
        assert Sandbox._render_docstring_block("first\nsecond") == '    """first\n    second\n    """'

    def test_blank_continuation_lines_are_left_bare(self) -> None:
        assert Sandbox._render_docstring_block("first\n\nthird") == '    """first\n\n    third\n    """'


class _Widget:
    size: int

    def grow(self) -> int:
        return 1


@dataclasses.dataclass
class _Box:
    label: str


class TestSettings:
    def test_defaults(self) -> None:
        box = Sandbox()

        assert (box.is_codeact, box.builtin_level, box.attr_level) == (False, "standard", "read_mutate")

    def test_is_codeact_is_read_only_and_must_be_a_bool(self) -> None:
        with pytest.raises(AttributeError):
            Sandbox().is_codeact = True  # type: ignore[misc]
        with pytest.raises(TypeError, match="bool"):
            Sandbox(is_codeact=1)  # type: ignore[arg-type]

    @pytest.mark.parametrize("kwargs", [{"builtin_level": "high"}, {"attr_level": "write"}])
    def test_an_unknown_level_raises_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            Sandbox(**kwargs)

    @pytest.mark.parametrize("kwargs", [{"builtin_level": 1}, {"attr_level": None}])
    def test_a_non_str_level_raises_type_error(self, kwargs: dict) -> None:
        with pytest.raises(TypeError, match="must be a str"):
            Sandbox(**kwargs)

    def test_the_levels_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            Sandbox([], True)  # type: ignore[misc]


class TestEquivalenceWithTheStrictProfiles:
    @pytest.mark.parametrize("is_codeact, profile", [(False, STATEMENT_STRICT), (True, CODE_STRICT)])
    def test_default_levels_read_exactly_like_the_profile(self, is_codeact: bool, profile) -> None:
        box = Sandbox(is_codeact=is_codeact)

        assert box.builtins == profile.builtins
        assert dict(box.attr_table) == dict(profile.attr_table)
        assert box.unknown_attrs == profile.unknown_attrs


class TestBuiltinLevels:
    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_none_is_empty_and_each_rung_holds_the_one_below(self, is_codeact: bool) -> None:
        table = CODE_BUILTINS if is_codeact else STATEMENT_BUILTINS

        assert table["none"] == frozenset()
        assert table["none"] < table["standard"] < table["file"]
        assert table["file"] - table["standard"] == {"open"}

    @pytest.mark.parametrize("is_codeact", [False, True])
    @pytest.mark.parametrize("level", BUILTIN_LEVELS)
    def test_no_level_holds_a_never_allowed_name_and_every_name_is_a_real_builtin(
        self, is_codeact: bool, level: str,
    ) -> None:
        import builtins

        names = Sandbox(is_codeact=is_codeact, builtin_level=level).builtins

        assert not names & NEVER_ALLOWED_BUILTINS
        assert all(hasattr(builtins, n) for n in names)

    def test_a_code_sandbox_adds_exception_and_the_decorators(self) -> None:
        assert {"Exception", "classmethod", "property", "staticmethod"} <= Sandbox(is_codeact=True).builtins
        assert not {"Exception", "property"} & Sandbox().builtins


class TestAttrLevels:
    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_none_has_no_entry_and_read_mutate_is_the_full_table(self, is_codeact: bool) -> None:
        tables = CODE_ATTRS if is_codeact else STATEMENT_ATTRS

        assert dict(Sandbox(is_codeact=is_codeact, attr_level="none").attr_table) == {}
        assert dict(Sandbox(is_codeact=is_codeact).attr_table) == tables["read_mutate"]

    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_read_only_drops_exactly_the_mutating_names(self, is_codeact: bool) -> None:
        table = Sandbox(is_codeact=is_codeact, attr_level="read_only").attr_table
        full = Sandbox(is_codeact=is_codeact).attr_table

        assert not any(names & MUTATING_ATTR_METHODS for owner, names in table.items() if owner is not property)
        assert table[list] == {"copy", "count", "index"}
        assert table[dict] == {"copy", "get", "items", "keys", "values"}
        assert table[list] == full[list] - MUTATING_ATTR_METHODS

    def test_property_extras_are_codeact_only_and_absent_at_none(self) -> None:
        assert Sandbox(is_codeact=True).attr_table[property] == {"setter", "deleter"}
        assert Sandbox(is_codeact=True, attr_level="read_only").attr_table[property] == {"setter", "deleter"}
        assert property not in Sandbox(is_codeact=True, attr_level="none").attr_table
        assert property not in Sandbox().attr_table


class TestFileLevel:
    def test_the_file_rung_adds_the_file_classes_and_lowering_it_removes_them(self) -> None:
        box = Sandbox(builtin_level="file")

        assert all(t in box.attr_table for t in FILE_TYPES)
        box.builtin_level = "standard"
        assert not any(t in box.attr_table for t in FILE_TYPES)

    def test_read_names_at_read_only_and_write_names_at_read_mutate(self) -> None:
        import io

        read_only = Sandbox(builtin_level="file", attr_level="read_only").attr_table[io.TextIOWrapper]
        mutate = Sandbox(builtin_level="file").attr_table[io.TextIOWrapper]

        assert "read" in read_only and "write" not in read_only
        assert {"read", "write", "truncate"} <= mutate

    def test_nothing_is_added_at_attr_level_none(self) -> None:
        assert dict(Sandbox(builtin_level="file", attr_level="none").attr_table) == {}

    def test_the_file_classes_are_what_open_returns(self, tmp_path) -> None:
        path = tmp_path / "f.bin"
        path.write_bytes(b"x")
        for mode, kwargs in (("r", {}), ("rb", {}), ("wb", {}), ("r+b", {}), ("rb", {"buffering": 0})):
            with open(path, mode, **kwargs) as handle:
                assert type(handle) in FILE_TYPES


class TestSettersTakeEffect:
    def test_a_builtin_level_change_updates_the_surfaces_and_the_gate(self) -> None:
        box = Sandbox()
        box.builtin_level = "none"

        assert box.builtins == frozenset()
        with pytest.raises(Exception, match="python builtin 'len'"):
            box.dispatch_tools[PY_BUILTIN_ALIAS].invoke({"name": "len", "args": ([1],), "kwargs": {}})
        box.builtin_level = "standard"
        assert box.dispatch_tools[PY_BUILTIN_ALIAS].invoke({"name": "len", "args": ([1],), "kwargs": {}}).result == 1

    def test_an_attr_level_change_updates_the_surfaces_and_the_gate(self) -> None:
        box = Sandbox()
        box.attr_level = "read_only"

        gate = box.dispatch_tools[ATTR_ALIAS]
        assert gate.invoke({"obj": [1], "attr_name": "count", "args": (1,), "kwargs": {}}).result == 1
        with pytest.raises(Exception, match="list.append"):
            gate.invoke({"obj": [1], "attr_name": "append", "args": (2,), "kwargs": {}})

    def test_an_earlier_gate_keeps_the_old_tables(self) -> None:
        box = Sandbox()
        old = box.dispatch_tools[ATTR_ALIAS]
        box.attr_level = "none"

        assert old.invoke({"obj": [1], "attr_name": "count", "args": (1,), "kwargs": {}}).result == 1
        assert box.dispatch_tools[ATTR_ALIAS] is not old

    def test_an_invalid_value_changes_nothing(self) -> None:
        box = Sandbox()
        with pytest.raises(ValueError):
            box.builtin_level = "bogus"
        with pytest.raises(TypeError):
            box.attr_level = 3  # type: ignore[assignment]

        assert (box.builtin_level, box.attr_level) == ("standard", "read_mutate")
        assert box.builtins == STATEMENT_STRICT.builtins


class TestAllowAndRevoke:
    def test_allow_adds_a_method_a_data_attribute_and_the_unknown_box(self) -> None:
        box = Sandbox()
        box.allow(_Widget, ["grow", "size"])
        box.allow(_Box, ["label"])
        box.allow(None, ["name"])

        assert box.attr_table[_Widget] == {"grow", "size"}
        assert box.attr_table[_Box] == {"label"}
        assert box.unknown_attrs == {"name"}
        assert None not in box.attr_table

    def test_user_types_apply_at_every_level(self) -> None:
        box = Sandbox(builtin_level="none", attr_level="none")
        box.allow(_Widget, ["grow"])
        box.allow(None, ["name"])

        assert dict(box.attr_table) == {_Widget: frozenset({"grow"})}
        assert box.unknown_attrs == {"name"}

    def test_allow_survives_a_level_change(self) -> None:
        box = Sandbox()
        box.allow(_Widget, ["grow"])
        box.attr_level = "read_only"

        assert box.attr_table[_Widget] == {"grow"}

    def test_a_built_in_type_is_refused(self) -> None:
        with pytest.raises(ValueError, match="built-in type"):
            Sandbox().allow(str, ["format"])

    @pytest.mark.parametrize(
        "owner, names, error",
        [
            (_Widget, ["_hidden"], ValueError),
            (_Widget, ["not an id"], ValueError),
            (_Widget, ["nope"], ValueError),
            (_Widget, "grow", TypeError),
            (_Widget, [1], TypeError),
            ("widget", ["grow"], TypeError),
            (None, ["_x"], ValueError),
        ],
    )
    def test_allow_rejects_bad_input_and_changes_nothing(self, owner: object, names: object, error: type) -> None:
        box = Sandbox()
        before = dict(box.attr_table), box.unknown_attrs
        with pytest.raises(error):
            box.allow(owner, names)  # type: ignore[arg-type]

        assert (dict(box.attr_table), box.unknown_attrs) == before

    def test_a_repeated_name_is_a_no_op(self) -> None:
        box = Sandbox()
        box.allow(_Widget, ["grow"])
        table = box.attr_table
        box.allow(_Widget, ["grow"])

        assert box.attr_table is table

    def test_revoke_removes_added_names_and_drops_an_empty_key(self) -> None:
        box = Sandbox()
        box.allow(_Widget, ["grow", "size"])
        box.revoke(_Widget, ["size"])
        assert box.attr_table[_Widget] == {"grow"}
        box.revoke(_Widget, ["grow"])

        assert _Widget not in box.attr_table

    def test_revoke_without_names_clears_one_type_and_the_box(self) -> None:
        box = Sandbox()
        box.allow(_Widget, ["grow"])
        box.allow(None, ["name"])
        box.revoke(_Widget)
        box.revoke(None)

        assert _Widget not in box.attr_table and box.unknown_attrs == frozenset()

    def test_revoke_without_names_is_a_no_op_when_nothing_was_added(self) -> None:
        box = Sandbox()
        box.revoke(_Widget)
        box.revoke(None)

        assert dict(box.attr_table) == dict(STATEMENT_STRICT.attr_table)

    def test_revoke_rejects_a_never_added_name_and_a_built_in_type(self) -> None:
        box = Sandbox()
        with pytest.raises(ValueError, match="never added"):
            box.revoke(_Widget, ["grow"])
        with pytest.raises(ValueError, match="built-in type"):
            box.revoke(list)
        with pytest.raises(ValueError, match="built-in type"):
            box.revoke(list, ["append"])

    def test_an_allowed_attribute_is_usable_through_the_gate(self) -> None:
        box = Sandbox()
        gate = box.dispatch_tools[ATTR_ALIAS]
        with pytest.raises(Exception, match="on ._Widget. values"):
            gate.invoke({"obj": _Widget(), "attr_name": "grow", "args": (), "kwargs": {}})
        box.allow(_Widget, ["grow"])

        assert box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Widget(), "attr_name": "grow", "args": (), "kwargs": {}}).result == 1


class TestToDictAndSharing:
    def test_shape_and_follows_changes(self) -> None:
        box = Sandbox([add], is_codeact=True, builtin_level="file")
        box.allow(_Widget, ["size", "grow"])
        box.allow(None, ["name"])
        d = box.to_dict()

        assert list(d["tools"]) == ["add"]
        assert (d["is_codeact"], d["builtin_level"], d["attr_level"]) == (True, "file", "read_mutate")
        assert d["user_types"] == {"None": ["name"], f"{_Widget.__module__}.{_Widget.__qualname__}": ["grow", "size"]}

    def test_one_object_shared_by_two_holders_is_one_registry(self) -> None:
        box = Sandbox()
        other = box
        other.register_tool(add)

        assert "add" in box

    def test_two_sandboxes_do_not_share_settings(self) -> None:
        first, second = Sandbox(), Sandbox()
        first.attr_level = "none"
        first.allow(_Widget, ["grow"])

        assert second.attr_level == "read_mutate" and _Widget not in second.attr_table
        assert second.dispatch_tools[ATTR_ALIAS] is not first.dispatch_tools[ATTR_ALIAS]


class TestDispatchTools:
    def test_is_the_tools_plus_the_two_gates_under_their_reserved_names(self) -> None:
        box = Sandbox([add])
        tools = box.dispatch_tools

        assert set(tools) == {"add", PY_BUILTIN_ALIAS, ATTR_ALIAS}
        assert tools["add"] is box["add"]
