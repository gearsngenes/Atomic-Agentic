"""ToolBox: the tool registry a ToolAgent delegates to."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import pytest

from atomic_agentic.agents.toolbox import ToolBox
from atomic_agentic.models.agents.sandbox import STATEMENT_STRICT
from atomic_agentic.constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.exceptions import ToolDefinitionError, ToolRegistrationError
from atomic_agentic.tools import Tool

from .conftest import add, multiply


def _tool(name: str, description: str = "Adds.") -> Tool:
    return Tool(function=add, name=name, description=description)


class TestConstruction:
    def test_no_tools_is_an_empty_box(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        assert len(box) == 0 and list(box) == []
        assert isinstance(box, Mapping)

    def test_none_and_empty_list_are_both_empty(self) -> None:
        assert len(ToolBox(STATEMENT_STRICT, None)) == 0 and len(ToolBox(STATEMENT_STRICT, [])) == 0

    def test_seed_batch_registers_callables_and_tools(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add, _tool("plus")])

        assert list(box) == ["add", "plus"]

    def test_a_duplicate_name_in_the_seed_batch_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
            ToolBox(STATEMENT_STRICT, [add, add])

    @pytest.mark.parametrize("name", [PY_BUILTIN_ALIAS, ATTR_ALIAS, "len", "sorted"])
    def test_a_name_a_statement_could_never_reach_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ToolRegistrationError):
            ToolBox(STATEMENT_STRICT, [_tool(name)])

    def test_attr_call_is_a_legal_tool_name_now(self) -> None:
        assert "attr_call" in ToolBox(STATEMENT_STRICT, [_tool("attr_call")])

    @pytest.mark.parametrize("name", ["for", "while"])
    def test_a_keyword_name_cannot_even_build_a_tool(self, name: str) -> None:
        with pytest.raises(ValueError, match="keyword"):
            ToolBox(STATEMENT_STRICT, [_tool(name)])

    @pytest.mark.parametrize("name", ["state", "_x", "_hidden", "__x__"])
    def test_state_underscore_and_other_dunder_names_register(self, name: str) -> None:
        assert list(ToolBox(STATEMENT_STRICT, [_tool(name)])) == [name]

    @pytest.mark.parametrize("name", ["__attr__", "open", "input"])
    def test_a_framework_or_builtin_name_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ToolRegistrationError):
            ToolBox(STATEMENT_STRICT, [_tool(name)])

    def test_a_parameter_named_state_builds(self) -> None:
        def f(state: int) -> int:
            """Echo state."""
            return state

        tool = Tool(function=f, name="echo_state", description="Echoes.")

        assert [p.name for p in tool.parameters] == ["state"]


class TestRegistration:
    def test_an_invokable_with_no_overrides_is_stored_as_is(self) -> None:
        tool = _tool("plus")
        box = ToolBox(STATEMENT_STRICT)

        assert box.register_tool(tool) is True
        assert box["plus"] is tool

    def test_a_callable_is_wrapped_under_its_own_name(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.register_tool(multiply)

        assert isinstance(box["multiply"], Tool)

    def test_name_and_description_overrides_build_a_tool(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.register_tool(add, name="plus", description="Sums.")

        assert box["plus"].description == "Sums."

    def test_a_duplicate_raises_by_default(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        with pytest.raises(ToolRegistrationError, match="already registered"):
            box.register_tool(add)

    def test_skip_keeps_the_original_and_reports_false(self) -> None:
        original = _tool("add")
        box = ToolBox(STATEMENT_STRICT, [original])

        assert box.register_tool(_tool("add", "Other."), name_collision_policy="skip") is False
        assert box["add"] is original

    def test_replace_overwrites(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])
        replacement = _tool("add", "Other.")

        assert box.register_tool(replacement, name_collision_policy="replace") is True
        assert box["add"] is replacement

    def test_an_unknown_policy_raises(self) -> None:
        with pytest.raises(ToolRegistrationError, match="name_collision_policy"):
            ToolBox(STATEMENT_STRICT).register_tool(add, name_collision_policy="merge")  # type: ignore[arg-type]

    def test_a_duplicate_inside_one_batch_raises_whatever_the_policy(self) -> None:
        for policy in ("raise", "skip", "replace"):
            with pytest.raises(ToolRegistrationError, match="duplicate tool name"):
                ToolBox(STATEMENT_STRICT).register_tools([add, add], name_collision_policy=policy)  # type: ignore[arg-type]

    def test_skip_reports_false_when_any_item_collides_and_registers_the_rest(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        assert box.register_tools([add, multiply], name_collision_policy="skip") is False
        assert list(box) == ["add", "multiply"]

    def test_a_failing_batch_changes_nothing(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        with pytest.raises(ToolRegistrationError):
            box.register_tools([multiply, _tool("len")])
        assert list(box) == ["add"]

    def test_a_conversion_failure_surfaces_and_leaves_the_box_alone(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        with pytest.raises(ToolDefinitionError):
            box.register_tools([multiply, 123])  # type: ignore[list-item]
        assert list(box) == ["add"]


class TestMappingAndRemoval:
    def test_mapping_behaviour(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add, multiply])

        assert "add" in box and "nope" not in box
        assert len(box) == 2
        assert list(box.keys()) == ["add", "multiply"]
        assert box.get("nope") is None
        with pytest.raises(KeyError):
            box["nope"]

    def test_remove_tool_returns_true_then_false(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        assert box.remove_tool("add") is True
        assert box.remove_tool("add") is False

    def test_clear_tools_empties_the_box(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add, multiply])
        box.clear_tools()

        assert len(box) == 0


class TestRender:
    def test_an_empty_box_renders_nothing(self) -> None:
        assert ToolBox(STATEMENT_STRICT).render() == ""

    def test_each_tool_is_its_signature_then_an_indented_description_joined_by_a_rule(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [_tool("plus", "Adds two numbers."), _tool("times", "Multiplies.")])

        blocks = box.render().split("\n---\n")
        assert len(blocks) == 2
        assert blocks[0] == f'{box["plus"].signature}\n    """Adds two numbers."""'
        assert blocks[1] == f'{box["times"].signature}\n    """Multiplies."""'

    def test_the_rendered_name_is_the_bare_tool_name(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [_tool("plus")])

        assert box["plus"].signature in box.render()
        assert "." not in box["plus"].signature.split("(")[0]

    def test_single_line_description_closes_on_the_same_line(self) -> None:
        assert ToolBox._render_docstring_block("hello") == '    """hello"""'

    def test_multi_line_description_indents_continuation(self) -> None:
        assert ToolBox._render_docstring_block("first\nsecond") == '    """first\n    second\n    """'

    def test_blank_continuation_lines_are_left_bare(self) -> None:
        assert ToolBox._render_docstring_block("first\n\nthird") == '    """first\n\n    third\n    """'


@dataclasses.dataclass
class _Result:
    name: str  # a data attribute with no default: found through annotations


class TestSandboxProfileHeld:
    def test_a_new_box_returns_the_profile_it_was_given(self) -> None:
        assert ToolBox(STATEMENT_STRICT).sandbox_profile is STATEMENT_STRICT

    def test_mutators_never_change_the_shared_profile(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.revoke_builtins(["print"])
        box.allow_attrs(_Result, ["name"])

        assert "print" in STATEMENT_STRICT.builtins
        assert dict(STATEMENT_STRICT.extra_attrs) == {}
        assert box.sandbox_profile is not STATEMENT_STRICT

    def test_two_boxes_from_one_profile_do_not_share_mutations(self) -> None:
        first, second = ToolBox(STATEMENT_STRICT), ToolBox(STATEMENT_STRICT)

        first.allow_builtins(["vars"])

        assert "vars" in first.sandbox_profile.builtins
        assert "vars" not in second.sandbox_profile.builtins


class TestBuiltinMutators:
    def test_allow_adds_a_builtin_and_is_a_no_op_for_a_present_one(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.allow_builtins(["vars"])
        after_first = box.sandbox_profile
        box.allow_builtins(["vars", "len"])

        assert "vars" in after_first.builtins
        assert box.sandbox_profile == after_first

    @pytest.mark.parametrize(
        ("names", "error"),
        [(["not_a_builtin"], ValueError), (["__import__"], ValueError), ("vars", TypeError)],
    )
    def test_allow_rejects_bad_names_and_changes_nothing(self, names: object, error: type) -> None:
        box = ToolBox(STATEMENT_STRICT)

        with pytest.raises(error):
            box.allow_builtins(names)  # type: ignore[arg-type]

        assert box.sandbox_profile is STATEMENT_STRICT

    def test_revoke_removes_a_default_builtin(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.revoke_builtins(["print", "len"])

        assert not {"print", "len"} & box.sandbox_profile.builtins
        assert "abs" in box.sandbox_profile.builtins

    @pytest.mark.parametrize("name", ["vars", "not_a_builtin"])
    def test_revoke_rejects_a_name_not_currently_allowed(self, name: str) -> None:
        box = ToolBox(STATEMENT_STRICT)

        with pytest.raises(ValueError):
            box.revoke_builtins(["print", name])

        assert box.sandbox_profile is STATEMENT_STRICT

    def test_a_tool_named_like_a_revoked_builtin_is_still_rejected(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.revoke_builtins(["len"])

        with pytest.raises(ToolRegistrationError):
            box.register_tool(_tool("len"))

    def test_a_tool_named_like_an_added_builtin_is_rejected(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_builtins(["vars"])

        with pytest.raises(ToolRegistrationError):
            box.register_tool(_tool("vars"))


class TestAttrMutators:
    def test_allow_adds_a_method_a_data_attribute_and_the_unknown_box(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.allow_attrs(str, ["format"])
        box.allow_attrs(_Result, ["name"])
        box.allow_attrs(None, ["status"])

        extras = box.sandbox_profile.extra_attrs
        assert extras[str] == frozenset({"format"})
        assert extras[_Result] == frozenset({"name"})
        assert extras[None] == frozenset({"status"})

    def test_allow_does_not_record_floor_names_or_repeat_additions(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.allow_attrs(str, ["strip", "lower"])
        assert box.sandbox_profile is STATEMENT_STRICT

        box.allow_attrs(str, ["format"])
        after = box.sandbox_profile
        box.allow_attrs(str, ["format"])
        assert box.sandbox_profile == after

    @pytest.mark.parametrize(
        ("owner", "names", "error"),
        [
            (str, ["formta"], ValueError),
            (str, ["_private"], ValueError),
            (str, "format", TypeError),
            ("str", ["format"], TypeError),
        ],
    )
    def test_allow_rejects_bad_input_and_changes_nothing(self, owner: object, names: object, error: type) -> None:
        box = ToolBox(STATEMENT_STRICT)

        with pytest.raises(error):
            box.allow_attrs(owner, names)  # type: ignore[arg-type]

        assert box.sandbox_profile is STATEMENT_STRICT

    def test_revoke_removes_added_names_and_drops_an_empty_key(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(str, ["format", "zfill"])

        box.revoke_attrs(str, ["format"])
        assert box.sandbox_profile.extra_attrs[str] == frozenset({"zfill"})

        box.revoke_attrs(str, ["zfill"])
        assert str not in box.sandbox_profile.extra_attrs

    def test_revoke_without_names_clears_that_types_additions(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(str, ["format", "zfill"])
        box.allow_attrs(_Result, ["name"])

        box.revoke_attrs(str)

        assert set(box.sandbox_profile.extra_attrs) == {_Result}

    def test_revoke_without_names_is_a_no_op_when_nothing_was_added(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.revoke_attrs(str)

        assert box.sandbox_profile is STATEMENT_STRICT

    def test_revoke_rejects_a_floor_name_and_a_never_added_name(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        box.allow_attrs(str, ["format"])
        before = box.sandbox_profile

        with pytest.raises(ValueError, match="floor"):
            box.revoke_attrs(str, ["strip"])
        with pytest.raises(ValueError, match="never added"):
            box.revoke_attrs(str, ["zfill"])

        assert box.sandbox_profile == before

    def test_the_floor_stays_unrevocable_even_when_the_profile_repeats_it(self) -> None:
        profile = dataclasses.replace(STATEMENT_STRICT, extra_attrs={str: ["strip", "format"]})
        box = ToolBox(profile)

        with pytest.raises(ValueError, match="floor"):
            box.revoke_attrs(str, ["strip"])

        box.revoke_attrs(str)  # removes only the real addition
        assert box.sandbox_profile.extra_attrs[str] == frozenset({"strip"})


class TestToolBoxToDict:
    def test_has_the_tools_by_name_and_the_profile(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add, _tool("plus")])

        d = box.to_dict()

        assert set(d) == {"tools", "sandbox_profile"}
        assert set(d["tools"]) == {"add", "plus"}
        assert d["sandbox_profile"] == STATEMENT_STRICT.to_dict()

    def test_follows_a_mutation(self) -> None:
        box = ToolBox(STATEMENT_STRICT)

        box.allow_attrs(str, ["format"])

        assert box.to_dict()["sandbox_profile"]["extra_attrs"] == {"str": ["format"]}


class TestDispatchTools:
    def test_is_the_tools_plus_the_two_gates_under_their_reserved_names(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [add])

        tools = box.dispatch_tools

        assert set(tools) == {"add", PY_BUILTIN_ALIAS, ATTR_ALIAS}
        assert tools["add"] is box["add"]
        assert tools[PY_BUILTIN_ALIAS].name == PY_BUILTIN_ALIAS
        assert tools[ATTR_ALIAS].name == ATTR_ALIAS
        assert set(box) == {"add"}  # the gates are never registered tools

    def test_the_gates_are_stable_until_the_profile_is_swapped(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        first = box.dispatch_tools

        assert box.dispatch_tools[ATTR_ALIAS] is first[ATTR_ALIAS]
        assert box.dispatch_tools[PY_BUILTIN_ALIAS] is first[PY_BUILTIN_ALIAS]

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda box: box.allow_builtins(["vars"]),
            lambda box: box.revoke_builtins(["len"]),
            lambda box: box.allow_attrs(str, ["zfill"]),
            lambda box: (box.allow_attrs(str, ["zfill"]), box.revoke_attrs(str)),
        ],
    )
    def test_every_mutator_rebuilds_both_gates(self, mutate) -> None:
        box = ToolBox(STATEMENT_STRICT)
        before = box.dispatch_tools

        mutate(box)

        after = box.dispatch_tools
        assert after[PY_BUILTIN_ALIAS] is not before[PY_BUILTIN_ALIAS]
        assert after[ATTR_ALIAS] is not before[ATTR_ALIAS]

    def test_a_failed_mutator_leaves_the_gates_alone(self) -> None:
        box = ToolBox(STATEMENT_STRICT)
        before = box.dispatch_tools

        with pytest.raises(ValueError):
            box.revoke_builtins(["not_allowed"])

        assert box.dispatch_tools[ATTR_ALIAS] is before[ATTR_ALIAS]

    def test_two_boxes_have_their_own_gates(self) -> None:
        first, second = ToolBox(STATEMENT_STRICT), ToolBox(STATEMENT_STRICT)

        assert first.dispatch_tools[ATTR_ALIAS] is not second.dispatch_tools[ATTR_ALIAS]


class TestAttrGateReadFollowsTheProfile:
    def test_an_added_data_attribute_is_readable_and_a_revoked_one_is_refused(self) -> None:
        class _Cfg:
            level = 2

        box = ToolBox(STATEMENT_STRICT)
        before = box.dispatch_tools[ATTR_ALIAS]
        with pytest.raises(Exception, match="not in the currently available sandbox"):
            before.invoke({"obj": _Cfg(), "attr_name": "level"})

        box.allow_attrs(_Cfg, ["level"])
        assert box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Cfg(), "attr_name": "level"}).result == 2

        box.revoke_attrs(_Cfg)
        with pytest.raises(Exception, match="not in the currently available sandbox"):
            box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Cfg(), "attr_name": "level"})
