"""Sandbox: the tools, levels and user types that bound a script."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import inspect
import math
import os
import traceback
from collections.abc import Mapping

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from atomic_agentic.constants.sandbox import (
    INSTANCE_LEVELS,
    MEMBER_LEVELS,
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    FILE_TYPES,
    NEVER_ALLOWED_BUILTINS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
)
from atomic_agentic.exceptions import ScriptContainmentError, ScriptTimeoutError
from atomic_agentic.models.agents.sandbox import ImportClause
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.tools import Tool
from atomic_agentic.utils.codeact import resolve_import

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
        with pytest.raises(ValueError, match="duplicate tool name"):
            Sandbox([add, add])

    @pytest.mark.parametrize("name", [PY_BUILTIN_ALIAS, ATTR_ALIAS, "len", "sorted"])
    def test_a_name_a_statement_could_never_reach_raises_at_seed(self, name: str) -> None:
        with pytest.raises(ValueError):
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
        with pytest.raises(ValueError):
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

        with pytest.raises(ValueError, match="already registered"):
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
        with pytest.raises(ValueError, match="name_collision_policy"):
            Sandbox().register_tool(add, name_collision_policy="merge")  # type: ignore[arg-type]

    def test_a_duplicate_inside_one_batch_raises_whatever_the_policy(self) -> None:
        for policy in ("raise", "skip", "replace"):
            with pytest.raises(ValueError, match="duplicate tool name"):
                Sandbox().register_tools([add, add], name_collision_policy=policy)  # type: ignore[arg-type]

    def test_skip_reports_false_when_any_item_collides_and_registers_the_rest(self) -> None:
        box = Sandbox([add])

        assert box.register_tools([add, multiply], name_collision_policy="skip") is False
        assert list(box) == ["add", "multiply"]

    def test_a_failing_batch_changes_nothing(self) -> None:
        box = Sandbox([add])

        with pytest.raises(ValueError):
            box.register_tools([multiply, _tool("len")])
        assert list(box) == ["add"]

    def test_a_conversion_failure_surfaces_and_leaves_the_box_alone(self) -> None:
        box = Sandbox([add])

        with pytest.raises(TypeError):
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

        assert (box.is_codeact, box.builtin_level, box.member_level) == (False, "standard", "read_mutate")

    def test_is_codeact_is_read_only_and_must_be_a_bool(self) -> None:
        with pytest.raises(AttributeError):
            Sandbox().is_codeact = True  # type: ignore[misc]
        with pytest.raises(TypeError, match="bool"):
            Sandbox(is_codeact=1)  # type: ignore[arg-type]

    @pytest.mark.parametrize("kwargs", [{"builtin_level": "high"}, {"member_level": "write"}])
    def test_an_unknown_level_raises_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            Sandbox(**kwargs)

    @pytest.mark.parametrize("kwargs", [{"builtin_level": 1}, {"member_level": None}])
    def test_a_non_str_level_raises_type_error(self, kwargs: dict) -> None:
        with pytest.raises(TypeError, match="must be a str"):
            Sandbox(**kwargs)

    def test_the_levels_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            Sandbox([], True)  # type: ignore[misc]


class TestBuiltinLevels:
    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_none_is_empty_and_each_rung_holds_the_one_below(self, is_codeact: bool) -> None:
        table = CODE_BUILTINS if is_codeact else STATEMENT_BUILTINS

        assert table["none"] == frozenset()
        assert table["none"] < table["standard"] < table["file"]
        assert {"open"} <= table["file"] - table["standard"]
        if not is_codeact:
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

    def test_a_code_sandbox_adds_the_exceptions_and_the_decorators(self) -> None:
        assert {"Exception", "ValueError", "UserWarning", "ExceptionGroup", "classmethod", "property",
                "staticmethod"} <= Sandbox(is_codeact=True).builtins
        assert not {"Exception", "ValueError", "property"} & Sandbox().builtins

    @pytest.mark.parametrize("level", ["standard", "file"])
    def test_no_level_holds_a_class_that_is_not_an_exception_subclass(self, level: str) -> None:
        names = Sandbox(is_codeact=True, builtin_level=level).builtins

        assert not names & {"BaseException", "BaseExceptionGroup", "GeneratorExit", "KeyboardInterrupt", "SystemExit"}

    def test_the_os_error_family_joins_only_at_the_file_level(self) -> None:
        family = {"OSError", "FileNotFoundError", "PermissionError"}

        assert not family & Sandbox(is_codeact=True).builtins
        assert family <= Sandbox(is_codeact=True, builtin_level="file").builtins

    def test_exception_attributes_follow_the_attribute_level(self) -> None:
        full = Sandbox(is_codeact=True).attr_rules
        read = Sandbox(is_codeact=True, member_level="read_only").attr_rules

        assert full[BaseException] == {"args", "add_note"} and read[BaseException] == {"args"}
        assert full[ExceptionGroup] >= {"exceptions", "split"} and full[StopIteration] == {"value"}
        assert BaseException not in Sandbox().attr_rules
        assert OSError not in full

    def test_the_os_error_attributes_come_with_the_file_level_for_codeact_only(self) -> None:
        code = Sandbox(is_codeact=True, builtin_level="file").attr_rules
        statement = Sandbox(builtin_level="file").attr_rules

        assert code[OSError] == {"errno", "strerror", "filename", "filename2"}
        assert OSError not in statement
        assert OSError not in Sandbox(is_codeact=True, builtin_level="file", member_level="none").attr_rules


class TestMemberLevels:
    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_none_has_no_entry_and_read_mutate_is_the_full_table(self, is_codeact: bool) -> None:
        tables = CODE_ATTRS if is_codeact else STATEMENT_ATTRS

        assert dict(Sandbox(is_codeact=is_codeact, member_level="none").attr_rules) == {}
        assert dict(Sandbox(is_codeact=is_codeact).attr_rules) == tables["read_mutate"]

    @pytest.mark.parametrize("is_codeact", [False, True])
    def test_read_only_drops_exactly_the_mutating_names(self, is_codeact: bool) -> None:
        table = Sandbox(is_codeact=is_codeact, member_level="read_only").attr_rules
        full = Sandbox(is_codeact=is_codeact).attr_rules

        assert table[list] == {"copy", "count", "index"}
        assert table[dict] == {"copy", "get", "items", "keys", "values"}
        assert table[list] == full[list] - {"append", "extend", "insert", "pop", "remove", "reverse", "sort"}

    def test_property_extras_are_codeact_only_and_absent_at_none(self) -> None:
        assert Sandbox(is_codeact=True).attr_rules[property] == {"setter", "deleter"}
        assert Sandbox(is_codeact=True, member_level="read_only").attr_rules[property] == {"setter", "deleter"}
        assert property not in Sandbox(is_codeact=True, member_level="none").attr_rules
        assert property not in Sandbox().attr_rules


class TestFileLevel:
    def test_the_file_rung_adds_the_file_classes_and_lowering_it_removes_them(self) -> None:
        box = Sandbox(builtin_level="file")

        assert all(t in box.attr_rules for t in FILE_TYPES)
        box.builtin_level = "standard"
        assert not any(t in box.attr_rules for t in FILE_TYPES)

    def test_read_names_at_read_only_and_write_names_at_read_mutate(self) -> None:
        import io

        read_only = Sandbox(builtin_level="file", member_level="read_only").attr_rules[io.TextIOWrapper]
        mutate = Sandbox(builtin_level="file").attr_rules[io.TextIOWrapper]

        assert "read" in read_only and "write" not in read_only
        assert {"read", "write", "truncate"} <= mutate

    def test_nothing_is_added_at_member_level_none(self) -> None:
        assert dict(Sandbox(builtin_level="file", member_level="none").attr_rules) == {}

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

    def test_a_member_level_change_updates_the_surfaces_and_the_gate(self) -> None:
        box = Sandbox()
        box.member_level = "read_only"

        gate = box.dispatch_tools[ATTR_ALIAS]
        assert gate.invoke({"obj": [1], "attr_name": "count", "args": (1,), "kwargs": {}}).result == 1
        with pytest.raises(Exception, match="list.append"):
            gate.invoke({"obj": [1], "attr_name": "append", "args": (2,), "kwargs": {}})

    def test_an_earlier_gate_keeps_the_old_tables(self) -> None:
        box = Sandbox()
        old = box.dispatch_tools[ATTR_ALIAS]
        box.member_level = "none"

        assert old.invoke({"obj": [1], "attr_name": "count", "args": (1,), "kwargs": {}}).result == 1
        assert box.dispatch_tools[ATTR_ALIAS] is not old

    def test_an_invalid_value_changes_nothing(self) -> None:
        box = Sandbox()
        with pytest.raises(ValueError):
            box.builtin_level = "bogus"
        with pytest.raises(TypeError):
            box.member_level = 3  # type: ignore[assignment]

        assert (box.builtin_level, box.member_level) == ("standard", "read_mutate")
        assert box.builtins == STATEMENT_BUILTINS["standard"]


def _allowed(box: Sandbox) -> dict:
    """``to_dict``'s ``allowed`` entries keyed by the class that was declared."""
    shown = box.to_dict()["allowed"]
    keys = {
        owner: owner.__qualname__ if owner.__module__ == "builtins" else f"{owner.__module__}.{owner.__qualname__}"
        for owner in box.attr_rules
    }
    return {owner: shown[key] for owner, key in keys.items() if key in shown}


class TestAllowLists:
    def test_an_accept_list_adds_names_for_a_type(self) -> None:
        box = Sandbox()
        box.allow(_Widget, accept=["grow", "size"])
        box.allow(_Box, accept=["label"])

        assert box.attr_rules[_Widget].known == {"grow", "size"}
        assert box.attr_rules[_Box].known == {"label"}
        assert {"grow", "size", "label"} <= box.attr_names
        assert _allowed(box)[_Widget] == {"accept": ["grow", "size"]} and set(_allowed(box)) == {_Widget, _Box}

    def test_a_reject_list_allows_every_public_name_but_those(self) -> None:
        box = Sandbox()
        box.allow(_Widget, reject=["grow"])

        rule = box.attr_rules[_Widget]
        assert "size" in rule and "grow" not in rule and "_x" not in rule
        assert rule.known == {"size"}
        assert _allowed(box)[_Widget] == {"reject": ["grow"]}

    def test_neither_list_allows_every_public_name_including_inherited_ones(self) -> None:
        class _Child(_Widget):
            extra = 1

        box = Sandbox()
        box.allow(_Child)

        rule = box.attr_rules[_Child]
        assert "grow" in rule and "extra" in rule and "anything_else" in rule and "_x" not in rule
        assert {"grow", "extra", "size"} <= rule.known
        assert _allowed(box)[_Child] == {"all": True}

    def test_the_lists_apply_at_every_level(self) -> None:
        box = Sandbox(builtin_level="none", member_level="none")
        box.allow(_Widget, accept=["grow"])

        assert set(box.attr_rules) == {_Widget} and box.attr_rules[_Widget].known == {"grow"}

    def test_allow_survives_a_level_change(self) -> None:
        box = Sandbox()
        box.allow(_Widget, accept=["grow"])
        box.member_level = "read_only"

        assert box.attr_rules[_Widget].known == {"grow"}

    def test_a_builtin_accept_list_adds_to_the_level_and_a_revoke_takes_it_back(self) -> None:
        box = Sandbox(member_level="none")
        box.allow(str, accept=["zfill"])

        assert box.attr_rules[str] == {"zfill"} and "zfill" in box.attr_rules[str]
        box.member_level = "read_only"
        assert "zfill" in box.attr_rules[str] and "strip" in box.attr_rules[str]
        box.revoke(str)
        assert "zfill" not in box.attr_rules[str]

    @pytest.mark.parametrize("name", ["format", "format_map"])
    def test_a_builtin_accept_list_refuses_the_format_methods(self, name: str) -> None:
        with pytest.raises(ValueError, match="format string"):
            Sandbox().allow(str, accept=[name])

    @pytest.mark.parametrize(
        "owner, kwargs, error, match",
        [
            (str, {"reject": ["zfill"]}, ValueError, "accept list only"),
            (str, {}, ValueError, "accept list only"),
            (None, {"accept": ["x"]}, TypeError, "type, got NoneType"),
            (object, {"accept": ["x"]}, ValueError, "would open every type"),
            (_Widget, {"accept": ["grow"], "reject": ["size"]}, ValueError, "not both"),
            (_Widget, {"accept": []}, ValueError, "empty"),
            (_Widget, {"reject": []}, ValueError, "empty"),
            (_Widget, {"accept": ["_hidden"]}, ValueError, "never be allowed"),
            (_Widget, {"accept": ["not an id"]}, ValueError, None),
            (_Widget, {"accept": ["nope"]}, ValueError, "no attribute"),
            (_Widget, {"reject": ["nope"]}, ValueError, "no attribute"),
            (_Widget, {"accept": "grow"}, TypeError, "bare"),
            (_Widget, {"accept": [1]}, TypeError, None),
            ("widget", {"accept": ["grow"]}, TypeError, "must be a type"),
            (str, {"accept": ["nope"]}, ValueError, "no attribute"),
        ],
    )
    def test_allow_rejects_bad_input_and_changes_nothing(self, owner, kwargs, error, match) -> None:
        box = Sandbox()
        before = dict(box.attr_rules), box.attr_names
        with pytest.raises(error, match=match):
            box.allow(owner, **kwargs)

        assert (dict(box.attr_rules), box.attr_names) == before and not _allowed(box)

    def test_the_same_declaration_again_changes_nothing_and_another_replaces_it(self) -> None:
        box = Sandbox()
        box.allow(_Widget, accept=["grow"])
        table = box.attr_rules
        box.allow(_Widget, accept=["grow"])
        assert box.attr_rules is table

        box.allow(_Widget, reject=["grow"])
        assert _allowed(box)[_Widget] == {"reject": ["grow"]} and "grow" not in box.attr_rules[_Widget]

    def test_revoke_removes_a_declaration_and_an_unknown_one_raises(self) -> None:
        box = Sandbox()
        box.allow(_Widget, accept=["grow"])
        box.revoke(_Widget)

        assert _Widget not in box.attr_rules and "grow" not in box.attr_names and not _allowed(box)
        with pytest.raises(KeyError):
            box.revoke(_Widget)
        with pytest.raises(KeyError):
            box.revoke(list)

    def test_a_keyword_name_is_refused_and_a_name_is_stored_nfkc_normalized(self) -> None:
        class _Ligature:
            file = 1

        box = Sandbox()
        with pytest.raises(ValueError, match="keyword"):
            box.allow(_Ligature, accept=["class"])
        box.allow(_Ligature, accept=["\ufb01le"])  # the "fi" ligature normalizes to "file"

        assert box.attr_rules[_Ligature].known == {"file"}

    def test_a_defined_class_and_an_allowed_class_exclude_each_other(self) -> None:
        box = _code_box()
        box.define(Ledger)
        with pytest.raises(ValueError, match="define"):
            box.allow(Ledger)
        box.undefine("Ledger")
        box.allow(Ledger, accept=["add"])
        with pytest.raises(ValueError, match="allow"):
            box.define(Ledger)

    def test_an_allowed_attribute_is_usable_through_the_gate(self) -> None:
        box = Sandbox()
        gate = box.dispatch_tools[ATTR_ALIAS]
        with pytest.raises(Exception, match="on ._Widget. values"):
            gate.invoke({"obj": _Widget(), "attr_name": "grow", "args": (), "kwargs": {}})
        box.allow(_Widget, accept=["grow"])

        assert box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Widget(), "attr_name": "grow", "args": (), "kwargs": {}}).result == 1

    def test_allow_none_is_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="must be a type"):
            Sandbox().allow(None, accept=["name"])
        with pytest.raises(KeyError):
            Sandbox().revoke(None)  # type: ignore[arg-type]

    def test_a_value_of_an_unlisted_type_is_refused_whatever_the_name(self) -> None:
        box = Sandbox()
        gate = box.dispatch_tools[ATTR_ALIAS]

        with pytest.raises(Exception, match="on ._Widget. values"):
            gate.invoke({"obj": _Widget(), "attr_name": "strip", "args": (), "kwargs": {}})


class TestDerivedViews:
    def test_attr_names_is_every_name_some_type_lists(self) -> None:
        box = Sandbox()
        assert {"strip", "append", "get"} <= box.attr_names and "grow" not in box.attr_names

        box.allow(_Widget, accept=["grow"])
        assert "grow" in box.attr_names
        box.revoke(_Widget)
        assert "grow" not in box.attr_names

    def test_define_and_undefine_leave_the_statement_gates_alone(self) -> None:
        box = _code_box()
        gate = box.dispatch_tools[ATTR_ALIAS]

        box.define(Ledger)
        box.undefine("Ledger")

        assert box.dispatch_tools[ATTR_ALIAS] is gate
        box.member_level = "read_only"
        assert box.dispatch_tools[ATTR_ALIAS] is not gate


class TestToDictAndSharing:
    def test_shape_and_follows_changes(self) -> None:
        box = Sandbox([add], is_codeact=True, builtin_level="file")
        box.allow(_Widget, accept=["size", "grow"])
        box.allow(_Box, reject=["label"])
        d = box.to_dict()

        assert list(d["tools"]) == ["add"]
        assert (d["is_codeact"], d["builtin_level"], d["member_level"]) == (True, "file", "read_mutate")
        assert d["allowed"] == {
            f"{_Widget.__module__}.{_Widget.__qualname__}": {"accept": ["grow", "size"]},
            f"{_Box.__module__}.{_Box.__qualname__}": {"reject": ["label"]},
        }
        assert d["imports"] == []

    def test_one_object_shared_by_two_holders_is_one_registry(self) -> None:
        box = Sandbox()
        other = box
        other.register_tool(add)

        assert "add" in box

    def test_two_sandboxes_do_not_share_settings(self) -> None:
        first, second = Sandbox(), Sandbox()
        first.member_level = "none"
        first.allow(_Widget, accept=["grow"])

        assert second.member_level == "read_mutate" and _Widget not in second.attr_rules
        assert second.dispatch_tools[ATTR_ALIAS] is not first.dispatch_tools[ATTR_ALIAS]


class TestDispatchTools:
    def test_is_the_tools_plus_the_two_gates_under_their_reserved_names(self) -> None:
        box = Sandbox([add])
        tools = box.dispatch_tools

        assert set(tools) == {"add", PY_BUILTIN_ALIAS, ATTR_ALIAS}
        assert tools["add"] is box["add"]


class TestGatesFollowTheSettings:
    def test_an_allowed_data_attribute_is_readable_and_a_revoked_one_is_refused(self) -> None:
        class _Cfg:
            level = 2

        box = Sandbox()
        with pytest.raises(Exception, match="not in the currently available sandbox"):
            box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Cfg(), "attr_name": "level"})

        box.allow(_Cfg, accept=["level"])
        assert box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Cfg(), "attr_name": "level"}).result == 2

        box.revoke(_Cfg)
        with pytest.raises(Exception, match="not in the currently available sandbox"):
            box.dispatch_tools[ATTR_ALIAS].invoke({"obj": _Cfg(), "attr_name": "level"})

    def test_the_gates_are_stable_until_a_setting_changes(self) -> None:
        box = Sandbox()
        first = box.dispatch_tools

        assert box.dispatch_tools[ATTR_ALIAS] is first[ATTR_ALIAS]
        assert box.dispatch_tools[PY_BUILTIN_ALIAS] is first[PY_BUILTIN_ALIAS]
        box.builtin_level = "none"
        assert box.dispatch_tools[PY_BUILTIN_ALIAS] is not first[PY_BUILTIN_ALIAS]
        assert box.dispatch_tools[ATTR_ALIAS] is not first[ATTR_ALIAS]

    @pytest.mark.parametrize(
        "change",
        [
            lambda b: setattr(b, "builtin_level", "file"),
            lambda b: setattr(b, "member_level", "read_only"),
            lambda b: b.allow(_Widget, accept=["grow"]),
        ],
    )
    def test_every_change_rebuilds_both_gates(self, change) -> None:
        box = Sandbox()
        before = box.dispatch_tools
        change(box)
        after = box.dispatch_tools

        assert after[PY_BUILTIN_ALIAS] is not before[PY_BUILTIN_ALIAS]
        assert after[ATTR_ALIAS] is not before[ATTR_ALIAS]

    def test_a_failed_change_leaves_the_gates_alone(self) -> None:
        box = Sandbox()
        before = box.dispatch_tools
        with pytest.raises(ValueError):
            box.allow(_Widget, accept=["nope"])
        with pytest.raises(ValueError):
            box.builtin_level = "bogus"

        assert box.dispatch_tools[ATTR_ALIAS] is before[ATTR_ALIAS]
        assert box.dispatch_tools[PY_BUILTIN_ALIAS] is before[PY_BUILTIN_ALIAS]


def _code_box(*tools) -> Sandbox:
    return Sandbox(list(tools) or [add], is_codeact=True)


class TestVet:
    def test_a_clean_script_has_no_issues(self) -> None:
        assert _code_box().vet("x = add(1, 2)") == []

    @pytest.mark.parametrize(
        ("script", "message"),
        [
            ("x = nope", "name 'nope' is not defined"),
            ("import os", "Import syntax is not available"),
            ("x = 'a'.format", "attribute 'format'"),
            ("__attr__ = 1", "reserved by the framework"),
        ],
    )
    def test_each_kind_of_problem_is_one_line_prefixed_issue(self, script: str, message: str) -> None:
        issues = _code_box().vet(script)

        assert len(issues) == 1 and issues[0].startswith("line 1: ") and message in issues[0]

    @pytest.mark.parametrize("context", [{"x": 1}, ["x"], (name for name in ["x"])])
    def test_context_is_any_iterable_of_names(self, context) -> None:
        assert _code_box().vet("y = x", context) == []

    def test_a_name_missing_from_the_context_is_an_issue(self) -> None:
        assert _code_box().vet("y = x") == ["line 1: name 'x' is not defined."]

    def test_a_statement_sandbox_reads_readonly_flags_from_a_context_mapping(self) -> None:
        class _Fixed:
            readonly = True

        class _Free:
            readonly = False

        box = Sandbox([add])
        context = {"fixed": _Fixed(), "free": _Free(), "plain": 3}

        assert box.vet("free = 1\nplain = 2", context) == []
        assert box.vet("fixed = 1", context) == ["line 1: cannot assign to 'fixed': it is a readonly variable."]
        assert box.vet("fixed = 1", ["fixed"]) == []

    def test_the_two_sandbox_kinds_use_their_own_grammar(self) -> None:
        script = "if True:\n    x = 1"

        assert _code_box().vet(script) == []
        assert "if statements are not available" in Sandbox([add]).vet(script)[0]
        with pytest.raises(ValueError, match="if statements"):
            Sandbox([add]).run(script)

    def test_arguments_are_checked(self) -> None:
        box = _code_box()

        with pytest.raises(TypeError, match="script must be a str"):
            box.vet(1)
        with pytest.raises(TypeError, match="not a bare str"):
            box.vet("y = x", "x")

    def test_it_runs_nothing(self) -> None:
        calls: list[int] = []

        def probe(n: int) -> int:
            """Counts calls."""
            calls.append(n)
            return n

        assert _code_box(probe).vet("x = probe(1)") == []
        assert calls == []

    def test_a_script_too_deep_to_gate_is_an_issue(self) -> None:
        issues = _code_box().vet("x = " + "+".join(["1"] * 800))

        assert len(issues) == 1 and "nested too deeply" in issues[0]


class TestRun:
    def test_a_script_runs_and_its_variables_come_back(self) -> None:
        namespace, attempt = _code_box().run("print('hi')\nx = add(1, 2)")

        assert namespace["x"] == 3
        assert isinstance(attempt, ScriptAttempt)
        assert attempt.source == "print('hi')\nx = add(1, 2)"
        assert attempt.error is None and attempt.error_line is None
        assert attempt.stdout == "hi\n"

    def test_context_values_are_shared(self) -> None:
        data = [1]

        namespace, _ = _code_box().run("data.append(2)", {"data": data})

        assert namespace["data"] is data and data == [1, 2]

    def test_rebinding_a_context_name_leaves_the_callers_mapping_alone(self) -> None:
        context = {"x": 1}

        namespace, _ = _code_box().run("x = 2", context)

        assert namespace["x"] == 2 and context == {"x": 1}

    def test_trace_records_the_tool_calls(self) -> None:
        _, traced = _code_box().run("x = add(1, 2)\ny = add(x, 3)", trace=True)
        _, untraced = _code_box().run("x = add(1, 2)")

        assert [step.tool for step in traced.calls] == ["add", "add"]
        assert untraced.calls == ()

    def test_a_script_with_problems_raises_and_runs_nothing(self) -> None:
        calls: list[int] = []

        def probe(n: int) -> int:
            """Counts calls."""
            calls.append(n)
            return n

        with pytest.raises(ValueError, match="line 2: name 'nope' is not defined"):
            _code_box(probe).run("x = probe(1)\ny = nope")

        assert calls == []

    def test_a_failed_run_returns_what_bound_before_the_error(self) -> None:
        namespace, attempt = _code_box().run("print('before')\nx = 1\nraise ValueError('boom')")

        assert namespace["x"] == 1
        assert isinstance(attempt.error, ValueError) and str(attempt.error) == "boom"
        assert attempt.error_line == 3 and attempt.stdout == "before\n"

    def test_a_deadline_is_the_attempt_error(self) -> None:
        namespace, attempt = _code_box().run("while True:\n    pass", timeout=0.2)

        assert isinstance(attempt.error, ScriptTimeoutError)

    def test_stdout_is_capped(self) -> None:
        _, attempt = _code_box().run("print('abcdefghij')", stdout_limit=4)

        assert attempt.stdout == "abcd"

    def test_a_successful_namespace_stays_alive_for_what_it_defined(self) -> None:
        namespace, _ = _code_box().run(
            "class Counter:\n    def __init__(self):\n        self.n = 0\n    def bump(self):\n        self.n += 1\n        return self.n\n"
            "def later():\n    return add(2, 3)"
        )

        assert namespace["Counter"]().bump() == 1
        assert namespace["later"]() == 5

    def test_a_function_from_a_traced_run_still_works_after_it(self) -> None:
        namespace, attempt = _code_box().run("def later():\n    return add(2, 3)", trace=True)

        assert namespace["later"]() == 5 and attempt.calls == ()

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            ({"timeout": 0}, ValueError, "timeout"),
            ({"timeout": -1}, ValueError, "timeout"),
            ({"timeout": "x"}, TypeError, "timeout"),
            ({"timeout": True}, TypeError, "timeout"),
            ({"stdout_limit": -1}, ValueError, "stdout_limit"),
            ({"stdout_limit": 1.5}, TypeError, "stdout_limit"),
            ({"trace": "yes"}, TypeError, "trace"),
            ({"context": [("x", 1)]}, TypeError, "context"),
        ],
    )
    def test_arguments_are_checked(self, kwargs: dict, error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=f"Sandbox.run: .*{message}"):
            _code_box().run("x = 1", **kwargs)

    def test_a_non_str_script_is_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="script must be a str"):
            _code_box().run(1)

    def test_a_statement_sandbox_can_run_a_plain_script_too(self) -> None:
        namespace, attempt = Sandbox([add]).run("x = add(1, 2)")

        assert namespace["x"] == 3 and attempt.error is None


class _Shelf:
    """A class a test defines in the sandbox."""

    def __init__(self) -> None:
        self.items = []

    def put(self, item) -> None:
        self.items.append(item)


class TestInstanceLevel:
    def test_the_default_is_forget_and_the_constructor_takes_each_level(self) -> None:
        assert Sandbox().instance_level == "forget"
        for level in INSTANCE_LEVELS:
            assert Sandbox(is_codeact=True, instance_level=level).instance_level == level

    def test_the_setter_validates(self) -> None:
        box = Sandbox(is_codeact=True)
        with pytest.raises(ValueError, match="instance_level must be one of"):
            box.instance_level = "keep"
        with pytest.raises(TypeError, match="instance_level must be a str"):
            box.instance_level = 1
        assert box.instance_level == "forget"

    @pytest.mark.parametrize("level", ["remember", "retain"])
    def test_a_statement_sandbox_takes_forget_only(self, level: str) -> None:
        with pytest.raises(ValueError, match="CodeAct sandbox"):
            Sandbox(instance_level=level)
        box = Sandbox()
        with pytest.raises(ValueError, match="CodeAct sandbox"):
            box.instance_level = level
        box.instance_level = "forget"

    def test_to_dict_reports_the_level(self) -> None:
        assert Sandbox(is_codeact=True, instance_level="retain").to_dict()["instance_level"] == "retain"

    @pytest.mark.parametrize(
        "script",
        [
            "class Box:\n    pass\nbox = Box()",
            "class Box:\n    pass\n__result__ = Box()",
            "class Box:\n    pass\nitems = [Box()]",
            "class Box:\n    pass\nitems = {'k': (1, Box())}",
            "class Box:\n    pass\nitems = {1: {2: [Box()]}}",
            "class Box:\n    pass\nitems = {Box()}",
            "class Box:\n    pass\nitems = frozenset([Box()])",
            "class Box:\n    pass\nclass Sub(Box):\n    pass\nsub = Sub()",
        ],
    )
    def test_forget_fails_a_run_that_ends_holding_an_instance(self, script: str) -> None:
        namespace, attempt = _code_box().run(script)

        assert isinstance(attempt.error, ScriptContainmentError)
        assert "instance_level='forget'" in str(attempt.error) and "Box" in str(attempt.error).replace("Sub", "Box")
        assert attempt.status == "failed" and attempt.error_line is None
        assert "Box" in namespace  # the namespace is returned as it stood, the refused instance's class included

    def test_the_message_names_the_variable_and_the_class(self) -> None:
        _, attempt = _code_box().run("class Box:\n    pass\nmine = [Box()]")

        assert "variable 'mine'" in str(attempt.error) and "instance of Box" in str(attempt.error)

    def test_an_instance_inside_a_defined_instance_is_found_without_running_script_code(self) -> None:
        box = _code_box()
        box.define(_Shelf)
        _, attempt = box.run("class Box:\n    pass\nshelf = _Shelf()\nshelf.put(Box())")

        assert isinstance(attempt.error, ScriptContainmentError) and "variable 'shelf'" in str(attempt.error)

    @pytest.mark.parametrize(
        "script",
        [
            "x = 1\nitems = [1, 'a', (2, 3)]\n__result__ = items",
            "class Box:\n    pass\nkind = Box",
            "def helper():\n    return 1",
            "shelf = _Shelf()\nshelf.put([1, 2])\n__result__ = shelf",
        ],
    )
    def test_forget_passes_plain_data_classes_functions_and_defined_instances(self, script: str) -> None:
        box = _code_box()
        box.define(_Shelf)

        _, attempt = box.run(script)

        assert attempt.error is None

    def test_remember_saves_the_instance_without_defining_its_class(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="remember")
        namespace, attempt = box.run("class Box:\n    def __init__(self):\n        self.n = 4\nbox = Box()")

        assert attempt.error is None and namespace["box"].n == 4
        assert box.defined == {}
        with pytest.raises(ValueError, match="n"):
            box.run("__result__ = box.n", {"box": namespace["box"]})

    def test_retain_turns_the_class_and_its_script_bases_into_defined_classes(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        namespace, attempt = box.run(
            "class Base:\n    def twice(self):\n        return self.n * 2\n"
            "class Box(Base):\n    def __init__(self):\n        self.n = 4\nbox = Box()"
        )

        assert attempt.error is None and set(box.defined) == {"Base", "Box"}
        assert box.defined["Box"].source == "class Box(Base):\n    def __init__(self):\n        self.n = 4"
        assert {"twice", "n"} <= box.defined["Box"].attrs | box.defined["Base"].attrs
        assert "class Box(Base):" in box.render() and "# DEFINED CLASSES" in box.render()
        later, attempt = box.run("__result__ = box.twice() + box.n", {"box": namespace["box"]})
        assert attempt.error is None and later["__result__"] == 12

    def test_a_retained_class_can_be_used_by_name_and_removed_like_any_defined_class(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        box.run("class Box:\n    def __init__(self):\n        self.n = 4\nbox = Box()")

        later, attempt = box.run("__result__ = Box().n")
        assert attempt.error is None and later["__result__"] == 4
        box.undefine("Box")
        assert box.defined == {}

    def test_a_retained_instance_in_a_later_run_is_not_a_script_instance(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        namespace, _ = box.run("class Box:\n    pass\nbox = Box()")

        _, attempt = box.run("__result__ = box", {"box": namespace["box"]})

        assert attempt.error is None

    def test_a_class_without_a_top_level_statement_cannot_be_retained(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        _, attempt = box.run("def make():\n    class Inner:\n        pass\n    return Inner()\nitem = make()")

        assert isinstance(attempt.error, ScriptContainmentError) and "top-level class statement" in str(attempt.error)
        assert box.defined == {}

    def test_a_name_that_is_taken_by_another_class_cannot_be_retained(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        box.define(_Shelf)

        _, attempt = box.run("class _Shelf:\n    pass\nitem = _Shelf()")

        assert isinstance(attempt.error, ScriptContainmentError) and "Use another class name" in str(attempt.error)
        assert list(box.defined) == ["_Shelf"] and box.defined["_Shelf"].cls is _Shelf

    def test_leaving_retain_keeps_the_classes_it_defined(self) -> None:
        box = Sandbox([add], is_codeact=True, instance_level="retain")
        box.run("class Box:\n    pass\nbox = Box()")

        box.instance_level = "forget"

        assert list(box.defined) == ["Box"]


class TestErrorScrubbing:
    def _failed(self, script: str, level: str = "forget") -> BaseException:
        _, attempt = Sandbox([add], is_codeact=True, instance_level=level).run(script)
        assert attempt.error is not None
        return attempt.error

    def test_a_script_instance_in_the_arguments_becomes_a_placeholder(self) -> None:
        error = self._failed("class Bad:\n    def __str__(self):\n        return str(len([1]))\nraise ValueError(Bad(), 'ok')")

        assert error.args == ("<instance of Bad>", "ok") and str(error) == "('<instance of Bad>', 'ok')"

    def test_a_container_holding_one_is_replaced_whole(self) -> None:
        error = self._failed("class Bad:\n    pass\nraise ValueError([1, Bad()])")

        assert error.args == ("<list holding an instance of Bad>",)

    @pytest.mark.parametrize("level", INSTANCE_LEVELS)
    def test_every_level_scrubs_a_failed_run(self, level: str) -> None:
        error = self._failed("class Bad:\n    pass\nraise ValueError(Bad())", level) if level == "forget" else None
        if level != "forget":
            _, attempt = Sandbox([add], is_codeact=True, instance_level=level).run(
                "class Bad:\n    pass\nraise ValueError(Bad())"
            )
            error = attempt.error
        assert error.args == ("<instance of Bad>",)

    def test_the_cause_and_context_chain_is_scrubbed(self) -> None:
        script = (
            "class Bad:\n    pass\n"
            "try:\n    raise KeyError(Bad())\nexcept KeyError as e:\n    raise ValueError('outer') from e"
        )
        error = self._failed(script)

        assert error.args == ("outer",) and error.__cause__.args == ("<instance of Bad>",)

    def test_an_exception_group_is_scrubbed(self) -> None:
        error = self._failed("class Bad:\n    pass\nraise ExceptionGroup('g', [ValueError(Bad())])")

        assert error.exceptions[0].args == ("<instance of Bad>",)

    def test_a_clean_error_is_left_as_it_was(self) -> None:
        error = self._failed("raise ValueError('plain', 3)")

        assert error.args == ("plain", 3)

    def test_the_hostile_str_never_runs_when_the_error_is_rendered(self) -> None:
        script = (
            "class Bad:\n    def __str__(self):\n        while True:\n            pass\n"
            "raise ValueError(Bad())"
        )
        error = self._failed(script)

        assert str(error) == "<instance of Bad>"
        assert "Bad" in "".join(traceback.format_exception(error))


class TestAsyncRun:
    def test_it_matches_run(self) -> None:
        namespace, attempt = asyncio.run(_code_box().async_run("x = add(1, 2)", trace=True))

        assert namespace["x"] == 3 and [step.tool for step in attempt.calls] == ["add"]

    def test_a_script_may_await_at_top_level(self) -> None:
        namespace, attempt = asyncio.run(
            _code_box().async_run("async def f():\n    return 2\nx = await f()")
        )

        assert attempt.error is None and namespace["x"] == 2

    def test_a_failed_run_is_not_raised(self) -> None:
        namespace, attempt = asyncio.run(_code_box().async_run("raise ValueError('boom')"))

        assert isinstance(attempt.error, ValueError)


class Ledger:
    """Keeps a running total."""

    def __init__(self, start: int = 0) -> None:
        self.total = start

    def add(self, amount: int) -> int:
        """Add and return the total."""
        self.total += amount
        return self.total


@dataclasses.dataclass
class Entry:
    label: str
    amount: int = 0


class TestDefine:
    def test_a_plain_class_is_stored_with_its_source_as_written(self) -> None:
        box = _code_box()

        box.define(Ledger)

        record = box.defined["Ledger"]
        assert record.cls is Ledger and record.name == "Ledger"
        assert record.source == inspect.getsource(Ledger).rstrip("\n")
        assert record.attrs == {"total", "add"}

    def test_a_dataclass_keeps_its_decorator_and_gives_its_fields(self) -> None:
        box = _code_box()

        box.define(Entry)

        assert box.defined["Entry"].source.startswith("@dataclasses.dataclass\nclass Entry:")
        assert box.defined["Entry"].attrs == {"label", "amount"}

    def test_a_pydantic_model_is_defined_by_its_fields(self) -> None:
        pydantic = pytest.importorskip("pydantic")

        class Item(pydantic.BaseModel):
            name: str
            price: float = 0.0

        box = _code_box()
        box.define(Item)

        assert {"name", "price"} <= box.defined["Item"].attrs

    def test_defining_twice_changes_nothing(self) -> None:
        box = _code_box()
        box.define(Ledger)
        before = box.defined["Ledger"]

        box.define(Ledger)

        assert box.defined["Ledger"] is before and len(box.defined) == 1

    def test_the_view_is_read_only_and_sorted(self) -> None:
        box = _code_box()
        box.define(Ledger)
        box.define(Entry)

        assert list(box.defined) == ["Entry", "Ledger"]
        with pytest.raises(TypeError):
            box.defined["X"] = None  # type: ignore[index]

    @pytest.mark.parametrize("bad", [1, "Ledger", None, Ledger()])
    def test_a_non_class_is_a_type_error(self, bad) -> None:
        with pytest.raises(TypeError, match="cls must be a class"):
            _code_box().define(bad)

    def test_a_statement_sandbox_defines_a_class_too(self) -> None:
        box = Sandbox([add])

        box.define(Ledger)

        assert box.defined["Ledger"].cls is Ledger and "total" in box.defined["Ledger"].attrs
        assert box.vet("a = Ledger(1)\nb = a.add(2)") == []
        namespace, attempt = box.run("a = Ledger(1)\nb = a.add(2)")
        assert attempt.error is None and namespace["b"] == 3
        box.undefine("Ledger")
        assert "Ledger" not in box.defined

    def test_a_builtin_type_is_refused(self) -> None:
        with pytest.raises(ValueError, match="built-in type"):
            _code_box().define(dict)

    @pytest.mark.parametrize("name", ["len", "__attr__", "__x__", "_SUB_a", "add"])
    def test_a_name_a_script_cannot_use_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError):
            _code_box().define(type(name, (), {}))

    def test_a_different_class_under_a_used_name_is_refused(self) -> None:
        box = _code_box()
        box.define(type("Dup", (), {}))

        with pytest.raises(ValueError, match="already defined as a different class"):
            box.define(type("Dup", (), {}))

    def test_a_tool_cannot_take_a_defined_classes_name(self) -> None:
        box = _code_box()
        box.define(Ledger)

        with pytest.raises(ValueError, match="defined class name"):
            box.register_tool(_tool("Ledger"))

    def test_undefine_removes_one_and_an_unknown_name_raises(self) -> None:
        box = _code_box()
        box.define(Ledger)
        box.define(Entry)

        box.undefine("Ledger")

        assert list(box.defined) == ["Entry"] and "total" not in box.defined["Entry"].attrs
        with pytest.raises(KeyError):
            box.undefine("Ledger")

    def test_to_dict_lists_the_defined_classes(self) -> None:
        box = _code_box()
        box.define(Ledger)

        assert box.to_dict()["defined"] == {"Ledger": f"{Ledger.__module__}.Ledger"}

    def test_render_shows_the_source_only_when_something_is_defined(self) -> None:
        box = _code_box()
        assert "DEFINED CLASSES" not in box.render()

        box.define(Ledger)

        text = box.render()
        assert "# DEFINED CLASSES" in text and inspect.getsource(Ledger).rstrip("\n") in text

    def test_scripts_vet_and_run_with_a_defined_class(self) -> None:
        box = _code_box()
        box.define(Ledger)
        script = "ledger = Ledger(1)\nledger.add(2)\nresult = ledger.total"

        assert box.vet(script) == []
        namespace, attempt = box.run(script)

        assert attempt.error is None and namespace["result"] == 3

    def test_an_attribute_no_defined_class_has_is_a_vet_issue(self) -> None:
        box = _code_box()
        box.define(Ledger)

        issues = box.vet("x = Ledger().nope")

        assert len(issues) == 1 and "attribute 'nope'" in issues[0]

    def test_an_exception_base_is_a_vet_issue_and_a_run_error(self) -> None:
        box = _code_box()

        assert "exception class" in box.vet("class E(ValueError):\n    pass")[0]
        with pytest.raises(ValueError, match="exception class"):
            box.run("class E(ValueError):\n    pass")

class TestAddImport:
    def test_a_statement_string_registers_one_clause_per_statement(self) -> None:
        box = _code_box()

        box.add_import("import math\nimport collections as c\nfrom datetime import date, timedelta as td")

        assert [clause.bound_names for clause in box.imports] == [("math",), ("c",), ("date", "td")]
        assert [clause.statement for clause in box.imports] == [
            "import math", "import collections as c", "from datetime import date, timedelta as td",
        ]
        assert box.imports[2].values == {"date": datetime.date, "td": datetime.timedelta}

    def test_a_module_clause_holds_the_public_bucket(self) -> None:
        box = _code_box()

        box.add_import("import math\nimport os")

        math_bucket, os_bucket = box.imports[0].values, box.imports[1].values
        assert math_bucket["sqrt"] is math.sqrt and math_bucket["pi"] == math.pi
        assert "path" not in os_bucket and "__name__" not in os_bucket and "_exit" not in os_bucket
        assert os_bucket["getcwd"] is os.getcwd and os_bucket["sep"] == os.sep
        assert box.imports[0].classes == () and datetime.date in ImportClause(
            "datetime").with_values({"date": datetime.date}).classes

    def test_a_clause_and_a_list_of_both_forms_work(self) -> None:
        box = _code_box()

        box.add_import(ImportClause("math"))
        box.add_import([ImportClause("datetime", names=("date",)), "import json"])

        assert [clause.bound_names for clause in box.imports] == [("math",), ("date",), ("json",)]
        assert all(clause.values is not None for clause in box.imports)

    def test_an_unresolved_clause_in_is_a_resolved_clause_out(self) -> None:
        box = _code_box()
        clause = ImportClause("math")

        box.add_import(clause)

        assert clause.values is None and box.imports[0] == clause and box.imports[0].values is not None
        assert resolve_import(clause).values == box.imports[0].values

    @pytest.mark.parametrize(
        "text, kind",
        [
            ("from math import sqrt", "function"),
            ("from math import pi", "float constant"),
            ("from datetime import date", "class"),
            ("from os import sep", "str constant"),
        ],
    )
    def test_a_from_import_takes_a_function_a_class_or_a_constant(self, text: str, kind: str) -> None:
        box = _code_box()

        box.add_import(text)

        assert len(box.imports) == 1 and len(box.imports[0].values) == 1

    @pytest.mark.parametrize(
        "text, message",
        [
            ("from os import path", "write 'import os.path as path'"),
            ("from os import path as p", "write 'import os.path as p'"),
            ("from sys import path", "only functions, classes"),
            ("from sys import stdout", "only functions, classes"),
            ("from math import nope", "has no name 'nope'"),
        ],
    )
    def test_a_from_import_of_a_module_or_an_instance_is_refused_with_the_fix(self, text: str, message: str) -> None:
        box = _code_box()

        with pytest.raises(ValueError, match=message):
            box.add_import(text)

        assert box.imports == ()

    def test_a_dotted_module_needs_as(self) -> None:
        box = _code_box()

        box.add_import("import os.path as osp")

        assert box.imports[0].bound_names == ("osp",) and box.imports[0].values["join"] is os.path.join
        with pytest.raises(ValueError, match="binds 'os'"):
            box.add_import("import os.path")

    @pytest.mark.parametrize(
        "text, message",
        [
            ("x = 1", "only import statements"),
            ("import math\nx = 1", "line 2: only import statements"),
            ("from math import *", "star imports"),
            ("from . import x", "relative import"),
            ("from .pkg import x", "relative import"),
            ("import", "not valid Python"),
            ("", "no import statement"),
            ("from math import nope", "has no name 'nope'"),
            ("import math as len", "builtin"),
            ("import math as __attr__", "reserved"),
        ],
    )
    def test_a_bad_statement_raises_and_registers_nothing(self, text: str, message: str) -> None:
        box = _code_box()

        with pytest.raises(ValueError, match=message):
            box.add_import(text)

        assert box.imports == ()

    def test_a_missing_module_raises_import_error(self) -> None:
        with pytest.raises(ImportError):
            _code_box().add_import("import no_such_module_anywhere")

    def test_a_bad_type_is_refused(self) -> None:
        with pytest.raises(TypeError):
            _code_box().add_import([3])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            _code_box().add_import(3)  # type: ignore[arg-type]

    def test_a_statement_sandbox_takes_imports_like_a_codeact_one(self) -> None:
        box = Sandbox([add])

        box.add_import("import math\nfrom datetime import timedelta")

        assert [clause.statement for clause in box.imports] == ["import math", "from datetime import timedelta"]
        namespace, attempt = box.run("a = math.sqrt(9)\nb = timedelta(days=1).days")
        assert attempt.error is None and (namespace["a"], namespace["b"]) == (3.0, 1)

    def test_the_same_source_again_is_a_no_op_and_a_different_one_under_the_name_raises(self) -> None:
        box = _code_box()
        box.add_import("import math")
        before = box.imports

        box.add_import("import math")
        assert box.imports == before
        with pytest.raises(ValueError, match="already bound"):
            box.add_import("import json as math")
        with pytest.raises(ValueError, match="already bound"):
            box.add_import("from json import dumps as math")

    def test_a_from_import_drops_the_names_already_bound_by_the_same_source(self) -> None:
        box = _code_box()
        box.add_import("from datetime import date, timedelta")

        box.add_import("from datetime import date, time")

        assert [clause.bound_names for clause in box.imports] == [("date", "timedelta"), ("time",)]
        box.add_import("from datetime import date")
        assert len(box.imports) == 2

    def test_a_different_target_under_a_used_name_raises(self) -> None:
        box = _code_box()
        box.add_import("from datetime import date as d")

        with pytest.raises(ValueError, match="already bound by 'from datetime import date as d'"):
            box.add_import("from datetime import time as d")

    def test_a_failing_batch_registers_nothing(self) -> None:
        box = _code_box()

        with pytest.raises(ValueError):
            box.add_import(["import math", "import json as math"])
        with pytest.raises(ValueError):
            box.add_import(["import math", "from os import path"])
        with pytest.raises(ValueError):
            box.add_import("from datetime import date\nfrom datetime import time as date")

        assert box.imports == ()

    def test_a_name_clash_with_a_tool_a_defined_class_or_a_later_registration_raises(self) -> None:
        box = _code_box()
        box.define(Ledger)
        with pytest.raises(ValueError, match="tool name"):
            box.add_import("import json as add")
        with pytest.raises(ValueError, match="tool name"):
            box.add_import("from json import dumps as add")
        with pytest.raises(ValueError, match="defined class"):
            box.add_import("import json as Ledger")

        box.add_import("import json\nfrom datetime import date")
        with pytest.raises(ValueError, match="imported name"):
            box.register_tool(_tool("json"))
        with pytest.raises(ValueError, match="imported name"):
            box.register_tool(_tool("date"))
        with pytest.raises(ValueError, match="imported name"):
            box.define(type("json", (), {}))

    def test_remove_import_drops_one_bound_name(self) -> None:
        box = _code_box()
        box.add_import("import numbers as n\nfrom datetime import date, timedelta as td, time")

        box.remove_import("n")
        assert [clause.bound_names for clause in box.imports] == [("date", "td", "time")]
        box.remove_import("td")

        clause = box.imports[0]
        assert clause.bound_names == ("date", "time") and clause.statement == "from datetime import date, time"
        assert clause.values == {"date": datetime.date, "time": datetime.time}
        with pytest.raises(KeyError):
            box.remove_import("td")
        with pytest.raises(KeyError):
            box.remove_import("numbers")
        box.remove_import("date")
        box.remove_import("time")
        assert box.imports == ()

    def test_remove_import_takes_the_granted_names_out_of_the_preflight_and_leaves_allow(self) -> None:
        box = _code_box()
        box.allow(datetime.date, accept=["year"])
        box.add_import("from datetime import date as d")
        assert "isoformat" in box.attr_names

        box.remove_import("d")

        assert "isoformat" not in box.attr_names and datetime.date in box.attr_rules

    def test_imports_grant_their_names_to_the_by_name_preflight(self) -> None:
        box = _code_box()
        assert "sqrt" not in box.attr_names and "isoformat" not in box.attr_names

        box.add_import("import math\nfrom datetime import date")

        assert {"sqrt", "pi", "isoformat", "fromordinal"} <= box.attr_names
        assert "_exit" not in box.attr_names

    def test_to_dict_lists_the_import_statements(self) -> None:
        box = _code_box()
        box.add_import("import math\nfrom datetime import date as d, time")

        assert box.to_dict()["imports"] == ["import math", "from datetime import date as d, time"]

    def test_the_render_lists_the_statements_sorted(self) -> None:
        box = _code_box()
        assert "# IMPORTS" not in box.render()

        box.add_import("import math\nimport numbers as n\nfrom datetime import timedelta as td, date\nfrom json import dumps")

        text = box.render()
        section = text[text.index("# IMPORTS"):text.index("# BUILTIN-TYPE METHODS")]
        assert section.splitlines()[2:] == [
            "from datetime import timedelta as td, date",
            "from json import dumps",
            "import math",
            "import numbers as n",
            "",
        ]
        assert text.index("# TOOLS") < text.index("# IMPORTS") < text.index("# BUILTIN-TYPE METHODS")

    def test_scripts_use_the_names_and_the_matching_import_is_stripped(self) -> None:
        box = _code_box()
        box.add_import("import math\nfrom datetime import date, timedelta as td")
        script = "import math\nfrom datetime import date, timedelta as td\nout = (math.sqrt(16), str(date(2026, 1, 1) + td(days=2)))"

        assert box.vet(script) == []
        namespace, attempt = box.run(script)

        assert attempt.error is None and namespace["out"] == (4.0, "2026-01-03")
        assert "math" in namespace

    def test_a_stripped_import_does_not_shift_the_line_numbers(self) -> None:
        box = _code_box()
        box.add_import("import math")

        issues = box.vet("import math\nx = 1\ny = nope")

        assert issues == ["line 3: name 'nope' is not defined."]

    @pytest.mark.parametrize(
        "script",
        [
            "import os",
            "import math as m",
            "from math import sqrt",
            "def f():\n    import math\nx = 1",
            "import math, json",
        ],
    )
    def test_any_other_import_is_an_issue_that_lists_what_is_available(self, script: str) -> None:
        box = _code_box()
        box.add_import("import math")

        issues = box.vet(script)

        assert len(issues) == 1 and "Already imported: math. Do not write imports." in issues[0]

    def test_an_import_with_nothing_registered_keeps_the_old_message(self) -> None:
        assert _code_box().vet("import os") == ["line 1: Import syntax is not available."]

    def test_a_script_of_only_registered_imports_is_empty(self) -> None:
        box = _code_box()
        box.add_import("import math")

        assert box.vet("import math")[0].startswith("no code found")
