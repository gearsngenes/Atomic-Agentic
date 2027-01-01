"""Sandbox: the tools, levels and user types that bound a script."""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
import traceback
from collections.abc import Mapping

import pytest

from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.constants.agents import ATTR_ALIAS
from atomic_agentic.constants.sandbox import (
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
from atomic_agentic import Tool
from atomic_agentic.utils.codeact import resolve_import, type_attribute_names

from ..sandbox_helpers import declare, import_class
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

    @pytest.mark.parametrize("name", [ATTR_ALIAS, "len", "sorted"])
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
    def test_a_builtin_level_change_updates_the_surfaces_and_the_run(self) -> None:
        box = Sandbox()
        box.builtin_level = "none"

        assert box.builtins == frozenset()
        assert box.vet("n = len([1])")
        box.builtin_level = "standard"
        assert box.run("n = len([1])")[0]["n"] == 1

    def test_a_member_level_change_updates_the_surfaces_and_the_run(self) -> None:
        box = Sandbox()
        box.member_level = "read_only"

        assert "append" not in box.attr_names and "count" in box.attr_names
        assert box.run("n = [1].count(1)")[0]["n"] == 1
        assert box.vet("items = [1]\nitems.append(2)")

    def test_an_invalid_value_changes_nothing(self) -> None:
        box = Sandbox()
        with pytest.raises(ValueError):
            box.builtin_level = "bogus"
        with pytest.raises(TypeError):
            box.member_level = 3  # type: ignore[assignment]

        assert (box.builtin_level, box.member_level) == ("standard", "read_mutate")
        assert box.builtins == STATEMENT_BUILTINS["standard"]


def _declared(box: Sandbox) -> dict:
    """``to_config``'s ``member_access`` entries keyed by the declared name."""
    return {entry["type"]: {k: v for k, v in entry.items() if k != "type"} for entry in box.to_config()["member_access"]}


class _Ligature:
    file = 1


class _Cfg:
    level = 2


class _Child(_Widget):
    extra = 1


class _Base:
    def keep(self) -> int:
        return 1

    def delete(self) -> int:
        return 2


class _Mid(_Base):
    pass


class _Leaf(_Mid):
    pass


def _importing(*classes: type) -> Sandbox:
    box = Sandbox([add], is_codeact=True)
    for cls in classes:
        import_class(box, cls)
    return box


def _ok(box: Sandbox, script: str, context: dict) -> bool:
    return box.run(script, context)[1].error is None


class TestImportLevel:
    def test_it_is_strict_by_default_and_only_two_values_pass(self) -> None:
        assert Sandbox().import_level == "strict"
        with pytest.raises(ValueError, match="import_level"):
            Sandbox(import_level="all")
        with pytest.raises(ValueError, match="declares no __all__"):
            Sandbox().add_import("import uuid")

    def test_it_is_part_of_the_config(self) -> None:
        box = Sandbox(import_level="open")
        box.add_import("import uuid")

        assert box.to_config()["import_level"] == "open"

    def test_lowering_the_builtin_level_takes_open_away(self) -> None:
        box = Sandbox(is_codeact=True, builtin_level="file")
        box.add_import("import io")
        box.add_import("from io import open as opener")
        assert _ok(box, "x = (io.open, opener)", {})

        box.builtin_level = "standard"

        assert not _ok(box, "x = io.open", {})
        assert not _ok(box, "x = opener", {})
        assert "opener" not in box.render()


class TestMemberAccess:
    def test_an_accept_list_adds_names_for_a_type(self) -> None:
        box = Sandbox()
        declare(box, _Widget, accept=["grow", "size"])
        declare(box, _Box, accept=["label"])

        assert box.attr_rules[_Widget].known == {"grow", "size"}
        assert box.attr_rules[_Box].known == {"label"}
        assert {"grow", "size", "label"} <= box.attr_names
        assert _declared(box) == {"_Widget": {"accept": ["grow", "size"]}, "_Box": {"accept": ["label"]}}

    def test_a_reject_list_allows_every_public_name_but_those(self) -> None:
        box = Sandbox()
        declare(box, _Widget, reject=["grow"])

        rule = box.attr_rules[_Widget]
        assert "size" in rule and "grow" not in rule and "_x" not in rule
        assert rule.known == {"size"}
        assert _declared(box) == {"_Widget": {"reject": ["grow"]}}

    def test_the_lists_apply_at_every_level(self) -> None:
        box = Sandbox(builtin_level="none", member_level="none")
        declare(box, _Widget, accept=["grow"])

        assert set(box.attr_rules) == {_Widget} and box.attr_rules[_Widget].known == {"grow"}

    def test_a_declaration_survives_a_level_change(self) -> None:
        box = Sandbox()
        declare(box, _Widget, accept=["grow"])
        box.member_level = "read_only"

        assert box.attr_rules[_Widget].known == {"grow"}

    def test_a_builtin_accept_list_adds_to_the_level_and_no_list_takes_it_back(self) -> None:
        box = Sandbox(member_level="none")
        box.set_member_access("str", accept=["zfill"])

        assert box.attr_rules[str] == {"zfill"}
        box.member_level = "read_only"
        assert "zfill" in box.attr_rules[str] and "strip" in box.attr_rules[str]
        box.set_member_access("str")
        assert "zfill" not in box.attr_rules[str]

    @pytest.mark.parametrize("name", ["format", "format_map"])
    def test_a_builtin_accept_list_refuses_the_format_methods(self, name: str) -> None:
        with pytest.raises(ValueError, match="format string"):
            Sandbox().set_member_access("str", accept=[name])

    @pytest.mark.parametrize(
        "name, kwargs, error, match",
        [
            ("str", {"reject": ["zfill"]}, ValueError, "accept list only"),
            (None, {"accept": ["x"]}, TypeError, "must be a str"),
            (str, {"accept": ["x"]}, TypeError, "must be a str"),
            ("object", {"accept": ["x"]}, ValueError, "would open every type"),
            ("_Widget", {"accept": ["grow"], "reject": ["size"]}, ValueError, "not both"),
            ("_Widget", {"accept": []}, ValueError, "empty"),
            ("_Widget", {"reject": []}, ValueError, "empty"),
            ("_Widget", {"accept": ["_hidden"]}, ValueError, "never be allowed"),
            ("_Widget", {"accept": ["not an id"]}, ValueError, None),
            ("_Widget", {"accept": ["nope"]}, ValueError, "no attribute"),
            ("_Widget", {"reject": ["nope"]}, ValueError, "no attribute"),
            ("_Widget", {"accept": "grow"}, TypeError, "bare"),
            ("_Widget", {"accept": [1]}, TypeError, None),
            ("widget", {"accept": ["grow"]}, ValueError, "not an imported class"),
            ("math", {"accept": ["grow"]}, ValueError, "not an imported class"),
            ("math.pi", {"accept": ["grow"]}, ValueError, "not a class"),
            ("str", {"accept": ["nope"]}, ValueError, "no attribute"),
        ],
    )
    def test_bad_input_raises_and_changes_nothing(self, name, kwargs, error, match) -> None:
        box = _importing(_Widget)
        box.add_import("import math")
        before = dict(box.attr_rules), box.attr_names
        with pytest.raises(error, match=match):
            box.set_member_access(name, **kwargs)

        assert (dict(box.attr_rules), box.attr_names) == before and not _declared(box)

    def test_an_attribute_set_in_a_method_can_be_rejected(self) -> None:
        box = _importing(Ledger)
        box.set_member_access("Ledger", reject=["total"])

        assert _ok(box, "x = o.add(1)", {"o": Ledger()}) and not _ok(box, "x = o.total", {"o": Ledger()})

    def test_a_name_resolves_as_a_script_would_write_it(self) -> None:
        box = Sandbox()
        box.add_import("import datetime as dt\nfrom datetime import time as clock")
        box.set_member_access("dt.date", accept=["year"])
        box.set_member_access("clock", accept=["hour"])

        assert set(_declared(box)) == {"dt.date", "clock"}
        assert {datetime.date, datetime.time} <= set(box.attr_rules)

    def test_the_same_declaration_again_changes_nothing_and_another_replaces_it(self) -> None:
        box = Sandbox()
        declare(box, _Widget, accept=["grow"])
        box.set_member_access("_Widget", accept=["grow"])
        assert _declared(box) == {"_Widget": {"accept": ["grow"]}}

        box.set_member_access("_Widget", reject=["grow"])
        assert _declared(box) == {"_Widget": {"reject": ["grow"]}} and "grow" not in box.attr_rules[_Widget]

    def test_no_list_removes_the_declaration_and_is_a_no_op_without_one(self) -> None:
        box = Sandbox()
        declare(box, _Widget, accept=["grow"])
        box.set_member_access("_Widget")

        assert _Widget not in box.attr_rules and not _declared(box)
        box.set_member_access("_Widget")
        assert not _declared(box)

    def test_a_keyword_name_is_refused_and_a_name_is_stored_nfkc_normalized(self) -> None:
        box = _importing(_Ligature)
        with pytest.raises(ValueError, match="keyword"):
            box.set_member_access("_Ligature", accept=["class"])
        box.set_member_access("_Ligature", accept=["\ufb01le"])  # the "fi" ligature normalizes to "file"

        assert box.attr_rules[_Ligature].known == {"file"}

    def test_a_declared_attribute_is_usable_through_the_gate(self) -> None:
        box = _importing(_Widget)
        box.set_member_access("_Widget", accept=["grow"])

        assert box.run("n = w.grow()", {"w": _Widget()})[0]["n"] == 1

    def test_a_value_of_an_unimported_type_is_refused_whatever_the_name(self) -> None:
        assert Sandbox().run("n = w.strip()", {"w": _Widget()})[1].error is not None


class _Acct:
    limit = 7

    def read(self):
        return "read"

    def delete(self):
        return "deleted"

    @classmethod
    def make(cls):
        return cls()

    @staticmethod
    def helper():
        return "help"


class _SubAcct(_Acct):
    def own(self):
        return "own"


class _Tools:
    """Functions a class only groups: no self, no staticmethod."""

    def double(x):
        return x * 2

    def name_of(obj):
        return type(obj).__name__

    def delete(obj):
        return "deleted"


class _Color(str):
    pass


class _Cart(list):
    pass


def _accounts(**declarations) -> Sandbox:
    box = _importing(_Acct, _SubAcct)
    for name, lists in declarations.items():
        box.set_member_access(name, **lists)
    return box


class TestInheritedDeclarations:
    @pytest.mark.parametrize(
        "base, child, allowed",
        [
            ({"reject": ["delete"]}, None, False),
            ({"reject": ["delete"]}, {"reject": ["read"]}, False),
            ({"reject": ["delete"]}, {"accept": ["delete"]}, True),
            ({"reject": ["delete"]}, {"accept": ["read"]}, False),
            ({"accept": ["read"]}, {"reject": ["own"]}, False),
            ({"accept": ["read", "delete"]}, {"accept": ["read"]}, False),
        ],
    )
    def test_the_first_declaration_that_speaks_decides(self, base, child, allowed) -> None:
        box = _accounts(_Acct=base, **({"_SubAcct": child} if child else {}))

        assert _ok(box, "x = o.delete()", {"o": _SubAcct()}) is allowed

    def test_a_subclass_method_no_declaration_speaks_about(self) -> None:
        assert not _ok(_accounts(_Acct={"accept": ["read"]}), "x = o.own()", {"o": _SubAcct()})
        assert _ok(_accounts(_Acct={"reject": ["delete"]}), "x = o.own()", {"o": _SubAcct()})

    def test_a_subclass_rule_governs_its_own_methods(self) -> None:
        box = _accounts(_Acct={"accept": ["read"]}, _SubAcct={"reject": ["delete"]})

        assert _ok(box, "x = o.own()", {"o": _SubAcct()})


class TestMethodsReadOffAClass:
    @pytest.mark.parametrize(
        "declarations",
        [{"_SubAcct": {"reject": ["delete"]}}, {"_SubAcct": {"accept": ["read"]}}],
    )
    def test_a_base_method_obeys_the_objects_rules(self, declarations) -> None:
        box = _accounts(**declarations)

        assert not _ok(box, "x = _Acct.delete(o)", {"o": _SubAcct()})
        assert _ok(box, "x = _Acct.read(o)", {"o": _SubAcct()})
        assert _ok(box, "x = _Acct.delete(o)", {"o": _Acct()})

    def test_self_given_by_name_is_checked_too(self) -> None:
        box = _accounts(_SubAcct={"reject": ["delete"]})

        assert not _ok(box, "x = _Acct.delete(self=o)", {"o": _SubAcct()})

    def test_a_plain_function_on_a_class_is_called_as_in_python(self) -> None:
        box = _importing(_Tools, _SubAcct)
        box.set_member_access("_SubAcct", reject=["delete"])

        namespace = box.run("a = _Tools.double(2)\nb = _Tools.double(x=3)", {})[0]

        assert (namespace["a"], namespace["b"]) == (4, 6)
        assert _ok(box, "x = _Tools.name_of(o)", {"o": _SubAcct()})
        assert not _ok(box, "x = _Tools.delete(o)", {"o": _SubAcct()})

    def test_class_and_static_methods_and_constants_read_as_before(self) -> None:
        box = _accounts(_Acct={"accept": ["read", "make", "helper", "limit"]})

        assert _ok(box, "a = _Acct.make()\nb = _Acct.helper()\nc = _Acct.limit", {})

    def test_a_builtin_class_method_obeys_the_objects_rules(self) -> None:
        box = _importing(_Color)
        box.set_member_access("_Color", reject=["upper"])

        assert not _ok(box, "x = str.upper(o)", {"o": _Color("a")})
        assert box.run("x = str.lower(o)\ny = sorted(['b', 'A'], key=str.lower)", {"o": _Color("A")})[0]["y"] == ["A", "b"]


class TestBuiltinSubclassDeclarations:
    def test_a_reject_list_does_not_widen_the_member_level(self) -> None:
        box = _importing(_Cart)
        box.member_level = "read_only"
        box.set_member_access("_Cart", reject=["pop"])

        assert not _ok(box, "x = o.append(1)", {"o": _Cart()})
        assert _ok(box, "x = o.count(1)", {"o": _Cart()})

    def test_an_accept_list_adds_a_builtin_name_past_the_level(self) -> None:
        box = _importing(_Cart)
        box.member_level = "read_only"
        box.set_member_access("_Cart", accept=["append"])

        assert _ok(box, "x = o.append(1)", {"o": _Cart()})

    def test_format_stays_withheld(self) -> None:
        box = _importing(_Color)
        box.set_member_access("_Color", reject=["upper"])

        assert not _ok(box, "def f(format):\n    pass\nx = o.format()" if box.is_codeact else "x = o.format()", {"o": _Color("a")})
        with pytest.raises(ValueError, match="never be allowed"):
            box.set_member_access("_Color", accept=["format"])


class TestRemoveImportAndDeclarations:
    def test_a_removed_base_takes_its_rule_with_it(self) -> None:
        box = _importing(_Base, _Mid, _Leaf)
        box.set_member_access("_Base", reject=["delete"])

        box.remove_import("_Base")

        assert not _declared(box) and _ok(box, "x = o.delete()", {"o": _Leaf()})

    def test_a_subclass_with_its_own_declaration_keeps_it(self) -> None:
        box = _importing(_Base, _Mid)
        box.set_member_access("_Base", reject=["delete"])
        box.set_member_access("_Mid", accept=["delete"])

        box.remove_import("_Base")

        assert _declared(box) == {"_Mid": {"accept": ["delete"]}}

    def test_a_class_still_bound_keeps_its_declaration_under_that_name(self) -> None:
        box = Sandbox()
        box.add_import("import datetime\nfrom datetime import date")
        box.set_member_access("date", accept=["year"])

        box.remove_import("date")

        assert _declared(box) == {"datetime.date": {"accept": ["year"]}}

    def test_a_class_no_longer_bound_loses_its_declaration_and_its_names(self) -> None:
        box = Sandbox()
        box.add_import("from datetime import date as d")
        box.set_member_access("d", accept=["year"])

        box.remove_import("d")

        assert not _declared(box) and datetime.date not in box.attr_rules and "year" not in box.attr_names


class TestDerivedViews:
    def test_attr_names_is_every_name_some_type_lists(self) -> None:
        box = Sandbox()
        assert {"strip", "append", "get"} <= box.attr_names and "grow" not in box.attr_names

        declare(box, _Widget, accept=["grow"])
        assert "grow" in box.attr_names
        box.remove_import("_Widget")
        assert "grow" not in box.attr_names


class TestImportedAttributeNames:
    def test_an_attribute_set_in_init_passes_both_draft_checks(self) -> None:
        for is_codeact in (False, True):
            box = Sandbox(is_codeact=is_codeact)
            import_class(box, Ledger)

            assert box.vet("x = l.total", {"l": Ledger()}) == []

    def test_dataclass_and_pydantic_fields_are_known(self) -> None:
        pydantic = pytest.importorskip("pydantic")

        class Item(pydantic.BaseModel):
            name: str
            price: float = 0.0

        assert {"label", "amount"} <= _importing(Entry).attr_names
        assert {"name", "price"} <= type_attribute_names(Item)

    def test_a_module_with_signatures_no_stub_can_show_still_imports(self) -> None:
        box = Sandbox()
        box.add_import("import os")

        assert "st_size" in box.attr_names


class TestToDictAndSharing:
    def test_shape_and_follows_changes(self) -> None:
        box = Sandbox([add], is_codeact=True, builtin_level="file")
        declare(box, _Widget, accept=["size", "grow"])
        declare(box, _Box, reject=["label"])
        d = box.to_config()

        assert list(d) == [
            "type", "is_codeact", "builtin_level", "member_level", "import_level", "keep_instances",
            "tools", "member_access", "imports", "components",
        ]
        assert d["type"] == "Sandbox" and d["tools"] == [{"ref": "add"}] and d["components"]["add"]["name"] == "add"
        assert (d["is_codeact"], d["builtin_level"], d["member_level"], d["keep_instances"]) == (True, "file", "read_mutate", False)
        assert d["member_access"] == [{"type": "_Box", "reject": ["label"]}, {"type": "_Widget", "accept": ["grow", "size"]}]
        assert d["imports"] == [f"from {__name__} import _Widget", f"from {__name__} import _Box"]

    def test_an_empty_sandbox_has_no_tools_and_no_components(self) -> None:
        d = Sandbox().to_config()

        assert d["tools"] == [] and "components" not in d

    def test_tool_refs_keep_registration_order(self) -> None:
        d = Sandbox([multiply, add]).to_config()

        assert d["tools"] == [{"ref": "multiply"}, {"ref": "add"}]

    def test_the_entry_holds_enough_to_rebuild_the_sandbox(self) -> None:
        box = Sandbox([add], is_codeact=True, member_level="read_only", keep_instances=True)
        box.add_import("import math\nfrom datetime import date as day")
        box.set_member_access("day", accept=["year"])
        box.set_member_access("str", accept=["zfill"])
        written = box.to_config()

        settings = ("is_codeact", "builtin_level", "member_level", "keep_instances")
        rebuilt = Sandbox(**{key: written[key] for key in settings})
        rebuilt.add_import(written["imports"])
        for entry in written["member_access"]:
            lists = {key: value for key, value in entry.items() if key != "type"}
            rebuilt.set_member_access(entry["type"], **lists)
        rebuilt.register_tools(box.values())

        assert rebuilt.to_config() == written

    def test_a_builtin_declared_through_an_alias_is_written_by_its_own_name(self) -> None:
        box = Sandbox()
        box.add_import("from builtins import str as text")
        box.set_member_access("text", accept=["zfill"])
        box.remove_import("text")

        assert box.to_config()["member_access"] == [{"type": "str", "accept": ["zfill"]}]

    def test_one_object_shared_by_two_holders_is_one_registry(self) -> None:
        box = Sandbox()
        other = box
        other.register_tool(add)

        assert "add" in box

    def test_two_sandboxes_do_not_share_settings(self) -> None:
        first, second = Sandbox(), Sandbox()
        first.member_level = "none"
        declare(first, _Widget, accept=["grow"])

        assert second.member_level == "read_mutate" and _Widget not in second.attr_rules


class TestGatesFollowTheSettings:
    def test_removing_a_declaration_reopens_the_imported_class(self) -> None:
        box = _importing(_Cfg)
        context = {"c": _Cfg()}
        assert box.run("n = c.level", context)[0]["n"] == 2

        box.set_member_access("_Cfg", reject=["level"])
        assert not _ok(box, "n = c.level", context)

        box.set_member_access("_Cfg")
        assert box.run("n = c.level", context)[0]["n"] == 2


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

    def test_the_returned_namespace_holds_no_name_the_sandbox_binds(self) -> None:
        box = _code_box()
        import_class(box, Ledger)
        box.add_import("import math\nfrom datetime import date as day")

        namespace, attempt = box.run("x: int = 1\ny = math.sqrt(4) + add(1, 1) + Ledger().add(1)\n__result__ = y")

        assert attempt.error is None
        assert set(namespace) == {"x", "y", "__result__"}

    def test_the_returned_namespace_keeps_context_aliases_and_script_functions(self) -> None:
        box = _code_box()
        namespace, attempt = box.run(
            "f = add\ndef later():\n    return f(1, 2)\nc = c + 1\n__result__ = later()", {"c": 1},
        )

        assert attempt.error is None
        assert set(namespace) == {"c", "f", "later", "__result__"}
        assert namespace["f"] is box["add"] and namespace["later"]() == 3 and namespace["c"] == 2

    def test_a_failed_run_keeps_its_variables_but_clears_the_live_namespace(self) -> None:
        namespace, attempt = _code_box().run("x = 1\ndef later():\n    return x\nraise ValueError('boom')")

        assert isinstance(attempt.error, ValueError)
        assert namespace["x"] == 1 and "later" in namespace
        assert namespace["later"].__globals__ == {}

    def test_a_clean_run_leaves_the_live_namespace_working(self) -> None:
        namespace, _ = _code_box().run("def later():\n    return add(1, 2)")

        assert namespace["later"].__globals__["add"] is not None and namespace["later"]() == 3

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
    """A class a test imports into the sandbox."""

    def __init__(self) -> None:
        self.items = []

    def put(self, item) -> None:
        self.items.append(item)


class TestKeepInstances:
    def test_the_default_is_off_and_the_setter_validates(self) -> None:
        box = Sandbox(is_codeact=True)
        assert box.keep_instances is False and Sandbox(is_codeact=True, keep_instances=True).keep_instances is True
        with pytest.raises(TypeError, match="keep_instances must be a bool"):
            box.keep_instances = 1
        assert box.keep_instances is False

    def test_a_statement_sandbox_cannot_keep_instances(self) -> None:
        with pytest.raises(ValueError, match="CodeAct sandbox"):
            Sandbox(keep_instances=True)
        box = Sandbox()
        with pytest.raises(ValueError, match="CodeAct sandbox"):
            box.keep_instances = True
        box.keep_instances = False

    def test_to_config_reports_it(self) -> None:
        assert Sandbox(is_codeact=True, keep_instances=True).to_config()["keep_instances"] is True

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
    def test_a_run_fails_that_ends_that_ends_holding_an_instance(self, script: str) -> None:
        namespace, attempt = _code_box().run(script)

        assert isinstance(attempt.error, ScriptContainmentError)
        assert "keep_instances=False" in str(attempt.error) and "Box" in str(attempt.error).replace("Sub", "Box")
        assert attempt.status == "failed" and attempt.error_line is None
        assert "Box" in namespace  # the namespace is returned as it stood, the refused instance's class included

    def test_the_message_names_the_variable_and_the_class(self) -> None:
        _, attempt = _code_box().run("class Box:\n    pass\nmine = [Box()]")

        assert "variable 'mine'" in str(attempt.error) and "instance of Box" in str(attempt.error)

    def test_an_instance_inside_an_imported_instance_is_found_without_running_script_code(self) -> None:
        box = _importing(_Shelf)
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
    def test_plain_data_classes_functions_and_imported_instances_pass(self, script: str) -> None:
        _, attempt = _importing(_Shelf).run(script)

        assert attempt.error is None

    def test_keeping_instances_saves_one(self) -> None:
        box = Sandbox([add], is_codeact=True, keep_instances=True)
        namespace, attempt = box.run("class Box:\n    def __init__(self):\n        self.n = 4\nbox = Box()")

        assert attempt.error is None and namespace["box"].n == 4
        with pytest.raises(ValueError, match="n"):
            box.run("__result__ = box.n", {"box": namespace["box"]})


class TestErrorScrubbing:
    def _failed(self, script: str, keep: bool = False) -> BaseException:
        _, attempt = Sandbox([add], is_codeact=True, keep_instances=keep).run(script)
        assert attempt.error is not None
        return attempt.error

    def test_a_script_instance_in_the_arguments_becomes_a_placeholder(self) -> None:
        error = self._failed("class Bad:\n    def __str__(self):\n        return str(len([1]))\nraise ValueError(Bad(), 'ok')")

        assert error.args == ("<instance of Bad>", "ok") and str(error) == "('<instance of Bad>', 'ok')"

    def test_a_container_holding_one_is_replaced_whole(self) -> None:
        error = self._failed("class Bad:\n    pass\nraise ValueError([1, Bad()])")

        assert error.args == ("<list holding an instance of Bad>",)

    @pytest.mark.parametrize("keep", [False, True])
    def test_a_failed_run_is_scrubbed_either_way(self, keep: bool) -> None:
        error = self._failed("class Bad:\n    pass\nraise ValueError(Bad())", keep)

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

    def test_a_name_clash_with_a_tool_or_a_later_registration_raises(self) -> None:
        box = _code_box()
        with pytest.raises(ValueError, match="tool name"):
            box.add_import("import json as add")
        with pytest.raises(ValueError, match="tool name"):
            box.add_import("from json import dumps as add")

        box.add_import("import json\nfrom datetime import date")
        with pytest.raises(ValueError, match="imported name"):
            box.register_tool(_tool("json"))
        with pytest.raises(ValueError, match="imported name"):
            box.register_tool(_tool("date"))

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

    def test_imports_grant_their_names_to_the_by_name_preflight(self) -> None:
        box = _code_box()
        assert "sqrt" not in box.attr_names and "isoformat" not in box.attr_names

        box.add_import("import math\nfrom datetime import date")

        assert {"sqrt", "pi", "isoformat", "fromordinal"} <= box.attr_names
        assert "_exit" not in box.attr_names

    def test_to_config_lists_the_import_statements(self) -> None:
        box = _code_box()
        box.add_import("import math\nfrom datetime import date as d, time")

        assert box.to_config()["imports"] == ["import math", "from datetime import date as d, time"]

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
        assert set(namespace) == {"out"}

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
