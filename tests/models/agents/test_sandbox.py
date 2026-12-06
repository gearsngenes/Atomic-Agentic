"""Tests for models/agents/sandbox.py."""

from __future__ import annotations

import dataclasses
import datetime
from dataclasses import dataclass
from typing import ClassVar

import pytest

from atomic_agentic.constants.agents import ALLOWED_ATTR_METHODS, ALLOWED_PY_BUILTINS
from atomic_agentic.models.agents import STATEMENT_STRICT, SandboxProfile, sandbox


class _Slotted:
    __slots__ = ("size",)


@dataclass
class _WithDefault:
    count: int = 0


@dataclass
class _NoDefault:
    name: str


@dataclass
class _Child(_NoDefault):
    extra: int = 1


class _AnnotatedBase:
    label: str


class _AnnotatedChild(_AnnotatedBase):
    pass


class TestSandboxProfileBuild:
    def test_accepts_any_iterable_and_stores_frozensets(self) -> None:
        for source in (["len", "abs"], ("len", "abs"), {"len", "abs"}, frozenset({"len", "abs"})):
            profile = SandboxProfile(builtins=source)
            assert profile.builtins == frozenset({"len", "abs"})
            assert isinstance(profile.builtins, frozenset)

    def test_extra_attrs_defaults_empty_and_stores_frozensets(self) -> None:
        assert dict(SandboxProfile(builtins=["len"]).extra_attrs) == {}
        profile = SandboxProfile(builtins=["len"], extra_attrs={str: ["format"]})
        assert profile.extra_attrs[str] == frozenset({"format"})
        assert isinstance(profile.extra_attrs[str], frozenset)

    def test_callers_dict_is_not_aliased(self) -> None:
        source = {str: ["format"]}
        profile = SandboxProfile(builtins=["len"], extra_attrs=source)
        source[int] = ["real"]
        source[str].append("zfill")
        assert set(profile.extra_attrs) == {str}
        assert profile.extra_attrs[str] == frozenset({"format"})

    def test_mappings_are_read_only(self) -> None:
        profile = SandboxProfile(builtins=["len"], extra_attrs={str: ["format"]})
        with pytest.raises(TypeError):
            profile.extra_attrs[int] = frozenset()  # type: ignore[index]
        with pytest.raises(TypeError):
            SandboxProfile.BASE_ATTRS[int] = frozenset()  # type: ignore[index]

    def test_frozen(self) -> None:
        profile = SandboxProfile(builtins=["len"])
        with pytest.raises(dataclasses.FrozenInstanceError):
            profile.builtins = frozenset()  # type: ignore[misc]

    def test_equality_and_replace(self) -> None:
        a = SandboxProfile(builtins=["len"], extra_attrs={str: ["format"]})
        b = SandboxProfile(builtins=frozenset({"len"}), extra_attrs={str: {"format"}})
        assert a == b
        replaced = dataclasses.replace(a, builtins=["abs"])
        assert replaced.builtins == frozenset({"abs"})
        assert replaced.extra_attrs == a.extra_attrs
        with pytest.raises(ValueError):
            dataclasses.replace(a, builtins=["not_a_builtin"])

    def test_not_hashable(self) -> None:
        with pytest.raises(TypeError):
            hash(SandboxProfile(builtins=["len"]))


class TestBuiltinValidation:
    def test_unknown_builtin(self) -> None:
        with pytest.raises(ValueError, match="not_a_builtin"):
            SandboxProfile(builtins=["len", "not_a_builtin"])

    def test_underscore_builtin(self) -> None:
        with pytest.raises(ValueError, match="__import__"):
            SandboxProfile(builtins=["__import__"])

    def test_bare_str_is_type_error(self) -> None:
        with pytest.raises(TypeError, match="builtins"):
            SandboxProfile(builtins="len")  # type: ignore[arg-type]

    def test_non_str_member(self) -> None:
        with pytest.raises(TypeError, match="builtins"):
            SandboxProfile(builtins=["len", 3])  # type: ignore[list-item]

    def test_non_iterable(self) -> None:
        with pytest.raises(TypeError, match="builtins"):
            SandboxProfile(builtins=5)  # type: ignore[arg-type]

    def test_non_identifier(self) -> None:
        with pytest.raises(ValueError, match="a-b"):
            SandboxProfile(builtins=["a-b"])


class TestExtraAttrsValidation:
    @pytest.mark.parametrize(
        ("owner", "name"),
        [
            (str, "format"),  # method
            (datetime.datetime, "year"),  # descriptor
            (_Slotted, "size"),  # slot
            (_WithDefault, "count"),  # field with a default
            (_NoDefault, "name"),  # field with no default (annotation only)
            (_Child, "name"),  # annotation on a base class (MRO walk)
            (_AnnotatedChild, "label"),
        ],
    )
    def test_accepts(self, owner: type, name: str) -> None:
        profile = SandboxProfile(builtins=["len"], extra_attrs={owner: [name]})
        assert profile.extra_attrs[owner] == frozenset({name})

    def test_none_key_takes_arbitrary_identifier(self) -> None:
        profile = SandboxProfile(builtins=["len"], extra_attrs={None: ["anything_goes"]})
        assert profile.extra_attrs[None] == frozenset({"anything_goes"})

    def test_typo_names_type_and_name(self) -> None:
        with pytest.raises(ValueError, match=r"str.*formta"):
            SandboxProfile(builtins=["len"], extra_attrs={str: ["formta"]})

    @pytest.mark.parametrize("name", ["_private", "__class__"])
    def test_underscore_name(self, name: str) -> None:
        with pytest.raises(ValueError, match="starts with '_'"):
            SandboxProfile(builtins=["len"], extra_attrs={str: [name]})

    def test_underscore_name_on_none_key(self) -> None:
        with pytest.raises(ValueError, match="starts with '_'"):
            SandboxProfile(builtins=["len"], extra_attrs={None: ["_x"]})

    def test_non_identifier_name(self) -> None:
        with pytest.raises(ValueError, match="not an identifier"):
            SandboxProfile(builtins=["len"], extra_attrs={None: ["a b"]})

    def test_bad_key(self) -> None:
        with pytest.raises(TypeError, match="keys"):
            SandboxProfile(builtins=["len"], extra_attrs={"str": ["format"]})  # type: ignore[dict-item]

    def test_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="extra_attrs"):
            SandboxProfile(builtins=["len"], extra_attrs=[str])  # type: ignore[arg-type]

    def test_bare_str_value(self) -> None:
        with pytest.raises(TypeError, match="extra_attrs"):
            SandboxProfile(builtins=["len"], extra_attrs={str: "format"})  # type: ignore[dict-item]


class TestFloor:
    def test_base_floor_equals_old_constant(self) -> None:
        assert dict(SandboxProfile.BASE_ATTRS) == ALLOWED_ATTR_METHODS

    def test_floor_with_missing_class_attribute_is_strict(self) -> None:
        @dataclass(frozen=True, slots=True)
        class Bad(SandboxProfile):
            BASE_ATTRS: ClassVar = {_NoDefault: frozenset({"name"})}  # annotation-only: no fallback

        with pytest.raises(ValueError, match="name"):
            Bad(builtins=["len"])

    def test_floor_with_underscore_name(self) -> None:
        @dataclass(frozen=True, slots=True)
        class Bad(SandboxProfile):
            BASE_ATTRS: ClassVar = {str: frozenset({"__len__"})}

        with pytest.raises(ValueError, match="starts with '_'"):
            Bad(builtins=["len"])

    def test_floor_with_none_key(self) -> None:
        @dataclass(frozen=True, slots=True)
        class Bad(SandboxProfile):
            BASE_ATTRS: ClassVar = {None: frozenset({"anything"})}

        with pytest.raises(ValueError, match="None"):
            Bad(builtins=["len"])

    def test_extras_add_to_a_floor_type_and_leave_the_floor_alone(self) -> None:
        before = dict(SandboxProfile.BASE_ATTRS)
        profile = SandboxProfile(builtins=["len"], extra_attrs={str: ["format"]})
        assert profile.extra_attrs[str] == frozenset({"format"})
        assert dict(SandboxProfile.BASE_ATTRS) == before
        assert "format" not in SandboxProfile.BASE_ATTRS[str]


class TestStatementStrict:
    def test_parity_with_old_constants(self) -> None:
        assert STATEMENT_STRICT.builtins == ALLOWED_PY_BUILTINS
        assert dict(type(STATEMENT_STRICT).BASE_ATTRS) == ALLOWED_ATTR_METHODS

    def test_no_extras_and_no_unknown_box(self) -> None:
        assert dict(STATEMENT_STRICT.extra_attrs) == {}
        assert None not in SandboxProfile.BASE_ATTRS


class TestEffectiveTable:
    def test_no_extras_is_the_floor_and_an_empty_box(self) -> None:
        profile = SandboxProfile(builtins=["len"])
        assert dict(profile.attr_table) == dict(SandboxProfile.BASE_ATTRS)
        assert profile.unknown_attrs == frozenset()

    def test_extras_merge_into_a_floor_type_and_add_a_new_type(self) -> None:
        profile = SandboxProfile(builtins=["len"], extra_attrs={str: ["zfill"], _NoDefault: ["name"]})
        table = profile.attr_table
        assert table[str] == SandboxProfile.BASE_ATTRS[str] | {"zfill"}
        assert table[_NoDefault] == frozenset({"name"})
        assert table[int] == SandboxProfile.BASE_ATTRS[int]
        assert "zfill" not in SandboxProfile.BASE_ATTRS[str]

    def test_the_none_extras_are_only_the_box(self) -> None:
        profile = SandboxProfile(builtins=["len"], extra_attrs={None: ["status"]})
        assert profile.unknown_attrs == frozenset({"status"})
        assert None not in profile.attr_table

    def test_the_table_is_read_only_and_holds_frozensets(self) -> None:
        table = SandboxProfile(builtins=["len"], extra_attrs={str: ["zfill"]}).attr_table
        with pytest.raises(TypeError):
            table[int] = frozenset()  # type: ignore[index]
        assert all(isinstance(names, frozenset) for names in table.values())

    def test_a_subclass_merges_against_its_own_floor(self) -> None:
        @dataclass(frozen=True, slots=True)
        class Narrow(SandboxProfile):
            BASE_ATTRS: ClassVar = {str: frozenset({"strip"})}

        table = Narrow(builtins=["len"], extra_attrs={str: ["zfill"]}).attr_table
        assert dict(table) == {str: frozenset({"strip", "zfill"})}


class TestToDict:
    def test_sorted_builtins_and_empty_extras(self) -> None:
        assert SandboxProfile(builtins=["len", "abs"]).to_dict() == {
            "builtins": ["abs", "len"],
            "extra_attrs": {},
        }

    def test_extras_keyed_by_label_and_ordered(self) -> None:
        profile = SandboxProfile(
            builtins=["len"],
            extra_attrs={_NoDefault: ["name"], None: ["zeta", "alpha"], str: ["format"]},
        )

        d = profile.to_dict()

        assert list(d["extra_attrs"]) == sorted(d["extra_attrs"])
        assert d["extra_attrs"]["str"] == ["format"]  # a builtin type keeps its bare name
        assert d["extra_attrs"]["None"] == ["alpha", "zeta"]
        assert d["extra_attrs"][f"{_NoDefault.__module__}.{_NoDefault.__qualname__}"] == ["name"]

    def test_the_class_floor_is_not_included(self) -> None:
        assert STATEMENT_STRICT.to_dict()["extra_attrs"] == {}


class TestExports:
    def test_names_import_from_package(self) -> None:
        import atomic_agentic.models.agents as pkg

        for name in ("SandboxProfile", "STATEMENT_STRICT"):
            assert name in pkg.__all__
            assert getattr(pkg, name) is getattr(sandbox, name)
