from __future__ import annotations

import dataclasses

import pytest

from atomic_agentic.models.agents.sandbox import TypeMembers


def _fs(*names: str) -> frozenset[str]:
    return frozenset(names)


class TestTypeMembers:
    def test_defaults_are_empty_and_falsy(self) -> None:
        members = TypeMembers()

        assert members.names == frozenset() and not members

    def test_names_is_the_union_of_the_three_kinds(self) -> None:
        members = TypeMembers(accessors=_fs("a"), mutators=_fs("m"), attributes=_fs("x"))

        assert members.names == {"a", "m", "x"} and members

    @pytest.mark.parametrize("field", ["accessors", "mutators", "attributes"])
    @pytest.mark.parametrize("value", [["a"], {"a"}, "a", _fs(1)])
    def test_each_kind_must_be_a_frozenset_of_str(self, field: str, value: object) -> None:
        with pytest.raises(TypeError, match=field):
            TypeMembers(**{field: value})  # type: ignore[arg-type]

    def test_a_name_in_two_kinds_is_refused(self) -> None:
        with pytest.raises(ValueError, match="more than one kind: a"):
            TypeMembers(accessors=_fs("a"), mutators=_fs("a"))
        with pytest.raises(ValueError):
            TypeMembers(mutators=_fs("a"), attributes=_fs("a"))

    def test_or_unions_kind_wise(self) -> None:
        merged = TypeMembers(accessors=_fs("a")) | TypeMembers(accessors=_fs("b"), mutators=_fs("m"))

        assert merged == TypeMembers(accessors=_fs("a", "b"), mutators=_fs("m"))

    def test_or_refuses_a_name_held_under_different_kinds(self) -> None:
        with pytest.raises(ValueError):
            TypeMembers(accessors=_fs("a")) | TypeMembers(mutators=_fs("a"))

    def test_without_drops_names_from_every_kind(self) -> None:
        members = TypeMembers(accessors=_fs("a", "b"), mutators=_fs("m"), attributes=_fs("x"))

        assert members.without(["a", "x", "zzz"]) == TypeMembers(accessors=_fs("b"), mutators=_fs("m"))

    def test_to_dict_sorts_each_kind(self) -> None:
        members = TypeMembers(accessors=_fs("b", "a"), attributes=_fs("x"))

        assert members.to_dict() == {"accessors": ["a", "b"], "mutators": [], "attributes": ["x"]}

    def test_it_is_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            TypeMembers().accessors = _fs("a")  # type: ignore[misc]
