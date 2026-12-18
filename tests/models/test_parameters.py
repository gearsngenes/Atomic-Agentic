from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, Mapping

import pytest

from atomic_agentic.models.parameters import OptionalParam, Param, normalize_type_tuple


class TestNormalizeTypeTuple:
    def test_str_is_one_member_and_not_split(self) -> None:
        assert normalize_type_tuple("int | str", label="t") == ("int | str",)

    @pytest.mark.parametrize(
        "value",
        [["str", "int", "str"], ("int", "str"), {"str", "int"}, frozenset({"int", "str"})],
    )
    def test_collections_are_sorted_and_deduplicated(self, value) -> None:
        assert normalize_type_tuple(value, label="t") == ("int", "str")

    def test_members_are_stripped(self) -> None:
        assert normalize_type_tuple(["  int ", "str"], label="t") == ("int", "str")

    def test_empty_collection_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="t must be non-empty"):
            normalize_type_tuple([], label="t")

    def test_blank_member_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="non-empty strings"):
            normalize_type_tuple(["int", "   "], label="t")

    def test_non_str_member_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="members must be str"):
            normalize_type_tuple(["int", 3], label="t")  # type: ignore[list-item]

    @pytest.mark.parametrize("value", [3, None, {"a": 1}, iter(["int"])])
    def test_wrong_container_raises_type_error(self, value) -> None:
        with pytest.raises(TypeError, match="must be a str, tuple, list or set"):
            normalize_type_tuple(value, label="t")

    def test_label_names_the_field_in_messages(self) -> None:
        with pytest.raises(TypeError, match="my_field"):
            normalize_type_tuple(3, label="my_field")  # type: ignore[arg-type]

    def test_param_type_accepts_a_set(self) -> None:
        spec = Param(name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD, type={"str", "int"})
        assert spec.type == ("int", "str")


_REQUIRED = object()


def make_param(
    name: str,
    index: int,
    kind: str = Param.POSITIONAL_OR_KEYWORD,
    *,
    type_: str = "Any",
    default: Any = _REQUIRED,
    description: str | None = None,
) -> Param:
    fields = dict(name=name, index=index, kind=kind, type=type_, description=description)
    if default is _REQUIRED:
        return Param(**fields)
    return OptionalParam(**fields, default=default)


class TestParam:
    def test_param_attribute_view_is_warning_free(self) -> None:
        spec = Param(
            name="x",
            index=0,
            kind=Param.POSITIONAL_OR_KEYWORD,
            type="int",
        )

        assert spec.name == "x"
        assert spec.index == 0
        assert spec.kind == Param.POSITIONAL_OR_KEYWORD
        assert spec.type == ("int",)
        assert not spec.has_default

    def test_param_mapping_getitem_is_not_supported(self) -> None:
        spec = Param(
            name="x",
            index=0,
            kind=Param.POSITIONAL_OR_KEYWORD,
            type="int",
        )

        with pytest.raises(TypeError):
            _ = spec["name"]  # type: ignore[index]

    def test_param_mapping_helpers_are_not_supported(self) -> None:
        spec = make_param("x", 0, type_="int")

        with pytest.raises(AttributeError):
            spec.get("name")  # type: ignore[attr-defined]

        with pytest.raises(TypeError):
            _ = "default" in spec  # type: ignore[operator]

        with pytest.raises(TypeError):
            list(spec)  # type: ignore[arg-type]

        with pytest.raises(AttributeError):
            spec.keys()  # type: ignore[attr-defined]

        with pytest.raises(AttributeError):
            spec.items()  # type: ignore[attr-defined]

        with pytest.raises(AttributeError):
            spec.values()  # type: ignore[attr-defined]

    def test_param_stores_default_when_present(self) -> None:
        spec = OptionalParam(
            name="limit",
            index=0,
            kind=Param.POSITIONAL_OR_KEYWORD,
            type="int",
            default=10,
        )

        assert spec.to_dict()["default"] == 10
        assert spec.default == 10

    def test_param_omits_default_key_when_required(self) -> None:
        spec = make_param("x", 0)

        assert "default" not in spec.to_dict()
        assert not spec.has_default

    def test_with_default_leaves_original_spec_and_hash_unchanged(self) -> None:
        spec = Param(
            name="x",
            index=0,
            kind=Param.POSITIONAL_OR_KEYWORD,
            type="int",
        )
        original_hash = hash(spec)

        new = spec.with_default(5)

        assert not spec.has_default
        assert hash(spec) == original_hash
        assert new.default == 5
        assert (new.name, new.index, new.kind, new.type) == (
            spec.name,
            spec.index,
            spec.kind,
            spec.type,
        )

    def test_param_is_mapping_immutable_via_setitem(self) -> None:
        spec = make_param("x", 0)

        with pytest.raises(TypeError):
            spec["name"] = "y"

    def test_param_is_mapping_immutable_via_delitem(self) -> None:
        spec = make_param("x", 0)

        with pytest.raises(TypeError):
            del spec["name"]

    def test_param_to_dict_round_trip_without_default(self) -> None:
        spec = make_param("x", 0, type_="str")

        data = spec.to_dict()
        round_trip = Param.from_dict(data)

        assert data == {
            "name": "x",
            "index": 0,
            "kind": Param.POSITIONAL_OR_KEYWORD,
            "type": ["str"],
        }
        assert round_trip.name == spec.name
        assert round_trip.index == spec.index
        assert round_trip.kind == spec.kind
        assert round_trip.type == spec.type
        assert type(round_trip) is Param
        assert not round_trip.has_default

    def test_param_to_dict_round_trip_with_default(self) -> None:
        spec = make_param("limit", 0, type_="int", default=10)

        data = spec.to_dict()
        round_trip = Param.from_dict(data)

        assert data == {
            "name": "limit",
            "index": 0,
            "kind": Param.POSITIONAL_OR_KEYWORD,
            "type": ["int"],
            "default": 10,
        }
        assert round_trip.default == 10

    def test_param_from_dict_requires_mapping(self) -> None:
        with pytest.raises(TypeError):
            Param.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "data",
        [
            {},
            {"name": "x", "index": 0, "kind": Param.POSITIONAL_OR_KEYWORD},
            {"name": "x", "index": "0", "kind": Param.POSITIONAL_OR_KEYWORD, "type": "Any"},
            {"name": 123, "index": 0, "kind": Param.POSITIONAL_OR_KEYWORD, "type": "Any"},
            {"name": "x", "index": 0, "kind": 123, "type": "Any"},
            {"name": "x", "index": 0, "kind": Param.POSITIONAL_OR_KEYWORD, "type": 123},
        ],
    )
    def test_param_from_dict_rejects_malformed_mapping(
        self,
        data: Mapping[str, Any],
    ) -> None:
        with pytest.raises(TypeError):
            Param.from_dict(data)


class TestParamDescription:
    def test_description_defaults_to_none(self) -> None:
        spec = make_param("x", 0)
        assert spec.description is None

    def test_description_stores_non_empty_string(self) -> None:
        spec = make_param("x", 0, description="the x value")
        assert spec.description == "the x value"

    def test_description_strips_surrounding_whitespace(self) -> None:
        spec = Param(
            name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD,
            type="Any", description="  hello  ",
        )
        assert spec.description == "hello"

    def test_description_whitespace_only_coerced_to_none(self) -> None:
        spec = Param(
            name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD,
            type="Any", description="   ",
        )
        assert spec.description is None

    def test_description_empty_string_coerced_to_none(self) -> None:
        spec = Param(
            name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD,
            type="Any", description="",
        )
        assert spec.description is None

    def test_description_none_explicit_accepted(self) -> None:
        spec = Param(
            name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD,
            type="Any", description=None,
        )
        assert spec.description is None

    def test_description_wrong_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            Param(
                name="x", index=0, kind=Param.POSITIONAL_OR_KEYWORD,
                type="Any", description=123,  # type: ignore[arg-type]
            )

    def test_to_dict_omits_description_key_when_none(self) -> None:
        spec = make_param("x", 0)
        assert "description" not in spec.to_dict()

    def test_to_dict_includes_description_key_when_set(self) -> None:
        spec = make_param("x", 0, description="docs")
        assert spec.to_dict()["description"] == "docs"

    def test_to_dict_round_trip_with_description(self) -> None:
        spec = make_param("x", 0, type_="str", description="the value")
        data = spec.to_dict()
        assert data == {
            "name": "x",
            "index": 0,
            "kind": Param.POSITIONAL_OR_KEYWORD,
            "type": ["str"],
            "description": "the value",
        }
        round_trip = Param.from_dict(data)
        assert round_trip.description == "the value"

    def test_from_dict_absent_description_key_yields_none(self) -> None:
        spec = Param.from_dict({
            "name": "x", "index": 0,
            "kind": Param.POSITIONAL_OR_KEYWORD, "type": "Any",
        })
        assert spec.description is None

    def test_to_parameter_list_copy_preserves_description(self) -> None:
        from atomic_agentic.utils.parameters import to_parameter_list

        original = [make_param("x", 0, description="kept")]
        result = to_parameter_list(original)
        assert result[0].description == "kept"

    def test_to_parameter_list_string_schema_yields_none_description(self) -> None:
        from atomic_agentic.utils.parameters import to_parameter_list

        result = to_parameter_list(["x", "y"])
        assert all(p.description is None for p in result)


class TestOptionalParam:
    def test_required_param_has_no_default_attribute(self) -> None:
        spec = make_param("x", 0)

        assert spec.has_default is False
        with pytest.raises(AttributeError):
            spec.default  # noqa: B018

    def test_optional_param_none_default_is_real(self) -> None:
        spec = make_param("x", 0, default=None)

        assert isinstance(spec, OptionalParam)
        assert spec.has_default is True
        assert spec.default is None

    def test_param_and_optional_param_with_equal_fields_are_not_equal(self) -> None:
        required = make_param("x", 0)
        optional = required.with_default(None)

        assert required != optional

    def test_with_default_and_without_default_round_trip_keep_every_field(self) -> None:
        spec = make_param("x", 0, type_="int", description="the x")

        optional = spec.with_default(3)
        back = optional.without_default()

        assert type(optional) is OptionalParam
        assert optional.default == 3
        assert type(back) is Param
        assert back == spec
        assert optional.description == "the x"

    def test_with_default_on_optional_param_replaces_the_default(self) -> None:
        spec = make_param("x", 0, default=1)

        assert spec.with_default(2).default == 2

    def test_to_dict_omits_default_for_param_and_keeps_none_for_optional(self) -> None:
        assert "default" not in make_param("x", 0).to_dict()
        assert make_param("x", 0, default=None).to_dict()["default"] is None

    def test_from_dict_picks_class_by_default_key(self) -> None:
        base = {"name": "x", "index": 0, "kind": Param.POSITIONAL_OR_KEYWORD, "type": ["int"]}

        assert type(Param.from_dict(base)) is Param
        assert type(OptionalParam.from_dict(base)) is Param
        with_none = Param.from_dict({**base, "default": None})
        assert type(with_none) is OptionalParam
        assert with_none.default is None

    def test_optional_param_default_is_keyword_only(self) -> None:
        spec = OptionalParam("x", 0, Param.POSITIONAL_OR_KEYWORD, ("int",), default=1)

        assert spec.default == 1
        with pytest.raises(TypeError):
            OptionalParam("x", 0, Param.POSITIONAL_OR_KEYWORD, ("int",), None, 1)  # type: ignore[misc]

    def test_deepcopied_required_param_equals_original(self) -> None:
        import copy

        spec = make_param("q", 0, Param.KEYWORD_ONLY, type_="str")

        assert copy.deepcopy(spec) == spec
