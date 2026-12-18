from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from atomic_agentic.models.parameters import OptionalParam, Param
from atomic_agentic.utils.mcp import (
    _build_mcp_tool_metadata,
    _infer_mcp_extraction_mode,
    _infer_mcp_return_type,
    _json_schema_type_to_tuple,
    _normalize_mcp_call_result,
    _plain_mcp_value,
)


class DumpableObject:
    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"mode": mode, "value": 123}


class TestJsonSchemaTypeToTuple:
    def test_non_mapping_schema_returns_any(self) -> None:
        assert _json_schema_type_to_tuple("not-a-schema") == ("Any",)  # type: ignore[arg-type]

    def test_primitive_schema_types(self) -> None:
        assert _json_schema_type_to_tuple({"type": "string"}) == ("str",)
        assert _json_schema_type_to_tuple({"type": "integer"}) == ("int",)
        assert _json_schema_type_to_tuple({"type": "number"}) == ("float",)
        assert _json_schema_type_to_tuple({"type": "boolean"}) == ("bool",)
        assert _json_schema_type_to_tuple({"type": "object"}) == ("dict[str, Any]",)
        assert _json_schema_type_to_tuple({"type": "null"}) == ("None",)

    def test_array_schema_type_infers_inner_type(self) -> None:
        assert _json_schema_type_to_tuple(
            {"type": "array", "items": {"type": "string"}}
        ) == ("list[str]",)

    def test_union_schema_type_deduplicates_parts(self) -> None:
        assert _json_schema_type_to_tuple(
            {"type": ["string", "null", "string"]}
        ) == ("None", "str")

    def test_unknown_schema_type_returns_any(self) -> None:
        assert _json_schema_type_to_tuple({"type": "unknown"}) == ("Any",)

    def test_any_of_union_of_primitives(self) -> None:
        assert _json_schema_type_to_tuple(
            {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        ) == ("int", "str")

    def test_one_of_with_null_is_optional_shape(self) -> None:
        assert _json_schema_type_to_tuple(
            {"oneOf": [{"type": "object"}, {"type": "null"}]}
        ) == ("None", "dict[str, Any]")

    def test_any_of_alternative_with_nested_type_array_flattens(self) -> None:
        assert _json_schema_type_to_tuple(
            {"anyOf": [{"type": ["string", "integer"]}, {"type": "null"}]}
        ) == ("None", "int", "str")

    def test_no_type_and_no_union_key_returns_any(self) -> None:
        assert _json_schema_type_to_tuple({"description": "no type info"}) == ("Any",)

    def test_all_of_alone_is_not_treated_as_a_union(self) -> None:
        assert _json_schema_type_to_tuple(
            {"allOf": [{"type": "string"}, {"type": "integer"}]}
        ) == ("Any",)


class TestPlainMcpValue:
    def test_plain_scalars_return_unchanged(self) -> None:
        assert _plain_mcp_value(None) is None
        assert _plain_mcp_value("x") == "x"
        assert _plain_mcp_value(1) == 1
        assert _plain_mcp_value(1.5) == 1.5
        assert _plain_mcp_value(True) is True

    def test_plain_nested_mapping_and_sequence(self) -> None:
        value = {"a": [1, {"b": 2}], "c": ("x", "y")}

        assert _plain_mcp_value(value) == {
            "a": [1, {"b": 2}],
            "c": ("x", "y"),
        }

    def test_model_dump_object_is_converted(self) -> None:
        assert _plain_mcp_value(DumpableObject()) == {
            "mode": "python",
            "value": 123,
        }

    def test_dunder_dict_object_is_converted_without_private_attrs(self) -> None:
        obj = SimpleNamespace(public=1, _private=2)

        assert _plain_mcp_value(obj) == {"public": 1}


class TestMcpExtractionAndReturnType:
    def test_non_mapping_output_schema_uses_content_blocks(self) -> None:
        assert _infer_mcp_extraction_mode(None) == "content_blocks"
        assert _infer_mcp_return_type(None) == ("list[ContentBlock]",)

    def test_single_result_property_extracts_result(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "integer"},
            },
        }

        assert _infer_mcp_extraction_mode(schema) == "extract_result"
        assert _infer_mcp_return_type(schema) == ("int",)

    def test_object_schema_uses_structured_content_dict(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "score": {"type": "number"},
            },
        }

        assert _infer_mcp_extraction_mode(schema) == "structured_content"
        assert _infer_mcp_return_type(schema) == ("dict[str, Any]",)

    def test_non_object_schema_returns_inferred_type(self) -> None:
        schema = {"type": "array", "items": {"type": "boolean"}}

        assert _infer_mcp_extraction_mode(schema) == "structured_content"
        assert _infer_mcp_return_type(schema) == ("list[bool]",)

    def test_any_of_result_schema_yields_multi_member_tuple(self) -> None:
        schema = {
            "type": "object",
            "properties": {"result": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
        }

        assert _infer_mcp_return_type(schema) == ("int", "str")

    def test_type_array_result_schema_yields_multi_member_tuple(self) -> None:
        schema = {
            "type": "object",
            "properties": {"result": {"type": ["string", "null"]}},
        }

        assert _infer_mcp_return_type(schema) == ("None", "str")

    def test_one_of_top_level_schema_yields_multi_member_tuple(self) -> None:
        schema = {"oneOf": [{"type": "boolean"}, {"type": "number"}]}

        assert _infer_mcp_return_type(schema) == ("bool", "float")

    def test_object_alternative_in_type_array_collapses_to_dict(self) -> None:
        schema = {"type": ["object", "string"]}

        assert _infer_mcp_return_type(schema) == ("dict[str, Any]",)


class TestBuildMcpToolMetadata:
    def test_builds_metadata_from_required_and_optional_schema_fields(self) -> None:
        raw_tool = SimpleNamespace(
            name="search",
            description="Search documents.",
            inputSchema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "top_k": {"type": "integer", "default": 5},
                    "debug": {"type": "boolean"},
                },
            },
            outputSchema={
                "type": "object",
                "properties": {
                    "result": {"type": "string"},
                },
            },
            annotations={"safe": True},
            _meta={"source": "unit-test"},
            title="Search",
        )

        metadata = _build_mcp_tool_metadata(raw_tool)

        assert metadata["description"] == "Search documents."
        assert metadata["return_type"] == ("str",)
        assert metadata["extraction_mode"] == "extract_result"
        assert metadata["raw_metadata"]["name"] == "search"
        assert metadata["raw_metadata"]["annotations"] == {"safe": True}
        assert metadata["raw_metadata"]["_meta"] == {"source": "unit-test"}
        assert metadata["raw_metadata"]["title"] == "Search"

        params = metadata["parameters"]
        assert [(p.name, p.kind, p.type, getattr(p, "default", "<required>"), p.description) for p in params] == [
            ("query", Param.POSITIONAL_OR_KEYWORD, ("str",), "<required>", "The search query."),
            ("top_k", Param.POSITIONAL_OR_KEYWORD, ("int",), 5, None),
            ("debug", Param.POSITIONAL_OR_KEYWORD, ("bool",), None, None),
        ]


class TestBuildMcpToolMetadataDescription:
    def _make_raw_tool(self, prop_schema: dict) -> SimpleNamespace:
        return SimpleNamespace(
            name="t",
            description="",
            inputSchema={
                "type": "object",
                "required": ["x"],
                "properties": {"x": prop_schema},
            },
            outputSchema=None,
        )

    def test_property_with_description_string_is_extracted(self) -> None:
        raw_tool = self._make_raw_tool({"type": "string", "description": "useful context"})
        params = _build_mcp_tool_metadata(raw_tool)["parameters"]
        assert params[0].description == "useful context"

    def test_property_without_description_key_yields_none(self) -> None:
        raw_tool = self._make_raw_tool({"type": "integer"})
        params = _build_mcp_tool_metadata(raw_tool)["parameters"]
        assert params[0].description is None

    def test_property_with_non_string_description_yields_none(self) -> None:
        raw_tool = self._make_raw_tool({"type": "string", "description": 42})
        params = _build_mcp_tool_metadata(raw_tool)["parameters"]
        assert params[0].description is None

    def test_property_with_whitespace_only_description_yields_none(self) -> None:
        raw_tool = self._make_raw_tool({"type": "string", "description": "   "})
        params = _build_mcp_tool_metadata(raw_tool)["parameters"]
        assert params[0].description is None

    def test_property_with_description_strips_surrounding_whitespace(self) -> None:
        raw_tool = self._make_raw_tool({"type": "string", "description": "  trimmed  "})
        params = _build_mcp_tool_metadata(raw_tool)["parameters"]
        assert params[0].description == "trimmed"


class TestNormalizeMcpCallResult:
    def test_normalizes_call_tool_result_envelope(self) -> None:
        raw = SimpleNamespace(
            content=["block-1", "block-2"],
            structuredContent={"answer": 42},
            isError=False,
        )

        assert _normalize_mcp_call_result(raw) == {
            "content": ["block-1", "block-2"],
            "structuredContent": {"answer": 42},
            "isError": False,
        }


COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class TestMcpParameterNames:
    @staticmethod
    def _tool(properties, required=()):
        return SimpleNamespace(
            name="remote",
            description="d",
            inputSchema={"type": "object", "properties": properties, "required": list(required)},
            outputSchema=None,
        )

    def test_required_comparison_is_nfkc_insensitive(self) -> None:
        meta = _build_mcp_tool_metadata(self._tool({DEC: {"type": "string"}}, [COMP]))
        spec = meta["parameters"][0]
        assert spec.name == COMP
        assert not spec.has_default

    def test_required_name_ignores_schema_default(self) -> None:
        meta = _build_mcp_tool_metadata(self._tool({"q": {"type": "string", "default": "x"}}, ["q"]))
        spec = meta["parameters"][0]
        assert type(spec) is Param
        assert not spec.has_default

    def test_optional_name_with_null_default_is_optional_none(self) -> None:
        meta = _build_mcp_tool_metadata(self._tool({"q": {"type": "string", "default": None}}))
        spec = meta["parameters"][0]
        assert type(spec) is OptionalParam
        assert spec.default is None

    def test_optional_name_without_default_key_is_optional_none(self) -> None:
        meta = _build_mcp_tool_metadata(self._tool({"q": {"type": "string"}}))
        spec = meta["parameters"][0]
        assert type(spec) is OptionalParam
        assert spec.default is None

    def test_keyword_property_raises_a_clear_error(self) -> None:
        with pytest.raises(ValueError, match="MCP tool 'remote': parameter 'class' is not a usable parameter name"):
            _build_mcp_tool_metadata(self._tool({"class": {"type": "string"}}))
