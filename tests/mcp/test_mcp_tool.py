from __future__ import annotations

import asyncio
from typing import Any, Mapping

import pytest

from atomic_agentic.models.parameters import OptionalParam, Param
from atomic_agentic.models.results.tools import MCPToolResult
from atomic_agentic.mcp import MCPTool
from atomic_agentic.mcp.mcp_client_hub import MCPClientHub
from atomic_agentic.utils.serialization import Serializable
from atomic_agentic import Tool
from atomic_agentic.utils.core import normalize_name_key

def param(
    name: str,
    index: int,
    *,
    kind: str = Param.KEYWORD_ONLY,
    type_: str = "Any",
    default: Any = None,
) -> Param:
    kwargs: dict[str, Any] = {
        "name": name,
        "index": index,
        "kind": kind,
        "type": type_,
    }
    if default is not None:
        return OptionalParam(**kwargs, default=default)
    return Param(**kwargs)


def search_metadata(
    *,
    description: str = "Remote search tool.",
    return_type: str = "str",
    extraction_mode: str = "extract_result",
    raw_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "description": description,
        "parameters": [
            param("query", 0, type_="str"),
            param("top_k", 1, type_="int", default=5),
        ],
        "return_type": return_type,
        "extraction_mode": extraction_mode,
        "raw_metadata": dict(raw_metadata or {"title": "Search"}),
    }


class FakeMCPClientHub(MCPClientHub):
    """Fake MCP hub that satisfies isinstance checks without opening transports."""

    def __init__(
        self,
        *,
        tools: dict[str, dict[str, Any]] | None = None,
        result: Any | None = None,
        async_result: Any | None = None,
        async_error: Exception | None = None,
        error: Exception | None = None,
        hub_name: str | None = None,
    ) -> None:
        self._hub_name = hub_name
        self._tools = {"search": search_metadata()} if tools is None else tools
        self.result = (
            result
            if result is not None
            else {
                "structuredContent": {"result": "remote result"},
                "content": ["content block"],
                "isError": False,
            }
        )
        self.async_result = async_result
        self.async_error = async_error
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.async_calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def transport_mode(self) -> str:
        return "stdio"

    @property
    def location(self) -> str:
        return "python"

    @property
    def name(self) -> str | None:
        return self._hub_name

    def _to_entry(self, ref: Any) -> dict[str, Any]:
        return {"type": type(self).__name__, "name": self.name}

    def list_tools(self) -> dict[str, dict[str, Any]]:
        return dict(self._tools)

    def call_tool(self, remote_name: str, inputs: Mapping[str, Any]) -> Any:
        self.calls.append((remote_name, dict(inputs)))
        if self.error is not None:
            raise self.error
        return self.result

    async def async_call_tool(self, remote_name: str, inputs: Mapping[str, Any]) -> Any:
        self.async_calls.append((remote_name, dict(inputs)))
        if self.async_error is not None:
            raise self.async_error
        return self.async_result if self.async_result is not None else self.result

    def to_dict(self) -> dict[str, Any]:
        return {
            "transport_mode": self.transport_mode,
            "location": self.location,
        }


def make_tool(
    *,
    hub: FakeMCPClientHub | None = None,
    remote_name: str = "search",
) -> MCPTool:
    return MCPTool(hub or FakeMCPClientHub(), remote_name)


class TestMCPToolConstruction:
    def test_valid_construction_with_existing_hub(self) -> None:
        hub = FakeMCPClientHub()
        tool = make_tool(hub=hub)

        assert tool.client_hub is hub
        assert tool.remote_name == "search"
        assert tool.name == "search"
        assert tool.description == "Remote search tool."
        assert tool.full_name == "MCPTool.search"

    def test_description_is_replaceable_through_setter(self) -> None:
        tool = make_tool()

        tool.description = "Local description."

        assert tool.description == "Local description."

    def test_description_falls_back_to_stub_when_remote_description_missing(self) -> None:
        hub = FakeMCPClientHub(
            tools={
                "search": search_metadata(description=""),
            }
        )

        tool = make_tool(hub=hub)

        assert tool.description == "MCP tool 'search'"

    def test_blank_remote_name_raises_hub_not_found(self) -> None:
        with pytest.raises(KeyError, match="not found"):
            make_tool(remote_name="   ")

    def test_constructor_takes_only_hub_and_name(self) -> None:
        hub = FakeMCPClientHub()

        with pytest.raises(TypeError):
            MCPTool(hub, "search", "local_search")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            MCPTool(hub, "search", description="x")  # type: ignore[call-arg]

    def test_missing_remote_tool_raises(self) -> None:
        hub = FakeMCPClientHub(tools={})

        with pytest.raises(KeyError, match="not found"):
            make_tool(hub=hub)


class TestMCPToolSignatureAndMetadata:
    def test_parameters_and_return_type_come_from_mcp_metadata(self) -> None:
        tool = make_tool()

        assert [(p.name, p.kind, p.type, getattr(p, "default", "<required>")) for p in tool.parameters] == [
            ("query", Param.KEYWORD_ONLY, ("str",), "<required>"),
            ("top_k", Param.KEYWORD_ONLY, ("int",), 5),
        ]
        assert tool.return_type == ("str",)

    def test_mcpdata_property_returns_copy(self) -> None:
        tool = make_tool()

        snapshot = tool.mcpdata
        snapshot["description"] = "mutated"

        assert tool.mcpdata["description"] == "Remote search tool."

    def test_raw_metadata_returns_copy(self) -> None:
        tool = make_tool()

        raw = tool.raw_metadata
        raw["title"] = "Mutated"

        assert tool.raw_metadata == {"title": "Search"}

    def test_raw_metadata_returns_empty_dict_when_missing_or_not_mapping(self) -> None:
        hub = FakeMCPClientHub(
            tools={
                "search": {
                    **search_metadata(),
                    "raw_metadata": ["not", "mapping"],
                }
            }
        )
        tool = make_tool(hub=hub)

        assert tool.raw_metadata == {}

    def test_invalid_metadata_return_type_raises(self) -> None:
        hub = FakeMCPClientHub(
            tools={
                "search": {
                    **search_metadata(),
                    "return_type": 123,
                }
            }
        )

        with pytest.raises(TypeError, match="return_type"):
            make_tool(hub=hub)


class TestMCPToolInvocation:
    def test_extract_result_mode_returns_structured_result(self) -> None:
        hub = FakeMCPClientHub(
            result={
                "structuredContent": {"result": "answer"},
                "content": ["ignored"],
                "isError": False,
            }
        )
        tool = make_tool(hub=hub)

        assert tool.invoke({"query": "hello"}).result == "answer"
        assert hub.calls == [("search", {"query": "hello", "top_k": 5})]

    def test_structured_content_mode_returns_structured_content(self) -> None:
        hub = FakeMCPClientHub(
            tools={"search": search_metadata(extraction_mode="structured_content")},
            result={
                "structuredContent": {"answer": 42},
                "isError": False,
            },
        )
        tool = make_tool(hub=hub)

        assert tool.invoke({"query": "hello"}).result == {"answer": 42}

    def test_content_blocks_mode_converts_sdk_objects_to_plain_dicts(self) -> None:
        from mcp import types as mcp_types

        hub = FakeMCPClientHub(
            tools={"search": search_metadata(extraction_mode="content_blocks")},
            result={"content": [mcp_types.TextContent(type="text", text="hello")], "isError": False},
        )
        tool = make_tool(hub=hub)

        blocks = tool.invoke({"query": "hello"}).result
        assert blocks == [{"type": "text", "text": "hello", "annotations": None, "meta": None}]

    def test_content_blocks_mode_returns_content(self) -> None:
        hub = FakeMCPClientHub(
            tools={"search": search_metadata(extraction_mode="content_blocks")},
            result={
                "content": [{"type": "text", "text": "hello"}],
                "isError": False,
            },
        )
        tool = make_tool(hub=hub)

        assert tool.invoke({"query": "hello"}).result == [{"type": "text", "text": "hello"}]

    def test_extract_result_requires_structured_content(self) -> None:
        hub = FakeMCPClientHub(result={"content": [], "isError": False})
        tool = make_tool(hub=hub)

        with pytest.raises(ValueError, match="structuredContent is required"):
            tool.invoke({"query": "hello"})

    def test_extract_result_requires_mapping_structured_content(self) -> None:
        hub = FakeMCPClientHub(
            result={"structuredContent": ["bad"], "isError": False}
        )
        tool = make_tool(hub=hub)

        with pytest.raises(ValueError, match="must be mapping-like"):
            tool.invoke({"query": "hello"})

    def test_extract_result_requires_result_key(self) -> None:
        hub = FakeMCPClientHub(
            result={"structuredContent": {"answer": 42}, "isError": False}
        )
        tool = make_tool(hub=hub)

        with pytest.raises(ValueError, match="missing required 'result'"):
            tool.invoke({"query": "hello"})

    def test_structured_content_mode_requires_structured_content(self) -> None:
        hub = FakeMCPClientHub(
            tools={"search": search_metadata(extraction_mode="structured_content")},
            result={"content": [], "isError": False},
        )
        tool = make_tool(hub=hub)

        with pytest.raises(ValueError, match="structuredContent is required"):
            tool.invoke({"query": "hello"})

    def test_content_blocks_mode_requires_content(self) -> None:
        hub = FakeMCPClientHub(
            tools={"search": search_metadata(extraction_mode="content_blocks")},
            result={"structuredContent": {}, "isError": False},
        )
        tool = make_tool(hub=hub)

        with pytest.raises(ValueError, match="missing 'content'"):
            tool.invoke({"query": "hello"})

    def test_remote_is_error_true_raises_with_structured_payload(self) -> None:
        hub = FakeMCPClientHub(
            result={
                "structuredContent": {"error": "boom"},
                "content": ["ignored"],
                "isError": True,
            }
        )
        tool = make_tool(hub=hub)

        with pytest.raises(RuntimeError, match="isError=True"):
            tool.invoke({"query": "hello"})

    def test_invoke_lets_a_hub_failure_propagate(self) -> None:
        hub = FakeMCPClientHub(error=RuntimeError("transport boom"))
        tool = make_tool(hub=hub)

        with pytest.raises(RuntimeError, match="transport boom"):
            tool.invoke({"query": "hello"})

    def test_invoke_propagates_the_hubs_own_exception_type(self) -> None:
        hub = FakeMCPClientHub(error=ConnectionError("known failure"))
        tool = make_tool(hub=hub)

        with pytest.raises(ConnectionError, match="known failure"):
            tool.invoke({"query": "hello"})

    def test_arguments_returns_a_copy_of_the_inputs(self) -> None:
        tool = make_tool()
        inputs = {"query": "hello"}

        arguments = tool._arguments(inputs)

        assert arguments == {"query": "hello"}
        assert arguments is not inputs


class TestMCPToolAsync:
    @staticmethod
    def _limit_tool(hub_cls: Any = FakeMCPClientHub) -> tuple[Any, MCPTool]:
        metadata = search_metadata()
        metadata["parameters"] = [
            param("query", 0, type_="str"),
            OptionalParam(name="limit", index=1, kind=Param.KEYWORD_ONLY, type=("int", "NoneType"), default=None),
        ]
        hub = hub_cls(tools={"search": metadata})
        return hub, make_tool(hub=hub)

    def test_unset_optional_argument_is_not_sent(self) -> None:
        hub, tool = self._limit_tool()

        tool.invoke({"query": "hello"})

        assert hub.calls == [("search", {"query": "hello"})]

    def test_unset_optional_argument_is_not_sent_on_the_async_path(self) -> None:
        hub, tool = self._limit_tool()
        hub.async_result = {"structuredContent": {"result": "x"}, "isError": False}

        asyncio.run(tool.async_invoke({"query": "hello"}))

        assert hub.async_calls == [("search", {"query": "hello"})]

    def test_given_optional_argument_is_sent(self) -> None:
        hub, tool = self._limit_tool()

        tool.invoke({"query": "hello", "limit": 3})

        assert hub.calls == [("search", {"query": "hello", "limit": 3})]

    def test_async_invoke_calls_fake_async_call_tool_and_extracts_result(self) -> None:
        hub = FakeMCPClientHub(
            async_result={
                "structuredContent": {"result": "async answer"},
                "isError": False,
            }
        )
        tool = make_tool(hub=hub)

        result = asyncio.run(tool.async_invoke({"query": "hello"}))

        assert result.result == "async answer"
        assert hub.async_calls == [("search", {"query": "hello", "top_k": 5})]

    def test_async_invoke_lets_a_hub_failure_propagate(self) -> None:
        hub = FakeMCPClientHub(async_error=RuntimeError("transport boom"))
        tool = make_tool(hub=hub)

        with pytest.raises(RuntimeError, match="transport boom"):
            asyncio.run(tool.async_invoke({"query": "hello"}))

    def test_async_invoke_propagates_the_hubs_own_exception_type(self) -> None:
        hub = FakeMCPClientHub(async_error=ConnectionError("known failure"))
        tool = make_tool(hub=hub)

        with pytest.raises(ConnectionError, match="known failure"):
            asyncio.run(tool.async_invoke({"query": "hello"}))


class TestMCPToolMakeResult:
    def test_invoke_returns_mcp_tool_result(self) -> None:
        tool = make_tool()

        result = tool.invoke({"query": "hello"})

        assert isinstance(result, MCPToolResult)

    def test_result_carries_transport_mode_from_hub(self) -> None:
        tool = make_tool()

        result = tool.invoke({"query": "hello"})

        assert result.transport_mode == "stdio"

    def test_result_carries_remote_name(self) -> None:
        tool = make_tool()

        result = tool.invoke({"query": "hello"})

        assert result.remote_name == "search"

    def test_result_carries_location(self) -> None:
        tool = make_tool()

        result = tool.invoke({"query": "hello"})

        assert result.location == "python"

    def test_to_dict_includes_transport_fields(self) -> None:
        tool = make_tool()

        data = tool.invoke({"query": "hello"}).to_dict()

        assert data["transport_mode"] == "stdio"
        assert data["remote_name"] == "search"
        assert data["location"] == "python"
        assert "endpoint" not in data
        assert "command" not in data

    def test_async_invoke_also_returns_mcp_tool_result(self) -> None:
        hub = FakeMCPClientHub(
            async_result={
                "structuredContent": {"result": "async answer"},
                "isError": False,
            }
        )
        tool = make_tool(hub=hub)

        result = asyncio.run(tool.async_invoke({"query": "hello"}))

        assert isinstance(result, MCPToolResult)
        assert result.transport_mode == "stdio"
        assert result.remote_name == "search"


class TestMCPToolResultHook:
    def test_invoke_populates_transport_fields(self) -> None:
        tool = make_tool()

        result = tool.invoke({"query": "hello"})

        assert type(result) is MCPToolResult
        assert result.transport_mode == "stdio"
        assert result.remote_name == tool.remote_name
        assert result.location == "python"

    def test_async_invoke_populates_transport_fields(self) -> None:
        hub = FakeMCPClientHub(
            async_result={"structuredContent": {"result": "x"}, "isError": False}
        )
        tool = make_tool(hub=hub)

        result = asyncio.run(tool.async_invoke({"query": "hello"}))

        assert type(result) is MCPToolResult
        assert result.transport_mode == "stdio"
        assert result.remote_name == tool.remote_name
        assert result.location == "python"

    def test_is_not_a_function_backed_tool(self) -> None:
        tool = make_tool()

        assert not isinstance(tool, Tool)
        for attr in ("function", "module", "qualname", "to_arg_kwarg", "execute", "async_execute"):
            assert not hasattr(tool, attr)


class TestNaming:
    def test_named_hub_prefixes_tool_name(self) -> None:
        tool = make_tool(hub=FakeMCPClientHub(hub_name="files"))

        assert tool.name == "files_search"
        assert tool.remote_name == "search"

    def test_unnamed_hub_uses_raw_name(self) -> None:
        tool = make_tool(hub=FakeMCPClientHub(hub_name=None))

        assert tool.name == "search"

    def test_call_path_uses_raw_remote_name(self) -> None:
        hub = FakeMCPClientHub(hub_name="files")
        tool = make_tool(hub=hub)

        tool.invoke({"query": "hello"})

        assert hub.calls[0][0] == "search"

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(KeyError, match="missing"):
            make_tool(remote_name="missing")

    def test_blank_name_raises(self) -> None:
        with pytest.raises(KeyError):
            make_tool(remote_name="  ")

    def test_description_remote_fallback_and_setter(self) -> None:
        assert make_tool().description == "Remote search tool."

        hub = FakeMCPClientHub(
            hub_name="files", tools={"search": search_metadata(description="")}
        )
        tool = make_tool(hub=hub)
        assert tool.description == "MCP tool 'files_search'"

        tool.description = "Replaced."
        assert tool.description == "Replaced."

    def test_result_validates_payload_fields(self) -> None:
        result = make_tool().invoke({"query": "hello"})

        assert isinstance(result, MCPToolResult)
        assert (result.transport_mode, result.remote_name, result.location) == (
            "stdio",
            "search",
            "python",
        )

    def test_passthrough_properties_are_gone(self) -> None:
        tool = make_tool()

        for attr in ("endpoint", "command", "args", "headers", "transport_mode"):
            assert not hasattr(tool, attr)


class TestMCPToolHeadersAndSerialization:
    def test_to_dict_refers_to_the_hub_in_components(self) -> None:
        tool = make_tool()

        data = tool.to_dict()

        assert data == {
            "type": "MCPTool",
            "name": "search",
            "description": tool.description,
            "remote_name": "search",
            "client_hub": {"ref": "FakeMCPClientHub"},
            "components": {"FakeMCPClientHub": {"type": "FakeMCPClientHub", "name": None}},
        }

    def test_a_hub_shared_by_two_tools_has_one_entry(self) -> None:
        hub = FakeMCPClientHub(tools={"search": search_metadata(), "fetch": search_metadata()}, hub_name="docs")

        tools = [MCPTool(hub, "search"), MCPTool(hub, "fetch")]

        class Holder(Serializable):
            name = "holder"

            def _to_entry(self, ref):
                return {"tools": [ref(tool) for tool in tools]}

        data = Holder().to_dict()

        assert list(data["components"]) == ["docs", "docs_search", "docs_fetch"]
        assert data["components"]["docs_fetch"]["client_hub"] == {"ref": "docs"}

    def test_a_real_hub_is_written_without_connecting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", lambda self: {"search": search_metadata()})
        hub = MCPClientHub("python", "stdio", name="docs")

        def _refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("to_dict must not connect")

        monkeypatch.setattr(MCPClientHub, "_connect_session", _refuse)

        data = MCPTool(hub, "search").to_dict()

        assert data["components"] == {"docs": hub.to_dict()}


class TestPackage:
    def test_package_builds_the_payload(self) -> None:
        tool = make_tool()

        payload = tool._package({"structuredContent": {"result": "ok"}, "isError": False})

        assert payload == {
            "transport_mode": "stdio",
            "remote_name": "search",
            "location": "python",
            "result": "ok",
        }

    def test_package_raises_on_is_error_and_treats_missing_flag_as_success(self) -> None:
        tool = make_tool()

        with pytest.raises(RuntimeError, match="isError=True"):
            tool._package({"structuredContent": {"result": "x"}, "isError": True})

        assert tool._package({"structuredContent": {"result": "x"}})["result"] == "x"

COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class TestToolNameNormalization:
    def test_joined_name_is_normalized_and_remote_name_stays_raw(self) -> None:
        hub = FakeMCPClientHub(tools={DEC: search_metadata()}, hub_name=DEC)
        tool = MCPTool(hub, DEC)
        assert tool.name == normalize_name_key(f"{COMP}_{COMP}")
        assert tool.remote_name == DEC
