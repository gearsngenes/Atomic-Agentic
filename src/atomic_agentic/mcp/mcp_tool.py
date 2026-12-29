"""One remote MCP tool as an ``AtomicInvokable``. Still a tool by name and use,
but not a ``Tool``: there is no local function, only a route through the hub."""
from __future__ import annotations

from typing import Any, ClassVar, Dict, Mapping

from ..invokables.atomic_invokable import AtomicInvokable
from ..models.results.tools import MCPToolResult
from ..utils.core import validate_name
from ..utils.mcp import _plain_mcp_value
from .mcp_client_hub import MCPClientHub

__all__ = ["MCPTool"]


class MCPTool(AtomicInvokable):
    """
    One remote MCP tool, invoked like any other AA invokable.

    Built from an `MCPClientHub` and the remote tool's name; the tool's
    metadata is read from the hub's stored catalog (`hub.get_tool(name)`, which
    raises `KeyError` for an unknown name) with no checks of its own and no
    network call. Its own name is
    `<hub.name>_<name>` (the raw name when the hub is unnamed); the raw
    remote name is kept as `remote_name` and is what calls use. The description
    comes from the remote tool and may be replaced through the `description`
    setter. Only hub-based construction is supported; a different identity
    comes from wrapping it with `to_tool(mcp_tool, name=..., description=...)`.
    """

    result_cls: ClassVar[type[MCPToolResult]] = MCPToolResult

    def __init__(self, client_hub: MCPClientHub, name: str) -> None:
        # The remote metadata comes from the hub's stored catalog; an unknown
        # name fails in get_tool.
        self._client_hub = client_hub
        self._remote_name = name
        self._mcpdata: Dict[str, Any] = dict(client_hub.get_tool(name))
        # Normalized here (not only by AtomicInvokable) so the description text agrees.
        joined = f"{client_hub.name}_{name}" if client_hub.name is not None else name
        try:
            tool_name = validate_name(joined, "proxy tool name")
        except ValueError as exc:
            raise ValueError(
                f"MCP remote tool {name!r} cannot become a tool name: {exc} "
                "Exclude it with the hub's exclude_names."
            ) from exc
        description = (
            str(self._mcpdata.get("description") or "").strip()
            or f"MCP proxy tool '{tool_name}'"
        )
        super().__init__(
            name=tool_name,
            description=description,
            parameters=list(self._mcpdata.get("parameters")),
            return_type=self._mcpdata.get("return_type"),
        )

    @property
    def client_hub(self) -> MCPClientHub:
        return self._client_hub

    @property
    def remote_name(self) -> str:
        return self._remote_name

    @property
    def mcpdata(self) -> Dict[str, Any]:
        return dict(self._mcpdata)

    @property
    def raw_metadata(self) -> Dict[str, Any]:
        raw = self._mcpdata.get("raw_metadata")
        return dict(raw) if isinstance(raw, Mapping) else {}

    def _arguments(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """The filtered inputs to send: an unset optional's ``None`` filler is dropped."""
        # MCP calls are always dict-first; the remote must not see the filler.
        params = {param.name: param for param in self.parameters}
        return {
            key: value
            for key, value in inputs.items()
            if not (value is None and key in params and params[key].has_default and params[key].default is None)
        }

    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Call the remote tool through the hub and package its envelope."""
        return self._package(self.client_hub.call_tool(self.remote_name, self._arguments(inputs)))

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Async twin of ``_invoke_impl``."""
        raw_result = await self.client_hub.async_call_tool(self.remote_name, self._arguments(inputs))
        return self._package(raw_result)

    def _package(self, raw_result: Any) -> Dict[str, Any]:
        """Raise on an ``isError`` envelope, else build the proxy payload;
        shared by both invoke hooks."""
        if bool(raw_result.get("isError")):
            self._raise_remote_error(raw_result)

        return {
            "transport_mode": self.client_hub.transport_mode,
            "remote_name": self.remote_name,
            "location": self.client_hub.location,
            "result": self._extract_proxy_result(raw_result),
        }

    def _extract_proxy_result(self, raw_result: Mapping[str, Any]) -> Any:
        mode = self._mcpdata.get("extraction_mode")

        if mode == "extract_result":
            structured = raw_result.get("structuredContent")
            if structured is None:
                raise ValueError(
                    f"{self.full_name}: structuredContent is required for extract_result mode."
                )
            if not isinstance(structured, Mapping):
                raise ValueError(
                    f"{self.full_name}: structuredContent must be mapping-like in extract_result mode."
                )
            if "result" not in structured:
                raise ValueError(
                    f"{self.full_name}: structuredContent is missing required 'result' key."
                )
            return structured["result"]

        if mode == "structured_content":
            structured = raw_result.get("structuredContent")
            if structured is None:
                raise ValueError(
                    f"{self.full_name}: structuredContent is required for structured_content mode."
                )
            return structured

        if "content" not in raw_result:
            raise ValueError(
                f"{self.full_name}: MCP client hub result is missing 'content'."
            )
        return [_plain_mcp_value(block) for block in raw_result["content"]]

    def _raise_remote_error(self, raw_result: Mapping[str, Any]) -> None:
        # Prefer the structured error payload when present. Otherwise surface the
        # content blocks, and finally the whole envelope.
        if raw_result.get("structuredContent") is not None:
            payload = raw_result["structuredContent"]
        elif raw_result.get("content") is not None:
            payload = raw_result["content"]
        else:
            payload = dict(raw_result)

        raise RuntimeError(
            f"{self.full_name}: remote MCP tool reported isError=True. Payload: {payload!r}"
        )

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data.update(
            {
                "remote_name": self.remote_name,
                "raw_metadata": self.raw_metadata,
                "client_hub": self.client_hub.to_dict(),
            }
        )
        return data
