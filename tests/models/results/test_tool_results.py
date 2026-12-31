from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from atomic_agentic.models.results.tools import A2AToolResult, MCPToolResult


def _envelope() -> dict:
    started_at = datetime.now(timezone.utc)
    return dict(
        result="payload",
        invoker_id="MCPTool.search",
        started_at=started_at,
        ended_at=started_at + timedelta(seconds=1),
    )


def make_mcp(**overrides) -> MCPToolResult:
    kwargs = dict(_envelope(), transport_mode="stdio", remote_name="search", location="python")
    kwargs.update(overrides)
    return MCPToolResult(**kwargs)


def make_a2a(**overrides) -> A2AToolResult:
    kwargs = dict(_envelope(), transport_mode="JSONRPC", location="http://example.test")
    kwargs.update(overrides)
    return A2AToolResult(**kwargs)


class TestMCPToolResult:
    def test_transport_mode_and_location_are_stripped(self) -> None:
        result = make_mcp(location="  python  ", transport_mode=" stdio ")

        assert (result.transport_mode, result.remote_name, result.location) == (
            "stdio",
            "search",
            "python",
        )

    @pytest.mark.parametrize("padded", [" search ", " search", "search "])
    def test_padded_remote_name_raises(self, padded: str) -> None:
        with pytest.raises(ValueError, match="remote_name"):
            make_mcp(remote_name=padded)

    def test_location_is_required(self) -> None:
        kwargs = dict(_envelope(), transport_mode="stdio", remote_name="search")

        with pytest.raises(TypeError):
            MCPToolResult(**kwargs)

    @pytest.mark.parametrize("field", ["transport_mode", "remote_name", "location"])
    @pytest.mark.parametrize("value", ["   ", "", 5, None])
    def test_blank_or_non_str_rejected(self, field: str, value) -> None:
        with pytest.raises(TypeError, match=field):
            make_mcp(**{field: value})

    def test_transport_fields(self) -> None:
        result = make_mcp()

        assert result.transport_mode == "stdio"
        assert result.remote_name == "search"
        assert result.location == "python"
        assert not hasattr(result, "endpoint")
        assert not hasattr(result, "command")


class TestA2AToolResult:
    def test_remote_name_optional(self) -> None:
        assert make_a2a().remote_name is None
        assert make_a2a(remote_name="add").remote_name == "add"

    def test_padded_remote_name_raises(self) -> None:
        with pytest.raises(ValueError, match="remote_name"):
            make_a2a(remote_name=" add ")

    def test_location_is_required(self) -> None:
        kwargs = dict(_envelope(), transport_mode="JSONRPC")

        with pytest.raises(TypeError):
            A2AToolResult(**kwargs)

    @pytest.mark.parametrize("field", ["transport_mode", "location"])
    @pytest.mark.parametrize("value", ["   ", "", 5, None])
    def test_blank_or_non_str_rejected(self, field: str, value) -> None:
        with pytest.raises(TypeError, match=field):
            make_a2a(**{field: value})

    @pytest.mark.parametrize("value", ["  ", 5])
    def test_bad_remote_name_rejected(self, value) -> None:
        with pytest.raises(TypeError, match="remote_name"):
            make_a2a(remote_name=value)

    def test_persistent_field_is_gone(self) -> None:
        assert not hasattr(make_a2a(), "persistent")
        with pytest.raises(TypeError):
            make_a2a(persistent=False)

    def test_transport_fields(self) -> None:
        result = make_a2a(remote_name="add")

        assert result.transport_mode == "JSONRPC"
        assert result.location == "http://example.test"
        assert result.remote_name == "add"
        assert not hasattr(result, "persistent")
        assert not hasattr(result, "base_url")
        assert not hasattr(result, "skill_id")
