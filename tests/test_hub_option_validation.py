import pytest

from atomic_agentic.a2a import A2AClientHub
from atomic_agentic.mcp import MCPClientHub


@pytest.mark.parametrize("bad", [0, -3, float("nan")])
def test_a2a_hub_rejects_bad_timeout(bad) -> None:
    with pytest.raises(ValueError, match="timeout_seconds must be a positive number"):
        A2AClientHub("http://localhost:1", "JSONRPC", timeout_seconds=bad)


@pytest.mark.parametrize("bad", [True, "10"])
def test_a2a_hub_rejects_non_number_timeout(bad) -> None:
    with pytest.raises(TypeError, match="timeout_seconds must be a number"):
        A2AClientHub("http://localhost:1", "JSONRPC", timeout_seconds=bad)


@pytest.mark.parametrize("bad", ["", "  ", 5])
def test_a2a_hub_rejects_bad_relative_card_path(bad) -> None:
    with pytest.raises(ValueError if isinstance(bad, str) else TypeError, match="relative_card_path"):
        A2AClientHub("http://localhost:1", "JSONRPC", relative_card_path=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_mcp_hub_rejects_bad_read_timeout(bad) -> None:
    with pytest.raises(ValueError, match="read_timeout_seconds must be a positive number"):
        MCPClientHub("python", "stdio", read_timeout_seconds=bad)


@pytest.mark.parametrize("bad", [True, "5"])
def test_mcp_hub_rejects_non_number_read_timeout(bad) -> None:
    with pytest.raises(TypeError, match="read_timeout_seconds must be a number"):
        MCPClientHub("python", "stdio", read_timeout_seconds=bad)
