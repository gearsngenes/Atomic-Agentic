from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

import pytest

from atomic_agentic.mcp.mcp_client_hub import MCPClientHub
from atomic_agentic.utils.core import start_background_loop, stop_background_loop

client_hub_module = importlib.import_module("atomic_agentic.mcp.mcp_client_hub")


@pytest.fixture(autouse=True)
def _stub_catalog_io(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every hub fetches its catalog at construction (and refresh() re-lists on
    a candidate connection); stub both to an empty catalog so constructions do
    not spawn or connect. Tests that exercise the real listing carry
    @pytest.mark.live_catalog."""
    if request.node.get_closest_marker("live_catalog"):
        return

    refresh_calls = {"n": 0}

    async def _no_candidate(self: MCPClientHub, headers: Any, client_kwargs: Any, session_kwargs: Any) -> dict:
        # A distinct catalog per call, so a test can tell that refresh()
        # actually re-listed and committed the result.
        refresh_calls["n"] += 1
        return {"refreshed": {"n": refresh_calls["n"]}}

    monkeypatch.setattr(MCPClientHub, "_fetch_tools", lambda self: {})
    monkeypatch.setattr(MCPClientHub, "_list_candidate", _no_candidate)


class FakeSession:
    def __init__(self) -> None:
        self.called_tools: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> Any:
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="search",
                    description="Search documents.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                        },
                        "required": ["query"],
                    },
                    outputSchema={
                        "type": "object",
                        "properties": {
                            "result": {"type": "string"},
                        },
                    },
                )
            ]
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.called_tools.append((name, arguments))
        return SimpleNamespace(
            content=["content"],
            structuredContent={"result": arguments},
            isError=False,
        )


class FakeMultiToolSession(FakeSession):
    async def list_tools(self) -> Any:
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="search",
                    description="Search documents.",
                    inputSchema={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                    outputSchema=None,
                ),
                SimpleNamespace(
                    name="delete",
                    description="Delete a document.",
                    inputSchema={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                    outputSchema=None,
                ),
            ]
        )


class FailingListSession(FakeSession):
    async def list_tools(self) -> Any:
        raise ValueError("boom")


class FailingCallSession(FakeSession):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        raise ValueError("boom")


class FakeHub(MCPClientHub):
    """persistent=False always -- __init__ would otherwise try to eagerly
    connect via the real (unmocked) _connect_session when persistent=True,
    since only _do_operation is overridden here, not connection setup."""

    def __init__(self, session: FakeSession, *args: Any, **kwargs: Any) -> None:
        self.fake_session = session
        super().__init__(*args, **kwargs)

    async def _do_operation(
        self,
        operation: Callable[[FakeSession], Awaitable[Any]],
    ) -> Any:
        return await operation(self.fake_session)


class TestMCPClientHubConstruction:
    def test_valid_stdio_construction(self) -> None:
        hub = MCPClientHub("python", "stdio", args=["server.py"])

        assert hub.transport_mode == "stdio"
        assert hub.location == "python"
        assert hub.args == ("server.py",)
        assert hub.persistent is False

    def test_valid_sse_construction(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        assert hub.transport_mode == "sse"
        assert hub.location == "http://localhost:8000/sse"

    def test_valid_streamable_http_construction(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/mcp", "streamable_http"
        )

        assert hub.transport_mode == "streamable_http"
        assert hub.location == "http://localhost:8000/mcp"

    @pytest.mark.parametrize("mode", ["bad", "", "websocket"])
    def test_invalid_transport_mode_raises(self, mode: str) -> None:
        with pytest.raises(ValueError, match="transport_mode"):
            MCPClientHub("python", mode)  # type: ignore[arg-type]

    def test_stdio_requires_location(self) -> None:
        with pytest.raises(ValueError, match="stdio transport requires"):
            MCPClientHub("", "stdio")

    @pytest.mark.parametrize("mode", ["sse", "streamable_http"])
    def test_http_modes_require_location(self, mode: str) -> None:
        with pytest.raises(ValueError, match="requires a non-empty location"):
            MCPClientHub("", mode)  # type: ignore[arg-type]

    def test_args_must_be_list_of_strings(self) -> None:
        with pytest.raises(TypeError, match="args"):
            MCPClientHub(
                "python", "stdio", args=("server.py",)
            )  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="args"):
            MCPClientHub(
                "python", "stdio", args=["server.py", 1]
            )  # type: ignore[list-item]

    def test_persistent_must_be_bool(self) -> None:
        with pytest.raises(TypeError, match="persistent must be a bool"):
            MCPClientHub("python", "stdio", persistent="yes")  # type: ignore[arg-type]


class TestMCPClientHubConstructionExtras:
    def test_defaults_are_none(self) -> None:
        hub = MCPClientHub("python", "stdio")

        assert hub.read_timeout_seconds is None
        assert hub.client_kwargs is None
        assert hub.session_kwargs is None

    def test_read_timeout_seconds_is_coerced_to_float(self) -> None:
        hub = MCPClientHub(
            "python", "stdio", read_timeout_seconds=5
        )

        assert hub.read_timeout_seconds == 5.0

    def test_client_kwargs_and_session_kwargs_are_stored(self) -> None:
        hub = MCPClientHub(
            "python",
            "stdio",
            client_kwargs={"cwd": "/tmp"},
            session_kwargs={"client_info": None},
        )

        assert hub.client_kwargs == {"cwd": "/tmp"}
        assert hub.session_kwargs == {"client_info": None}

    @pytest.mark.parametrize("param_name", ["client_kwargs", "session_kwargs"])
    def test_non_mapping_kwargs_raise(self, param_name: str) -> None:
        with pytest.raises(TypeError, match=f"{param_name} must be a mapping"):
            MCPClientHub(
                "python", "stdio", **{param_name: "bad"}
            )  # type: ignore[arg-type]

    @pytest.mark.parametrize("param_name", ["client_kwargs", "session_kwargs"])
    def test_kwargs_properties_are_immutable_mapping(self, param_name: str) -> None:
        hub = MCPClientHub(
            "python", "stdio", **{param_name: {"a": 1}}
        )

        with pytest.raises(TypeError):
            getattr(hub, param_name)["a"] = 2  # type: ignore[index]

    def test_streamable_http_headers_and_http_client_collide(self) -> None:
        with pytest.raises(ValueError, match="Cannot set both headers"):
            MCPClientHub(
                "http://localhost:8000/mcp",
                "streamable_http",
                headers={"Authorization": "Bearer x"},
                client_kwargs={"http_client": object()},
            )

    def test_streamable_http_headers_alone_is_fine(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/mcp",
            "streamable_http",
            headers={"Authorization": "Bearer x"},
        )

        assert hub.headers == {"Authorization": "Bearer x"}

    def test_streamable_http_client_kwargs_without_http_client_is_fine(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/mcp",
            "streamable_http",
            headers={"Authorization": "Bearer x"},
            client_kwargs={"terminate_on_close": False},
        )

        assert hub.client_kwargs == {"terminate_on_close": False}

    def test_collision_check_does_not_apply_to_sse(self) -> None:
        sentinel = object()
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"Authorization": "Bearer x"},
            client_kwargs={"http_client": sentinel},
        )

        assert hub.headers == {"Authorization": "Bearer x"}
        assert hub.client_kwargs["http_client"] is sentinel


class TestMCPClientHubHeaders:
    def test_scalar_header_values_are_normalized(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={
                "X-Int": 1,
                "X-Float": 1.5,
                "X-Bool": True,
                "X-Bytes": b"abc",
                "X-ByteArray": bytearray(b"xyz"),
            },  # type: ignore[arg-type]
        )

        assert hub.headers == {
            "X-Int": "1",
            "X-Float": "1.5",
            "X-Bool": "true",
            "X-Bytes": "abc",
            "X-ByteArray": "xyz",
        }

    def test_headers_are_normalized_and_hidden_in_to_config(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"Authorization": "Bearer secret", "X-Test": "yes"},
        )

        assert hub.headers == {"Authorization": "Bearer secret", "X-Test": "yes"}

        data = hub.to_config()
        assert data["needs"] == ["headers"]
        assert "Bearer secret" not in str(data)

    def test_headers_are_immutable_mapping(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"Authorization": "Bearer secret"},
        )

        with pytest.raises(TypeError):
            hub.headers["Authorization"] = "changed"  # type: ignore[index]

    def test_headers_has_no_setter(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        with pytest.raises(AttributeError):
            hub.headers = {"X-Test": "yes"}  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("headers", "match"),
        [
            ({1: "ok"}, "header names must be strings"),
            ({"bad": None}, "must not be None"),
            ({"bad": {"nested": "value"}}, "must not be a mapping"),
            ({"bad": ["value"]}, "must not be a collection"),
            ({"bad": object()}, "must be str, int, float, bool, bytes, or bytearray"),
            ({"bad": b"\xff"}, "ASCII-decodable"),
            ({"bad\n": "value"}, "forbidden character"),
            ({"bad": "line\nbreak"}, "forbidden character"),
        ],
    )
    def test_invalid_headers_raise(self, headers: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            MCPClientHub(
                "http://localhost:8000/sse",
                "sse",
                headers=headers,  # type: ignore[arg-type]
            )


class TestMCPClientHubLocalHelpers:
    def test_to_config_shape(self) -> None:
        hub = MCPClientHub(
            "python",
            "stdio",
            args=["server.py"],
        )

        assert hub.to_config() == {
            "type": "MCPClientHub",
            "name": None,
            "location": "python",
            "transport_mode": "stdio",
            "args": ["server.py"],
            "persistent": False,
            "read_timeout_seconds": None,
            "include_names": None,
            "exclude_names": None,
        }

    def test_unpack_transport_streams_accepts_two_tuple(self) -> None:
        hub = MCPClientHub("python", "stdio")

        assert hub._unpack_transport_streams(("read", "write")) == ("read", "write")

    def test_unpack_transport_streams_accepts_three_tuple(self) -> None:
        hub = MCPClientHub("python", "stdio")

        assert hub._unpack_transport_streams(("read", "write", "session")) == (
            "read",
            "write",
        )

    def test_unpack_transport_streams_rejects_bad_shape(self) -> None:
        hub = MCPClientHub("python", "stdio")

        with pytest.raises(RuntimeError, match="Unexpected transport stream shape"):
            hub._unpack_transport_streams(("only-one",))


class TestMCPClientHubOperationsWithoutRealServer:
    @pytest.mark.live_catalog
    def test_list_tools_uses_fake_session(self) -> None:
        session = FakeSession()
        hub = FakeHub(
            session,
            "python",
            "stdio",
        )

        tools = hub.list_tools()

        assert list(tools) == ["search"]
        assert tools["search"]["description"] == "Search documents."
        assert tools["search"]["return_type"] == ("str",)

    def test_call_tool_uses_fake_session(self) -> None:
        session = FakeSession()
        hub = FakeHub(
            session,
            "python",
            "stdio",
        )

        result = hub.call_tool("search", {"query": "hello"})

        assert session.called_tools == [("search", {"query": "hello"})]
        assert result == {
            "content": ["content"],
            "structuredContent": {"result": {"query": "hello"}},
            "isError": False,
        }

    def test_call_tool_rejects_blank_remote_name(self) -> None:
        hub = FakeHub(
            FakeSession(), "python", "stdio"
        )

        with pytest.raises(ValueError, match="remote_name"):
            hub.call_tool("   ", {"query": "hello"})

    def test_call_tool_rejects_non_mapping_inputs(self) -> None:
        hub = FakeHub(
            FakeSession(), "python", "stdio"
        )

        with pytest.raises(TypeError, match="inputs"):
            hub.call_tool("search", ["not", "mapping"])  # type: ignore[arg-type]

    @pytest.mark.live_catalog
    def test_construction_lets_a_list_failure_propagate(self) -> None:
        with pytest.raises(ValueError, match="boom"):
            FakeHub(FailingListSession(), "python", "stdio")

    def test_call_tool_lets_a_session_failure_propagate(self) -> None:
        hub = FakeHub(
            FailingCallSession(), "python", "stdio"
        )

        with pytest.raises(ValueError, match="boom"):
            hub.call_tool("search", {"query": "hello"})


@pytest.mark.live_catalog
class TestMCPClientHubNameFiltering:
    """include_names/exclude_names filter the stored catalog only --
    construction-time, discovery-only."""

    def test_include_names_narrows_list_tools(self) -> None:
        hub = FakeHub(
            FakeMultiToolSession(),
            "python",
            "stdio",
            include_names=["search"],
        )

        assert list(hub.list_tools()) == ["search"]

    def test_exclude_names_removes_from_list_tools(self) -> None:
        hub = FakeHub(
            FakeMultiToolSession(),
            "python",
            "stdio",
            exclude_names=["delete"],
        )

        assert list(hub.list_tools()) == ["search"]

    def test_include_names_entry_absent_from_available_is_silently_dropped(self) -> None:
        hub = FakeHub(
            FakeMultiToolSession(),
            "python",
            "stdio",
            include_names=["search", "does_not_exist"],
        )

        assert list(hub.list_tools()) == ["search"]

    def test_call_tool_ignores_the_filter(self) -> None:
        session = FakeMultiToolSession()
        hub = FakeHub(
            session,
            "python",
            "stdio",
            exclude_names=["delete"],
        )

        assert "delete" not in hub.list_tools()
        hub.call_tool("delete", {"query": "x"})

        assert session.called_tools == [("delete", {"query": "x"})]

    def test_filter_is_applied_to_the_stored_catalog(self) -> None:
        hub = FakeHub(
            FakeMultiToolSession(),
            "python",
            "stdio",
            exclude_names=["delete"],
        )

        assert list(hub._tools) == ["search"]

    def test_empty_include_names_raises_at_construction(self) -> None:
        with pytest.raises(ValueError):
            FakeHub(
                FakeMultiToolSession(),
                "python",
                "stdio",
                include_names=[],
            )

    def test_include_exclude_overlap_raises_at_construction(self) -> None:
        with pytest.raises(ValueError):
            FakeHub(
                FakeMultiToolSession(),
                "python",
                "stdio",
                include_names=["search"],
                exclude_names=["search"],
            )

    def test_to_config_reports_include_and_exclude_names(self) -> None:
        hub = FakeHub(
            FakeMultiToolSession(),
            "python",
            "stdio",
            include_names=["search"],
        )

        data = hub.to_config()

        assert data["include_names"] == ["search"]
        assert data["exclude_names"] is None


class TestMCPClientHubRefresh:
    def test_bare_refresh_is_valid_and_keeps_config(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"X-Old": "yes"},
        )

        assert hub.list_tools() == {}

        hub.refresh()

        assert hub.headers == {"X-Old": "yes"}
        assert hub.list_tools() == {"refreshed": {"n": 1}}

    def test_refresh_with_headers_updates_stored_headers(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        hub.refresh(headers={"X-New": "yes"})

        assert hub.headers == {"X-New": "yes"}
        assert hub.list_tools() == {"refreshed": {"n": 1}}

    def test_refresh_header_validation_applies(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        with pytest.raises(TypeError, match="headers must be a mapping"):
            hub.refresh(headers="bad")  # type: ignore[arg-type]

    def test_refresh_client_kwargs_alone_updates_only_client_kwargs(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"X-Old": "yes"},
            session_kwargs={"client_info": None},
        )

        hub.refresh(client_kwargs={"timeout": 10})

        assert hub.client_kwargs == {"timeout": 10}
        assert hub.headers == {"X-Old": "yes"}
        assert hub.session_kwargs == {"client_info": None}
        assert hub.list_tools() == {"refreshed": {"n": 1}}

    def test_refresh_session_kwargs_alone_updates_only_session_kwargs(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"X-Old": "yes"},
            client_kwargs={"timeout": 10},
        )

        hub.refresh(session_kwargs={"client_info": None})

        assert hub.session_kwargs == {"client_info": None}
        assert hub.headers == {"X-Old": "yes"}
        assert hub.client_kwargs == {"timeout": 10}
        assert hub.list_tools() == {"refreshed": {"n": 1}}

    def test_refresh_replaces_client_kwargs_wholesale_not_merged(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        hub.refresh(client_kwargs={"a": 1})
        hub.refresh(client_kwargs={"b": 2})

        assert hub.client_kwargs == {"b": 2}
        assert hub.list_tools() == {"refreshed": {"n": 2}}

    def test_refresh_client_kwargs_validation_applies(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")

        with pytest.raises(TypeError, match="client_kwargs must be a mapping"):
            hub.refresh(client_kwargs="bad")  # type: ignore[arg-type]

    def test_refresh_revalidates_streamable_http_collision(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/mcp",
            "streamable_http",
            headers={"Authorization": "Bearer x"},
        )

        with pytest.raises(ValueError, match="Cannot set both headers"):
            hub.refresh(client_kwargs={"http_client": object()})

    def test_refresh_collision_failure_does_not_mutate_stored_state(self) -> None:
        """A refresh() call that fails validation must leave headers/
        client_kwargs/session_kwargs exactly as they were — not partially
        applied despite the raise."""
        hub = MCPClientHub(
            "http://localhost:8000/mcp",
            "streamable_http",
            headers={"Authorization": "Bearer x"},
            session_kwargs={"client_info": None},
        )

        with pytest.raises(ValueError, match="Cannot set both headers"):
            hub.refresh(
                client_kwargs={"http_client": object()},
                session_kwargs={"client_info": "changed"},
            )

        assert hub.headers == {"Authorization": "Bearer x"}
        assert hub.client_kwargs is None
        assert hub.session_kwargs == {"client_info": None}


class FakeAsyncCM:
    """Minimal async context manager yielding a fixed value."""

    def __init__(self, value: Any) -> None:
        self._value = value

    async def __aenter__(self) -> Any:
        return self._value

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False


class FakeRealSession:
    """Stands in for `mcp.ClientSession` — just enough surface for
    `_connect_session`/`_do_operation` to reach `operation(session)`."""

    async def initialize(self) -> None:
        return None

    async def __aenter__(self) -> "FakeRealSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False


class TestDoOperationErrorWrapping:
    """
    Exercises the *real* (non-`FakeHub`-overridden) `_do_operation` by
    monkeypatching `stdio_client`/`ClientSession` at module scope so setup
    trivially succeeds without a real subprocess/server. Proves the
    that an exception raised by `operation` propagates unchanged.
    """

    def _make_hub(self, monkeypatch: pytest.MonkeyPatch) -> MCPClientHub:
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server_params: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )
        return MCPClientHub("python", "stdio")

    def test_exception_from_operation_passes_through_unchanged(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hub = self._make_hub(monkeypatch)

        async def op(session: Any) -> Any:
            raise RuntimeError("x: boom")

        with pytest.raises(RuntimeError, match=r"^x: boom$"):
            asyncio.run(hub._do_operation(op))

    def test_a_builtin_exception_from_operation_is_not_wrapped(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hub = self._make_hub(monkeypatch)

        async def op(session: Any) -> Any:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            asyncio.run(hub._do_operation(op))


class RecordingCall:
    """Captures every (args, kwargs) call and delegates to a return-value factory."""

    def __init__(self, return_value_factory: Callable[..., Any]) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self._return_value_factory = return_value_factory

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self._return_value_factory(*args, **kwargs)


async def _identity_op(session: Any) -> Any:
    return session


class TestDoOperationKwargsForwarding:
    """
    Proves client_kwargs/session_kwargs/read_timeout_seconds actually reach
    the underlying transport constructors and ClientSession, by
    monkeypatching those symbols with recording fakes (same style as
    `TestDoOperationErrorWrapping._make_hub`).
    """

    def test_stdio_forwards_client_kwargs_to_server_params(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = RecordingCall(lambda **kwargs: SimpleNamespace(**kwargs))
        monkeypatch.setattr(client_hub_module, "StdioServerParameters", recorder)
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub(
            "python", "stdio", client_kwargs={"cwd": "/tmp"}
        )
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["command"] == "python"
        assert kwargs["cwd"] == "/tmp"

    def test_sse_forwards_client_kwargs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = RecordingCall(lambda **kwargs: FakeAsyncCM(("read", "write")))
        monkeypatch.setattr(client_hub_module, "sse_client", recorder)
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            client_kwargs={"timeout": 10},
        )
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["url"] == "http://localhost:8000/sse"
        assert kwargs["timeout"] == 10

    def test_streamable_http_forwards_client_kwargs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = RecordingCall(lambda **kwargs: FakeAsyncCM(("read", "write")))
        monkeypatch.setattr(client_hub_module, "streamable_http_client", recorder)
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub(
            "http://localhost:8000/mcp",
            "streamable_http",
            client_kwargs={"terminate_on_close": False},
        )
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["url"] == "http://localhost:8000/mcp"
        assert kwargs["terminate_on_close"] is False

    def test_client_session_forwards_read_timeout_and_session_kwargs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server: FakeAsyncCM(("read", "write")),
        )
        recorder = RecordingCall(lambda *a, **k: FakeRealSession())
        monkeypatch.setattr(client_hub_module, "ClientSession", recorder)

        hub = MCPClientHub(
            "python",
            "stdio",
            read_timeout_seconds=12.5,
            session_kwargs={"client_info": None},
        )
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["read_timeout_seconds"] == 12.5
        assert kwargs["client_info"] is None

    def test_foreign_client_kwargs_key_surfaces_the_sdk_type_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_sse_client(
            url: str,
            headers: dict[str, Any] | None = None,
            timeout: float = 5,
            sse_read_timeout: float = 300,
        ) -> FakeAsyncCM:
            return FakeAsyncCM(("read", "write"))

        monkeypatch.setattr(client_hub_module, "sse_client", fake_sse_client)
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            client_kwargs={"env": {"X": "1"}},
        )

        # This failure originates in connection setup (an unexpected kwarg
        # rejected by sse_client): the SDK-level TypeError propagates as is.
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            asyncio.run(hub._do_operation(_identity_op))


class FakeRealCallableSession(FakeSession, FakeRealSession):
    """Combines FakeSession's list_tools()/call_tool() behavior with
    FakeRealSession's async-context-manager protocol (initialize/__aenter__/
    __aexit__) -- what standing in for `ClientSession` needs to support for
    persistent-mode tests that actually drive list_tools()/call_tool()
    through a live (faked) session, not just prove kwargs forwarding."""


class RecordingSessionFactory:
    """Builds a fresh FakeRealCallableSession per call and records how many
    times it was invoked -- proves session reuse (or lack of it) without
    needing a real transport/subprocess."""

    def __init__(self, session_cls: type = None) -> None:  # type: ignore[assignment]
        self.session_cls = session_cls or FakeRealCallableSession
        self.call_count = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        return self.session_cls()


def _patch_stdio_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_factory: RecordingSessionFactory | None = None,
) -> RecordingSessionFactory:
    factory = session_factory or RecordingSessionFactory()
    monkeypatch.setattr(
        client_hub_module,
        "stdio_client",
        lambda server_params: FakeAsyncCM(("read", "write")),
    )
    monkeypatch.setattr(client_hub_module, "ClientSession", factory)
    return factory


class TestMCPClientHubPersistentConnect:
    def test_persistent_construction_connects_eagerly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)

        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            assert factory.call_count == 1
            assert hub.is_connected is True
        finally:
            hub.close()

    def test_persistent_session_is_reused_across_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)

        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            hub.call_tool("search", {"query": "hi"})
            hub.call_tool("search", {"query": "hi"})
            hub.call_tool("search", {"query": "hi"})

            # One connect at construction, zero more across three calls.
            assert factory.call_count == 1
        finally:
            hub.close()

    def test_non_persistent_reconnects_every_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)

        hub = MCPClientHub("python", "stdio")

        hub.call_tool("search", {"query": "hi"})
        hub.call_tool("search", {"query": "hi"})

        assert factory.call_count == 2

    def test_persistent_construction_failure_leaves_no_running_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_stdio_client(server_params: Any) -> Any:
            raise RuntimeError("boom")

        monkeypatch.setattr(client_hub_module, "stdio_client", failing_stdio_client)

        before = threading.active_count()
        with pytest.raises(RuntimeError, match="boom"):
            MCPClientHub("python", "stdio", persistent=True)
        after = threading.active_count()

        assert after == before


class TestMCPClientHubClose:
    def test_close_is_idempotent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_stdio_fakes(monkeypatch)
        hub = MCPClientHub("python", "stdio", persistent=True)

        hub.close()
        assert hub.is_connected is False
        hub.close()  # second call: safe no-op
        assert hub.is_connected is False

    def test_close_on_non_persistent_hub_is_a_no_op(self) -> None:
        hub = MCPClientHub("python", "stdio")

        hub.close()  # must not raise -- nothing was ever opened

        assert hub.is_connected is False

    def test_use_after_close_falls_back_to_fresh_per_call_connect(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)
        hub = MCPClientHub("python", "stdio", persistent=True)
        hub.close()
        assert factory.call_count == 1

        result = hub.call_tool("search", {"query": "hi"})

        assert result["isError"] is False
        assert factory.call_count == 2  # a fresh, one-off connect, not a raise
        assert hub.is_connected is False  # still not held open afterward

    def test_context_manager_closes_on_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_stdio_fakes(monkeypatch)

        with MCPClientHub("python", "stdio", persistent=True) as hub:
            assert hub.is_connected is True

        assert hub.is_connected is False

    def test_atexit_registered_on_persistent_construction_and_unregistered_on_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_stdio_fakes(monkeypatch)
        registered: list[Any] = []
        unregistered: list[Any] = []
        monkeypatch.setattr(client_hub_module.atexit, "register", registered.append)
        monkeypatch.setattr(client_hub_module.atexit, "unregister", unregistered.append)

        hub = MCPClientHub("python", "stdio", persistent=True)
        assert registered == [hub.close]

        hub.close()
        assert unregistered == [hub.close]

    @pytest.mark.parametrize("use_async", [False, True], ids=["close", "async_close"])
    def test_close_clears_state_even_when_teardown_raises(
        self, monkeypatch: pytest.MonkeyPatch, use_async: bool
    ) -> None:
        _patch_stdio_fakes(monkeypatch)
        unregistered: list[Any] = []
        monkeypatch.setattr(client_hub_module.atexit, "unregister", unregistered.append)
        stops: list[Any] = []
        real_stop = client_hub_module.stop_background_loop

        def recording_stop(loop: Any, thread: Any) -> None:
            stops.append((loop, thread))
            real_stop(loop, thread)

        monkeypatch.setattr(client_hub_module, "stop_background_loop", recording_stop)

        hub = MCPClientHub("python", "stdio", persistent=True)
        loop, thread = hub._bg_loop, hub._bg_thread

        real_do_close = hub._do_close

        async def failing_close() -> None:
            await real_do_close()
            raise RuntimeError("teardown boom")

        monkeypatch.setattr(hub, "_do_close", failing_close)

        with pytest.raises(RuntimeError, match="teardown boom"):
            if use_async:
                asyncio.run(hub.async_close())
            else:
                hub.close()

        assert stops == [(loop, thread)]
        assert hub._bg_loop is None
        assert hub._bg_thread is None
        assert hub.is_connected is False
        assert unregistered == [hub.close]

        hub.close()  # second close is a no-op
        assert stops == [(loop, thread)]


class TestMCPClientHubPersistentRefresh:
    def test_refresh_on_persistent_sse_reconnects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingSessionFactory()
        monkeypatch.setattr(
            client_hub_module,
            "sse_client",
            lambda url, headers=None, **kw: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(client_hub_module, "ClientSession", factory)

        hub = MCPClientHub("http://localhost:8000/sse", "sse", persistent=True)
        try:
            assert factory.call_count == 1

            hub.refresh(headers={"X-New": "yes"})

            assert factory.call_count == 2
            assert hub.headers == {"X-New": "yes"}
            assert hub.is_connected is True
        finally:
            hub.close()

    def test_refresh_on_persistent_stdio_warns_and_respawns(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)
        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            assert factory.call_count == 1

            with caplog.at_level("WARNING"):
                hub.refresh(client_kwargs={"cwd": "/tmp"})

            assert factory.call_count == 2
            assert hub.client_kwargs == {"cwd": "/tmp"}
            assert any(
                "restarts the underlying server process" in record.message
                for record in caplog.records
            )
        finally:
            hub.close()

    def test_refresh_failure_on_persistent_hub_keeps_old_session_alive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        attempt = {"n": 0}

        def flaky_stdio_client(server_params: Any) -> Any:
            attempt["n"] += 1
            if attempt["n"] > 1:
                raise RuntimeError("second connect fails")
            return FakeAsyncCM(("read", "write"))

        monkeypatch.setattr(client_hub_module, "stdio_client", flaky_stdio_client)
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            with pytest.raises(RuntimeError, match="second connect fails"):
                hub.refresh(client_kwargs={"cwd": "/tmp"})

            # Rolled back: config unchanged, hub still connected on the
            # original session.
            assert hub.client_kwargs is None
            assert hub.is_connected is True
        finally:
            hub.close()


class SlowFakeSession(FakeRealCallableSession):
    """Yields control mid-call so concurrent dispatches onto the shared
    background loop actually get a chance to interleave."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        await asyncio.sleep(0.01)
        return await super().call_tool(name, arguments)


class TestMCPClientHubConcurrency:
    def test_concurrent_calls_against_one_persistent_hub_all_succeed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session = SlowFakeSession()
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server_params: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(client_hub_module, "ClientSession", lambda *a, **k: session)

        hub = MCPClientHub("python", "stdio", persistent=True)
        results: list[Any] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker(i: int) -> None:
            try:
                result = hub.call_tool("search", {"query": f"q{i}"})
                with lock:
                    results.append(result)
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        try:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

            assert errors == []
            assert len(results) == 5
            assert len(session.called_tools) == 5
        finally:
            hub.close()


class TestMCPClientHubToDictPersistence:
    def test_to_config_reflects_persistence_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_stdio_fakes(monkeypatch)
        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            data = hub.to_config()
            assert data["persistent"] is True
            assert "is_connected" not in data
            assert hub.is_connected is True
        finally:
            hub.close()

        assert hub.is_connected is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific subprocess/event-loop check")
class TestWindowsBackgroundLoopSubprocessSupport:
    """
    Regression guard, not a fix: confirms start_background_loop()'s loop
    actually supports subprocess spawning on Windows (the concrete gap this
    pass investigated -- see the spec's Validation notes). If a future
    dependency ever silently overrides the ambient asyncio event-loop
    policy, this test is what would catch it.
    """

    def test_background_loop_supports_anyio_subprocess(self) -> None:
        import anyio

        loop, thread = start_background_loop()
        try:

            async def spawn() -> bytes:
                process = await anyio.open_process([sys.executable, "--version"])
                try:
                    return await process.stdout.receive()
                finally:
                    await process.wait()

            future = asyncio.run_coroutine_threadsafe(spawn(), loop)
            output = future.result(timeout=15)
            assert b"Python" in output
        finally:
            stop_background_loop(loop, thread)


class TestConstructionContract:
    def test_two_required_arguments(self) -> None:
        hub = MCPClientHub("python", "stdio")

        assert hub.location == "python"
        assert hub.transport_mode == "stdio"
        assert hub.persistent is False
        assert hub.name is None

    def test_options_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            MCPClientHub("python", "stdio", ["server.py"])  # type: ignore[misc]

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_location_required_and_stripped_per_transport(self, blank: str) -> None:
        with pytest.raises(
            ValueError, match=r"stdio transport requires a non-empty location \(the command\)"
        ):
            MCPClientHub(blank, "stdio")

        for mode in ("sse", "streamable_http"):
            with pytest.raises(
                ValueError,
                match=rf"{mode} transport requires a non-empty location \(the URL\)",
            ):
                MCPClientHub(blank, mode)  # type: ignore[arg-type]

        assert MCPClientHub(" python ", "stdio").location == "python"
        assert MCPClientHub(" http://h/sse ", "sse").location == "http://h/sse"

    @pytest.mark.parametrize("bad", [None, 5, ["python"]])
    def test_non_str_location_raises_type_error(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="location must be a string"):
            MCPClientHub(bad, "stdio")

    @pytest.mark.parametrize("mode", ["sse", "streamable_http"])
    def test_args_on_non_stdio_raises(self, mode: str) -> None:
        with pytest.raises(ValueError, match="args is only valid for the stdio transport"):
            MCPClientHub("http://localhost:8000/x", mode, args=["a"])  # type: ignore[arg-type]

    def test_headers_on_stdio_raises(self) -> None:
        with pytest.raises(ValueError, match="headers are not valid for the stdio transport"):
            MCPClientHub("python", "stdio", headers={"X-Test": "yes"})

    def test_refresh_headers_rejected_for_stdio_non_persistent(self) -> None:
        hub = MCPClientHub("python", "stdio")

        with pytest.raises(ValueError, match="headers are not valid for the stdio transport"):
            hub.refresh(headers={"X-Test": "yes"})

        assert hub.headers is None

    def test_refresh_headers_rejected_for_stdio_persistent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)
        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            with pytest.raises(
                ValueError, match="headers are not valid for the stdio transport"
            ):
                hub.refresh(headers={"X-Test": "yes"})

            assert hub.headers is None
            assert factory.call_count == 1  # no respawn attempted
            assert hub.is_connected is True
        finally:
            hub.close()

    def test_env_and_cwd_travel_in_client_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingCall(lambda **kwargs: SimpleNamespace(**kwargs))
        monkeypatch.setattr(client_hub_module, "StdioServerParameters", recorder)
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub(
            "python", "stdio", client_kwargs={"env": {"A": "1"}, "cwd": "/tmp"}
        )
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["env"] == {"A": "1"}
        assert kwargs["cwd"] == "/tmp"


class TestName:
    def test_default_none(self) -> None:
        assert MCPClientHub("python", "stdio").name is None

    def test_valid_identifier_stored_and_in_to_config(self) -> None:
        hub = MCPClientHub("python", "stdio", name="files_1")

        assert hub.name == "files_1"
        assert hub.to_config()["name"] == "files_1"

    @pytest.mark.parametrize("bad", [5, ["a"], b"a"])
    def test_non_str_raises_type_error(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="name must be a string"):
            MCPClientHub("python", "stdio", name=bad)

    @pytest.mark.parametrize("bad", ["", " ", " a", "a ", "a\n", "a-b", "1a"])
    def test_empty_whitespace_and_non_identifier_raise_value_error(self, bad: str) -> None:
        with pytest.raises(ValueError, match="valid Python identifier"):
            MCPClientHub("python", "stdio", name=bad)

    @pytest.mark.parametrize("bad", ["class", "return", "None"])
    def test_keyword_raises_value_error(self, bad: str) -> None:
        with pytest.raises(ValueError, match="must not be a Python keyword"):
            MCPClientHub("python", "stdio", name=bad)

    def test_unicode_name_stored_and_in_to_config(self) -> None:
        hub = MCPClientHub("python", "stdio", name="имя")

        assert hub.name == "имя"
        assert hub.to_config()["name"] == "имя"

    def test_name_is_nfkc_normalized(self) -> None:
        hub = MCPClientHub("python", "stdio", name="ｈｕｂ")

        assert hub.name == "hub"

    def test_name_has_no_setter(self) -> None:
        hub = MCPClientHub("python", "stdio", name="files")

        with pytest.raises(AttributeError):
            hub.name = "other"  # type: ignore[misc]


class TestViews:
    def test_endpoint_and_command_views_are_gone(self) -> None:
        for hub in (
            MCPClientHub("python", "stdio"),
            MCPClientHub("http://localhost:8000/x", "sse"),
        ):
            assert not hasattr(hub, "endpoint")
            assert not hasattr(hub, "command")
            assert "endpoint" not in hub.to_config()
            assert "command" not in hub.to_config()

    def test_location_property(self) -> None:
        assert MCPClientHub("python", "stdio").location == "python"
        assert MCPClientHub("http://localhost:8000/sse", "sse").location == (
            "http://localhost:8000/sse"
        )


class TestAsyncCreate:
    def test_async_create_non_persistent(self) -> None:
        hub = asyncio.run(MCPClientHub.async_create("python", "stdio"))

        assert isinstance(hub, MCPClientHub)
        assert hub.location == "python"
        assert hub.persistent is False

    def test_async_create_persistent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_stdio_fakes(monkeypatch)

        hub = asyncio.run(MCPClientHub.async_create("python", "stdio", persistent=True))
        try:
            assert hub.is_connected is True
        finally:
            hub.close()

        assert hub.is_connected is False

    def test_async_create_forwards_options(self) -> None:
        hub = asyncio.run(
            MCPClientHub.async_create(
                "http://localhost:8000/sse",
                "sse",
                name="remote",
                read_timeout_seconds=7,
                headers={"X-Test": "yes"},
            )
        )

        assert hub.name == "remote"
        assert hub.read_timeout_seconds == 7.0
        assert hub.headers == {"X-Test": "yes"}


class TestToDict:
    def test_adds_name_and_location_and_keeps_redaction(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            name="remote",
            headers={"Authorization": "Bearer secret"},
        )

        data = hub.to_config()

        assert data["name"] == "remote"
        assert data["location"] == "http://localhost:8000/sse"
        assert data["needs"] == ["headers"]
        assert "Bearer secret" not in str(data)

    def test_needs_lists_every_withheld_setting_and_no_values(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            headers={"Authorization": "secret-header"},
            client_kwargs={"auth": "secret-client"},
            session_kwargs={"client_info": "secret-session"},
        )

        data = hub.to_config()

        assert data["needs"] == ["headers", "client_kwargs", "session_kwargs"]
        assert "secret" not in str(data)

    def test_empty_settings_give_no_needs(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse", "sse", headers={}, client_kwargs={}, session_kwargs={}
        )

        assert "needs" not in hub.to_config()

    def test_stdio_env_and_cwd_are_withheld(self) -> None:
        hub = MCPClientHub.stdio("python", env={"TOKEN": "secret"}, cwd="secret-dir")

        data = hub.to_config()

        assert data["needs"] == ["client_kwargs"]
        assert "secret" not in str(data)

    def test_its_own_entry_plus_the_needed_values_builds_an_equal_hub(self) -> None:
        hub = MCPClientHub(
            "http://localhost:8000/sse",
            "sse",
            name="remote",
            headers={"Authorization": "Bearer secret"},
            read_timeout_seconds=5,
            include_names=["search", "fetch"],
        )
        data = hub.to_config()
        settings = {key: value for key, value in data.items() if key not in ("type", "needs")}

        rebuilt = MCPClientHub(**settings, headers={"Authorization": "Bearer other"})

        assert rebuilt.to_config() == data

    def test_dumping_opens_no_connection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        hub = MCPClientHub("python", "stdio")

        def _refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("to_config must not connect")

        monkeypatch.setattr(MCPClientHub, "_connect_session", _refuse)
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", _refuse)

        assert hub.to_config()["location"] == "python"

    def test_needs_follows_a_refresh(self) -> None:
        hub = MCPClientHub("http://localhost:8000/sse", "sse")
        assert "needs" not in hub.to_config()

        hub.refresh(headers={"Authorization": "secret"})

        assert hub.to_config()["needs"] == ["headers"]


def _hub_snapshot(hub: MCPClientHub) -> dict[str, Any]:
    return {
        "location": hub.location,
        "transport_mode": hub.transport_mode,
        "args": hub.args,
        "name": hub.name,
        "persistent": hub.persistent,
        "headers": hub.headers,
        "read_timeout_seconds": hub.read_timeout_seconds,
        "include_names": hub.include_names,
        "exclude_names": hub.exclude_names,
        "client_kwargs": hub.client_kwargs,
        "session_kwargs": hub.session_kwargs,
        "to_config": hub.to_config(),
    }


class TestSecondaryConstructors:
    def test_stdio_equivalent_to_general_form(self) -> None:
        options: dict[str, Any] = {
            "name": "files",
            "read_timeout_seconds": 5,
            "include_names": ["read_file"],
            "client_kwargs": {"encoding": "utf-8"},
            "session_kwargs": {"sampling_callback": None},
        }

        built = MCPClientHub.stdio("python", ["server.py"], **options)
        general = MCPClientHub("python", "stdio", args=["server.py"], **options)

        assert _hub_snapshot(built) == _hub_snapshot(general)
        assert built.args == ("server.py",)

    def test_sse_equivalent_to_general_form(self) -> None:
        options: dict[str, Any] = {
            "name": "remote",
            "headers": {"X-Test": "yes"},
            "read_timeout_seconds": 3,
            "exclude_names": ["hidden"],
            "session_kwargs": {"sampling_callback": None},
        }

        built = MCPClientHub.sse("http://localhost:8000/sse", **options)
        general = MCPClientHub("http://localhost:8000/sse", "sse", **options)

        assert _hub_snapshot(built) == _hub_snapshot(general)
        assert built.transport_mode == "sse"

    def test_http_equivalent_to_general_form(self) -> None:
        options: dict[str, Any] = {
            "name": "remote",
            "headers": {"X-Test": "yes"},
            "read_timeout_seconds": 3,
            "include_names": ["search"],
            "client_kwargs": {"follow_redirects": True},
        }

        built = MCPClientHub.http("http://localhost:8000/mcp", **options)
        general = MCPClientHub("http://localhost:8000/mcp", "streamable_http", **options)

        assert _hub_snapshot(built) == _hub_snapshot(general)
        assert built.transport_mode == "streamable_http"

    def test_stdio_env_and_cwd_merge_into_client_kwargs(self) -> None:
        hub = MCPClientHub.stdio(
            "python",
            env={"A": "1"},
            cwd=Path("/tmp/x"),
            client_kwargs={"encoding": "utf-8"},
        )

        assert dict(hub.client_kwargs) == {
            "encoding": "utf-8",
            "env": {"A": "1"},
            "cwd": os.fspath(Path("/tmp/x")),
        }
        assert isinstance(hub.client_kwargs["cwd"], str)
        assert type(hub.client_kwargs["env"]) is dict

    def test_stdio_env_and_cwd_without_client_kwargs(self) -> None:
        hub = MCPClientHub.stdio("python", env={"A": "1"})

        assert dict(hub.client_kwargs) == {"env": {"A": "1"}}

    def test_stdio_env_cwd_do_not_mutate_callers_client_kwargs(self) -> None:
        source = {"encoding": "utf-8"}
        env = {"A": "1"}

        MCPClientHub.stdio("python", env=env, cwd="/tmp", client_kwargs=source)

        assert source == {"encoding": "utf-8"}
        assert env == {"A": "1"}

    def test_stdio_env_or_cwd_duplicated_in_client_kwargs_raises(self) -> None:
        with pytest.raises(ValueError, match=r"client_kwargs already sets \['env'\]"):
            MCPClientHub.stdio("python", env={"A": "1"}, client_kwargs={"env": {"B": "2"}})

        with pytest.raises(ValueError, match=r"client_kwargs already sets \['cwd'\]"):
            MCPClientHub.stdio("python", cwd="/tmp", client_kwargs={"cwd": "/other"})

        with pytest.raises(ValueError, match=r"client_kwargs already sets \['cwd', 'env'\]"):
            MCPClientHub.stdio(
                "python",
                env={"A": "1"},
                cwd="/tmp",
                client_kwargs={"env": {}, "cwd": "/other"},
            )

    def test_stdio_client_kwargs_env_without_named_env_is_untouched(self) -> None:
        hub = MCPClientHub.stdio("python", client_kwargs={"env": {"B": "2"}})

        assert dict(hub.client_kwargs) == {"env": {"B": "2"}}

    def test_stdio_non_mapping_client_kwargs_still_raises_init_error(self) -> None:
        with pytest.raises(TypeError, match="client_kwargs must be a mapping"):
            MCPClientHub.stdio("python", env={"A": "1"}, client_kwargs=["x"])  # type: ignore[arg-type]

    def test_stdio_env_cwd_reach_stdio_server_parameters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingCall(lambda **kwargs: SimpleNamespace(**kwargs))
        monkeypatch.setattr(client_hub_module, "StdioServerParameters", recorder)
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server: FakeAsyncCM(("read", "write")),
        )
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: FakeRealSession()
        )

        hub = MCPClientHub.stdio("python", env={"A": "1"}, cwd=Path("/tmp/x"))
        asyncio.run(hub._do_operation(_identity_op))

        _, kwargs = recorder.calls[0]
        assert kwargs["env"] == {"A": "1"}
        assert kwargs["cwd"] == os.fspath(Path("/tmp/x"))

    def test_classmethods_return_the_subclass(self) -> None:
        class SubHub(MCPClientHub):
            pass

        assert type(SubHub.stdio("python")) is SubHub
        assert type(SubHub.sse("http://localhost:8000/sse")) is SubHub
        assert type(SubHub.http("http://localhost:8000/mcp")) is SubHub

    def test_options_a_classmethod_does_not_declare_raise_type_error(self) -> None:
        with pytest.raises(TypeError):
            MCPClientHub.stdio("python", headers={"X-Test": "yes"})  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            MCPClientHub.sse("http://localhost:8000/sse", args=["a"])  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            MCPClientHub.http("http://localhost:8000/mcp", args=["a"])  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            MCPClientHub.sse("http://localhost:8000/sse", env={"A": "1"})  # type: ignore[call-arg]

    def test_persistent_stdio_via_classmethod_connects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)

        hub = MCPClientHub.stdio("python", persistent=True)
        try:
            assert hub.persistent is True
            assert hub.is_connected is True
            assert factory.call_count == 1
        finally:
            hub.close()

        assert hub.is_connected is False

    def test_signature_parity_with_init(self) -> None:
        init_params = dict(inspect.signature(MCPClientHub.__init__).parameters)
        del init_params["self"]

        expectations = {
            MCPClientHub.stdio: (
                {"location", "transport_mode", "headers"},
                {"command", "env", "cwd"},
            ),
            MCPClientHub.sse: ({"location", "transport_mode", "args"}, {"url"}),
            MCPClientHub.http: ({"location", "transport_mode", "args"}, {"url"}),
        }

        for method, (removed, added) in expectations.items():
            params = dict(inspect.signature(method).parameters)
            assert set(params) == (set(init_params) - removed) | added

            for pname in set(params) & set(init_params):
                assert params[pname].default == init_params[pname].default
                if pname != "args":
                    assert params[pname].kind == init_params[pname].kind == (
                        inspect.Parameter.KEYWORD_ONLY
                    )

        stdio_args = inspect.signature(MCPClientHub.stdio).parameters["args"]
        assert stdio_args.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


class _MultiToolRealSession(FakeMultiToolSession, FakeRealSession):
    """list_tools() of FakeMultiToolSession plus the async-context protocol."""


class _FailingListRealSession(FailingListSession, FakeRealSession):
    """A connectable session whose list_tools() raises."""


class _CountingCM(FakeAsyncCM):
    """Transport stand-in that counts exits (a closed candidate connection)."""

    exits = 0

    async def __aexit__(self, *exc_info: Any) -> bool:
        type(self).exits += 1
        return False


_STUB_CATALOG: dict[str, dict[str, Any]] = {
    "search": {"description": "Search documents."},
    "delete": {"description": "Delete a document."},
}


class _FetchRecorder:
    """Replaces MCPClientHub._fetch_tools, counting calls and returning a copy
    of a fixed catalog."""

    def __init__(self, catalog: dict[str, dict[str, Any]] | None = None) -> None:
        self.catalog = dict(_STUB_CATALOG if catalog is None else catalog)
        self.calls = 0

    def __call__(self) -> dict[str, dict[str, Any]]:
        self.calls += 1
        return dict(self.catalog)


class TestCatalogAtConstruction:
    def test_non_persistent_construction_fetches_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = _FetchRecorder()
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", recorder)

        hub = MCPClientHub("python", "stdio")

        assert recorder.calls == 1
        assert list(hub.list_tools()) == ["search", "delete"]

    def test_persistent_construction_fetches_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_stdio_fakes(monkeypatch)
        recorder = _FetchRecorder()
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", recorder)

        hub = MCPClientHub("python", "stdio", persistent=True)
        try:
            assert recorder.calls == 1
            assert list(hub.list_tools()) == ["search", "delete"]
        finally:
            hub.close()

    @pytest.mark.parametrize("persistent", [False, True], ids=["non_persistent", "persistent"])
    def test_list_tools_afterwards_makes_no_fetch_and_no_connection(
        self, monkeypatch: pytest.MonkeyPatch, persistent: bool
    ) -> None:
        factory = _patch_stdio_fakes(monkeypatch)
        recorder = _FetchRecorder()
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", recorder)

        hub = MCPClientHub("python", "stdio", persistent=persistent)
        try:
            connects_before = factory.call_count
            hub.list_tools()
            hub.list_tools()

            assert recorder.calls == 1
            assert factory.call_count == connects_before
        finally:
            hub.close()

    def test_list_tools_returns_a_copy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", _FetchRecorder())
        hub = MCPClientHub("python", "stdio")

        tools = hub.list_tools()
        tools["injected"] = {}
        del tools["search"]

        assert list(hub.list_tools()) == ["search", "delete"]

    def test_async_list_tools_is_gone(self) -> None:
        assert not hasattr(MCPClientHub, "async_list_tools")

    @pytest.mark.live_catalog
    @pytest.mark.parametrize("persistent", [False, True], ids=["non_persistent", "persistent"])
    def test_real_fetch_applies_filters_to_stored_catalog(
        self, monkeypatch: pytest.MonkeyPatch, persistent: bool
    ) -> None:
        _patch_stdio_fakes(
            monkeypatch, session_factory=RecordingSessionFactory(_MultiToolRealSession)
        )

        hub = MCPClientHub(
            "python", "stdio", persistent=persistent, exclude_names=["delete"]
        )
        try:
            assert list(hub.list_tools()) == ["search"]
            assert list(hub._tools) == ["search"]
        finally:
            hub.close()

    def test_failing_fetch_non_persistent_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(self: MCPClientHub) -> Any:
            raise ConnectionError("unreachable")

        monkeypatch.setattr(MCPClientHub, "_fetch_tools", failing)

        with pytest.raises(ConnectionError, match="unreachable"):
            MCPClientHub("python", "stdio")

    def test_failing_fetch_persistent_tears_down_and_raises_original(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_stdio_fakes(monkeypatch)
        registered: list[Any] = []
        monkeypatch.setattr(client_hub_module.atexit, "register", registered.append)
        created: list[MCPClientHub] = []

        def failing(self: MCPClientHub) -> Any:
            created.append(self)
            raise ConnectionError("list boom")

        monkeypatch.setattr(MCPClientHub, "_fetch_tools", failing)

        before = threading.active_count()
        with pytest.raises(ConnectionError, match="list boom"):
            MCPClientHub("python", "stdio", persistent=True)

        hub = created[0]
        assert hub._bg_loop is None
        assert hub._bg_thread is None
        assert hub.is_connected is False
        assert registered == []
        assert threading.active_count() == before


class TestGetTool:
    def test_hit_returns_the_stored_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", _FetchRecorder())
        hub = MCPClientHub("python", "stdio")

        assert hub.get_tool("search") == {"description": "Search documents."}

    def test_miss_names_the_tool_and_lists_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", _FetchRecorder())
        hub = MCPClientHub("python", "stdio")

        with pytest.raises(KeyError, match="'nope'") as excinfo:
            hub.get_tool("nope")

        assert "['delete', 'search']" in str(excinfo.value)

    def test_get_tool_does_not_fetch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = _FetchRecorder()
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", recorder)
        hub = MCPClientHub("python", "stdio")

        hub.get_tool("search")

        assert recorder.calls == 1


@pytest.mark.live_catalog
class TestRefreshRelists:
    @pytest.mark.parametrize("persistent", [False, True], ids=["non_persistent", "persistent"])
    def test_bare_refresh_replaces_the_catalog(
        self, monkeypatch: pytest.MonkeyPatch, persistent: bool
    ) -> None:
        factory = _patch_stdio_fakes(
            monkeypatch, session_factory=RecordingSessionFactory(_MultiToolRealSession)
        )
        hub = MCPClientHub("python", "stdio", persistent=persistent)
        try:
            assert list(hub.list_tools()) == ["search", "delete"]
            hub._tools = {"stale": {}}

            hub.refresh()

            assert list(hub.list_tools()) == ["search", "delete"]
            assert factory.call_count == 2  # construction + the re-list connection
        finally:
            hub.close()

    def test_non_persistent_failed_relist_leaves_everything_untouched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = _patch_stdio_fakes(
            monkeypatch, session_factory=RecordingSessionFactory(_MultiToolRealSession)
        )
        hub = MCPClientHub("python", "stdio", client_kwargs={"cwd": "/orig"})
        catalog_before = hub.list_tools()
        factory.session_cls = _FailingListRealSession

        with pytest.raises(ValueError, match="boom"):
            hub.refresh(client_kwargs={"cwd": "/new"})

        assert hub.client_kwargs == {"cwd": "/orig"}
        assert hub.list_tools() == catalog_before

    def test_persistent_failed_relist_rolls_back_and_closes_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _CountingCM.exits = 0
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server_params: _CountingCM(("read", "write")),
        )
        factory = RecordingSessionFactory(_MultiToolRealSession)
        monkeypatch.setattr(client_hub_module, "ClientSession", factory)

        hub = MCPClientHub("python", "stdio", persistent=True, client_kwargs={"cwd": "/orig"})
        try:
            original_session = hub._session
            original_holder = hub._holder_task
            catalog_before = hub.list_tools()
            factory.session_cls = _FailingListRealSession

            with pytest.raises(ValueError, match="boom"):
                hub.refresh(client_kwargs={"cwd": "/new"})

            assert hub.client_kwargs == {"cwd": "/orig"}
            assert hub.list_tools() == catalog_before
            assert hub._session is original_session
            assert hub._holder_task is original_holder
            assert hub.is_connected is True
            # Only the candidate connection was closed; the live one is open.
            assert _CountingCM.exits == 1
        finally:
            hub.close()


def _page_tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        description=f"Tool {name}.",
        inputSchema={"type": "object", "properties": {}, "required": []},
        outputSchema=None,
    )


class _TwoPageRealSession(FakeRealSession):
    """list_tools() serves page 1 (cursor 'page-2') and, when asked with that
    cursor through params, page 2 (no cursor)."""

    requests: list[Any] = []

    async def list_tools(self, params: Any = None) -> Any:
        cursor = getattr(params, "cursor", None)
        type(self).requests.append(cursor)
        if cursor is None:
            return SimpleNamespace(tools=[_page_tool("one")], next_cursor="page-2")
        assert cursor == "page-2"
        return SimpleNamespace(tools=[_page_tool("two")], next_cursor=None)


@pytest.mark.live_catalog
class TestListToolsPagination:
    def test_construction_and_refresh_merge_every_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _TwoPageRealSession.requests = []
        _patch_stdio_fakes(
            monkeypatch, session_factory=RecordingSessionFactory(_TwoPageRealSession)
        )

        hub = MCPClientHub("python", "stdio")
        try:
            assert sorted(hub.list_tools()) == ["one", "two"]
            assert _TwoPageRealSession.requests == [None, "page-2"]

            hub._tools = {}
            hub.refresh()

            assert sorted(hub.list_tools()) == ["one", "two"]
            assert _TwoPageRealSession.requests == [None, "page-2", None, "page-2"]
        finally:
            hub.close()

    def test_single_page_session_without_params_support_still_works(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # FakeSession.list_tools() takes no arguments and returns no cursor.
        _patch_stdio_fakes(
            monkeypatch, session_factory=RecordingSessionFactory(FakeRealCallableSession)
        )

        hub = MCPClientHub("python", "stdio")
        try:
            assert list(hub.list_tools()) == ["search"]
        finally:
            hub.close()


class TestCatalogCopies:
    @staticmethod
    def _nested_catalog() -> dict[str, dict[str, Any]]:
        return {
            "search": {
                "description": "Search.",
                "parameters": [{"name": "query"}],
                "raw_metadata": {"title": "Search", "tags": ["a"]},
            }
        }

    @pytest.mark.parametrize("via", ["list_tools", "get_tool"])
    def test_edits_to_returned_entries_never_reach_the_hub(
        self, monkeypatch: pytest.MonkeyPatch, via: str
    ) -> None:
        monkeypatch.setattr(
            MCPClientHub,
            "_fetch_tools",
            _FetchRecorder(self._nested_catalog()),
        )
        hub = MCPClientHub("python", "stdio")

        entry = hub.list_tools()["search"] if via == "list_tools" else hub.get_tool("search")
        entry["description"] = "changed"
        entry["parameters"].append({"name": "extra"})
        entry["parameters"][0]["name"] = "renamed"
        entry["raw_metadata"]["title"] = "changed"
        entry["raw_metadata"]["tags"].append("b")

        assert hub.get_tool("search") == self._nested_catalog()["search"]
        assert hub.list_tools() == self._nested_catalog()


class TestNonPersistentRefreshThreadSafety:
    def test_concurrent_refreshes_are_serialized_and_commit_one_whole_catalog(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = {"active": 0, "max": 0, "n": 0}
        state_lock = threading.Lock()

        async def slow_candidate(
            self: MCPClientHub, headers: Any, client_kwargs: Any, session_kwargs: Any
        ) -> dict:
            with state_lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
                state["n"] += 1
                mine = state["n"]
            await asyncio.sleep(0.05)
            with state_lock:
                state["active"] -= 1
            return {f"cat{mine}": {"n": mine}}

        monkeypatch.setattr(MCPClientHub, "_list_candidate", slow_candidate)
        hub = MCPClientHub("python", "stdio")
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                hub.refresh()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        try:
            threads = [threading.Thread(target=worker, daemon=True) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

            assert not any(t.is_alive() for t in threads)
            assert errors == []
            assert state["n"] == 4
            assert state["max"] == 1
            final = hub.list_tools()
            assert len(final) == 1
            ((name, entry),) = final.items()
            assert name == f"cat{entry['n']}"
        finally:
            hub.close()


class _ExitRecordingCM(FakeAsyncCM):
    exits: list[Any] = []

    async def __aexit__(self, *exc_info: Any) -> bool:
        type(self).exits.append(exc_info[0])
        return False


class _BlockingEnterSession(FakeRealSession):
    async def __aenter__(self) -> Any:
        await asyncio.Event().wait()  # never set; only cancellation ends this
        return self


class TestConnectCancellation:
    def test_cancelled_connect_closes_the_exit_stack(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ExitRecordingCM.exits = []
        monkeypatch.setattr(
            client_hub_module,
            "stdio_client",
            lambda server_params: _ExitRecordingCM(("read", "write")),
        )
        monkeypatch.setattr(
            client_hub_module, "ClientSession", lambda *a, **k: _BlockingEnterSession()
        )
        hub = MCPClientHub("python", "stdio")
        try:
            with pytest.raises(asyncio.TimeoutError):
                asyncio.run(
                    asyncio.wait_for(hub._connect_session(None, None, None), timeout=0.3)
                )

            # The transport that was already entered was unwound on cancellation.
            assert len(_ExitRecordingCM.exits) == 1
        finally:
            hub.close()

COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class _BadParamSession(FakeSession):
    async def list_tools(self) -> Any:
        good = SimpleNamespace(
            name="good",
            description="ok",
            inputSchema={"type": "object", "properties": {"q": {"type": "string"}}},
            outputSchema=None,
        )
        bad = SimpleNamespace(
            name="bad",
            description="keyword parameter",
            inputSchema={"type": "object", "properties": {"class": {"type": "string"}}},
            outputSchema=None,
        )
        return SimpleNamespace(tools=[good, bad])


class TestFilterBeforeBuild:
    @pytest.mark.live_catalog
    def test_excluding_a_bad_tool_lets_the_hub_construct(self) -> None:
        hub = FakeHub(_BadParamSession(), "python", "stdio", exclude_names=["bad"])
        assert list(hub.list_tools()) == ["good"]

    @pytest.mark.live_catalog
    def test_include_list_skips_the_bad_tool_too(self) -> None:
        hub = FakeHub(_BadParamSession(), "python", "stdio", include_names=["good"])
        assert list(hub.list_tools()) == ["good"]

    @pytest.mark.live_catalog
    def test_keeping_the_bad_tool_raises_the_clear_error(self) -> None:
        with pytest.raises(ValueError, match="MCP tool 'bad': parameter 'class'"):
            FakeHub(_BadParamSession(), "python", "stdio")
