from __future__ import annotations

import asyncio
import atexit
import copy
import logging
import os
import threading
from contextlib import AsyncExitStack
from types import MappingProxyType
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Literal,
    Mapping,
)

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from ..constants.core import HeaderValue, T
from ..exceptions import MCPConnectionError, MCPToolError
from ..utils.core import (
    apply_name_filter,
    normalize_headers,
    normalize_timeout_seconds,
    run_coro_async,
    run_coro_sync,
    start_background_loop,
    stop_background_loop,
    validate_name,
    validate_name_filter,
)
from ..utils.mcp import (
    _build_mcp_tool_metadata,
    _normalize_mcp_call_result,
)


__all__ = ["MCPClientHub"]

logger = logging.getLogger(__name__)


class MCPClientHub:
    """
    MCP transport/session hub, with an explicit connection-lifetime choice.

    The hub owns a fixed tool catalog: the remote tool metadata is fetched
    once at construction and replaced only by refresh(). list_tools() and
    get_tool() are local reads of that catalog (no network). A server that
    cannot be reached or listed fails construction. include_names/
    exclude_names are applied when the catalog is stored.

    persistent=False: the catalog fetch and every call_tool() open a fresh
    transport + ClientSession, use it once, and tear it down; nothing is
    held between operations.

    persistent=True: the transport + ClientSession are opened once, at
    construction, and held open across every subsequent call via one
    dedicated background event loop (utils/core.py's start_background_loop),
    for the identical cross-event-loop-safety reason A2AClientHub's own
    persistent gRPC channel needs one: ClientSession and every MCP transport
    (stdio/sse/streamable_http) are anyio task-group-owning resources whose
    live background tasks are pinned to the loop that created them.
    close()/async_close() are real, idempotent teardown; a persistent hub
    that's never explicitly closed still gets torn down automatically when
    the process exits normally (atexit-registered at construction), so a
    forgotten close() doesn't orphan the underlying stdio subprocess.

    Construction takes two required arguments, `location` (the command for
    stdio, the URL for sse and streamable_http) and `transport_mode`; every
    other option is keyword-only. `args` is stdio-only and `headers` is
    sse/streamable_http-only; the wrong transport raises. `env` and `cwd`
    for stdio travel in `client_kwargs`. A non-persistent stdio hub spawns
    the server process for every call.

    The secondary constructors `stdio`, `sse` and `http` fix the transport and
    expose only its options; each builds the same hub as the matching general
    call. `stdio` takes `env` and `cwd` and carries them in `client_kwargs`.

    Immutable identity: location, transport_mode, name, args, persistent,
    include_names, exclude_names. Mutable through refresh() only: headers,
    client_kwargs, session_kwargs. read_timeout_seconds is fixed at
    construction.

    include_names/exclude_names filter the stored catalog only --
    discovery-only, not enforced on call_tool()/async_call_tool(), which
    remain callable by any remote name regardless of this filter.

    Lifecycle: a persistent hub holds a background thread, an event loop and
    (for stdio) a server subprocess until close(). Use the hub in a `with`
    block or call close() yourself. A forgotten hub is closed at normal
    process exit through its atexit registration, which also keeps the hub
    alive until then. That close() waits for teardown, so an unresponsive
    server can slow process exit.

    Limits: a persistent hub whose server dies still reports connected and
    its calls fail until refresh(...) reconnects (there is no automatic
    reconnect); refresh()/close() can fail a call already in flight on the
    old connection.
    """

    def __init__(
        self,
        location: str,
        transport_mode: Literal["stdio", "sse", "streamable_http"],
        *,
        args: list[str] | None = None,
        headers: Mapping[str, HeaderValue] | None = None,
        name: str | None = None,
        persistent: bool = False,
        read_timeout_seconds: float | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        session_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        mode = str(transport_mode).strip()
        if mode not in {"stdio", "sse", "streamable_http"}:
            raise ValueError(
                "transport_mode must be one of: 'stdio', 'sse', 'streamable_http'."
            )

        if not isinstance(persistent, bool):
            raise TypeError("persistent must be a bool.")

        if not isinstance(location, str):
            raise ValueError("location must be a string.")
        normalized_location = location.strip()
        if not normalized_location:
            what = "the command" if mode == "stdio" else "the URL"
            raise ValueError(
                f"{mode} transport requires a non-empty location ({what})."
            )

        normalized_args: tuple[str, ...] | None = None
        if args is not None:
            if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
                raise ValueError("args must be a list of strings when provided.")
            if mode != "stdio":
                raise ValueError("args is only valid for the stdio transport.")
            normalized_args = tuple(args)

        normalized_headers = normalize_headers(headers)
        self._validate_headers_for_transport(mode, normalized_headers)

        normalized_name = None if name is None else validate_name(name, "name")

        normalized_read_timeout_seconds: float | None = (
            normalize_timeout_seconds(read_timeout_seconds, "read_timeout_seconds")
            if read_timeout_seconds is not None
            else None
        )
        normalized_client_kwargs = self._normalize_kwargs_mapping(
            client_kwargs, param_name="client_kwargs"
        )
        normalized_session_kwargs = self._normalize_kwargs_mapping(
            session_kwargs, param_name="session_kwargs"
        )
        normalized_include_names, normalized_exclude_names = validate_name_filter(
            include_names, exclude_names
        )

        self._validate_streamable_http_collision(
            transport_mode=mode,
            headers=normalized_headers,
            client_kwargs=normalized_client_kwargs,
        )

        self._transport_mode: Literal["stdio", "sse", "streamable_http"] = mode
        self._location: str = normalized_location
        self._name: str | None = normalized_name
        self._args: tuple[str, ...] | None = normalized_args
        self._headers: Mapping[str, str] | None = normalized_headers
        self._read_timeout_seconds: float | None = normalized_read_timeout_seconds
        self._client_kwargs: Dict[str, Any] | None = normalized_client_kwargs
        self._session_kwargs: Dict[str, Any] | None = normalized_session_kwargs
        self._include_names: frozenset[str] | None = normalized_include_names
        self._exclude_names: frozenset[str] | None = normalized_exclude_names
        self._persistent: bool = persistent
        self._tools: Dict[str, Dict[str, Any]] = {}

        # Persistent-connection state -- None/absent unless persistent=True.
        # No self._exit_stack field: the AsyncExitStack that opens the
        # transport/session lives entirely inside _run_persistent_session's
        # own local scope, since it must be entered *and* exited by that one
        # task (see _run_persistent_session's docstring). self._close_event/
        # self._holder_task are the external handles used to ask that task
        # to close and to know when it actually has.
        self._bg_loop: asyncio.AbstractEventLoop | None = None
        self._bg_thread: threading.Thread | None = None
        self._close_event: asyncio.Event | None = None
        self._holder_task: "asyncio.Task[None] | None" = None
        self._session: ClientSession | None = None
        # Created unconditionally regardless of mode -- modern asyncio.Lock
        # is not loop-bound at construction, so this is safe to create here
        # even though it may later be awaited from the background loop's
        # own thread. Guards close()/refresh() against racing each other.
        self._lock: asyncio.Lock = asyncio.Lock()
        # Serializes non-persistent refresh() calls. An asyncio lock cannot do
        # that: each such call runs on its own throwaway loop, so a thread
        # lock is needed.
        self._refresh_thread_lock: threading.Lock = threading.Lock()

        if not persistent:
            self._tools = self._fetch_tools()
            return

        self._bg_loop, self._bg_thread = start_background_loop()
        try:
            self._session, self._close_event, self._holder_task = run_coro_sync(
                self._spawn_holder(
                    self._headers, self._client_kwargs, self._session_kwargs
                ),
                loop=self._bg_loop,
            )
        except Exception:
            stop_background_loop(self._bg_loop, self._bg_thread)
            self._bg_loop = None
            self._bg_thread = None
            raise

        try:
            self._tools = self._fetch_tools()
        except Exception:
            # The session is open: tear it down through close(), but let the
            # original fetch error be the one that propagates.
            try:
                self.close()
            except Exception:
                logger.warning(
                    "MCPClientHub: close() failed while unwinding a failed "
                    "catalog fetch.",
                    exc_info=True,
                )
            raise

        # Self-contained safety net: if the process exits normally
        # without an explicit close(), still tear down the held
        # connection (and any spawned stdio subprocess) rather than
        # orphaning it. Unregistered by close() itself.
        atexit.register(self.close)

    def _fetch_tools(self) -> Dict[str, Dict[str, Any]]:
        """List the remote tools (on the live session when persistent, one
        throwaway connection otherwise); the list operation applies the name filters."""
        return run_coro_sync(
            self._do_operation(self._list_tools_op()), loop=self._bg_loop
        )

    @classmethod
    async def async_create(
        cls,
        location: str,
        transport_mode: Literal["stdio", "sse", "streamable_http"],
        **options: Any,
    ) -> MCPClientHub:
        """Non-blocking construction: a persistent hub connects inside
        __init__ through a blocking run_coro_sync, so the constructor runs
        on a worker thread. Takes the same options as __init__."""
        return await asyncio.to_thread(cls, location, transport_mode, **options)

    @classmethod
    def stdio(
        cls,
        command: str,
        args: list[str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        name: str | None = None,
        persistent: bool = False,
        read_timeout_seconds: float | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        session_kwargs: Mapping[str, Any] | None = None,
    ) -> "MCPClientHub":
        """
        A stdio hub: `command` is the server command, `args` its arguments.

        `env` and `cwd` are merged into `client_kwargs` (a copy; the caller's
        mapping is never mutated); naming either in both places raises.
        """
        extra: dict[str, Any] = {}
        if env is not None:
            extra["env"] = dict(env)
        if cwd is not None:
            extra["cwd"] = os.fspath(cwd)

        merged = client_kwargs
        if extra and isinstance(client_kwargs, Mapping):
            clash = extra.keys() & client_kwargs.keys()
            if clash:
                raise ValueError(
                    f"client_kwargs already sets {sorted(clash)!r}; pass env/cwd "
                    "either by name or inside client_kwargs, not both."
                )
            merged = {**client_kwargs, **extra}
        elif extra and client_kwargs is None:
            merged = extra

        return cls(
            command,
            "stdio",
            args=args,
            name=name,
            persistent=persistent,
            read_timeout_seconds=read_timeout_seconds,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=merged,
            session_kwargs=session_kwargs,
        )

    @classmethod
    def sse(
        cls,
        url: str,
        *,
        headers: Mapping[str, HeaderValue] | None = None,
        name: str | None = None,
        persistent: bool = False,
        read_timeout_seconds: float | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        session_kwargs: Mapping[str, Any] | None = None,
    ) -> "MCPClientHub":
        """An SSE hub at `url`."""
        return cls(
            url,
            "sse",
            headers=headers,
            name=name,
            persistent=persistent,
            read_timeout_seconds=read_timeout_seconds,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=client_kwargs,
            session_kwargs=session_kwargs,
        )

    @classmethod
    def http(
        cls,
        url: str,
        *,
        headers: Mapping[str, HeaderValue] | None = None,
        name: str | None = None,
        persistent: bool = False,
        read_timeout_seconds: float | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        session_kwargs: Mapping[str, Any] | None = None,
    ) -> "MCPClientHub":
        """A streamable-HTTP hub at `url`."""
        return cls(
            url,
            "streamable_http",
            headers=headers,
            name=name,
            persistent=persistent,
            read_timeout_seconds=read_timeout_seconds,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=client_kwargs,
            session_kwargs=session_kwargs,
        )

    @staticmethod
    def _validate_headers_for_transport(
        transport_mode: str,
        headers: Mapping[str, str] | None,
    ) -> None:
        """Raise if headers are given for the stdio transport. Takes explicit
        candidate values (not self.*) so refresh() can validate before
        committing."""
        if transport_mode == "stdio" and headers is not None:
            raise ValueError("headers are not valid for the stdio transport.")

    @staticmethod
    def _normalize_kwargs_mapping(
        value: Mapping[str, Any] | None,
        *,
        param_name: str,
    ) -> Dict[str, Any] | None:
        """Validate an escape-hatch kwargs bucket is a mapping (or None)."""
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError(f"{param_name} must be a mapping when provided.")
        return dict(value)

    @staticmethod
    def _validate_streamable_http_collision(
        *,
        transport_mode: str,
        headers: Mapping[str, str] | None,
        client_kwargs: Mapping[str, Any] | None,
    ) -> None:
        """Raise if headers and client_kwargs['http_client'] both target the
        same auth surface under transport_mode="streamable_http". Takes
        explicit candidate values (not self.*) so callers can validate
        before committing a mutation."""
        if (
            transport_mode == "streamable_http"
            and headers is not None
            and client_kwargs is not None
            and "http_client" in client_kwargs
        ):
            raise ValueError(
                "Cannot set both headers and client_kwargs['http_client'] "
                "under transport_mode='streamable_http'; both configure the "
                "same underlying auth surface."
            )

    @property
    def transport_mode(self) -> Literal["stdio", "sse", "streamable_http"]:
        return self._transport_mode

    @property
    def location(self) -> str:
        return self._location

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def args(self) -> tuple[str, ...] | None:
        return self._args

    @property
    def headers(self) -> Mapping[str, str] | None:
        return self._headers

    @property
    def read_timeout_seconds(self) -> float | None:
        return self._read_timeout_seconds

    @property
    def client_kwargs(self) -> Mapping[str, Any] | None:
        """Read-only view; mutate via refresh(client_kwargs=...)."""
        return MappingProxyType(self._client_kwargs) if self._client_kwargs is not None else None

    @property
    def session_kwargs(self) -> Mapping[str, Any] | None:
        """Read-only view; mutate via refresh(session_kwargs=...)."""
        return MappingProxyType(self._session_kwargs) if self._session_kwargs is not None else None

    @property
    def persistent(self) -> bool:
        return self._persistent

    @property
    def include_names(self) -> frozenset[str] | None:
        return self._include_names

    @property
    def exclude_names(self) -> frozenset[str] | None:
        return self._exclude_names

    @property
    def is_connected(self) -> bool:
        """
        True iff this hub currently holds a live, open session.

        Always False for a non-persistent hub (nothing is held between
        calls) and False for a persistent hub after close().
        """
        return self._session is not None

    def refresh(
        self,
        headers: Mapping[str, HeaderValue] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        session_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Re-list the remote tools and replace the stored catalog, optionally
        updating request/session configuration first.

        Each provided bucket wholesale-replaces its stored value (never
        merged); a bare refresh() just re-lists. Validation runs against the
        resolved candidate values and the re-list runs on a candidate
        connection before anything is committed, so a failed refresh()
        leaves stored config, session and catalog untouched.

        Non-persistent hubs (and persistent hubs after close()): opens one
        throwaway connection to list, then commits.

        Persistent, connected hubs: sse/streamable_http reconnect
        transparently. stdio fully restarts the underlying server process
        (a warning is logged when this happens) -- there is no cheaper way
        to apply new stdio launch config to an already-running process.
        """
        if self._bg_loop is None:
            with self._refresh_thread_lock:
                resolved_headers, resolved_client_kwargs, resolved_session_kwargs = (
                    self._resolve_refresh(headers, client_kwargs, session_kwargs)
                )
                tools = run_coro_sync(
                    self._list_candidate(
                        resolved_headers, resolved_client_kwargs, resolved_session_kwargs
                    )
                )

                self._headers = resolved_headers
                self._client_kwargs = resolved_client_kwargs
                self._session_kwargs = resolved_session_kwargs
                self._tools = tools
            return

        run_coro_sync(
            self._do_refresh(headers, client_kwargs, session_kwargs), loop=self._bg_loop
        )

    def _resolve_refresh(
        self,
        headers: Mapping[str, HeaderValue] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
    ) -> tuple[
        Mapping[str, str] | None, Dict[str, Any] | None, Dict[str, Any] | None
    ]:
        """Resolve refresh() candidates (a provided bucket replaces, an omitted
        one keeps the stored value) and validate them; commits nothing."""
        resolved_headers = (
            normalize_headers(headers) if headers is not None else self._headers
        )
        resolved_client_kwargs = (
            self._normalize_kwargs_mapping(client_kwargs, param_name="client_kwargs")
            if client_kwargs is not None
            else self._client_kwargs
        )
        resolved_session_kwargs = (
            self._normalize_kwargs_mapping(session_kwargs, param_name="session_kwargs")
            if session_kwargs is not None
            else self._session_kwargs
        )

        self._validate_headers_for_transport(self._transport_mode, resolved_headers)
        self._validate_streamable_http_collision(
            transport_mode=self._transport_mode,
            headers=resolved_headers,
            client_kwargs=resolved_client_kwargs,
        )
        return resolved_headers, resolved_client_kwargs, resolved_session_kwargs

    async def _list_candidate(
        self,
        headers: Mapping[str, str] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
    ) -> Dict[str, Dict[str, Any]]:
        """Connect with candidate config, list the tools, close; returns the
        name-filtered catalog. Commits nothing."""
        stack, session = await self._connect_session(headers, client_kwargs, session_kwargs)
        try:
            return await self._run_operation(self._list_tools_op(), session)
        finally:
            await stack.aclose()

    async def _do_refresh(
        self,
        headers: Mapping[str, HeaderValue] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
    ) -> None:
        """Persistent-mode refresh core. Guarded by self._lock so a
        concurrent refresh() or close() can't interleave inconsistently.
        Builds and validates the new connection before committing it --
        a failure here leaves stored config and the live session untouched."""
        async with self._lock:
            resolved_headers, resolved_client_kwargs, resolved_session_kwargs = (
                self._resolve_refresh(headers, client_kwargs, session_kwargs)
            )

            if self._transport_mode == "stdio":
                logger.warning(
                    "Refreshing a persistent stdio MCPClientHub restarts the "
                    "underlying server process; any process-local state it "
                    "held is discarded."
                )

            new_session, new_close_event, new_holder_task = await self._spawn_holder(
                resolved_headers, resolved_client_kwargs, resolved_session_kwargs
            )

            try:
                new_tools = await self._run_operation(self._list_tools_op(), new_session)
            except BaseException:
                # Roll back: retire the candidate session, commit nothing.
                new_close_event.set()
                try:
                    await new_holder_task
                except Exception:
                    pass
                raise

            old_close_event, old_holder_task = self._close_event, self._holder_task
            self._tools = new_tools
            self._session = new_session
            self._close_event = new_close_event
            self._holder_task = new_holder_task
            self._headers = resolved_headers
            self._client_kwargs = resolved_client_kwargs
            self._session_kwargs = resolved_session_kwargs

            # Retire the old connection through its own holder task -- the
            # same task-affinity requirement close() has to respect applies
            # here too (see _run_persistent_session's docstring).
            old_close_event.set()
            try:
                await old_holder_task
            except Exception:
                # Best-effort; the refresh itself already succeeded, a
                # failure closing the now-discarded old connection shouldn't
                # surface as a refresh() failure.
                pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "location": self.location,
            "transport_mode": self.transport_mode,
            "args": list(self.args) if self.args is not None else None,
            "has_headers": self.headers is not None,
            "header_keys": sorted(self.headers.keys()) if self.headers is not None else [],
            "read_timeout_seconds": self.read_timeout_seconds,
            "has_client_kwargs": self._client_kwargs is not None,
            "client_kwargs_keys": (
                sorted(self._client_kwargs.keys()) if self._client_kwargs is not None else []
            ),
            "has_session_kwargs": self._session_kwargs is not None,
            "session_kwargs_keys": (
                sorted(self._session_kwargs.keys()) if self._session_kwargs is not None else []
            ),
            "persistent": self.persistent,
            "is_connected": self.is_connected,
            "include_names": sorted(self.include_names) if self.include_names is not None else None,
            "exclude_names": sorted(self.exclude_names) if self.exclude_names is not None else None,
        }

    def _unpack_transport_streams(self, transport: Any) -> tuple[Any, Any]:
        if isinstance(transport, tuple):
            if len(transport) == 2:
                read_stream, write_stream = transport
                return read_stream, write_stream
            if len(transport) == 3:
                read_stream, write_stream, _ = transport
                return read_stream, write_stream

        raise MCPConnectionError(
            f"Unexpected transport stream shape for {self.transport_mode}: {type(transport)!r}"
        )

    async def _connect_session(
        self,
        headers: Mapping[str, str] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
    ) -> tuple[AsyncExitStack, ClientSession]:
        """
        Build one fresh (AsyncExitStack, ClientSession) pair, without
        closing it. Takes headers/client_kwargs/session_kwargs explicitly
        (rather than always reading self.*) so refresh() can build-and-
        validate a candidate connection before committing it.

        The AsyncExitStack is entered manually (not via `async with`) so it
        can outlive this coroutine call -- callers that want a fresh,
        immediately-torn-down connection are responsible for closing it
        themselves (see _do_operation's non-persistent path).
        """
        transport_kwargs = dict(client_kwargs) if client_kwargs is not None else {}

        stack = AsyncExitStack()
        await stack.__aenter__()

        try:
            if self.transport_mode == "stdio":
                server_params = StdioServerParameters(
                    command=self.location,
                    args=list(self.args or ()),
                    **transport_kwargs,
                )
                client_context = stdio_client(server_params)

            elif self.transport_mode == "sse":
                headers_dict = dict(headers) if headers is not None else None
                client_context = sse_client(
                    url=self.location,
                    headers=headers_dict,
                    **transport_kwargs,
                )

            else:
                if headers is not None:
                    http_client = await stack.enter_async_context(
                        httpx.AsyncClient(
                            headers=dict(headers),
                            follow_redirects=True,
                        )
                    )
                    client_context = streamable_http_client(
                        url=self.location,
                        http_client=http_client,
                        **transport_kwargs,
                    )
                else:
                    client_context = streamable_http_client(
                        url=self.location,
                        **transport_kwargs,
                    )

            transport = await stack.enter_async_context(client_context)
            read_stream, write_stream = self._unpack_transport_streams(transport)

            resolved_session_kwargs = dict(session_kwargs) if session_kwargs is not None else {}
            session = await stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=self._read_timeout_seconds,
                    **resolved_session_kwargs,
                )
            )
            await session.initialize()
            return stack, session

        except (MCPConnectionError, MCPToolError):
            # AsyncExitStack's manual/unscoped form does not auto-unwind
            # already-entered contexts when a later enter_async_context call
            # raises -- unwind explicitly before propagating.
            await stack.aclose()
            raise
        except Exception as exc:
            await stack.aclose()
            raise MCPConnectionError(
                f"Failed to establish MCP session ({self.transport_mode}): {exc}"
            ) from exc
        except BaseException:
            # Cancellation must not orphan an already-entered transport
            # (e.g. a stdio subprocess).
            await stack.aclose()
            raise

    async def _run_persistent_session(
        self,
        headers: Mapping[str, str] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
        ready: asyncio.Event,
        close_event: asyncio.Event,
        result_box: Dict[str, Any],
    ) -> None:
        """
        Owns one persistent session's entire open-through-close lifecycle
        within a single asyncio Task.

        ClientSession and every MCP transport (stdio/sse/streamable_http)
        are built on anyio task groups, whose cancel scopes may only be
        exited by the same Task that entered them -- confirmed by direct
        reproduction: dispatching "open" (at construction) and "close" (at
        a later close()/refresh() call) as two independently-dispatched
        coroutines via run_coroutine_threadsafe, each becoming its own Task,
        raised "Attempted to exit cancel scope in a different task than it
        was entered in" the moment the second one tried to close what the
        first one opened. This is stricter than the same-*loop* requirement
        A2AClientHub's gRPC/httpx resources have -- those aren't anyio
        task-group-owning, so A2AClientHub's close() dispatching as its own
        separate task is safe there but not transferable here.

        Stays alive (parked on close_event.wait()) after signaling ready,
        so the *same* task that opened the connection is still the one
        running when it's later asked to close it.
        """
        try:
            stack, session = await self._connect_session(headers, client_kwargs, session_kwargs)
        except Exception as exc:
            result_box["error"] = exc
            ready.set()
            return

        result_box["session"] = session
        ready.set()
        await close_event.wait()
        await stack.aclose()

    async def _spawn_holder(
        self,
        headers: Mapping[str, str] | None,
        client_kwargs: Mapping[str, Any] | None,
        session_kwargs: Mapping[str, Any] | None,
    ) -> tuple[ClientSession, asyncio.Event, "asyncio.Task[None]"]:
        """
        Must be called from a coroutine already running on self._bg_loop
        (dispatched there via run_coro_sync/run_coro_async, or awaited
        directly from another coroutine already running on it, e.g.
        _do_refresh).

        Starts a new _run_persistent_session task and waits for it to
        either connect successfully or fail. On success, returns
        (session, close_event, task): the caller commits `session` as the
        live one, and holds onto close_event/task to signal and await a
        later close (see close()/_do_close() and _do_refresh()). On
        failure, raises the already-typed MCPConnectionError directly --
        the task has already returned by that point, nothing further to
        signal or await.
        """
        close_event = asyncio.Event()
        ready = asyncio.Event()
        result_box: Dict[str, Any] = {}

        task = asyncio.create_task(
            self._run_persistent_session(
                headers, client_kwargs, session_kwargs, ready, close_event, result_box
            )
        )
        await ready.wait()

        if "error" in result_box:
            raise result_box["error"]

        return result_box["session"], close_event, task

    async def _do_operation(
        self,
        operation: Callable[[ClientSession], Awaitable[T]],
    ) -> T:
        """
        Run operation against the live, held-open session (persistent mode,
        currently connected), or against a fresh session that's opened,
        used, and closed within this one call (non-persistent mode, or a
        persistent hub after close()).

        A typed MCPConnectionError/MCPToolError raised by operation is
        already meaningful and passes through unwrapped; any other
        exception is wrapped as MCPConnectionError -- a blanket safety net
        around every operation, even though _list_tools_op/_call_tool_op
        already wrap their specific failure points too.
        """
        if self._session is not None:
            return await self._run_operation(operation, self._session)

        stack, session = await self._connect_session(
            self._headers, self._client_kwargs, self._session_kwargs
        )
        try:
            return await self._run_operation(operation, session)
        finally:
            await stack.aclose()

    async def _run_operation(
        self,
        operation: Callable[[ClientSession], Awaitable[T]],
        session: ClientSession,
    ) -> T:
        try:
            return await operation(session)
        except (MCPConnectionError, MCPToolError):
            raise
        except Exception as exc:
            raise MCPConnectionError(
                f"Failed MCP operation ({self.transport_mode}): {exc}"
            ) from exc

    def close(self) -> None:
        """
        Real teardown for persistent mode; a no-op for non-persistent
        (nothing held between calls). Idempotent -- self._bg_loop is None
        both before construction ever ran in persistent mode and after this
        has already run once, so a second call is a safe no-op.
        """
        if self._bg_loop is None:
            return
        loop, thread = self._bg_loop, self._bg_thread
        try:
            run_coro_sync(self._do_close(), loop=loop)
        finally:
            stop_background_loop(loop, thread)
            self._reset_persistent_state()

    async def async_close(self) -> None:
        """Async counterpart to close()."""
        if self._bg_loop is None:
            return
        loop, thread = self._bg_loop, self._bg_thread
        try:
            await run_coro_async(self._do_close(), loop=loop)
        finally:
            stop_background_loop(loop, thread)
            self._reset_persistent_state()

    def _reset_persistent_state(self) -> None:
        """Drop every persistent-connection handle and the atexit hook. Runs
        in close()'s finally, so the hub always ends closed even when the
        teardown itself raised."""
        atexit.unregister(self.close)
        self._bg_loop = None
        self._bg_thread = None
        self._close_event = None
        self._holder_task = None
        self._session = None

    async def _do_close(self) -> None:
        """
        Guarded by self._lock so close() can't race an in-flight refresh().
        Signals the holder task to proceed past its close_event.wait() and
        awaits it -- the actual stack.aclose() runs inside that task, the
        same one that originally opened it (see _run_persistent_session's
        docstring for why that matters).
        """
        async with self._lock:
            self._close_event.set()
            await self._holder_task

    def __enter__(self) -> "MCPClientHub":
        """No-op: persistent mode is already connected by construction;
        non-persistent mode has nothing to open. Returns self either way."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Calls close() unconditionally; a no-op for non-persistent hubs
        via close()'s own guard. No async counterpart; use async_close()."""
        self.close()

    def _list_tools_op(self) -> Callable[[ClientSession], Awaitable[Dict[str, Dict[str, Any]]]]:
        """The list-tools operation shared by the construction fetch and refresh().

        Filter first, build second: the name filters run on the raw tool names
        and metadata is built only for the kept tools, so a tool the user
        excluded can never fail the refresh.
        """

        async def _op(session: ClientSession) -> Dict[str, Dict[str, Any]]:
            raw: dict[str, Any] = {}
            cursor: str | None = None
            while True:
                try:
                    tools_result = await (
                        session.list_tools()
                        if cursor is None
                        else session.list_tools(
                            params=types.PaginatedRequestParams(cursor=cursor)
                        )
                    )
                except Exception as exc:
                    raise MCPConnectionError(f"Failed to list MCP tools: {exc}") from exc

                raw_tools = getattr(tools_result, "tools", tools_result)
                if raw_tools is not None:
                    for raw_tool in raw_tools:
                        raw[raw_tool.name] = raw_tool

                cursor = getattr(tools_result, "next_cursor", None)
                if not cursor:
                    break

            kept = apply_name_filter(raw, self._include_names, self._exclude_names)
            return {name: _build_mcp_tool_metadata(tool) for name, tool in kept.items()}

        return _op

    def _call_tool_op(
        self,
        remote_name: str,
        inputs: Mapping[str, Any],
    ) -> Callable[[ClientSession], Awaitable[Dict[str, Any]]]:
        """Validate the call arguments and return the call-tool operation
        shared by call_tool()/async_call_tool()."""
        if not isinstance(remote_name, str) or not remote_name:
            raise ValueError("remote_name must be a non-empty string.")
        if remote_name != remote_name.strip():
            raise ValueError(f"remote_name must not have surrounding whitespace; got {remote_name!r}.")
        resolved_remote_name = remote_name
        if not isinstance(inputs, Mapping):
            raise ValueError("inputs must be a mapping.")

        async def _op(session: ClientSession) -> Dict[str, Any]:
            try:
                raw_result = await session.call_tool(
                    resolved_remote_name,
                    arguments=dict(inputs),
                )
            except Exception as exc:
                raise MCPToolError(
                    f"Failed to call MCP tool '{resolved_remote_name}': {exc}"
                ) from exc

            return _normalize_mcp_call_result(raw_result)

        return _op

    def list_tools(self) -> Dict[str, Dict[str, Any]]:
        """The stored, name-filtered {name: metadata} catalog, as deep copies:
        editing them never changes the hub. Local read; no network."""
        return {name: copy.deepcopy(entry) for name, entry in self._tools.items()}

    def get_tool(self, name: str) -> Dict[str, Any]:
        """A deep copy of the stored metadata for one remote tool (editing it
        never changes the hub); raises MCPToolError naming the tool when it
        is not in the catalog."""
        if name not in self._tools:
            raise MCPToolError(
                f"MCPClientHub: remote tool {name!r} not found; "
                f"available: {sorted(self._tools)!r}."
            )
        return copy.deepcopy(self._tools[name])

    def call_tool(
        self,
        remote_name: str,
        inputs: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Sync entry point -- dispatches onto the background loop when
        persistent and connected, else a fresh temporary loop per call."""
        op = self._call_tool_op(remote_name, inputs)
        return run_coro_sync(self._do_operation(op), loop=self._bg_loop)

    async def async_call_tool(
        self,
        remote_name: str,
        inputs: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Native async implementation -- public so async callers can await
        it directly instead of paying for run_coro_sync's thread bridging.
        Input validation lives in _call_tool_op, shared with call_tool."""
        op = self._call_tool_op(remote_name, inputs)
        if self._bg_loop is not None:
            return await run_coro_async(self._do_operation(op), loop=self._bg_loop)
        return await self._do_operation(op)
