from __future__ import annotations

import asyncio
import atexit
import threading
import uuid
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urlsplit

import grpc
import httpx
from a2a.client import Client, ClientConfig, create_client
from a2a.extensions.common import find_extension_by_uri
from a2a.helpers import get_data_parts, get_text_parts, new_data_part
from a2a.types import AgentCard, Message, Part, Role, SendMessageRequest, StreamResponse, TaskState
from google.protobuf.json_format import MessageToDict

from ..constants.a2a_sdk import (
    ATOMIC_RESULT_KEY,
    PARAM_SCHEMA_EXT_URI,
    SKILL_ROUTING_KEY,
    TERMINAL_FAILURE_STATES,
    TRANSPORT_GRPC,
    TRANSPORT_JSON_RPC,
    TRANSPORT_REST,
    VALID_TRANSPORT_MODES,
)
from ..constants.core import HeaderValue
from ..models.a2a_sdk import A2AtomicSkillMetadata, A2ASendResult
from ..utils.serialization import Serializable
from ..utils.core import (
    apply_name_filter,
    normalize_headers,
    normalize_name_key,
    normalize_timeout_seconds,
    run_coro_async,
    run_coro_sync,
    start_background_loop,
    stop_background_loop,
    validate_name,
    validate_name_filter,
)

__all__ = ["A2AClientHub"]


class A2AClientHub(Serializable):
    """
    Connectivity to one remote A2A server, over the caller's choice of
    JSON-RPC, REST (HTTP+JSON), or gRPC -- and the caller's choice of
    connection lifetime via a `persistent` knob (default False).

    Purely mechanical: accepts and returns literal a2a-sdk Part objects with
    zero Python-native type dispatch (A2ATool owns that).

    persistent=True: one connection is opened at construction and held for
    the instance's whole lifetime. Owns one background (loop, thread) pair
    via start_background_loop(); every async operation dispatches onto that
    same loop via run_coro_sync(..., loop=self._bg_loop) / run_coro_async(...,
    loop=self._bg_loop) -- required because a grpc.aio.Channel breaks when
    reused across independently-created event loops (confirmed by direct
    reproduction), and this is what keeps a persistent gRPC channel bound to
    one stable loop for its whole life. close() is the real, necessary
    teardown; an unclosed persistent hub leaks a live background thread +
    loop + connection for the process's remaining life (the thread is a
    daemon, so it won't hang process exit). close() is idempotent, and after
    it runs this hub transparently behaves like a non-persistent one for any
    further calls (self._bg_loop is None is the single source of truth:
    async_send_parts and _do_refresh check it, and send_parts passes
    loop=self._bg_loop to run_coro_sync, which runs on a fresh loop when it
    is None).

    persistent=False: no connection is held between calls (httpx.AsyncClient
    and grpc.aio.Channel are both terminal once closed -- there is no
    keep-the-instance-reopen-it path in the underlying libraries). Each
    send_parts call opens, uses, and closes its own connection within one
    run_coro_sync call, safe because nothing outlives that one call.
    agent_card is still resolved and cached once at construction regardless
    of mode.

    Construction takes two required arguments, `location` (the HTTP(S) base
    URL of the remote agent; the agent card is fetched over HTTP for every
    transport) and `transport_mode`; every other option is keyword-only.
    `client_kwargs` are options for the httpx client the hub builds (verify,
    auth, proxy, ...); `headers` and `timeout_seconds` are explicit and may
    not be repeated there.

    The secondary constructors `jsonrpc`, `rest` and `grpc` fix the transport
    and take the same options as the general call; the agent card is fetched
    over HTTP(S) at `url` for every transport, including gRPC.

    Immutable identity: location, transport_mode, name, persistent,
    relative_card_path, include_names, exclude_names. Mutable through
    refresh() only: headers, timeout_seconds, client_kwargs.

    include_names/exclude_names filter list_skills()'s output only --
    discovery-only, not enforced on call_atomic_skill()/
    async_call_atomic_skill() or the always-available generic-mode
    A2ATool path, both of which remain reachable by any skill id
    regardless of this filter.

    Lifecycle: a persistent hub holds a background thread, an event loop and
    a live client connection until close(). Use the hub in a `with` block or
    call close() yourself. A forgotten hub is closed at normal process exit
    through its atexit registration, which also keeps the hub alive until
    then. That close() waits for teardown, so an unresponsive server can slow
    process exit.

    Limits: a persistent hub whose server dies still reports connected and
    its calls fail until refresh(...) reconnects (there is no automatic
    reconnect); refresh()/close() can fail a call already in flight on the
    old connection.
    """

    def __init__(
        self,
        location: str,
        transport_mode: Literal["JSONRPC", "HTTP+JSON", "GRPC"],
        *,
        name: str | None = None,
        persistent: bool = False,
        headers: Mapping[str, HeaderValue] | None = None,
        timeout_seconds: float = 600,
        relative_card_path: str | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Validate identity/config, then build the underlying connection.

        1. Validate location is a non-empty string.
        2. Validate transport_mode against VALID_TRANSPORT_MODES.
        3. Validate persistent is a bool.
        4. Validate name.
        5. Normalize headers, timeout_seconds and client_kwargs.
        6. Store the identity, an unconditional refresh lock, and the frozen
           include_names/exclude_names filter (via validate_name_filter).
        7. persistent=True: start_background_loop(), connect on it, roll the
           loop back if connection fails. persistent=False: self._bg_loop/
           _bg_thread/_client are all None; a plain run_coro_sync
           connect/resolve/close cycle resolves only the agent card.
        """
        if not isinstance(location, str):
            raise TypeError("location must be a string.")
        resolved_location = location.strip()
        if not resolved_location:
            raise ValueError("location must be a non-empty string.")

        mode = str(transport_mode).strip()
        if mode not in VALID_TRANSPORT_MODES:
            raise ValueError(
                f"transport_mode must be one of {VALID_TRANSPORT_MODES!r}; got {transport_mode!r}."
            )

        if not isinstance(persistent, bool):
            raise TypeError("persistent must be a bool.")

        self._name: str | None = None if name is None else validate_name(name, "name")
        self._headers: Mapping[str, str] | None = normalize_headers(headers)
        self._timeout_seconds: float = normalize_timeout_seconds(
            timeout_seconds, "timeout_seconds"
        )
        self._client_kwargs: dict[str, Any] | None = self._normalize_client_kwargs(client_kwargs)
        if relative_card_path is not None and not isinstance(relative_card_path, str):
            raise TypeError("relative_card_path must be a string when provided.")
        if relative_card_path is not None and not relative_card_path.strip():
            raise ValueError("relative_card_path must be a non-empty string when provided.")
        self._relative_card_path: str | None = relative_card_path
        self._location: str = resolved_location
        self._transport_mode: str = mode
        self._persistent: bool = persistent
        # Persistent mode: serializes refresh() and close() on the one
        # background loop. Not shared across non-persistent calls, which each
        # run on their own throwaway loop.
        self._refresh_lock: asyncio.Lock = asyncio.Lock()
        # Serializes non-persistent refresh() calls; an asyncio lock cannot
        # span separate loops, a thread lock can.
        self._refresh_thread_lock: threading.Lock = threading.Lock()
        self._include_names, self._exclude_names = validate_name_filter(
            include_names, exclude_names
        )

        if persistent:
            self._bg_loop, self._bg_thread = start_background_loop()
            self._client: Client | None = None
            try:
                self._client, self._agent_card = run_coro_sync(
                    self._connect(self._headers, self._timeout_seconds, self._client_kwargs),
                    loop=self._bg_loop,
                )
                self._atomic_skills = self._build_atomic_skills(
                    self._agent_card, self._include_names, self._exclude_names
                )
            except Exception:
                # _client is only set once _connect succeeded; close it if
                # the skill build is what failed.
                if self._client is not None:
                    try:
                        run_coro_sync(self._client.close(), loop=self._bg_loop)
                    except Exception:
                        pass
                stop_background_loop(self._bg_loop, self._bg_thread)
                self._bg_loop = None
                self._bg_thread = None
                raise
            # Safety net: tear down a forgotten persistent hub at normal
            # process exit; unregistered by close().
            atexit.register(self.close)
        else:
            self._bg_loop = None
            self._bg_thread = None
            self._client = None
            self._agent_card = run_coro_sync(
                self._resolve_card(self._headers, self._timeout_seconds, self._client_kwargs)
            )
            self._atomic_skills = self._build_atomic_skills(
                self._agent_card, self._include_names, self._exclude_names
            )

    @classmethod
    async def async_create(
        cls,
        location: str,
        transport_mode: Literal["JSONRPC", "HTTP+JSON", "GRPC"],
        **options: Any,
    ) -> "A2AClientHub":
        """
        Non-blocking construction. __init__ performs blocking async-bridging
        internally (run_coro_sync), so this runs it in a worker thread rather
        than stalling the caller's event loop. Takes the same options as
        __init__.
        """
        return await asyncio.to_thread(cls, location, transport_mode, **options)

    @classmethod
    def jsonrpc(
        cls,
        url: str,
        *,
        name: str | None = None,
        persistent: bool = False,
        headers: Mapping[str, HeaderValue] | None = None,
        timeout_seconds: float = 600,
        relative_card_path: str | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> "A2AClientHub":
        """A JSON-RPC hub for the agent at `url`."""
        return cls(
            url,
            TRANSPORT_JSON_RPC,
            name=name,
            persistent=persistent,
            headers=headers,
            timeout_seconds=timeout_seconds,
            relative_card_path=relative_card_path,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=client_kwargs,
        )

    @classmethod
    def rest(
        cls,
        url: str,
        *,
        name: str | None = None,
        persistent: bool = False,
        headers: Mapping[str, HeaderValue] | None = None,
        timeout_seconds: float = 600,
        relative_card_path: str | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> "A2AClientHub":
        """An HTTP+JSON hub for the agent at `url`."""
        return cls(
            url,
            TRANSPORT_REST,
            name=name,
            persistent=persistent,
            headers=headers,
            timeout_seconds=timeout_seconds,
            relative_card_path=relative_card_path,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=client_kwargs,
        )

    # The module-level `grpc` import is unaffected: method bodies resolve the
    # module global, not this class attribute.
    @classmethod
    def grpc(
        cls,
        url: str,
        *,
        name: str | None = None,
        persistent: bool = False,
        headers: Mapping[str, HeaderValue] | None = None,
        timeout_seconds: float = 600,
        relative_card_path: str | None = None,
        include_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> "A2AClientHub":
        """
        A gRPC hub for the agent at `url` (the card is still fetched over HTTP;
        the channel target comes from the card).
        """
        return cls(
            url,
            TRANSPORT_GRPC,
            name=name,
            persistent=persistent,
            headers=headers,
            timeout_seconds=timeout_seconds,
            relative_card_path=relative_card_path,
            include_names=include_names,
            exclude_names=exclude_names,
            client_kwargs=client_kwargs,
        )

    @staticmethod
    def _normalize_client_kwargs(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Validate the httpx options bucket: a mapping (or None) that does not repeat headers/timeout."""
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise TypeError("client_kwargs must be a mapping when provided.")
        for key in ("headers", "timeout"):
            if key in value:
                raise ValueError(
                    f"client_kwargs may not set {key!r}; use the named option instead."
                )
        return dict(value)

    async def _connect(
        self,
        headers: Mapping[str, str] | None,
        timeout_seconds: float,
        client_kwargs: Mapping[str, Any] | None,
    ) -> tuple[Client, AgentCard]:
        """
        Build one fresh Client and resolve its AgentCard.

        Takes headers/timeout_seconds/client_kwargs explicitly (rather than
        always reading self.*) so refresh() can build-and-validate a
        candidate connection before committing it.
        """
        httpx_client = httpx.AsyncClient(
            headers=dict(headers) if headers is not None else None,
            timeout=timeout_seconds,
            **dict(client_kwargs or {}),
        )
        grpc_channel_factory = (
            self._build_grpc_channel_factory() if self._transport_mode == TRANSPORT_GRPC else None
        )
        config = ClientConfig(
            streaming=False,
            polling=False,
            httpx_client=httpx_client,
            supported_protocol_bindings=[self._transport_mode],
            grpc_channel_factory=grpc_channel_factory,
        )
        try:
            client = await create_client(
                self._location,
                client_config=config,
                relative_card_path=self._relative_card_path,
            )
        except BaseException:
            await httpx_client.aclose()
            raise

        # create_client(agent=location) is used (not a pre-resolved
        # AgentCard) specifically so each transport resolves its card
        # through its own native path with zero AA-side custom
        # per-transport logic; reading the cached result off the private
        # attribute afterward is the only custom part.
        return client, client._card

    async def _resolve_card(
        self,
        headers: Mapping[str, str] | None,
        timeout_seconds: float,
        client_kwargs: Mapping[str, Any] | None,
    ) -> AgentCard:
        """
        One-shot connect -> resolve -> close, used by non-persistent
        construction to determine the agent card. Kept as a single
        coroutine (one run_coro_sync call) rather than a separate connect
        call followed by a separate close call -- closing a connection
        under a different event loop than the one that opened it breaks
        httpx's underlying transport teardown (confirmed by direct
        reproduction), the same cross-loop hazard that already forced
        persistent mode onto one dedicated background loop.
        """
        client, card = await self._connect(headers, timeout_seconds, client_kwargs)
        await client.close()
        return card

    @staticmethod
    def _build_atomic_skills(
        card: AgentCard,
        include_names: frozenset[str] | None,
        exclude_names: frozenset[str] | None,
    ) -> dict[str, A2AtomicSkillMetadata]:
        """
        Detection only -- no Tool-building here.
        Empty dict, not an error, when the extension is absent: a plain
        spec-compliant A2A server that never published AA's extension is a
        legitimate, expected case, not a malformed one. A malformed *present*
        entry (bad shape once the extension IS there) raises naturally out of
        A2AtomicSkillMetadata.from_dict/Param.from_dict and propagates to
        the caller (constructor or refresh).

        include_names/exclude_names (already validated) prune the raw
        extension payload before any A2AtomicSkillMetadata is built, so a
        filtered-out skill's payload is never even parsed.
        """
        extension = find_extension_by_uri(card, PARAM_SCHEMA_EXT_URI)
        if extension is None:
            return {}
        raw = MessageToDict(extension.params)
        filtered_raw = apply_name_filter(raw, include_names, exclude_names)
        return {
            remote_name: A2AtomicSkillMetadata.from_dict(payload)
            for remote_name, payload in filtered_raw.items()
        }

    def _build_grpc_channel_factory(self) -> Callable[[str], "grpc.aio.Channel"]:
        """
        Build this hub's gRPC channel factory (a2a-sdk ships none).

        Insecure-vs-TLS is inferred once from self._location's scheme (bare
        host:port or grpc:// -> insecure; grpcs:///https:// -> system-trust
        TLS) -- not a per-call decision.
        """
        parsed = urlsplit(self._location)
        is_secure = parsed.scheme in {"grpcs", "https"}

        def _factory(url: str) -> "grpc.aio.Channel":
            # Strip any scheme prefix the resolved AgentCard's matching gRPC
            # AgentInterface URL may carry -- GrpcTransport.create() calls
            # this factory with whatever URL string that interface
            # declares, which may itself be scheme-less.
            target = urlsplit(url).netloc or url
            if is_secure:
                return grpc.aio.secure_channel(target, grpc.ssl_channel_credentials())
            return grpc.aio.insecure_channel(target)

        return _factory

    @property
    def transport_mode(self) -> str:
        return self._transport_mode

    @property
    def location(self) -> str:
        return self._location

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def persistent(self) -> bool:
        return self._persistent

    @property
    def headers(self) -> Mapping[str, str] | None:
        return self._headers

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def client_kwargs(self) -> Mapping[str, Any] | None:
        """Read-only view; mutate via refresh(client_kwargs=...)."""
        return MappingProxyType(self._client_kwargs) if self._client_kwargs is not None else None

    @property
    def agent_card(self) -> AgentCard:
        return self._agent_card

    @property
    def include_names(self) -> frozenset[str] | None:
        return self._include_names

    @property
    def exclude_names(self) -> frozenset[str] | None:
        return self._exclude_names

    def list_skills(self) -> Mapping[str, A2AtomicSkillMetadata]:
        """
        Detection-only view of whatever Atomic skills the remote server's
        card publishes, resolved at construction and rebuilt on refresh().
        Pure local read -- no network call. Returns a shallow copy so a
        caller can't mutate the hub's own internal collection through it
        (the A2AtomicSkillMetadata values are already frozen).
        """
        return dict(self._atomic_skills)

    def get_skill(self, name: str) -> A2AtomicSkillMetadata:
        """The stored metadata for one remote skill; raises KeyError
        naming the skill when it is not in the cached skills."""
        skills = self.list_skills()
        key = normalize_name_key(name)
        if key not in skills:
            raise KeyError(
                f"A2AClientHub: skill {name!r} not found; available: {sorted(skills)!r}."
            )
        return skills[key]

    def call_atomic_skill(self, remote_name: str, inputs: Mapping[str, Any]) -> Any:
        """
        Invoke one remote Atomic skill by remote_name with a plain input dict,
        returning the raw result value. Thin wrapper over send_parts: builds
        one DataPart from inputs, routes via
        Message.metadata[SKILL_ROUTING_KEY], and unwraps the single-key
        result DataPart the remote A2AtomicExecutor wraps its result in.
        """
        part, metadata = self._prepare_atomic_call(remote_name, inputs)
        sent = self.send_parts([part], metadata=metadata)
        return self._unwrap_atomic_result(sent.parts)

    async def async_call_atomic_skill(self, remote_name: str, inputs: Mapping[str, Any]) -> Any:
        """Async counterpart to call_atomic_skill."""
        part, metadata = self._prepare_atomic_call(remote_name, inputs)
        sent = await self.async_send_parts([part], metadata=metadata)
        return self._unwrap_atomic_result(sent.parts)

    @staticmethod
    def _prepare_atomic_call(remote_name: str, inputs: Mapping[str, Any]) -> tuple[Part, dict[str, str]]:
        """Shared validation + Part/metadata construction for both call_atomic_skill entry points."""
        remote_name = validate_name(remote_name, "remote_name")
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must be a Mapping.")

        return new_data_part(dict(inputs)), {SKILL_ROUTING_KEY: remote_name}

    @staticmethod
    def _unwrap_atomic_result(parts: tuple[Part, ...]) -> Any:
        if len(parts) != 1 or not parts[0].HasField("data"):
            raise ValueError(
                f"A2AClientHub: call_atomic_skill expected exactly one data Part back, got {parts!r}."
            )
        payload = get_data_parts(parts)[0]
        if not isinstance(payload, dict) or set(payload.keys()) != {ATOMIC_RESULT_KEY}:
            raise ValueError(
                f"A2AClientHub: call_atomic_skill response missing/malformed {ATOMIC_RESULT_KEY!r} key: {payload!r}."
            )
        return payload[ATOMIC_RESULT_KEY]

    def refresh(
        self,
        headers: Mapping[str, HeaderValue] | None = None,
        timeout_seconds: float | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Update stored headers/timeout_seconds/client_kwargs (client_kwargs is
        replaced wholesale) and re-resolve the agent card. A failed refresh
        leaves stored config, the live client and the cached skills untouched.

        location/transport_mode/name/persistent are not refreshable --
        immutable identity; construct a new A2AClientHub to change them.
        A bare refresh() is valid: it re-resolves the card and rebuilds the
        skills with the stored configuration.
        """
        if self._bg_loop is None:
            with self._refresh_thread_lock:
                run_coro_sync(self._refresh_core(headers, timeout_seconds, client_kwargs))
        else:
            run_coro_sync(
                self._do_refresh(headers, timeout_seconds, client_kwargs), loop=self._bg_loop
            )

    async def _do_refresh(
        self,
        headers: Mapping[str, HeaderValue] | None,
        timeout_seconds: float | None,
        client_kwargs: Mapping[str, Any] | None,
    ) -> None:
        """Persistent-mode refresh: _refresh_core under self._refresh_lock,
        so concurrent refresh() and close() calls on the background loop
        cannot interleave."""
        async with self._refresh_lock:
            await self._refresh_core(headers, timeout_seconds, client_kwargs)

    async def _refresh_core(
        self,
        headers: Mapping[str, HeaderValue] | None,
        timeout_seconds: float | None,
        client_kwargs: Mapping[str, Any] | None,
    ) -> None:
        """
        Resolve candidate config, connect, build the skills, then commit.
        Callers serialize it (the asyncio lock when persistent, the thread
        lock otherwise). Branches on self._bg_loop is not None (not
        self._persistent) so a closed persistent hub's refresh() degrades
        like send_parts does, instead of touching a client that no longer
        exists.
        """
        resolved_headers = normalize_headers(headers) if headers is not None else self._headers
        resolved_timeout = (
            normalize_timeout_seconds(timeout_seconds, "timeout_seconds")
            if timeout_seconds is not None
            else self._timeout_seconds
        )
        resolved_client_kwargs = (
            self._normalize_client_kwargs(client_kwargs)
            if client_kwargs is not None
            else self._client_kwargs
        )

        new_client, new_card = await self._connect(
            resolved_headers, resolved_timeout, resolved_client_kwargs
        )
        # Built before any commit -- a malformed extension payload on the
        # refreshed card raises here and the whole refresh rolls back.
        # include_names/exclude_names are frozen, not a refresh() parameter.
        try:
            new_atomic_skills = self._build_atomic_skills(
                new_card, self._include_names, self._exclude_names
            )
        except BaseException:
            await new_client.close()
            raise

        if self._bg_loop is not None:
            old_client = self._client
            self._client = new_client
            try:
                await old_client.close()
            except Exception:
                # Best-effort; the refresh itself already succeeded, a
                # failure closing the now-discarded old client shouldn't
                # surface as a refresh() failure.
                pass
        else:
            await new_client.close()

        self._agent_card, self._headers = new_card, resolved_headers
        self._timeout_seconds, self._client_kwargs = resolved_timeout, resolved_client_kwargs
        self._atomic_skills = new_atomic_skills

    @property
    def is_connected(self) -> bool:
        """True while a persistent hub holds a live client; False for a
        non-persistent hub and after close()."""
        return self._client is not None

    async def _do_close(self) -> None:
        """Close the held client under the refresh lock, so a close() racing a
        mid-flight refresh closes whichever client the refresh left in place."""
        async with self._refresh_lock:
            await self._client.close()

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
            atexit.unregister(self.close)
            self._bg_loop = None
            self._bg_thread = None
            self._client = None

    async def async_close(self) -> None:
        """Async counterpart to close()."""
        if self._bg_loop is None:
            return
        loop, thread = self._bg_loop, self._bg_thread
        try:
            await run_coro_async(self._do_close(), loop=loop)
        finally:
            stop_background_loop(loop, thread)
            atexit.unregister(self.close)
            self._bg_loop = None
            self._bg_thread = None
            self._client = None

    def __enter__(self) -> "A2AClientHub":
        """No-op: a persistent hub is connected by construction, a
        non-persistent one has nothing to open. Returns self."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Calls close() (a no-op for a non-persistent hub)."""
        self.close()

    def send_parts(
        self,
        parts: Sequence[Part],
        metadata: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        context_id: str | None = None,
    ) -> A2ASendResult:
        """
        Send one list of Parts and return the reply as an A2ASendResult (parts
        plus task id, context id and state). task_id/context_id continue an
        earlier exchange.

        Dispatches onto the background loop if one is currently held
        (persistent mode, not yet closed); else runs a fresh open/send/close
        cycle -- safe because nothing outlives that one call.
        """
        return run_coro_sync(
            self._do_send_parts(parts, self._client, metadata, task_id=task_id, context_id=context_id),
            loop=self._bg_loop,
        )

    async def async_send_parts(
        self,
        parts: Sequence[Part],
        metadata: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        context_id: str | None = None,
    ) -> A2ASendResult:
        """Async counterpart to send_parts."""
        coro = self._do_send_parts(
            parts, self._client if self._bg_loop is not None else None, metadata,
            task_id=task_id, context_id=context_id,
        )
        if self._bg_loop is not None:
            return await run_coro_async(coro, loop=self._bg_loop)
        return await coro

    async def _do_send_parts(
        self,
        parts: Sequence[Part],
        client: Client | None,
        metadata: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        context_id: str | None = None,
    ) -> A2ASendResult:
        """
        Core send/receive logic. client=None (always true for non-persistent
        mode, and true for a persistent mode already torn down by close())
        means this connects first and closes after; an explicit live client
        (persistent mode's self._client) means only send, leaving the held
        connection open.

        1. Validate parts. 2. Connect if client is None. 3-4. Build and send
        an outbound Message/SendMessageRequest, consuming exactly one
        StreamResponse (streaming=False guarantees this). 5-7. Unwrap the
        response into an A2ASendResult: a completed or input-required task
        returns its status-message parts followed by every artifact's parts;
        any other state raises RuntimeError. 8. Close the connection if it
        was opened just for this call.
        """
        if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
            raise TypeError("parts must be a sequence of a2a-sdk Part objects.")
        if not parts:
            raise ValueError("parts must be a non-empty sequence of a2a-sdk Part objects.")
        if not all(isinstance(part, Part) for part in parts):
            raise TypeError("every item in parts must be an a2a-sdk Part instance.")

        owns_client = client is None
        if owns_client:
            client, _ = await self._connect(
                self._headers, self._timeout_seconds, self._client_kwargs
            )

        try:
            # Built directly rather than via the a2a-sdk's new_message()
            # helper -- that helper has no metadata parameter at all (it's
            # third-party code, not something AA can extend). role=ROLE_USER
            # is passed explicitly since new_message()'s equivalent default
            # is ROLE_AGENT (a server-reply-oriented default) and this is
            # the client's outbound message.
            message = Message(
                role=Role.ROLE_USER,
                parts=list(parts),
                message_id=str(uuid.uuid4()),
                task_id=task_id,
                context_id=context_id,
            )
            # metadata rides on the *request* wrapper, not the Message --
            # RequestContext.metadata (what A2AtomicExecutor.execute() reads
            # for SKILL_ROUTING_KEY) is sourced from SendMessageRequest.metadata,
            # a distinct sibling field to Message.metadata, confirmed against
            # a2a_pb2.pyi (SendMessageRequest has its own top-level
            # `metadata: Struct` field) and RequestContext.metadata's own
            # implementation (`MessageToDict(self._params.metadata)` where
            # self._params is the SendMessageRequest, not the Message).
            request = SendMessageRequest(
                message=message,
                metadata=dict(metadata) if metadata is not None else None,
            )

            stream_response: StreamResponse | None = None
            async for item in client.send_message(request):
                stream_response = item
                break  # streaming=False guarantees exactly one item.

            if stream_response is None:
                raise RuntimeError(f"{type(self).__name__}: send_parts received no response.")

            if stream_response.HasField("message"):
                reply = stream_response.message
                return A2ASendResult(
                    parts=tuple(reply.parts),
                    task_id=reply.task_id or None,
                    context_id=reply.context_id or None,
                )

            if stream_response.HasField("task"):
                task = stream_response.task
                state = task.status.state
                if state in (TaskState.TASK_STATE_COMPLETED, TaskState.TASK_STATE_INPUT_REQUIRED):
                    status_parts = tuple(task.status.message.parts) if task.status.HasField("message") else ()
                    return A2ASendResult(
                        parts=status_parts + tuple(part for artifact in task.artifacts for part in artifact.parts),
                        task_id=task.id or None,
                        context_id=task.context_id or None,
                        state=TaskState.Name(state),
                    )
                if state in TERMINAL_FAILURE_STATES:
                    remote = (
                        "\n".join(get_text_parts(task.status.message.parts))
                        if task.status.HasField("message")
                        else ""
                    )
                    raise RuntimeError(
                        f"{type(self).__name__}: remote task ended in state {TaskState.Name(state)!r}"
                        + (f": {remote}" if remote else "")
                    )
                raise RuntimeError(
                    f"{type(self).__name__}: remote task returned unsupported state "
                    f"{TaskState.Name(state)!r}; only completed and input-required are returned "
                    f"(submitted/working shouldn't occur under blocking config)"
                )

            raise ValueError(f"{type(self).__name__}: response had neither task nor message")
        finally:
            if owns_client:
                await client.close()

    def _to_entry(self, ref: Callable[[Serializable], dict[str, str]]) -> dict[str, Any]:
        """The settings that rebuild this hub.

        ``headers`` and ``client_kwargs`` are never written: ``needs`` names the
        non-empty ones, to be supplied again. ``location`` is written as given,
        so a token in it is written too. Reads stored settings only; never
        connects.
        """
        data: dict[str, Any] = {
            "type": type(self).__name__,
            "name": self.name,
            "location": self.location,
            "transport_mode": self.transport_mode,
            "persistent": self.persistent,
            "timeout_seconds": self.timeout_seconds,
            "relative_card_path": self._relative_card_path,
            "include_names": sorted(self.include_names) if self.include_names is not None else None,
            "exclude_names": sorted(self.exclude_names) if self.exclude_names is not None else None,
        }
        withheld = (("headers", self._headers), ("client_kwargs", self._client_kwargs))
        needs = [setting for setting, value in withheld if value]
        if needs:
            data["needs"] = needs
        return data
