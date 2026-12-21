from __future__ import annotations

import asyncio
import socket
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from a2a.helpers import new_data_part, new_text_part
from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueueLegacy
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import TaskState, TaskStatusUpdateEvent
from google.protobuf.json_format import MessageToDict
from starlette.applications import Starlette

from atomic_agentic.a2a.a2a_client_hub import A2AClientHub
from atomic_agentic.a2a.a2atomic_executor import A2AtomicExecutor
from atomic_agentic.constants.a2a_sdk import PARAM_SCHEMA_EXT_URI, TRANSPORT_JSON_RPC
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.models.parameters import Param
from atomic_agentic.utils.core import run_coro_sync, start_background_loop, stop_background_loop


# --------------------------------------------------------------------------- #
# Fixture AtomicInvokables
# --------------------------------------------------------------------------- #


def make_param(name: str, index: int) -> Param:
    return Param(name=name, index=index, kind=Param.POSITIONAL_OR_KEYWORD, type="Any")


class AddInvokable(AtomicInvokable):
    def _invoke_impl(self, inputs): return {"result": inputs["a"] + inputs["b"]}
    async def _async_invoke_impl(self, inputs): return {"result": inputs["a"] + inputs["b"]}


class FailingInvokable(AtomicInvokable):
    def _invoke_impl(self, inputs): raise RuntimeError("deliberate failure")
    async def _async_invoke_impl(self, inputs): raise RuntimeError("deliberate failure")


def make_add_invokable(name: str = "add") -> AddInvokable:
    return AddInvokable(
        name=name,
        description="Adds two numbers.",
        parameters=[make_param("a", 0), make_param("b", 1)],
        return_type="int",
    )


class ShoutInvokable(AtomicInvokable):
    def _invoke_impl(self, inputs): return {"result": inputs["text"].upper()}
    async def _async_invoke_impl(self, inputs): return {"result": inputs["text"].upper()}


def make_shout_invokable(name: str = "shout") -> ShoutInvokable:
    return ShoutInvokable(
        name=name,
        description="Upper-cases text.",
        parameters=[Param(name="text", index=0, kind=Param.POSITIONAL_OR_KEYWORD, type="str")],
        return_type="str",
    )


def make_failing_invokable(name: str = "boom") -> FailingInvokable:
    return FailingInvokable(
        name=name, description="Always raises.", parameters=[], return_type="Any"
    )


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


class TestConstruction:
    def test_list_form_keys_by_name(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable("add"), make_add_invokable("add2")])
        assert set(executor._invokables) == {"add", "add2"}

    def test_mapping_form_uses_explicit_aliases(self) -> None:
        executor = A2AtomicExecutor({"alias_name": make_add_invokable("add")})
        assert set(executor._invokables) == {"alias_name"}

    def test_list_form_duplicate_name_raises(self) -> None:
        with pytest.raises(ValueError):
            A2AtomicExecutor([make_add_invokable("dup"), make_add_invokable("dup")])

    def test_mapping_form_bad_identifier_key_raises(self) -> None:
        with pytest.raises(ValueError):
            A2AtomicExecutor({"not a valid identifier": make_add_invokable()})

    def test_non_invokable_item_raises(self) -> None:
        with pytest.raises(TypeError):
            A2AtomicExecutor([object()])  # type: ignore[list-item]

    def test_wrong_invokables_type_raises(self) -> None:
        with pytest.raises(TypeError):
            A2AtomicExecutor("not a list or mapping")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# to_agent_card()
# --------------------------------------------------------------------------- #


class TestToAgentCard:
    def test_builds_one_skill_per_invokable_from_shared_metadata(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable("add")])
        card = executor.to_agent_card(
            "http://127.0.0.1:9",
            name="TestAgent",
            description="Test.",
            version="0.1.0",
            transport_mode=TRANSPORT_JSON_RPC,
        )
        assert card.name == "TestAgent"
        assert card.version == "0.1.0"
        assert len(card.skills) == 1
        assert card.skills[0].id == "add"
        assert card.skills[0].name == "add"
        assert card.skills[0].description == "Adds two numbers."

    def test_supported_interface_matches_transport_mode(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable()])
        card = executor.to_agent_card(
            "http://127.0.0.1:9", name="A", description="D", transport_mode=TRANSPORT_JSON_RPC
        )
        assert len(card.supported_interfaces) == 1
        assert card.supported_interfaces[0].protocol_binding == TRANSPORT_JSON_RPC
        assert card.supported_interfaces[0].url == "http://127.0.0.1:9"

    def test_publishes_param_schema_extension_with_full_metadata(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable("add")])
        card = executor.to_agent_card(
            "http://127.0.0.1:9", name="A", description="D", transport_mode=TRANSPORT_JSON_RPC
        )

        extensions = list(card.capabilities.extensions)
        assert len(extensions) == 1
        ext = extensions[0]
        assert ext.uri == PARAM_SCHEMA_EXT_URI
        assert ext.required is False

        raw = MessageToDict(ext.params)
        assert set(raw.keys()) == {"add"}
        assert raw["add"]["remote_name"] == "add"
        assert raw["add"]["description"] == "Adds two numbers."
        assert len(raw["add"]["params"]) == 2
        assert raw["add"]["return_type"] == ["int"]

    def test_builds_fresh_card_every_call_no_stale_caching(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable()])
        card1 = executor.to_agent_card(
            "http://127.0.0.1:9", name="First", description="D", transport_mode=TRANSPORT_JSON_RPC
        )
        card2 = executor.to_agent_card(
            "http://127.0.0.1:9", name="Second", description="D", transport_mode=TRANSPORT_JSON_RPC
        )
        assert card1.name == "First"
        assert card2.name == "Second"

    def test_invalid_transport_mode_raises(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable()])
        with pytest.raises(ValueError):
            executor.to_agent_card(
                "http://127.0.0.1:9", name="A", description="D", transport_mode="bogus"
            )

    def test_empty_base_url_raises(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable()])
        with pytest.raises(ValueError):
            executor.to_agent_card("", name="A", description="D", transport_mode=TRANSPORT_JSON_RPC)


class DescribedInvokable(AtomicInvokable):
    """Described parameter plus a non-empty extra description."""

    def _invoke_impl(self, inputs): return {"result": inputs}
    async def _async_invoke_impl(self, inputs): return {"result": inputs}

    def _extra_description(self) -> str:
        return "Output schema: [value]"


def make_described_invokable(name: str = "described") -> DescribedInvokable:
    return DescribedInvokable(
        name=name,
        description="Described invokable.",
        parameters=[
            Param(
                name="value",
                index=0,
                kind=Param.POSITIONAL_OR_KEYWORD,
                type="Any",
                description="The value to echo back.",
            )
        ],
        return_type="dict[str, Any]",
    )


class TestMetadataPropagation:
    def test_skill_metadata_carries_raw_description_not_rendered(self) -> None:
        invokable = make_described_invokable()
        executor = A2AtomicExecutor([invokable])

        description = executor._skill_metadata["described"].description

        assert description == invokable._description
        assert description != invokable.description
        assert "- value:" not in description

    def test_extension_carries_extra_description(self) -> None:
        executor = A2AtomicExecutor([make_described_invokable()])
        card = executor.to_agent_card(
            "http://127.0.0.1:9", name="A", description="D", transport_mode=TRANSPORT_JSON_RPC
        )

        raw = MessageToDict(list(card.capabilities.extensions)[0].params)

        assert raw["described"]["extra_description"] == "Output schema: [value]"

    def test_extra_description_empty_by_default(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable("add")])

        assert executor._skill_metadata["add"].extra_description == ""


class TestToDict:
    def test_executor_to_dict(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable("add"), make_failing_invokable("boom")])

        assert executor.to_dict() == {
            "type": "A2AtomicExecutor",
            "invokable_names": ["add", "boom"],
            "invokable_count": 2,
        }


# --------------------------------------------------------------------------- #
# cancel() -- unit-level, no live server needed
# --------------------------------------------------------------------------- #


class TestCancel:
    def test_publishes_task_state_canceled(self) -> None:
        executor = A2AtomicExecutor([make_add_invokable()])
        queue = EventQueueLegacy()
        context = RequestContext(call_context=SimpleNamespace(), task_id="t1", context_id="c1")

        asyncio.run(executor.cancel(context, queue))

        event = asyncio.run(queue.dequeue_event())
        assert isinstance(event, TaskStatusUpdateEvent)
        assert event.status.state == TaskState.TASK_STATE_CANCELED


# --------------------------------------------------------------------------- #
# End-to-end dispatch via a real running server + A2AClientHub
# --------------------------------------------------------------------------- #


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class FixtureServer:
    http_url: str


@pytest.fixture(scope="module")
def fixture_server():
    """Real A2AtomicExecutor server, JSON-RPC only (transport-layer
    correctness across all three transports is already Pass 1's job; this
    pass only needs to prove routing/dispatch). JSON-RPC is mounted at the
    site root so one shared base_url works for both the agent-card route and
    the RPC route without a caller-chosen rpc_url suffix.

    Runs on a dedicated background loop via start_background_loop()/
    stop_background_loop() -- the same mechanism test_client_hub.py's own
    fixture_server uses -- rather than a bare threading.Thread(target=
    uvicorn_server.run). A bare-thread uvicorn.Server.run() spins up its own
    fresh event loop per thread and stopping it via should_exit doesn't
    guarantee in-flight ActiveTask producer/consumer tasks get cancelled
    before that loop closes; on Windows this left orphaned asyncio Tasks
    that hung the whole interpreter at process exit (observed directly
    during this pass's own test run, not theoretical)."""
    port = _free_port()
    http_url = f"http://127.0.0.1:{port}"

    executor = A2AtomicExecutor(
        {
            "add": make_add_invokable("add"),
            "boom": make_failing_invokable("boom"),
            "shout": make_shout_invokable("shout"),
        }
    )
    card = executor.to_agent_card(
        http_url, name="AtomicFixtureAgent", description="Fixture.", transport_mode=TRANSPORT_JSON_RPC
    )

    request_handler = DefaultRequestHandler(
        agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card
    )
    app = Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(request_handler, rpc_url="/"),
        ]
    )

    import uvicorn

    uvicorn_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical")
    uvicorn_server = uvicorn.Server(uvicorn_config)

    loop, thread = start_background_loop()
    run_coro_sync(_start_uvicorn(uvicorn_server), loop=loop)

    deadline = time.monotonic() + 10
    with httpx.Client() as probe:
        while True:
            try:
                response = probe.get(f"{http_url}/.well-known/agent-card.json", timeout=1)
                if response.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("fixture A2A server did not become ready in time.")
            time.sleep(0.1)

    yield FixtureServer(http_url=http_url)

    async def _shutdown() -> None:
        # request_handler.aclose() drains DefaultRequestHandler's
        # ActiveTaskRegistry -- confirmed via its own docstring as the
        # SDK-sanctioned shutdown hook ("so a server shutdown leaves no
        # pending asyncio.Task", "intended to be wired into an ASGI
        # lifespan/on_shutdown hook"). Skipping this is exactly what left
        # every request's ActiveTask (producer+consumer tasks) orphaned,
        # which is what hung the whole pytest session at final teardown --
        # confirmed directly during this pass's own verification.
        await request_handler.aclose()
        uvicorn_server.should_exit = True
        await asyncio.sleep(0.3)

    run_coro_sync(_shutdown(), loop=loop)
    stop_background_loop(loop, thread)


async def _start_uvicorn(uvicorn_server: "uvicorn.Server") -> None:
    asyncio.ensure_future(uvicorn_server.serve())


class TestEndToEndDispatch:
    def test_successful_call_round_trips_result(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            assert hub.call_atomic_skill("add", {"a": 2, "b": 3}) == 5
        finally:
            hub.close()

    def test_unknown_skill_raises(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            with pytest.raises(RuntimeError, match="Unknown or missing"):
                hub.call_atomic_skill("does_not_exist", {})
        finally:
            hub.close()

    def test_invokable_exception_raises(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            with pytest.raises(RuntimeError, match="RuntimeError: deliberate failure"):
                hub.call_atomic_skill("boom", {})
        finally:
            hub.close()

    def test_an_unconvertible_result_fails_the_task_with_its_message(
        self, fixture_server: FixtureServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def cannot_convert(*args: Any, **kwargs: Any) -> Any:
            raise TypeError("cannot convert the result")

        monkeypatch.setattr("atomic_agentic.a2a.a2atomic_executor.new_data_part", cannot_convert)
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            with pytest.raises(RuntimeError, match="TypeError: cannot convert the result"):
                hub.call_atomic_skill("add", {"a": 1, "b": 2})
        finally:
            hub.close()

    def test_hub_detects_published_atomic_skills(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            skills = hub.list_skills()
            assert set(skills) == {"add", "boom", "shout"}
            assert skills["add"].description == "Adds two numbers."
            assert len(skills["add"].params) == 2
        finally:
            hub.close()


class TestTextInput:
    @staticmethod
    def _send(fixture_server: FixtureServer, skill: str, parts: list[Any]) -> Any:
        hub = A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC)
        try:
            return hub.send_parts(parts, metadata={"skill_id": skill})
        finally:
            hub.close()

    def test_text_binds_to_the_single_required_str_parameter(self, fixture_server: FixtureServer) -> None:
        sent = self._send(fixture_server, "shout", [new_text_part("hello")])

        assert sent.state == "TASK_STATE_COMPLETED"
        assert sent.task_id and sent.context_id
        assert MessageToDict(sent.parts[0].data) == {"__atomic_result__": "HELLO"}

    def test_text_for_a_multi_parameter_skill_fails_the_task(self, fixture_server: FixtureServer) -> None:
        with pytest.raises(RuntimeError, match="TASK_STATE_FAILED.*exactly one required str parameter"):
            self._send(fixture_server, "add", [new_text_part("hello")])

    def test_more_than_one_data_part_fails_the_task(self, fixture_server: FixtureServer) -> None:
        parts = [new_data_part({"a": 1, "b": 2}), new_data_part({"a": 3, "b": 4})]

        with pytest.raises(RuntimeError, match="TASK_STATE_FAILED.*Expected one DataPart input; got 2"):
            self._send(fixture_server, "add", parts)


class TestHubNameFiltering:
    """include_names/exclude_names filter list_skills()'s output only
    -- construction-time, discovery-only, per A2AClientHub's own docstring."""

    def test_include_names_narrows_to_matching_skill(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(
            fixture_server.http_url, TRANSPORT_JSON_RPC, include_names=["add"]
        )
        try:
            assert set(hub.list_skills()) == {"add"}
        finally:
            hub.close()

    def test_exclude_names_removes_matching_skill(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(
            fixture_server.http_url, TRANSPORT_JSON_RPC, exclude_names=["boom"]
        )
        try:
            assert set(hub.list_skills()) == {"add", "shout"}
        finally:
            hub.close()

    def test_include_names_entry_absent_from_available_is_silently_dropped(
        self, fixture_server: FixtureServer
    ) -> None:
        hub = A2AClientHub(
            fixture_server.http_url,
            TRANSPORT_JSON_RPC,
            include_names=["add", "does_not_exist"],
        )
        try:
            assert set(hub.list_skills()) == {"add"}
        finally:
            hub.close()

    def test_call_atomic_skill_ignores_the_filter(self, fixture_server: FixtureServer) -> None:
        # Discovery-only: a name excluded from list_skills() must
        # still be directly callable.
        hub = A2AClientHub(
            fixture_server.http_url, TRANSPORT_JSON_RPC, exclude_names=["add"]
        )
        try:
            assert "add" not in hub.list_skills()
            assert hub.call_atomic_skill("add", {"a": 2, "b": 3}) == 5
        finally:
            hub.close()

    def test_refresh_reapplies_the_stored_filter(self, fixture_server: FixtureServer) -> None:
        hub = A2AClientHub(
            fixture_server.http_url, TRANSPORT_JSON_RPC, include_names=["add"]
        )
        try:
            hub.refresh(timeout_seconds=123.0)
            assert set(hub.list_skills()) == {"add"}
        finally:
            hub.close()

    def test_empty_include_names_raises_at_construction(
        self, fixture_server: FixtureServer
    ) -> None:
        with pytest.raises(ValueError):
            A2AClientHub(fixture_server.http_url, TRANSPORT_JSON_RPC, include_names=[])

    def test_include_exclude_overlap_raises_at_construction(
        self, fixture_server: FixtureServer
    ) -> None:
        with pytest.raises(ValueError):
            A2AClientHub(
                fixture_server.http_url,
                TRANSPORT_JSON_RPC,
                include_names=["add"],
                exclude_names=["add"],
            )

    def test_to_dict_reports_include_and_exclude_names(
        self, fixture_server: FixtureServer
    ) -> None:
        hub = A2AClientHub(
            fixture_server.http_url, TRANSPORT_JSON_RPC, include_names=["add"]
        )
        try:
            data = hub.to_dict()
            assert data["include_names"] == ["add"]
            assert data["exclude_names"] is None
        finally:
            hub.close()

COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class TestRemoteNameNormalization:
    def test_mapping_key_is_stored_composed(self) -> None:
        executor = A2AtomicExecutor({DEC: make_add_invokable("add")})
        assert set(executor._invokables) == {COMP}

    def test_keys_that_normalize_equal_are_a_duplicate(self) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            A2AtomicExecutor({COMP: make_add_invokable("a"), DEC: make_add_invokable("b")})

    def test_keyword_key_raises(self) -> None:
        with pytest.raises(ValueError, match="keyword"):
            A2AtomicExecutor({"class": make_add_invokable()})

    def test_non_str_key_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            A2AtomicExecutor({3: make_add_invokable()})  # type: ignore[dict-item]
