"""``build_from``: a config back into a live object. No live calls."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
from typing import Any

import pytest

from atomic_agentic.a2a import A2AClientHub, A2ATool
from atomic_agentic.agents import (
    BasicAgent,
    CodeActAgent,
    PlanActAgent,
    PlanAskAgent,
    ReActAgent,
    Sandbox,
    ScratchpadAgent,
    SelfAskAgent,
)
from atomic_agentic.composites import Graph, Pipeline, Router
from atomic_agentic.factories import build_from
from atomic_agentic.factories.construction import _KINDS
from atomic_agentic.invokables import PromptTemplate, Tool
from atomic_agentic.llm import AnthropicEngine, GeminiEngine, LiteLLMEngine, LlamaCppEngine, MistralEngine, OpenAIEngine
from atomic_agentic.llm import llama_engine as llama_module
from atomic_agentic.mcp import MCPClientHub, MCPTool
from atomic_agentic.mcp.mcp_client_hub import _build_mcp_tool_metadata
from atomic_agentic.models.parameters import OptionalParam, Param
from atomic_agentic.utils.serialization import Serializable

from ..a2a.test_client_hub import fixture_server  # noqa: F401  (a pytest fixture)
from ..fake_engines import FakeLLMEngine
from ..llm.test_llama_engine import FakeLlama


def add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    return a + b


def double(result: int) -> int:
    return result * 2


def as_result(a: int) -> dict[str, int]:
    return {"result": a}


def pick(a: int) -> str:
    return "big" if a > 1 else "small"


def roundtrip(obj: Serializable, supply: dict[str, Any] | None = None) -> Any:
    """Build ``obj`` again from its config, through JSON, and check the config is unchanged."""
    config = json.loads(json.dumps(obj.to_config()))
    rebuilt = build_from(config, supply)
    assert type(rebuilt) is type(obj) and rebuilt is not obj
    assert rebuilt.to_config() == config
    return rebuilt


def engine() -> FakeLLMEngine:
    return FakeLLMEngine(["hi"])


SUPPLY_ENGINE = lambda: {"FakeLLMEngine": engine()}  # noqa: E731


class TestInvokables:
    def test_a_tool_imports_its_function(self) -> None:
        rebuilt = roundtrip(Tool(add, name="adder", description="Adds."))

        assert rebuilt.invoke({"a": 2}).result == 3

    def test_a_tool_with_no_path_takes_a_supplied_function(self) -> None:
        tool = Tool(lambda a: a, name="same", description="Same.")

        assert roundtrip(tool, {"same": {"function": lambda a: a}}).invoke({"a": 4}).result == 4

    def test_a_prompt_template(self) -> None:
        prompt = PromptTemplate(
            "Hi {who}", name="greet", description="Greets.",
            parameters=[OptionalParam("who", 0, Param.POSITIONAL_OR_KEYWORD, ("str",), default="you")],
        )

        assert roundtrip(prompt).invoke({}).result == "Hi you"

    def test_an_mcp_tool_and_its_hub(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = SimpleNamespace(
            name="search", description="Search.", outputSchema=None,
            inputSchema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
        )
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", lambda self: {"search": _build_mcp_tool_metadata(raw)})
        hub = MCPClientHub("http://localhost:1/mcp", "streamable_http", name="docs", headers={"a": "b"})
        tool = MCPTool(hub, "search")
        tool.description = "My own words."

        rebuilt = roundtrip(tool, {"docs": {"headers": {"a": "c"}}})

        assert rebuilt.client_hub.headers == {"a": "c"}

    def test_a_remote_tool_under_another_name_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = SimpleNamespace(name="search", description="S.", outputSchema=None, inputSchema={"type": "object"})
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", lambda self: {"search": _build_mcp_tool_metadata(raw)})
        config = MCPTool(MCPClientHub("http://localhost:1/mcp", "streamable_http", name="docs"), "search").to_config()
        config["name"] = "other"

        with pytest.raises(ValueError, match="now named"):
            build_from(config)

    def test_an_a2a_tool_and_its_hub(self, fixture_server) -> None:  # noqa: F811
        hub = A2AClientHub(fixture_server.http_url, "JSONRPC", name="echo_hub")
        try:
            rebuilt = roundtrip(A2ATool(hub))  # generic mode: a null ``remote_name``
            rebuilt.client_hub.close()
        finally:
            hub.close()


class TestEngines:
    @pytest.mark.parametrize("cls", [OpenAIEngine, MistralEngine, AnthropicEngine, GeminiEngine])
    def test_a_client_engine_with_a_supplied_client(self, cls: type) -> None:
        client = SimpleNamespace()
        original = cls("some-model", client=client)
        if "strict" in original.to_config():
            original.strict = False
        original.update_runtime_parameters(top_p=0.5)

        rebuilt = roundtrip(original, {cls.__name__: {"client": client}})

        assert rebuilt._client is client

    def test_the_client_may_be_left_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
        config = OpenAIEngine("some-model", client=SimpleNamespace()).to_config()

        rebuilt = build_from(config)

        assert rebuilt.to_config() == config and rebuilt._client.api_key == "not-a-real-key"

    def test_litellm_takes_its_withheld_settings(self) -> None:
        original = LiteLLMEngine("openai/x", api_key="secret", timeout=3)
        original.update_runtime_parameters(temperature=0)

        roundtrip(original, {"LiteLLMEngine": {"api_key": "other"}})

    def test_llama(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(llama_module, "Llama", FakeLlama)

        rebuilt = roundtrip(LlamaCppEngine("/models/x.gguf", n_gpu_layers=2))

        assert rebuilt._llm.kwargs["n_gpu_layers"] == 2


AGENTS = [
    lambda e: BasicAgent("a", "An agent.", e, instructions="About {topic}", context_map={"topic": "topic"},
                         response_schema={"type": "object"}, records_window=2),
    lambda e: ScratchpadAgent("a", "An agent.", e, thinking_rounds=2, stop_early=False),
    lambda e: PlanAskAgent("a", "An agent.", e, ["Why?"]),
    lambda e: PlanAskAgent("a", "An agent.", e, add),
    lambda e: SelfAskAgent("a", "An agent.", e, "What first?", thinking_rounds=2),
    lambda e: ReActAgent("a", "An agent.", e, sandbox=[add], statements_limit=5),
    lambda e: PlanActAgent("a", "An agent.", e, instructions="Be brief.", sandbox=[add], replanning_limit=1),
    lambda e: CodeActAgent("a", "An agent.", e, sandbox=[add], timeout=None, rewrite_limit=1),
]


class TestAgentsAndSandbox:
    @pytest.mark.parametrize("make", AGENTS)
    def test_every_agent(self, make: Any) -> None:
        roundtrip(make(engine()), SUPPLY_ENGINE())

    def test_a_rebuilt_agent_answers_as_the_original(self) -> None:
        script = "```python\n__result__ = add(2, 3)\n```"
        original = CodeActAgent("a", "An agent.", FakeLLMEngine([script]), sandbox=[add])

        rebuilt = roundtrip(original, {"FakeLLMEngine": FakeLLMEngine([script])})

        assert rebuilt.invoke({"prompt": "go"}).result == original.invoke({"prompt": "go"}).result == 5

    def test_a_sandbox_with_imports_and_limits(self) -> None:
        box = Sandbox([add], is_codeact=True, member_level="read_only", keep_instances=True)
        box.add_import("import math\nfrom datetime import date as day")
        box.set_member_access("day", accept=["year"])
        box.set_member_access("str", accept=["zfill"])

        assert "add" in roundtrip(box)

    def test_a_self_registered_agent(self) -> None:
        agent = ReActAgent("a", "An agent.", engine())
        agent.sandbox.register_tool(agent)

        rebuilt = roundtrip(agent, SUPPLY_ENGINE())

        assert rebuilt.sandbox["a"] is rebuilt

    def test_a_shared_sandbox_and_engine_stay_one_object(self) -> None:
        box, shared = Sandbox([add]), engine()
        first = ReActAgent("first", "An agent.", shared, sandbox=box)
        second = ReActAgent("second", "An agent.", shared, sandbox=box)
        rebuilt = roundtrip(Pipeline("p", "Both.", [first, second], state_maps={0: "prompt"}), SUPPLY_ENGINE())

        one, two = rebuilt.steps
        assert one.sandbox is two.sandbox and one.llm_engine is two.llm_engine


class TestComposites:
    def test_a_pipeline(self) -> None:
        original = Pipeline("p", "Adds then doubles.", [as_result, double], state_maps={0: {"result": "result"}})

        assert roundtrip(original).invoke({"a": 3}).result == 6

    def test_a_router_with_overridden_parameters(self) -> None:
        params = [Param("a", 0, Param.POSITIONAL_OR_KEYWORD, ("int",))]
        original = Router("r", "Routes.", pick, {"big": add, "small": add}, parameters=params)

        rebuilt = roundtrip(original)

        assert rebuilt.invoke({"a": 3}).result == original.invoke({"a": 3}).result

    def test_a_graph(self) -> None:
        def route(**state: Any) -> None:
            return None

        original = Graph(
            "g", "A graph.", {"one": add, "two": double}, [("one", "two")], "one",
            {"one": "result", "two": {}}, returns="result", max_traversal_depth=7,
            collision_handling_order=["two"],
        )
        original.add_edges([("two", route)])
        router = original.nodes["two"].routers[0]

        rebuilt = roundtrip(original, {router.name: {"function": route}})

        assert rebuilt.invoke({"a": 2}).result == original.invoke({"a": 2}).result == 3

    def test_a_graph_is_filled_before_anything_is_built_around_it(self) -> None:
        graph = Graph("g", "A graph.", {"one": as_result}, start="one")
        original = Pipeline("p", "Graph then double.", [graph, double])

        assert roundtrip(original).invoke({"a": 3}).result == original.invoke({"a": 3}).result == 6

    def test_a_graph_that_holds_itself(self) -> None:
        graph = Graph("g", "A graph.")
        graph.add_nodes({"me": graph})

        rebuilt = roundtrip(graph)

        assert rebuilt.nodes["me"].invokable is rebuilt


def _concrete(cls: type) -> set[str]:
    found = set()
    for sub in cls.__subclasses__():
        if sub.__module__.startswith("atomic_agentic.") and not inspect.isabstract(sub):
            found.add(sub.__name__)
        found |= _concrete(sub)
    return found


def test_every_built_in_serializable_has_a_kind() -> None:
    assert _concrete(Serializable) == set(_KINDS)


class TestProblems:
    def test_config_and_supply_must_be_mappings(self) -> None:
        with pytest.raises(TypeError, match="config"):
            build_from([])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="supply"):
            build_from({}, [])  # type: ignore[arg-type]

    def test_every_problem_is_reported_at_once_and_nothing_is_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = Pipeline("p", "Two.", [Tool(lambda a: a, name="f", description="F."), add]).to_config()
        config["components"]["p_1"]["type"] = "Nope"
        monkeypatch.setattr(Tool, "__init__", lambda *a, **k: pytest.fail("built"))

        with pytest.raises(ValueError) as caught:
            build_from(config, {"stray": {}})

        message = str(caught.value)
        assert "needs ['function']" in message and "unknown type 'Nope'" in message and "'stray'" in message

    @pytest.mark.parametrize(
        "change, supply, match",
        [
            (lambda c: c["steps"].append({"ref": "gone"}), None, "refers to no component"),
            (lambda c: c.pop("state_maps"), None, "missing fields"),
            (lambda c: c.update(extra=1), None, "unknown fields"),
            (lambda c: c["steps"].append({"ref": "p"}), None, "needs itself"),
            (lambda c: None, {"p_0": {"function": add}}, "does not need"),
            (lambda c: None, {"p_0": 3}, "a dict of settings or a ready object"),
            (lambda c: None, {"p_0": Tool(add, name="other", description="O.")}, "the supplied object"),
        ],
    )
    def test_each_problem(self, change: Any, supply: Any, match: str) -> None:
        config = Pipeline("p", "One.", [add]).to_config()
        change(config)

        with pytest.raises(ValueError, match=match):
            build_from(config, supply)

    def test_a_supplied_object_is_used_and_not_linked_into(self) -> None:
        box = Sandbox([add])
        agent = ReActAgent("a", "An agent.", engine(), sandbox=box)
        own = Sandbox()

        rebuilt = build_from(agent.to_config(), {"Sandbox": own, **SUPPLY_ENGINE()})

        assert rebuilt.sandbox is own and len(own) == 0

    def test_supply_for_something_only_a_supplied_object_holds_raises(self) -> None:
        agent = ReActAgent("a", "An agent.", engine(), sandbox=[add])

        with pytest.raises(ValueError, match="nothing being built uses it"):
            build_from(agent.to_config(), {"Sandbox": Sandbox(), "add": {}, **SUPPLY_ENGINE()})

    def test_a_built_hub_is_closed_when_building_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = SimpleNamespace(name="search", description="S.", outputSchema=None, inputSchema={"type": "object"})
        monkeypatch.setattr(MCPClientHub, "_fetch_tools", lambda self: {"search": _build_mcp_tool_metadata(raw)})
        config = MCPTool(MCPClientHub("http://localhost:1/mcp", "streamable_http", name="docs"), "search").to_config()
        config["remote_name"] = "gone"
        closed: list[str] = []
        monkeypatch.setattr(MCPClientHub, "close", lambda self: closed.append(self.name))

        with pytest.raises(KeyError):
            build_from(config)

        assert closed == ["docs"]
