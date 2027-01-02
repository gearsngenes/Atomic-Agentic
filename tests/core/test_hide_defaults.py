"""``hide_defaults``: a default is applied but never shown."""

from __future__ import annotations

import asyncio
import datetime

import pytest

from atomic_agentic.a2a import A2AtomicExecutor
from atomic_agentic.adapters import to_tool
from atomic_agentic.agents import BasicAgent
from atomic_agentic.composites import Graph, Pipeline, Router
from atomic_agentic.factories import build_from
from atomic_agentic.invokables import PromptTemplate, Tool
from atomic_agentic.mcp import MCPTool
from atomic_agentic.models.a2a_sdk import A2AtomicSkillMetadata
from atomic_agentic.models.parameters import OptionalParam, Param

from ..a2a.test_a2a_tool import _FakeHub
from ..fake_engines import FakeLLMEngine
from ..mcp.test_mcp_tool import FakeMCPClientHub, search_metadata


def query(sql: str, dsn: str = "S3CRET", limit: int = 10) -> str:
    """Run a query."""
    return f"{sql}|{dsn}|{limit!r}"


def since(day: datetime.date = datetime.date(2027, 1, 1)) -> str:
    """Since a day."""
    return str(day)


def _shown(tool) -> str:
    return f"{tool.signature} {tool!s} {tool.parameters!r} {tool.parameters_map!r}"


def _card(tool) -> dict:
    executor = A2AtomicExecutor({"skill": tool})
    card = executor.to_agent_card("http://localhost", name="n", description="d", transport_mode="JSONRPC")
    return str(card)


class TestHideDefaults:
    def test_off_by_default(self) -> None:
        tool = Tool(query)

        assert tool.hide_defaults is False and "S3CRET" in tool.signature

    def test_nothing_shows_the_value(self) -> None:
        tool = to_tool(query, hide_defaults=True)

        assert "S3CRET" not in _shown(tool) and "10" not in tool.signature
        assert all(p.default is None and "NoneType" in p.type for p in tool.parameters if p.has_default)
        assert not tool.parameters[0].has_default

    def test_omitted_and_none_get_the_real_value(self) -> None:
        tool = to_tool(query, hide_defaults=True)

        assert tool.invoke({"sql": "s"}).result == "s|S3CRET|10"
        assert tool.invoke({"sql": "s", "dsn": None, "limit": 50}).result == "s|S3CRET|50"
        assert asyncio.run(tool.async_invoke({"sql": "s", "limit": None})).result == "s|S3CRET|10"

    def test_a_later_set_defaults_is_applied_and_hidden(self) -> None:
        tool = to_tool(query, hide_defaults=True)
        tool.set_defaults({"dsn": "OTHER-SECRET"})

        assert "OTHER-SECRET" not in _shown(tool)
        assert tool.invoke({"sql": "s"}).result == "s|OTHER-SECRET|10"

    def test_a_composite_over_it_shows_nothing_and_still_runs(self) -> None:
        pipeline = Pipeline("p", "p", [to_tool(query, hide_defaults=True)])

        assert "S3CRET" not in _shown(pipeline)
        assert pipeline.invoke({"sql": "s"}).result == "s|S3CRET|10"

    def test_the_flag_is_checked(self) -> None:
        with pytest.raises(TypeError, match="hide_defaults"):
            Tool(query, hide_defaults="yes")
        with pytest.raises(TypeError, match="hide_defaults"):
            to_tool(Tool(query), hide_defaults=True)

    def test_the_decorator_form_passes_it_on(self) -> None:
        assert to_tool(hide_defaults=True)(query).hide_defaults

    def test_a_rebuild_keeps_the_flag(self) -> None:
        config = Tool(query, hide_defaults=True).to_config()

        assert config["hide_defaults"] is True
        assert build_from(config).hide_defaults is True

    def test_the_card_carries_no_value(self) -> None:
        assert "S3CRET" not in _card(to_tool(query, hide_defaults=True))

    def test_a_default_that_cannot_be_published_is_named(self) -> None:
        with pytest.raises(ValueError, match="day.*hide_defaults"):
            _card(to_tool(since))
        _card(to_tool(since, hide_defaults=True))


def _own_parameters() -> list[Param]:
    return [OptionalParam(name="sql", index=0, kind=Param.POSITIONAL_OR_KEYWORD, type=("str",), default="OWN-SECRET")]


def pick(sql: str) -> str:
    return "only"


class TestEveryInvokable:
    def test_a_composite_hides_its_own_declared_default_and_keeps_it_in_the_recipe(self) -> None:
        pipeline = Pipeline("p", "p", [Tool(query)], parameters=_own_parameters(), hide_defaults=True)

        assert "OWN-SECRET" not in _shown(pipeline)
        assert pipeline.invoke({}).result.startswith("OWN-SECRET|")
        config = pipeline.to_config()
        assert config["hide_defaults"] is True and config["parameters"][0]["default"] == "OWN-SECRET"
        rebuilt = build_from(config)
        assert rebuilt.hide_defaults and rebuilt.invoke({}).result.startswith("OWN-SECRET|")

    def test_the_other_invokables_take_it(self) -> None:
        prompt = PromptTemplate("{sql}", "t", "d", _own_parameters(), hide_defaults=True)
        router = Router("r", "r", pick, {"only": Tool(query)}, hide_defaults=True)
        graph = Graph("g", "g", parameters=_own_parameters(), hide_defaults=True)
        agent = BasicAgent("a", "a", FakeLLMEngine(), pre_invoke=Tool(query), hide_defaults=True)

        for made in (prompt, router, graph, agent):
            assert made.hide_defaults and "SECRET" not in made.signature and "S3CRET" not in made.signature
        assert prompt.invoke({}).result == "OWN-SECRET"

    def test_an_absent_key_reads_false(self) -> None:
        config = Tool(query).to_config()

        assert "hide_defaults" not in config and build_from(config).hide_defaults is False


def _remote_hubs() -> list[tuple[object, str]]:
    """``(hub, tool name)`` for a fake MCP hub and a fake A2A hub, each with one secret default."""
    secret = (
        Param(name="sql", index=0, kind=Param.KEYWORD_ONLY, type="str"),
        OptionalParam(name="dsn", index=1, kind=Param.KEYWORD_ONLY, type="str", default="REMOTE-SECRET"),
    )
    mcp = FakeMCPClientHub(tools={"search": {**search_metadata(), "parameters": list(secret)}})
    a2a = _FakeHub(skills={"search": A2AtomicSkillMetadata(
        remote_name="search", description="d", params=secret, return_type="str",
    )})
    return [(mcp, "search"), (a2a, "search")]


class TestRemoteTools:
    @pytest.mark.parametrize("which", [0, 1], ids=["mcp", "a2a"])
    def test_to_tool_passes_it_to_the_tool_it_makes(self, which: int) -> None:
        hub, name = _remote_hubs()[which]

        shown = to_tool(hub, name)
        hidden = to_tool(hub, name, hide_defaults=True)

        assert "REMOTE-SECRET" in shown.signature and not shown.hide_defaults
        assert hidden.hide_defaults and "REMOTE-SECRET" not in _shown(hidden)
        assert hidden.to_config()["hide_defaults"] is True

    def test_an_mcp_tool_still_sends_the_real_value(self) -> None:
        hub, name = _remote_hubs()[0]
        tool = MCPTool(hub, name, hide_defaults=True)

        tool.invoke({"sql": "s", "dsn": None})

        assert hub.calls == [(name, {"sql": "s", "dsn": "REMOTE-SECRET"})]
