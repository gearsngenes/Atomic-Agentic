"""``hide_defaults``: a default is applied but never shown."""

from __future__ import annotations

import asyncio
import datetime
from typing import Any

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
    return f"{tool.signature} {tool!s}"


def _card(tool) -> dict:
    executor = A2AtomicExecutor({"skill": tool})
    card = executor.to_agent_card("http://localhost", name="n", description="d", transport_mode="JSONRPC")
    return str(card)


class TestHideDefaults:
    def test_off_by_default(self) -> None:
        tool = Tool(query)

        assert tool.hide_defaults is False and "S3CRET" in tool.signature

    def test_the_signature_prints_no_value(self) -> None:
        tool = to_tool(query, hide_defaults=True)

        assert tool.signature == "query(sql: str, dsn: str = ..., limit: int = ...) -> str"
        assert "S3CRET" not in _shown(tool)

    def test_parameters_are_not_altered(self) -> None:
        hidden, plain = to_tool(query, hide_defaults=True), Tool(query)

        assert hidden.parameters == plain.parameters and hidden.parameters_map == plain.parameters_map

    def test_none_means_the_default_only_where_hiding_and_the_type_forbids_it(self) -> None:
        def f(limit: int = 10, ttl: int | None = 60, note: str = None, extra: Any = 5) -> str:
            return f"{limit!r}|{ttl!r}|{note!r}|{extra!r}"

        inputs = {"limit": None, "ttl": None, "note": None, "extra": None}
        hidden = to_tool(f, hide_defaults=True)

        assert hidden.invoke(inputs).result == "10|None|None|None"
        assert asyncio.run(hidden.async_invoke(inputs)).result == "10|None|None|None"
        assert hidden.invoke({}).result == "10|60|None|5"
        assert Tool(f).invoke(inputs).result == "None|None|None|None"

    def test_a_later_set_defaults_is_applied_and_hidden(self) -> None:
        tool = to_tool(query, hide_defaults=True)
        tool.set_defaults({"dsn": "OTHER-SECRET"})

        assert "OTHER-SECRET" not in _shown(tool)
        assert tool.invoke({"sql": "s"}).result == "s|OTHER-SECRET|10"

    def test_a_pipeline_follows_its_first_step_unless_told(self) -> None:
        hidden = Pipeline("p", "p", [to_tool(query, hide_defaults=True)])
        shown = Pipeline("p", "p", [to_tool(query, hide_defaults=True)], hide_defaults=False)

        assert hidden.hide_defaults and "S3CRET" not in _shown(hidden)
        assert hidden.invoke({"sql": "s"}).result == "s|S3CRET|10"
        assert not shown.hide_defaults and "S3CRET" in shown.signature
        assert not Pipeline("p", "p", [Tool(query)]).hide_defaults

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

    @pytest.mark.parametrize("hide", [False, True])
    def test_a_card_never_carries_a_value(self, hide: bool) -> None:
        assert "S3CRET" not in _card(to_tool(query, hide_defaults=hide))
        _card(to_tool(since, hide_defaults=hide))

    def test_a_card_builds_whatever_the_default_is(self) -> None:
        def huge(size: int = 10**400) -> str:
            return "x"

        _card(to_tool(huge))

    def test_the_server_drops_the_none_a_caller_sends_for_an_optional(self) -> None:
        tool = Tool(query)
        sent = {"sql": None, "dsn": None, "limit": 50}

        assert A2AtomicExecutor._drop_unset(tool, sent) == {"sql": None, "limit": 50}


def _own_parameters() -> list[Param]:
    return [OptionalParam(name="sql", index=0, kind=Param.POSITIONAL_OR_KEYWORD, type=("str",), default="OWN-SECRET")]


def pick(sql: str) -> str:
    return "only"


class TestEveryInvokable:
    def test_own_parameters_stop_a_composite_following_its_source(self) -> None:
        source = to_tool(query, hide_defaults=True)
        same, other = source.parameters, _own_parameters()

        assert Pipeline("p", "p", [source], parameters=same).hide_defaults
        assert not Pipeline("p", "p", [source], parameters=other).hide_defaults
        assert Pipeline("p", "p", [source], parameters=other, hide_defaults=True).hide_defaults
        assert Router("r", "r", source, {"only": Tool(query)}, parameters=same).hide_defaults
        assert not Router("r", "r", source, {"only": Tool(query)}, parameters=other).hide_defaults

    def test_composites_take_it(self) -> None:
        hidden_selector = to_tool(pick, hide_defaults=True)
        router = Router("r", "r", hidden_selector, {"only": Tool(query)})
        graph = Graph("g", "g", parameters=_own_parameters(), hide_defaults=True)

        assert router.hide_defaults and not Router("r", "r", pick, {"only": Tool(query)}).hide_defaults
        assert graph.hide_defaults and "OWN-SECRET" not in _shown(graph)
        assert graph.parameters_map["sql"].default == "OWN-SECRET"
        config = Pipeline("p", "p", [Tool(query)], parameters=_own_parameters(), hide_defaults=True).to_config()
        assert config["hide_defaults"] is True and build_from(config).hide_defaults

    def test_a_prompt_and_an_agent_take_it(self) -> None:
        prompt = PromptTemplate("{sql}", "t", "d", _own_parameters(), hide_defaults=True)
        agent = BasicAgent("a", "a", FakeLLMEngine(), pre_invoke=Tool(query), hide_defaults=True)

        for made in (prompt, agent):
            assert made.hide_defaults and "SECRET" not in made.signature and "S3CRET" not in made.signature
        assert prompt.invoke({}).result == "OWN-SECRET"
        assert build_from(prompt.to_config()).hide_defaults

    def test_every_config_carries_the_key_and_may_omit_it(self) -> None:
        config = Tool(query).to_config()

        assert config["hide_defaults"] is False and FakeLLMEngine().to_config()["hide_defaults"] is False
        del config["hide_defaults"]
        assert build_from(config).hide_defaults is False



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
