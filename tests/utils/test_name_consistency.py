"""Writers and readers of a name agree on NFKC, and names are never stripped (pass P7).

``DEC`` is a decomposed Telugu name and ``COMP`` its NFKC form: one name, two
spellings. Lookups by either spelling must reach the stored (composed) name.
"""
from __future__ import annotations

import asyncio
import unicodedata
from types import SimpleNamespace
from typing import Any

import pytest
from a2a.helpers import new_data_part
from a2a.server.events import EventQueueLegacy
from a2a.types import Message, Role, TaskState, TaskStatusUpdateEvent

from atomic_agentic.a2a.a2a_client_hub import A2AClientHub
from atomic_agentic.a2a.a2atomic_executor import A2AtomicExecutor
from atomic_agentic.agents.toolbox import ToolBox
from atomic_agentic.models.agents.sandbox import STATEMENT_STRICT
from atomic_agentic.constants.a2a_sdk import SKILL_ROUTING_KEY
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.agents.conversations import Conversation
from atomic_agentic.models.parameters import ParamSpec
from atomic_agentic.tools import Tool
from atomic_agentic.utils.core import normalize_name_key

from ..agents.test_base_agent import make_agent
from ..mcp.test_client_hub import FakeHub, FakeSession
from ..tools.test_a2a_proxy_tool import _FakeHub as FakeA2AHub, _skill
from ..tools.test_mcp_tool import FakeMCPClientHub, search_metadata

DEC = "కై"
COMP = unicodedata.normalize("NFKC", DEC)


@pytest.fixture(autouse=True)
def _pair_is_one_identifier() -> None:
    assert DEC != COMP


def _tool_named(name: str) -> Tool:
    def fn(x: int = 0) -> int:
        return x

    return Tool(fn, name=name)


class TestFilterInputs:
    @staticmethod
    def _template(default: Any = None) -> PromptTemplate:
        spec_kwargs: dict[str, Any] = {}
        if default is not None:
            spec_kwargs["default"] = default
        spec = ParamSpec(
            name=COMP, index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="Any", **spec_kwargs
        )
        return PromptTemplate("{" + COMP + "}", name="t", description=".", parameters=[spec])

    def test_decomposed_key_reaches_the_composed_parameter(self) -> None:
        template = self._template(default="default")

        assert template.filter_inputs({DEC: "given"}) == {COMP: "given"}

    def test_two_spellings_of_one_key_raise(self) -> None:
        with pytest.raises(ValueError, match="normalize to the same name"):
            self._template().filter_inputs({COMP: 1, DEC: 2})

    def test_unknown_non_str_key_still_reaches_kwargs(self) -> None:
        def fn(**kwargs: Any) -> Any:
            return kwargs

        tool = Tool(fn)

        assert tool.filter_inputs({5: "five", DEC: "d"}) == {"kwargs": {5: "five", COMP: "d"}}


class TestConversationDoors:
    def test_every_spelling_reaches_the_conversation(self) -> None:
        agent = make_agent()
        conv = Conversation()
        agent.import_conversation(conv, name=DEC)

        assert agent.conversation_names == ["default", COMP]
        assert agent.get_conversation(DEC) is conv
        assert agent.get_conversation(COMP) is conv

        agent.switch_conversation(DEC)
        assert agent.active_conversation == COMP
        agent.switch_conversation("default")

        assert agent.remove_conversation(DEC) is conv
        assert agent.conversation_names == ["default"]

    def test_switch_and_remove_by_composed_spelling(self) -> None:
        agent = make_agent()
        conv = Conversation()
        agent.import_conversation(conv, name=DEC)

        agent.switch_conversation(COMP)
        assert agent.active_conversation == COMP
        agent.switch_conversation("default")
        assert agent.remove_conversation(COMP) is conv


class TestToolBoxLookups:
    def test_decomposed_spelling_matches_a_composed_tool(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [_tool_named(COMP)])

        assert box[DEC] is box[COMP]
        assert DEC in box
        assert box.get(DEC) is box[COMP]

    def test_remove_tool_by_decomposed_spelling(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [_tool_named(COMP)])

        assert box.remove_tool(DEC) is True
        assert len(box) == 0

    def test_non_str_is_not_in_the_box(self) -> None:
        box = ToolBox(STATEMENT_STRICT, [_tool_named(COMP)])

        assert 5 not in box
        with pytest.raises(KeyError):
            box[5]  # type: ignore[index]


class TestPromptTemplateNames:
    def test_listed_name_is_normalized(self) -> None:
        template = PromptTemplate("{x}", name="t", description=".", parameters=["ｘ"])

        assert [p.name for p in template.parameters] == ["x"]
        assert template.invoke({"x": "v"}).result == "v"

    def test_two_spellings_in_the_list_are_a_duplicate(self) -> None:
        with pytest.raises(TypeError, match="duplicate parameter names"):
            PromptTemplate("{x}", name="t", description=".", parameters=["x", "ｘ"])

    @pytest.mark.parametrize("template, rendered", [
        ("Answer {class} now", "Answer {class} now"),
        ("{None}", "{None}"),
    ])
    def test_keyword_placeholder_is_literal(self, template: str, rendered: str) -> None:
        built = PromptTemplate(template, name="t", description=".")

        assert len(built.parameters) == 0
        assert built.invoke({}).result == rendered


class TestA2ANames:
    def test_decomposed_remote_name_routes_under_the_composed_name(self) -> None:
        _, metadata = A2AClientHub._prepare_atomic_call(DEC, {})

        assert metadata == {SKILL_ROUTING_KEY: COMP}

    @pytest.mark.parametrize("bad", [" add", "add ", "class", ""])
    def test_padded_empty_or_keyword_remote_name_raises(self, bad: str) -> None:
        with pytest.raises(ValueError):
            A2AClientHub._prepare_atomic_call(bad, {})

    def test_non_str_remote_name_is_a_type_error(self) -> None:
        with pytest.raises(TypeError):
            A2AClientHub._prepare_atomic_call(5, {})  # type: ignore[arg-type]

    def test_get_skill_matches_any_spelling(self) -> None:
        hub = FakeA2AHub(skills={COMP: _skill(COMP)})

        assert hub.get_skill(DEC) is hub._skills[COMP]

    def test_executor_finds_a_skill_by_the_decomposed_spelling(self) -> None:
        tool = _tool_named(COMP)
        executor = A2AtomicExecutor([tool])
        queue = EventQueueLegacy()
        message = Message(
            message_id="m1", context_id="c1", role=Role.ROLE_USER, parts=[new_data_part({"x": 4})]
        )
        context = SimpleNamespace(message=message, metadata={SKILL_ROUTING_KEY: DEC})

        asyncio.run(executor.execute(context, queue))  # type: ignore[arg-type]

        states: list[Any] = []
        while True:
            try:
                event = asyncio.run(asyncio.wait_for(queue.dequeue_event(), 0.2))
            except Exception:
                break
            if isinstance(event, TaskStatusUpdateEvent):
                states.append(event.status.state)
        assert TaskState.TASK_STATE_COMPLETED in states
        assert TaskState.TASK_STATE_FAILED not in states


class TestMCPCallDoor:
    @pytest.mark.parametrize("padded", [" search", "search ", "  "])
    def test_padded_remote_name_raises_before_any_session_call(self, padded: str) -> None:
        session = FakeSession()
        hub = FakeHub(session, "python", "stdio")

        with pytest.raises(ValueError, match="remote_name"):
            hub.call_tool(padded, {"query": "q"})

        assert session.called_tools == []

    def test_raw_spelling_is_sent_as_given(self) -> None:
        session = FakeSession()
        hub = FakeHub(session, "python", "stdio")

        hub.call_tool(DEC, {"query": "q"})

        assert session.called_tools[0][0] == DEC


class TestToolNameStrip:
    def test_padded_name_raises(self) -> None:
        def add(x: int) -> int:
            return x

        with pytest.raises(ValueError):
            Tool(add, name=" add ")

    def test_description_is_still_stripped(self) -> None:
        def add(x: int) -> int:
            return x

        assert Tool(add, description=" d ").description == "d"


class TestProxyErrorWording:
    def test_mcp_proxy_names_the_remote_tool_and_suggests_exclude(self) -> None:
        from atomic_agentic.tools.mcp import MCPProxyTool

        hub = FakeMCPClientHub(tools={"get-weather": search_metadata()})

        with pytest.raises(ValueError, match="'get-weather'") as info:
            MCPProxyTool(hub, "get-weather")
        assert "exclude_names" in str(info.value)

    def test_a2a_proxy_names_the_remote_skill_and_suggests_exclude(self) -> None:
        from atomic_agentic.tools.a2a_sdk import A2AProxyTool

        # A2AtomicSkillMetadata validates its own name, so a real hub never holds
        # such a skill; the fake keys valid metadata under the bad name.
        hub = FakeA2AHub(skills={"get-weather": _skill("add")})

        with pytest.raises(ValueError, match="'get-weather'") as info:
            A2AProxyTool(hub, "get-weather")
        assert "exclude_names" in str(info.value)


class TestNormalizeNameKey:
    def test_non_str_raises_a_clear_type_error(self) -> None:
        with pytest.raises(TypeError, match="must be a string"):
            normalize_name_key(5)  # type: ignore[arg-type]
