"""Offline end-to-end check of international names (pass P6).

A Telugu name in its composed (``COMP``) and decomposed (``DEC``) spellings goes
through a PlanAct script, a ReAct round, a parameter schema and a Pipeline
state key, all with a fake engine. The two spellings are one name; only the
NFKC-composed form is stored or shown to the model.
"""
from __future__ import annotations

import json
import unicodedata
from typing import Any

import pytest

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.composites.pipeline import Pipeline
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.models.parameters import Param
from atomic_agentic.tools import Tool

from .fake_engines import FakeLLMEngine

DEC = "\u0c15\u0c46\u0c56"
COMP = unicodedata.normalize("NFKC", DEC)


@pytest.fixture(autouse=True)
def _pair_is_one_identifier() -> None:
    assert unicodedata.normalize("NFKC", DEC) == COMP
    assert DEC != COMP


def _add(x: int, y: int) -> int:
    return x + y


def _make_add() -> Any:
    def add(x: int, y: int) -> int:
        return x + y

    add.__name__ = DEC
    return add


def _engine_text(engine: FakeLLMEngine, call: int = 0) -> str:
    return "\n".join(m["content"] for m in engine.calls[call])


def _planact(responses: list[str], **kwargs: Any) -> PlanActAgent:
    agent = PlanActAgent(
        name="tests", description=".", llm_engine=FakeLLMEngine(responses), **kwargs
    )
    agent.sandbox.register_tool(_make_add())
    return agent


def _react(responses: list[str]) -> ReActAgent:
    agent = ReActAgent(name="tests", description=".", llm_engine=FakeLLMEngine(responses))
    agent.sandbox.register_tool(_make_add())
    return agent


class TestPlanAct:
    def test_decomposed_tool_and_variable_run(self) -> None:
        agent = _planact([f"{DEC}_v = {DEC}(1, 2)\n__result__ = {DEC}_v"])
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_prompt_carries_only_the_composed_name(self) -> None:
        agent = _planact([f"{DEC}_v = {DEC}(1, 2)\n__result__ = {DEC}_v"])
        agent.invoke({"prompt": "run"})
        messages = [m["content"] for m in agent._llm_engine.calls[0]]
        assert any(COMP in text for text in messages)
        assert not any(DEC in text for text in messages)

    def test_context_variable_in_script(self) -> None:
        agent = _planact([f"{DEC}_n = 7\n__result__ = {DEC}_n", f"__result__ = {DEC}_n + 1"], context_map=[f"{DEC}_n"])
        assert agent.invoke({"prompt": "first"}).result == 7
        assert list(agent.get_conversation().context) == [f"{COMP}_n"]
        assert agent.invoke({"prompt": "second"}).result == 8


class TestReAct:
    def test_decomposed_tool_call_runs(self) -> None:
        agent = _react([f"__result__ = {DEC}(1, 2)"])
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_prompt_carries_the_composed_name(self) -> None:
        agent = _react([f"__result__ = {DEC}(1, 2)"])
        agent.invoke({"prompt": "run"})
        messages = [m["content"] for m in agent._llm_engine.calls[0]]
        assert any(COMP in text for text in messages)
        assert not any(DEC in text for text in messages)


class _Echo(AtomicInvokable):
    def __init__(self) -> None:
        spec = Param(name=DEC, index=0, kind=Param.POSITIONAL_OR_KEYWORD, type="int")
        super().__init__(name="echo", description=".", parameters=[spec], return_type="int")

    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {"result": inputs[COMP]}

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return self._invoke_impl(inputs)


class TestParameters:
    def test_parameter_is_stored_composed(self) -> None:
        assert [p.name for p in _Echo().parameters] == [COMP]

    def test_composed_input_key_invokes(self) -> None:
        assert _Echo().invoke({COMP: 2}).result == 2

    def test_tool_schema_key_is_composed(self) -> None:
        tool = Tool(function=_add, name=DEC, description="Adds.")
        assert tool.name == COMP
        assert COMP in json.dumps(tool.to_dict(), ensure_ascii=False)
        assert DEC not in json.dumps(tool.to_dict(), ensure_ascii=False)


class TestGraphState:
    def test_state_key_spelled_two_ways_is_one_key(self) -> None:
        def first(value: int) -> int:
            return value + 1

        namespace: dict[str, Any] = {}
        exec(f"def second({COMP}: int) -> int:\n    return {COMP} * 2", namespace)
        pipe = Pipeline("pipe", "Test pipeline.", [first, namespace["second"]], state_maps={0: DEC})
        assert pipe.invoke({"value": 2}).result == 6


class TestKeywordsStillRejected:
    def test_keyword_tool_name(self) -> None:
        with pytest.raises(ValueError, match="keyword"):
            Tool(function=_add, name="class", description=".")

    def test_keyword_parameter_name(self) -> None:
        with pytest.raises(ValueError, match="keyword"):
            Param(name="class", index=0, kind=Param.POSITIONAL_OR_KEYWORD, type="Any")

    def test_keyword_context_variable(self) -> None:
        agent = _planact(["__result__ = 1"])
        with pytest.raises(ValueError, match="keyword"):
            agent.get_conversation().remember("class", 1)

    @pytest.mark.parametrize("name", ["state", "_x"])
    def test_state_and_underscore_names_are_accepted(self, name: str) -> None:
        assert Tool(function=_add, name=name, description=".").name == name
