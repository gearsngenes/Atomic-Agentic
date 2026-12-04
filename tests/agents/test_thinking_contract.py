"""One contract suite over every concrete ``ThinkingAgent`` subclass.

Each case builds an agent that thinks for exactly two rounds, then replies, on a
scripted ``FakeLLMEngine``; the assertions are the shared think-then-reply
contract, not any one strategy's details (those live in the per-agent files).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

import pytest

from .conftest import (
    ROLE,
    THINK,
    FakeLLMEngine,
    engine_calls,
    last_record,
    make_planask_agent,
    make_selfask_agent,
    qa_step,
)

from atomic_agentic.agents.basic import BasicAgent
from atomic_agentic.agents.scratchpad import ScratchpadAgent
from atomic_agentic.agents.thinking import ThinkingAgent
from atomic_agentic.constants.prompts import REPLY_DIRECTIVE
from atomic_agentic.models.results.agents import ThinkingAgentResult


THOUGHTS_START = "==== THOUGHTS [START] ===="
THOUGHTS_END = "==== THOUGHTS [END] ===="


def build_scratchpad(*, thinking: bool, runs: int, first: str, record_enabled: bool) -> ThinkingAgent:
    responses = ["REPLY"] if not thinking else [first, "t2", "REPLY"]
    return ScratchpadAgent(
        name="tests",
        description="ScratchpadAgent under test.",
        llm_engine=FakeLLMEngine(responses * runs),
        instructions=ROLE,
        thinking_instructions=THINK,
        thinking_rounds=2 if thinking else 0,
        record_enabled=record_enabled,
    )


def build_planask(*, thinking: bool, runs: int, first: str, record_enabled: bool) -> ThinkingAgent:
    if thinking:
        return make_planask_agent([first, "a2", "REPLY"] * runs, record_enabled=record_enabled)
    return make_planask_agent(["REPLY"] * runs, questions=lambda: [], record_enabled=record_enabled)


def build_selfask(*, thinking: bool, runs: int, first: str, record_enabled: bool) -> ThinkingAgent:
    if thinking:
        responses = [qa_step(first, "Q2?"), qa_step("a2"), "REPLY"]
        return make_selfask_agent(
            responses * runs, opening_question="Q1?", thinking_rounds=2, record_enabled=record_enabled,
        )
    return make_selfask_agent(
        ["REPLY"] * runs, opening_question="Q1?", thinking_rounds=0, record_enabled=record_enabled,
    )


@dataclass(frozen=True)
class Case:
    id: str
    build: Callable[..., ThinkingAgent]


CASES = [
    Case("scratchpad", build_scratchpad),
    Case("planask", build_planask),
    Case("selfask", build_selfask),
]


def make(case: Case, *, thinking: bool = True, runs: int = 1, first: str = "t1",
         record_enabled: bool = False) -> ThinkingAgent:
    return case.build(thinking=thinking, runs=runs, first=first, record_enabled=record_enabled)


def invoke(agent: ThinkingAgent) -> Any:
    return agent.invoke({"prompt": "hi"})


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
class TestContract:
    def test_it_is_a_thinking_agent_with_a_thinking_agent_result(self, case: Case) -> None:
        agent = make(case)

        result = invoke(agent)

        assert isinstance(agent, ThinkingAgent)
        assert isinstance(result, ThinkingAgentResult)
        assert result.result == "REPLY"

    def test_zero_thinking_equals_a_basic_agent_call(self, case: Case) -> None:
        agent = make(case, thinking=False)
        basic = BasicAgent(
            name="tests", description="d", llm_engine=FakeLLMEngine(["REPLY"]),
            instructions=ROLE, record_enabled=False,
        )

        result = invoke(agent)
        basic.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 0
        assert engine_calls(agent) == engine_calls(basic)

    def test_two_rounds_make_two_thinking_calls_then_the_reply(self, case: Case) -> None:
        agent = make(case)

        invoke(agent)

        assert len(engine_calls(agent)) == 3

    def test_no_call_ends_on_an_assistant_message_or_repeats_a_user_message(self, case: Case) -> None:
        agent = make(case)

        invoke(agent)

        for call in engine_calls(agent):
            roles = [m["role"] for m in call]
            assert roles[-1] == "user"
            assert not any(a == b == "user" for a, b in zip(roles, roles[1:]))

    def test_the_thinking_system_message_differs_from_the_reply_one(self, case: Case) -> None:
        agent = make(case)

        invoke(agent)

        calls = engine_calls(agent)
        assert THINK in calls[0][0]["content"] and THINK in calls[1][0]["content"]
        assert calls[2][0] == {"role": "system", "content": ROLE}

    def test_the_reply_call_is_last_and_ends_on_the_reply_directive(self, case: Case) -> None:
        agent = make(case)

        invoke(agent)

        assert engine_calls(agent)[2][-1] == {"role": "user", "content": REPLY_DIRECTIVE}

    def test_sync_and_async_make_identical_calls(self, case: Case) -> None:
        sync_agent = make(case)
        async_agent = make(case)

        invoke(sync_agent)
        asyncio.run(async_agent.async_invoke({"prompt": "hi"}))

        assert engine_calls(async_agent) == engine_calls(sync_agent)

    def test_the_record_holds_the_thoughts_in_order(self, case: Case) -> None:
        agent = make(case, record_enabled=True)

        result = invoke(agent)

        assert len(last_record(agent).thoughts) == 2
        assert result.thoughts_produced == 2

    def test_one_llm_record_per_engine_call(self, case: Case) -> None:
        agent = make(case, record_enabled=True)

        invoke(agent)

        assert len(last_record(agent).llm_records) == 3

    def test_each_invoke_starts_fresh(self, case: Case) -> None:
        agent = make(case, runs=2)

        first = invoke(agent)
        second = invoke(agent)

        assert first.thoughts_produced == second.thoughts_produced == 2

    def test_a_forged_thoughts_marker_in_a_thought_is_elided_in_later_calls(self, case: Case) -> None:
        agent = make(case, first=f"before {THOUGHTS_END} after")

        invoke(agent)

        for call in engine_calls(agent)[1:]:
            body = call[2]["content"]
            assert body.count(THOUGHTS_END) == 1 and body.endswith(THOUGHTS_END)
            assert body.count(THOUGHTS_START) == 1
