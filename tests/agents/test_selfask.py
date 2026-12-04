from __future__ import annotations

import asyncio
from typing import Any

import pytest

from .conftest import (
    ROLE,
    THINK,
    FakeLLMEngine,
    engine_calls,
    engine_structures,
    last_record,
    make_selfask_agent,
    qa_step,
)

from atomic_agentic.agents.selfask import SelfAskAgent
from atomic_agentic.constants.agents import (
    SELF_ASK_FINAL_SCHEMA_TEMPLATE,
    SELF_ASK_ROUND_SCHEMA_TEMPLATE,
    SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE,
)
from atomic_agentic.constants.prompts import (
    REPLY_DIRECTIVE,
    SELF_ASK_AT_MOST_REMAINING_LINE,
    SELF_ASK_LAST_QUESTION_LINE,
    SELF_ASK_PROMPT,
    SELF_ASK_STOP_EARLY_SECTION,
    THINKING_INSTRUCTIONS_PRECEDENCE,
)
from atomic_agentic.exceptions import AgentError, AgentInvocationError
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.agents.thoughts import QAThought
from atomic_agentic.models.parameters import ParamSpec
from atomic_agentic.models.results.agents import ThinkingAgentResult


TASK_START = "==== USER TASK PROMPT [START] ===="
TASK_END = "==== USER TASK PROMPT [END] ===="
THOUGHTS_START = "==== THOUGHTS [START] ===="
THOUGHTS_END = "==== THOUGHTS [END] ===="
SELF_ASK_START = "==== SELF-ASK INSTRUCTIONS [START] ===="
SELF_ASK_END = "==== SELF-ASK INSTRUCTIONS [END] ===="
USER_THINKING_START = "==== USER-DEFINED THINKING INSTRUCTIONS [START] ===="
USER_THINKING_END = "==== USER-DEFINED THINKING INSTRUCTIONS [END] ===="


def wrap(prompt: str) -> str:
    return f"{TASK_START}\n{prompt}\n{TASK_END}"


def three_rounds() -> list[Any]:
    """Scripted run for ``thinking_rounds=3``: Open?, Q2?, Q3?, then the reply."""
    return [qa_step("a1", "Q2?"), qa_step("a2", "Q3?"), qa_step("a3"), "REPLY"]


class _Spy(SelfAskAgent):
    """Keeps every task ``_thinking_done`` sees."""

    def _thinking_done(self, task: Any) -> bool:
        self.tasks.append(task)
        return super()._thinking_done(task)


def spy_agent(responses: list[Any], **kwargs: Any) -> _Spy:
    agent = make_selfask_agent(responses, cls=_Spy, **kwargs)
    agent.tasks = []
    return agent


class TestConstruction:
    def test_opening_question_defaults_to_a_caller_supplied_input(self) -> None:
        agent = SelfAskAgent(
            name="tests",
            description="d",
            llm_engine=FakeLLMEngine([qa_step("a1"), "REPLY"]),
            instructions=ROLE,
            thinking_rounds=1,
            record_enabled=True,
        )

        agent.invoke({"prompt": "hi", "opening_question": "What now?"})

        assert [p.name for p in agent.parameters] == ["prompt", "opening_question"]
        assert last_record(agent).thoughts[0].question == "What now?"

    def test_a_string_opener_becomes_a_template_whose_placeholders_join_the_signature(self) -> None:
        agent = make_selfask_agent(opening_question="About {topic}?")

        assert [p.name for p in agent.parameters] == ["prompt", "topic"]
        assert agent.opening_question.name == "tests_opening_question"

    def test_a_callable_or_invokable_opener_is_used_as_is(self) -> None:
        def opener() -> str:
            return "Open?"

        from_callable = make_selfask_agent(opening_question=opener)
        assert from_callable.opening_question.invoke({}).result == "Open?"

        invokable = from_callable.opening_question
        assert make_selfask_agent(opening_question=invokable).opening_question is invokable

    def test_thinking_rounds_is_required(self) -> None:
        with pytest.raises(TypeError, match="thinking_rounds"):
            SelfAskAgent(
                name="tests", description="d", llm_engine=FakeLLMEngine([]),
                opening_question="Open?",
            )

    @pytest.mark.parametrize("bad", [-1, True, "2", 1.5, None])
    def test_invalid_thinking_rounds_raises(self, bad: Any) -> None:
        with pytest.raises(AgentError, match="thinking_rounds"):
            make_selfask_agent(thinking_rounds=bad)

    @pytest.mark.parametrize("bad", [-1, True, "2", 1.5, None])
    def test_setting_invalid_thinking_rounds_raises_and_keeps_the_value(self, bad: Any) -> None:
        agent = make_selfask_agent(thinking_rounds=2)

        with pytest.raises(AgentError, match="thinking_rounds"):
            agent.thinking_rounds = bad

        assert agent.thinking_rounds == 2

    @pytest.mark.parametrize("bad", [1, 0, "yes", None])
    def test_non_bool_stop_early_raises(self, bad: Any) -> None:
        with pytest.raises(AgentError, match="stop_early"):
            make_selfask_agent(stop_early=bad)

    def test_zero_rounds_is_allowed(self) -> None:
        assert make_selfask_agent(thinking_rounds=0).thinking_rounds == 0

    def test_thinking_rounds_is_mutable_and_stop_early_read_only(self) -> None:
        agent = make_selfask_agent(thinking_rounds=2)

        agent.thinking_rounds = 4
        assert agent.thinking_rounds == 4
        with pytest.raises(AttributeError):
            agent.stop_early = True  # type: ignore[misc]

    def test_the_slots_are_read_only(self) -> None:
        agent = make_selfask_agent()

        with pytest.raises(AttributeError):
            agent.opening_question = agent.opening_question  # type: ignore[misc]
        with pytest.raises(AttributeError):
            agent.thinking_instructions = agent.thinking_instructions  # type: ignore[misc]

    def test_parameter_sources_are_instructions_then_thinking_then_opener(self) -> None:
        agent = make_selfask_agent()

        assert agent._extra_parameter_sources() == [
            agent.instructions, agent.thinking_instructions, agent.opening_question,
        ]

    def test_thinking_rounds_is_not_an_invoke_input(self) -> None:
        assert [p.name for p in make_selfask_agent().parameters] == ["prompt"]

    @pytest.mark.parametrize("stop_early, round_template", [
        (False, SELF_ASK_ROUND_SCHEMA_TEMPLATE),
        (True, SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE),
    ])
    def test_the_output_schemas_are_copies_of_the_templates(
        self, stop_early: bool, round_template: dict[str, Any],
    ) -> None:
        agent = make_selfask_agent(stop_early=stop_early)

        assert agent._round_output == round_template
        assert agent._round_output is not round_template
        assert agent._final_output == SELF_ASK_FINAL_SCHEMA_TEMPLATE
        assert agent._final_output is not SELF_ASK_FINAL_SCHEMA_TEMPLATE

    def test_to_dict_carries_the_slots_and_knobs(self) -> None:
        data = make_selfask_agent(thinking_rounds=4, stop_early=True).to_dict()

        assert data["opening_question"]["name"] == "tests_opening_question"
        assert data["thinking_instructions"]["name"] == "tests_thinking_instructions"
        assert data["thinking_rounds"] == 4
        assert data["stop_early"] is True


class TestRoundFlow:
    def test_each_followup_is_the_next_question(self) -> None:
        agent = make_selfask_agent(three_rounds(), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).thoughts == (
            QAThought("Open?", "a1"), QAThought("Q2?", "a2"), QAThought("Q3?", "a3"),
        )

    def test_n_rounds_make_n_thinking_calls_then_the_reply(self) -> None:
        agent = make_selfask_agent(three_rounds())

        result = agent.invoke({"prompt": "hi"})

        assert result.result == "REPLY"
        assert len(engine_calls(agent)) == 4

    def test_the_schema_is_the_round_schema_until_the_last_round(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        assert engine_structures(agent) == [
            SELF_ASK_ROUND_SCHEMA_TEMPLATE,
            SELF_ASK_ROUND_SCHEMA_TEMPLATE,
            SELF_ASK_FINAL_SCHEMA_TEMPLATE,
            None,
        ]

    def test_round_one_is_one_merged_user_message_ending_on_the_question(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        first = engine_calls(agent)[0]
        assert [m["role"] for m in first] == ["system", "user"]
        assert first[1]["content"] == f"{wrap('hi')}\n\nQUESTION: Open?"

    def test_without_stop_early_a_middle_round_has_no_budget_line(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        second = engine_calls(agent)[1]
        assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
        assert second[3]["content"] == "QUESTION: Q2?"

    def test_the_last_round_starts_with_the_last_question_line(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        third = engine_calls(agent)[2]
        assert third[3]["content"] == f"{SELF_ASK_LAST_QUESTION_LINE}\nQUESTION: Q3?"

    def test_a_single_round_is_already_the_last_question(self) -> None:
        agent = make_selfask_agent([qa_step("a1"), "REPLY"], thinking_rounds=1)

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[0][1]["content"] == (
            f"{wrap('hi')}\n\n{SELF_ASK_LAST_QUESTION_LINE}\nQUESTION: Open?"
        )

    def test_under_stop_early_a_non_final_round_carries_the_at_most_line(self) -> None:
        agent = make_selfask_agent(three_rounds(), stop_early=True)

        agent.invoke({"prompt": "hi"})

        calls = engine_calls(agent)
        assert calls[0][1]["content"].endswith(
            f"{SELF_ASK_AT_MOST_REMAINING_LINE.format(remaining=2)}\nQUESTION: Open?"
        )
        assert calls[1][3]["content"] == (
            f"{SELF_ASK_AT_MOST_REMAINING_LINE.format(remaining=1)}\nQUESTION: Q2?"
        )
        assert calls[2][3]["content"] == f"{SELF_ASK_LAST_QUESTION_LINE}\nQUESTION: Q3?"

    def test_a_followup_on_the_last_round_is_ignored(self) -> None:
        responses = [qa_step("a1", "Q2?"), qa_step("a2", "extra?"), "REPLY"]
        agent = spy_agent(responses, thinking_rounds=2, record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert [t.question for t in last_record(agent).thoughts] == ["Open?", "Q2?"]
        assert agent.tasks[-1].next_question == ""

    def test_answers_are_stripped_and_a_blank_one_is_kept(self) -> None:
        responses = [qa_step("  a1 \n", "Q2?"), qa_step("   "), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=2, record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert [t.answer for t in last_record(agent).thoughts] == ["a1", ""]

    def test_followups_are_stripped(self) -> None:
        responses = [qa_step("a1", "  Q2?  "), qa_step("a2"), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=2, record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).thoughts[1].question == "Q2?"

    def test_the_reply_sees_every_pair(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        reply = engine_calls(agent)[3]
        assert reply[2]["content"] == (
            f"{THOUGHTS_START}\nQ: Open?\nA: a1\n---\nQ: Q2?\nA: a2\n---\nQ: Q3?\nA: a3\n{THOUGHTS_END}"
        )
        assert reply[3] == {"role": "user", "content": REPLY_DIRECTIVE}

    def test_async_matches_sync(self) -> None:
        sync_agent = make_selfask_agent(three_rounds(), record_enabled=True)
        async_agent = make_selfask_agent(three_rounds(), record_enabled=True)

        sync_result = sync_agent.invoke({"prompt": "hi"})
        async_result = asyncio.run(async_agent.async_invoke({"prompt": "hi"}))

        assert engine_calls(async_agent) == engine_calls(sync_agent)
        assert engine_structures(async_agent) == engine_structures(sync_agent)
        assert last_record(async_agent).thoughts == last_record(sync_agent).thoughts
        assert async_result.result == sync_result.result == "REPLY"

    def test_each_invoke_starts_fresh(self) -> None:
        responses = [qa_step("a1", "Q2?"), qa_step("a2"), "R"] * 2
        agent = make_selfask_agent(responses, thinking_rounds=2, record_enabled=True)

        agent.invoke({"prompt": "hi"})
        second = agent.invoke({"prompt": "hi"})

        assert second.thoughts_produced == 2
        assert last_record(agent).thoughts[0].question == "Open?"

    def test_a_runtime_placeholder_in_the_opener_is_rendered(self) -> None:
        agent = make_selfask_agent(
            [qa_step("a1"), "REPLY"], opening_question="About {topic}?", thinking_rounds=1,
            record_enabled=True,
        )

        agent.invoke({"prompt": "hi", "topic": "cats"})

        assert last_record(agent).thoughts[0].question == "About cats?"

    def test_a_question_with_braces_is_not_formatted(self) -> None:
        responses = [qa_step("a1", "What is {x} and {}?"), qa_step("a2"), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=2)

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[1][3]["content"].endswith("QUESTION: What is {x} and {}?")

    def test_changing_thinking_rounds_between_invokes_takes_effect(self) -> None:
        responses = [
            qa_step("a1"), "R",
            qa_step("a1", "Q2?"), qa_step("a2"), "R",
        ]
        agent = make_selfask_agent(responses, thinking_rounds=1)

        assert agent.invoke({"prompt": "hi"}).thoughts_produced == 1
        agent.thinking_rounds = 2
        assert agent.invoke({"prompt": "hi"}).thoughts_produced == 2


class TestStopEarly:
    def test_a_null_followup_ends_thinking_after_recording_the_answer(self) -> None:
        responses = [qa_step("a1", "Q2?"), qa_step("a2", None), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=5, stop_early=True, record_enabled=True)

        result = agent.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 2
        assert len(engine_calls(agent)) == 3
        assert last_record(agent).thoughts[1] == QAThought("Q2?", "a2")

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_followup_ends_thinking_too(self, blank: str) -> None:
        responses = [qa_step("a1", blank), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=5, stop_early=True)

        result = agent.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 1
        assert len(engine_calls(agent)) == 2

    def test_a_missing_followup_key_ends_thinking_like_a_null(self) -> None:
        responses = [qa_step("a1"), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=5, stop_early=True)

        assert agent.invoke({"prompt": "hi"}).thoughts_produced == 1

    def test_never_stopping_ends_at_the_cap(self) -> None:
        responses = [qa_step("a1", "Q2?"), qa_step("a2"), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=2, stop_early=True)

        result = agent.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 2
        assert engine_structures(agent)[1] == SELF_ASK_FINAL_SCHEMA_TEMPLATE

    def test_a_cap_of_one_runs_one_round_with_the_response_only_schema(self) -> None:
        agent = make_selfask_agent([qa_step("a1"), "REPLY"], thinking_rounds=1, stop_early=True)

        result = agent.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 1
        assert engine_structures(agent)[0] == SELF_ASK_FINAL_SCHEMA_TEMPLATE

    def test_a_cap_of_zero_makes_no_thinking_call_and_renders_nothing(self) -> None:
        seen: list[str] = []

        def opener() -> str:
            seen.append("opener")
            return "Open?"

        def think() -> str:
            seen.append("think")
            return "Think."

        agent = make_selfask_agent(
            ["REPLY"], opening_question=opener, thinking_instructions=think,
            thinking_rounds=0, stop_early=True,
        )

        result = agent.invoke({"prompt": "hi"})

        assert result.thoughts_produced == 0
        assert len(engine_calls(agent)) == 1
        assert seen == []

    def test_every_non_final_thinking_call_uses_the_stop_early_round_schema(self) -> None:
        responses = [qa_step("a1", "Q2?"), qa_step("a2", "Q3?"), qa_step("a3"), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=3, stop_early=True)

        agent.invoke({"prompt": "hi"})

        assert engine_structures(agent)[:2] == [SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE] * 2

    def test_the_stop_early_section_is_in_the_system_message_only_when_on(self) -> None:
        on = make_selfask_agent([qa_step("a1"), "R"], thinking_rounds=1, stop_early=True)
        off = make_selfask_agent([qa_step("a1"), "R"], thinking_rounds=1)

        on.invoke({"prompt": "hi"})
        off.invoke({"prompt": "hi"})

        assert SELF_ASK_STOP_EARLY_SECTION in engine_calls(on)[0][0]["content"]
        assert SELF_ASK_STOP_EARLY_SECTION not in engine_calls(off)[0][0]["content"]


class TestReplyErrors:
    @pytest.mark.parametrize("bad", [
        "plain text",
        None,
        5,
        ["response"],
        {"followup": "Q?"},
        {"response": 5, "followup": "Q?"},
        {"response": None},
    ])
    def test_a_reply_without_a_str_response_raises_invocation_error(self, bad: Any) -> None:
        agent = make_selfask_agent([bad], thinking_rounds=2)

        with pytest.raises(AgentInvocationError, match="response"):
            agent.invoke({"prompt": "hi"})

    def test_a_reply_without_a_str_response_raises_on_the_async_path_too(self) -> None:
        agent = make_selfask_agent([{"followup": "Q?"}], thinking_rounds=2)

        with pytest.raises(AgentInvocationError, match="response"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))

    @pytest.mark.parametrize("reply", [
        {"response": "a"},
        {"response": "a", "followup": None},
        {"response": "a", "followup": ""},
        {"response": "a", "followup": "   "},
        {"response": "a", "followup": 5},
    ])
    def test_without_stop_early_a_missing_blank_or_bad_followup_raises(self, reply: Any) -> None:
        agent = make_selfask_agent([reply], thinking_rounds=2)

        with pytest.raises(AgentInvocationError, match="followup"):
            agent.invoke({"prompt": "hi"})
        agent = make_selfask_agent([reply], thinking_rounds=2)
        with pytest.raises(AgentInvocationError, match="followup"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))

    @pytest.mark.parametrize("reply", [
        {"response": "a", "followup": 5},
        {"response": "a", "followup": ["Q?"]},
    ])
    def test_under_stop_early_a_non_str_non_null_followup_raises(self, reply: Any) -> None:
        agent = make_selfask_agent([reply], thinking_rounds=2, stop_early=True)

        with pytest.raises(AgentInvocationError, match="followup"):
            agent.invoke({"prompt": "hi"})

    def test_a_bad_reply_leaves_the_task_unchanged(self) -> None:
        agent = spy_agent([{"response": "a", "followup": ""}], thinking_rounds=2)

        with pytest.raises(AgentInvocationError):
            agent.invoke({"prompt": "hi"})

        task = agent.tasks[-1]
        assert task.thoughts == []
        assert task.next_question == "Open?"

    def test_a_blank_response_is_kept_not_an_error(self) -> None:
        agent = make_selfask_agent([qa_step("", "Q2?"), qa_step("a2"), "R"], thinking_rounds=2,
                                   record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).thoughts[0] == QAThought("Open?", "")

    def test_there_is_no_retry(self) -> None:
        agent = make_selfask_agent(["plain text", qa_step("a1", "Q2?")], thinking_rounds=2)

        with pytest.raises(AgentInvocationError):
            agent.invoke({"prompt": "hi"})

        assert agent._llm_engine.call_count == 1


class TestOpenerAndInstructionErrors:
    def test_a_non_str_opener_result_raises_type_error(self) -> None:
        agent = make_selfask_agent(opening_question=lambda: 5)

        with pytest.raises(TypeError, match="opening question"):
            agent.invoke({"prompt": "hi"})
        with pytest.raises(TypeError, match="opening question"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))

    @pytest.mark.parametrize("opener, inputs", [
        ("{topic}", {"prompt": "hi", "topic": "   "}),
        (lambda: "  ", {"prompt": "hi"}),
    ])
    def test_a_blank_rendered_opener_raises_value_error(self, opener: Any, inputs: dict) -> None:
        agent = make_selfask_agent(opening_question=opener)

        with pytest.raises(ValueError, match="must not be blank"):
            agent.invoke(inputs)

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_string_opener_raises_at_construction(self, blank: str) -> None:
        with pytest.raises(ValueError):
            make_selfask_agent(opening_question=blank)

    def test_a_bad_opener_fails_before_any_engine_call(self) -> None:
        agent = make_selfask_agent(opening_question=lambda: 5)

        with pytest.raises(TypeError):
            agent.invoke({"prompt": "hi"})

        assert agent._llm_engine.call_count == 0

    def test_non_str_thinking_instructions_raise_type_error_naming_them(self) -> None:
        def think() -> int:
            return 5

        agent = make_selfask_agent(thinking_instructions=think)

        with pytest.raises(TypeError, match=r"tests_thinking_instructions.*int"):
            agent.invoke({"prompt": "hi"})
        with pytest.raises(TypeError, match=r"tests_thinking_instructions.*int"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))


class TestSystemMessage:
    def test_the_thinking_message_is_the_self_ask_frame_then_precedence_then_the_user_frame(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        expected = (
            f"{SELF_ASK_START}\n{SELF_ASK_PROMPT}\n{SELF_ASK_END}\n\n"
            f"{THINKING_INSTRUCTIONS_PRECEDENCE}\n"
            f"{USER_THINKING_START}\n{THINK}\n{USER_THINKING_END}"
        )
        for call in engine_calls(agent)[:3]:
            assert call[0] == {"role": "system", "content": expected}

    def test_the_stop_early_section_sits_inside_the_self_ask_frame(self) -> None:
        agent = make_selfask_agent(three_rounds(), stop_early=True)

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[0][0]["content"].startswith(
            f"{SELF_ASK_START}\n{SELF_ASK_PROMPT}\n\n{SELF_ASK_STOP_EARLY_SECTION}\n{SELF_ASK_END}\n\n"
        )

    def test_the_reply_phase_uses_the_normal_instructions_message(self) -> None:
        agent = make_selfask_agent(three_rounds())

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[3][0] == {"role": "system", "content": ROLE}

    def test_the_thinker_does_not_see_the_main_instructions(self) -> None:
        agent = make_selfask_agent(three_rounds(), instructions="SECRET ROLE TEXT")

        agent.invoke({"prompt": "hi"})

        for call in engine_calls(agent)[:3]:
            assert "SECRET ROLE TEXT" not in call[0]["content"]

    def test_a_placeholder_in_the_thinking_instructions_joins_the_signature(self) -> None:
        agent = make_selfask_agent(
            [qa_step("a1"), "R"], thinking_rounds=1, thinking_instructions="Focus on {angle}.",
        )

        agent.invoke({"prompt": "hi", "angle": "costs"})

        assert [p.name for p in agent.parameters] == ["prompt", "angle"]
        assert f"{USER_THINKING_START}\nFocus on costs.\n{USER_THINKING_END}" in (
            engine_calls(agent)[0][0]["content"]
        )

    def test_a_name_shared_by_the_instructions_and_the_opener_is_one_input(self) -> None:
        agent = make_selfask_agent(
            [qa_step("a1"), "REPLY"],
            thinking_rounds=1,
            instructions=PromptTemplate(template="You are {persona}.", name="r", description="d"),
            opening_question=PromptTemplate(template="As {persona}, what first?", name="o", description="d"),
            record_enabled=True,
        )

        agent.invoke({"prompt": "hi", "persona": "a chef"})

        assert [p.name for p in agent.parameters] == ["prompt", "persona"]
        assert last_record(agent).thoughts[0].question == "As a chef, what first?"
        assert engine_calls(agent)[1][0]["content"] == "You are a chef."

    def test_a_true_collision_raises(self) -> None:
        role = PromptTemplate(
            template="You are {persona}.", name="r", description="d",
            parameters=[ParamSpec(
                name="persona", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="str",
            )],
        )

        def opener(persona: int) -> str:
            return "Open?"

        with pytest.raises(AgentError, match="no compatible reconciliation"):
            make_selfask_agent(instructions=role, opening_question=opener)


class TestRecordAndResult:
    def test_the_result_is_a_thinking_agent_result_with_the_count(self) -> None:
        agent = make_selfask_agent(three_rounds())

        result = agent.invoke({"prompt": "hi"})

        assert isinstance(result, ThinkingAgentResult)
        assert result.thoughts_produced == 3

    def test_thoughts_produced_counts_the_rounds_actually_run(self) -> None:
        responses = [qa_step("a1", None), "REPLY"]
        agent = make_selfask_agent(responses, thinking_rounds=4, stop_early=True)

        assert agent.invoke({"prompt": "hi"}).thoughts_produced == 1

    def test_one_llm_record_per_call(self) -> None:
        agent = make_selfask_agent(three_rounds(), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert len(last_record(agent).llm_records) == 4

    def test_the_record_serializes_the_thoughts_as_dicts(self) -> None:
        agent = make_selfask_agent(three_rounds(), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).to_dict()["thoughts"][0] == {"question": "Open?", "answer": "a1"}

    def test_runtime_context_reaches_the_thinking_calls(self) -> None:
        agent = make_selfask_agent(
            [qa_step("a1", "Q2?"), qa_step("a2"), "REPLY"], thinking_rounds=2,
            use_runtime_context=True,
        )

        agent.invoke({"prompt": "hi", "runtime_context": {"codename": "BLUE-HERON"}})

        calls = engine_calls(agent)
        assert "BLUE-HERON" in calls[0][1]["content"]
        assert "BLUE-HERON" in calls[1][1]["content"]
