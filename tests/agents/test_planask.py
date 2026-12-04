from __future__ import annotations

import asyncio
import warnings
from typing import Any

import pytest

from .conftest import (
    ROLE,
    THINK,
    FakeLLMEngine,
    engine_calls,
    engine_structures,
    last_record,
    make_planask_agent,
)

from atomic_agentic.agents.basic import BasicAgent
from atomic_agentic.agents.planask import PlanAskAgent
from atomic_agentic.constants.prompts import (
    DEFAULT_ASK_THINKING_INSTRUCTIONS,
    PLAN_ASK_PROMPT,
    REPLY_DIRECTIVE,
    THINKING_INSTRUCTIONS_PRECEDENCE,
)
from atomic_agentic.exceptions import AgentError, ToolDefinitionError
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.agents.thoughts import QAThought
from atomic_agentic.models.parameters import ParamSpec
from atomic_agentic.models.results.agents import ThinkingAgentResult


TASK_START = "==== USER TASK PROMPT [START] ===="
TASK_END = "==== USER TASK PROMPT [END] ===="
THOUGHTS_START = "==== THOUGHTS [START] ===="
THOUGHTS_END = "==== THOUGHTS [END] ===="
PLAN_ASK_START = "==== PLAN-ASK INSTRUCTIONS [START] ===="
PLAN_ASK_END = "==== PLAN-ASK INSTRUCTIONS [END] ===="
USER_THINKING_START = "==== USER-DEFINED THINKING INSTRUCTIONS [START] ===="
USER_THINKING_END = "==== USER-DEFINED THINKING INSTRUCTIONS [END] ===="

RESPONSES = ["a1", "a2", "REPLY"]


def wrap(prompt: str) -> str:
    return f"{TASK_START}\n{prompt}\n{TASK_END}"


class _Spy(PlanAskAgent):
    """Keeps every task ``_thinking_done`` sees."""

    def _thinking_done(self, task: Any) -> bool:
        self.tasks.append(task)
        return super()._thinking_done(task)


def spy_agent(responses: list[Any], **kwargs: Any) -> _Spy:
    agent = make_planask_agent(responses, cls=_Spy, **kwargs)
    agent.tasks = []
    return agent


class TestConstruction:
    def test_a_list_or_tuple_becomes_a_fixed_supplier(self) -> None:
        agent = make_planask_agent(questions=["Q1?", "Q2?"])
        supplier = agent.questions_supplier

        assert supplier.name == "tests_questions_supplier"
        assert supplier.parameters == []
        first = supplier.invoke({}).result
        first.append("mutated")
        assert supplier.invoke({}).result == ["Q1?", "Q2?"]
        assert make_planask_agent(questions=("A?",)).questions_supplier.invoke({}).result == ["A?"]

    def test_the_list_is_snapshotted_at_construction(self) -> None:
        questions = ["Q1?", "Q2?"]
        agent = make_planask_agent(list(RESPONSES), questions=questions)
        questions.append("Q3?")

        agent.invoke({"prompt": "hi"})

        assert len(engine_calls(agent)) == 3

    def test_items_are_stripped(self) -> None:
        agent = make_planask_agent(["a1", "REPLY"], questions=["  Q1?  "], record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).thoughts[0].question == "Q1?"

    def test_a_bare_str_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="not a str"):
            make_planask_agent(questions="Q1?")

    def test_an_empty_list_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="at least one question"):
            make_planask_agent(questions=[])

    @pytest.mark.parametrize("bad", [["ok", ""], ["ok", 5], [None]])
    def test_a_bad_item_raises_with_its_position(self, bad: list[Any]) -> None:
        with pytest.raises((TypeError, ValueError), match=r"questions_supplier\[\d\]"):
            make_planask_agent(questions=bad)

    def test_a_callable_is_used_as_is_and_an_invokable_passes_through(self) -> None:
        def gen() -> list[str]:
            return ["Q?"]

        from_callable = make_planask_agent(questions=gen)
        assert from_callable.questions_supplier.invoke({}).result == ["Q?"]

        supplier = from_callable.questions_supplier
        assert make_planask_agent(questions=supplier).questions_supplier is supplier

    def test_the_slots_are_read_only(self) -> None:
        agent = make_planask_agent()

        with pytest.raises(AttributeError):
            agent.questions_supplier = agent.questions_supplier  # type: ignore[misc]
        with pytest.raises(AttributeError):
            agent.thinking_instructions = agent.thinking_instructions  # type: ignore[misc]

    def test_a_bad_thinking_instructions_type_raises(self) -> None:
        with pytest.raises(ToolDefinitionError):
            make_planask_agent(thinking_instructions=123)

    def test_parameter_sources_are_instructions_then_thinking_then_supplier(self) -> None:
        agent = make_planask_agent()

        assert agent._extra_parameter_sources() == [
            agent.instructions, agent.thinking_instructions, agent.questions_supplier,
        ]

    def test_there_is_no_questions_limit(self) -> None:
        with pytest.raises(TypeError, match="questions_limit"):
            make_planask_agent(questions_limit=3)

    def test_to_dict_carries_both_slots(self) -> None:
        data = make_planask_agent().to_dict()

        assert data["thinking_instructions"]["name"] == "tests_thinking_instructions"
        assert data["questions_supplier"]["name"] == "tests_questions_supplier"


class TestLifecycle:
    def test_one_free_text_call_per_question_then_the_reply(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        result = agent.invoke({"prompt": "hi"})

        assert result.result == "REPLY"
        assert len(engine_calls(agent)) == 3
        assert engine_structures(agent)[:2] == [None, None]

    def test_the_answer_is_stripped_and_a_blank_one_kept(self) -> None:
        agent = make_planask_agent(["  a1 \n", "   ", "REPLY"], record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert [t.answer for t in last_record(agent).thoughts] == ["a1", ""]

    def test_round_one_is_one_merged_user_message(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        first = engine_calls(agent)[0]
        assert [m["role"] for m in first] == ["system", "user"]
        assert first[1]["content"] == f"{wrap('hi')}\n\nQUESTION: Q1?"

    def test_round_two_ends_with_the_label_and_the_question(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        second = engine_calls(agent)[1]
        assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
        assert second[1]["content"] == wrap("hi")
        assert second[3]["content"] == "QUESTION: Q2?"

    def test_each_round_sees_the_earlier_pairs_in_the_thoughts_frame(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        second = engine_calls(agent)[1]
        assert second[2]["content"] == f"{THOUGHTS_START}\nQ: Q1?\nA: a1\n{THOUGHTS_END}"

    def test_the_reply_sees_every_pair_and_ends_on_the_reply_directive(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        reply = engine_calls(agent)[2]
        assert reply[2]["content"] == (
            f"{THOUGHTS_START}\nQ: Q1?\nA: a1\n---\nQ: Q2?\nA: a2\n{THOUGHTS_END}"
        )
        assert reply[3] == {"role": "user", "content": REPLY_DIRECTIVE}

    def test_the_reply_call_uses_the_response_schema_only(self) -> None:
        schema = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
        agent = make_planask_agent(["a1", "a2", {"x": "done"}], response_schema=schema)

        agent.invoke({"prompt": "hi"})

        structures = engine_structures(agent)
        assert structures[:2] == [None, None]
        assert structures[2] == schema

    def test_a_question_with_braces_is_not_formatted(self) -> None:
        agent = make_planask_agent(["a1", "REPLY"], questions=["What is {x} and {}?"])

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[0][1]["content"].endswith("QUESTION: What is {x} and {}?")

    def test_async_matches_sync(self) -> None:
        sync_agent = make_planask_agent(list(RESPONSES), record_enabled=True)
        async_agent = make_planask_agent(list(RESPONSES), record_enabled=True)

        sync_result = sync_agent.invoke({"prompt": "hi"})
        async_result = asyncio.run(async_agent.async_invoke({"prompt": "hi"}))

        assert engine_calls(async_agent) == engine_calls(sync_agent)
        assert last_record(async_agent).thoughts == last_record(sync_agent).thoughts
        assert async_result.result == sync_result.result == "REPLY"
        assert engine_structures(async_agent) == engine_structures(sync_agent)

    def test_each_invoke_starts_fresh(self) -> None:
        agent = make_planask_agent(RESPONSES + RESPONSES)

        first = agent.invoke({"prompt": "hi"})
        second = agent.invoke({"prompt": "hi"})

        assert first.thoughts_produced == second.thoughts_produced == 2


class TestSupplier:
    def test_it_is_called_once_per_invoke_and_again_on_the_next(self) -> None:
        seen: list[int] = []

        def gen() -> list[str]:
            seen.append(1)
            return ["Q1?", "Q2?"]

        agent = make_planask_agent(RESPONSES + RESPONSES, questions=gen)

        agent.invoke({"prompt": "hi"})
        assert len(seen) == 1
        agent.invoke({"prompt": "hi"})
        assert len(seen) == 2

    def test_it_receives_only_its_own_parameter_names(self) -> None:
        got: dict[str, Any] = {}

        def gen(topic: str) -> list[str]:
            got["topic"] = topic
            return [f"About {topic}?"]

        agent = make_planask_agent(["a1", "REPLY"], questions=gen)

        agent.invoke({"prompt": "hi", "topic": "cats"})

        assert got == {"topic": "cats"}
        assert engine_calls(agent)[0][1]["content"].endswith("QUESTION: About cats?")

    def test_its_parameters_join_the_agent_signature(self) -> None:
        def gen(topic: str) -> list[str]:
            return [f"About {topic}?"]

        agent = make_planask_agent(questions=gen)

        assert [p.name for p in agent.parameters] == ["prompt", "topic"]

    def test_a_supplier_can_vary_questions_between_runs(self) -> None:
        state = {"n": 0}

        def gen() -> list[str]:
            state["n"] += 1
            return [f"Run {state['n']}?"]

        agent = make_planask_agent(["a", "R", "b", "R"], questions=gen, record_enabled=True)

        agent.invoke({"prompt": "hi"})
        agent.invoke({"prompt": "hi"})

        records = agent.get_conversation().records
        assert [r.thoughts[0].question for r in records] == ["Run 1?", "Run 2?"]

    def test_an_agent_with_an_array_schema_can_be_the_supplier(self) -> None:
        generator = BasicAgent(
            name="gen",
            description="Writes the questions.",
            llm_engine=FakeLLMEngine([["A?", "B?"]]),
            response_schema={"type": "array", "items": {"type": "string"}},
        )
        agent = make_planask_agent(["a1", "a2", "REPLY"], questions=generator, record_enabled=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            agent.invoke({"prompt": "hi"})

        assert [t.question for t in last_record(agent).thoughts] == ["A?", "B?"]
        assert len(last_record(agent).llm_records) == 3

    def test_an_empty_return_skips_thinking(self) -> None:
        thinking_calls: list[int] = []

        def think() -> str:
            thinking_calls.append(1)
            return "Think."

        agent = make_planask_agent(
            ["REPLY"], questions=lambda: [], thinking_instructions=think, record_enabled=True,
        )

        result = agent.invoke({"prompt": "hi"})

        assert result.result == "REPLY"
        assert result.thoughts_produced == 0
        assert len(engine_calls(agent)) == 1
        assert thinking_calls == []
        assert last_record(agent).thoughts == ()

    def test_an_empty_return_skips_thinking_async(self) -> None:
        agent = make_planask_agent(["REPLY"], questions=lambda: [])

        result = asyncio.run(agent.async_invoke({"prompt": "hi"}))

        assert result.thoughts_produced == 0
        assert len(engine_calls(agent)) == 1

    @pytest.mark.parametrize("bad, error", [
        ("a string", TypeError),
        (None, TypeError),
        (5, TypeError),
        ([""], ValueError),
        (["ok", 3], TypeError),
    ])
    def test_a_bad_return_raises(self, bad: Any, error: type[Exception]) -> None:
        agent = make_planask_agent(questions=lambda: bad)

        with pytest.raises(error, match=r"tests: questions supplier"):
            agent.invoke({"prompt": "hi"})
        with pytest.raises(error, match=r"tests: questions supplier"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))

    def test_a_bad_return_fails_before_any_engine_call(self) -> None:
        agent = make_planask_agent(questions=lambda: "no")

        with pytest.raises(TypeError):
            agent.invoke({"prompt": "hi"})

        assert agent._llm_engine.call_count == 0

    def test_questions_land_on_the_task_as_a_tuple(self) -> None:
        agent = spy_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        assert agent.tasks[0].questions == ("Q1?", "Q2?")

    def test_a_compatible_overlap_warns_and_a_collision_raises(self) -> None:
        role = PromptTemplate(
            template="You are {persona}.", name="r", description="d",
            parameters=[ParamSpec(
                name="persona", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD,
                type="Any", default="a helper",
            )],
        )

        def compatible(persona: str) -> list[str]:
            return [f"As {persona}?"]

        def colliding(persona: int) -> list[str]:
            return ["Q?"]

        with pytest.warns(UserWarning, match="not identical"):
            make_planask_agent(instructions=role, questions=compatible)
        strict_role = PromptTemplate(
            template="You are {persona}.", name="r2", description="d",
            parameters=[ParamSpec(
                name="persona", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="str",
            )],
        )
        with pytest.raises(AgentError, match="no compatible reconciliation"):
            make_planask_agent(instructions=strict_role, questions=colliding)


class TestThinkingInstructionsAndSystemMessage:
    def test_the_thinking_system_message_has_the_plan_ask_frame_then_the_user_frame(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        expected = (
            f"{PLAN_ASK_START}\n{PLAN_ASK_PROMPT}\n{PLAN_ASK_END}\n\n"
            f"{USER_THINKING_START}\n{THINK}\n{USER_THINKING_END}"
        )
        assert engine_calls(agent)[0][0] == {"role": "system", "content": expected}
        assert engine_calls(agent)[1][0] == {"role": "system", "content": expected}

    def test_there_is_no_precedence_line(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        assert THINKING_INSTRUCTIONS_PRECEDENCE not in engine_calls(agent)[0][0]["content"]

    def test_the_thinker_does_not_see_the_main_instructions(self) -> None:
        agent = make_planask_agent(list(RESPONSES), instructions="SECRET ROLE TEXT")

        agent.invoke({"prompt": "hi"})

        assert "SECRET ROLE TEXT" not in engine_calls(agent)[0][0]["content"]
        assert "SECRET ROLE TEXT" not in engine_calls(agent)[1][0]["content"]

    def test_the_reply_phase_uses_the_normal_instructions_message(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        agent.invoke({"prompt": "hi"})

        assert engine_calls(agent)[2][0] == {"role": "system", "content": ROLE}

    def test_thinking_instructions_run_once_per_invoke(self) -> None:
        seen: list[int] = []

        def think() -> str:
            seen.append(1)
            return "Think."

        agent = make_planask_agent(list(RESPONSES), thinking_instructions=think)

        agent.invoke({"prompt": "hi"})

        assert len(seen) == 1

    def test_a_placeholder_in_the_thinking_instructions_joins_the_signature(self) -> None:
        agent = make_planask_agent(list(RESPONSES), thinking_instructions="Focus on {angle}.")

        agent.invoke({"prompt": "hi", "angle": "costs"})

        assert [p.name for p in agent.parameters] == ["prompt", "angle"]
        assert f"{USER_THINKING_START}\nFocus on costs.\n{USER_THINKING_END}" in (
            engine_calls(agent)[0][0]["content"]
        )

    def test_non_str_thinking_instructions_raise_type_error_naming_them(self) -> None:
        def think() -> int:
            return 5

        agent = make_planask_agent(list(RESPONSES), thinking_instructions=think)

        with pytest.raises(TypeError, match=r"tests_thinking_instructions.*int"):
            agent.invoke({"prompt": "hi"})
        with pytest.raises(TypeError, match=r"tests_thinking_instructions.*int"):
            asyncio.run(agent.async_invoke({"prompt": "hi"}))

    def test_the_default_thinking_instructions_are_used_when_omitted(self) -> None:
        agent = PlanAskAgent(
            name="tests",
            description="d",
            llm_engine=FakeLLMEngine(list(RESPONSES)),
            questions_supplier=["Q1?", "Q2?"],
            instructions=ROLE,
            record_enabled=False,
        )

        agent.invoke({"prompt": "hi"})

        assert DEFAULT_ASK_THINKING_INSTRUCTIONS in engine_calls(agent)[0][0]["content"]


class TestRecordAndResult:
    def test_the_record_holds_the_qa_thoughts_in_order(self) -> None:
        agent = make_planask_agent(list(RESPONSES), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).thoughts == (QAThought("Q1?", "a1"), QAThought("Q2?", "a2"))

    def test_the_asked_questions_are_recoverable_from_the_thoughts(self) -> None:
        agent = make_planask_agent(list(RESPONSES), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert [t.question for t in last_record(agent).thoughts] == ["Q1?", "Q2?"]

    def test_the_result_is_a_thinking_agent_result_with_the_count(self) -> None:
        agent = make_planask_agent(list(RESPONSES))

        result = agent.invoke({"prompt": "hi"})

        assert isinstance(result, ThinkingAgentResult)
        assert result.thoughts_produced == 2

    def test_one_llm_record_per_call(self) -> None:
        agent = make_planask_agent(list(RESPONSES), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert len(last_record(agent).llm_records) == 3

    def test_the_record_serializes_the_thoughts_as_dicts(self) -> None:
        agent = make_planask_agent(list(RESPONSES), record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert last_record(agent).to_dict()["thoughts"] == [
            {"question": "Q1?", "answer": "a1"},
            {"question": "Q2?", "answer": "a2"},
        ]
