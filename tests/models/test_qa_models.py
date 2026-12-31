from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from ..agents.conftest import FakeLLMEngine, StubThinker, make_stub_thinker
from atomic_agentic.models.agents.records import LLMRecord
from atomic_agentic.models.agents.tasks import PlanAskTask, SelfAskTask, ThinkingTask
from atomic_agentic.models.agents.thoughts import QAThought


class _QAStub(StubThinker):
    """StubThinker whose thoughts are ``QAThought("Q<n>", <engine answer>)``."""

    def _generate_thoughts(self, task: ThinkingTask) -> None:
        n = len(task.thoughts)
        result = self._llm_engine.invoke({"messages": self.render_task(task)})
        task.llm_records.append(LLMRecord(messages=list(task.task_messages), llm_result=result))
        task.thoughts.append(QAThought(question=f"Q{n}", answer=result.result))

    async def _agenerate_thoughts(self, task: ThinkingTask) -> None:
        self._generate_thoughts(task)


def _qa_agent(responses: list[Any], *, done_after: int = 2) -> _QAStub:
    return _QAStub(
        name="tests",
        description="QA stub under test.",
        llm_engine=FakeLLMEngine(responses),
        instructions="You are a careful assistant.",
        record_enabled=True,
        done_after=done_after,
    )


class TestQAThought:
    def test_fields_are_positional_question_then_answer(self) -> None:
        thought = QAThought("q", "a")

        assert (thought.question, thought.answer) == ("q", "a")

    def test_is_frozen(self) -> None:
        thought = QAThought("q", "a")

        with pytest.raises(dataclasses.FrozenInstanceError):
            thought.answer = "b"  # type: ignore[misc]

    def test_is_slotted(self) -> None:
        assert not hasattr(QAThought("q", "a"), "__dict__")

    def test_equality_and_hash_follow_the_fields(self) -> None:
        assert QAThought("q", "a") == QAThought("q", "a")
        assert QAThought("q", "a") != QAThought("q", "b")
        assert hash(QAThought("q", "a")) == hash(QAThought("q", "a"))

    def test_no_validation(self) -> None:
        thought = QAThought(5, None)  # type: ignore[arg-type]

        assert (thought.question, thought.answer) == (5, None)


class TestAskTasks:
    def test_plan_ask_task_defaults(self) -> None:
        task = PlanAskTask(turns=[], inputs={})

        assert task.questions == ()
        assert task.thinking_instructions == ""

    def test_self_ask_task_defaults(self) -> None:
        task = SelfAskTask(turns=[], inputs={})

        assert task.next_question == ""
        assert task.thinking_instructions == ""

    @pytest.mark.parametrize("cls", [PlanAskTask, SelfAskTask])
    def test_both_are_thinking_tasks_and_start_in_the_thinking_phase(self, cls: type) -> None:
        task = cls(turns=[], inputs={})

        assert isinstance(task, ThinkingTask)
        assert task.thinking_complete is False
        assert task.thoughts == []


class TestThinkingRecordThoughts:
    def test_the_record_keeps_qa_thoughts(self) -> None:
        agent = _qa_agent(["a0", "a1", "REPLY"])

        agent.invoke({"prompt": "hi"})
        thoughts = agent.get_conversation().records[-1].thoughts

        assert [(t.question, t.answer) for t in thoughts] == [("Q0", "a0"), ("Q1", "a1")]

    def test_string_thoughts_are_kept_unchanged(self) -> None:
        agent = make_stub_thinker(["t0", "REPLY"], done_after=1, record_enabled=True)

        agent.invoke({"prompt": "hi"})

        assert agent.get_conversation().records[-1].thoughts == ("t0",)

    def test_thoughts_stay_objects_on_the_record_itself(self) -> None:
        agent = _qa_agent(["a0", "a1", "REPLY"])

        agent.invoke({"prompt": "hi"})
        record = agent.get_conversation().records[-1]

        assert record.thoughts == (QAThought("Q0", "a0"), QAThought("Q1", "a1"))
