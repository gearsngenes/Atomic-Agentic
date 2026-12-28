from __future__ import annotations

import pytest

from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.models.agents.tasks import (
    AgentTask,
    ToolAgentTask,
    PlanActTask,
    ReActTask,
    ScratchpadTask,
    ThinkingTask,
)
from atomic_agentic.models.agents.context import ContextVariable


class TestAgentTask:
    def test_required_fields_are_stored(self) -> None:
        task = AgentTask(turns=[], inputs={}, user_prompt="hi")

        assert task.turns == []
        assert task.inputs == {}
        assert task.user_prompt == "hi"

    def test_defaults(self) -> None:
        first = AgentTask(turns=[], inputs={}, user_prompt="hi")
        second = AgentTask(turns=[], inputs={}, user_prompt="hi")

        assert first.llm_records == []
        assert first.complete is False
        assert first.generated_response is None
        assert first.historic_messages == []
        assert first.task_messages == []

        # Guard against a shared default_factory bug.
        first.llm_records.append("marker")  # type: ignore[arg-type]
        first.historic_messages.append({"role": "user", "content": "x"})
        first.task_messages.append({"role": "user", "content": "y"})
        assert second.llm_records == []
        assert second.historic_messages == []
        assert second.task_messages == []

    def test_is_mutable(self) -> None:
        task = AgentTask(turns=[], inputs={}, user_prompt="hi")

        task.complete = True
        task.generated_response = "x"

        assert task.complete is True
        assert task.generated_response == "x"


class TestThinkingComplete:
    """``thinking_complete`` replaced ``system_prompt_name``: True by default
    for a single-phase task, False for a thinking task."""

    def test_agent_task_defaults_to_complete(self) -> None:
        assert AgentTask(turns=[], inputs={}).thinking_complete is True

    def test_tool_task_defaults_to_complete(self) -> None:
        assert ToolAgentTask(turns=[], inputs={}).thinking_complete is True

    def test_thinking_task_defaults_to_not_complete(self) -> None:
        assert ThinkingTask(turns=[], inputs={}).thinking_complete is False

    def test_no_system_prompt_name_field(self) -> None:
        assert not hasattr(AgentTask(turns=[], inputs={}), "system_prompt_name")

    def test_is_mutable(self) -> None:
        task = ThinkingTask(turns=[], inputs={})
        task.thinking_complete = True
        assert task.thinking_complete is True


class TestToolAgentTask:
    def test_inherits_agent_task_fields(self) -> None:
        task = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")

        assert isinstance(task, AgentTask)

    def test_added_field_defaults(self) -> None:
        task = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "cache")
        assert not hasattr(task, "constant_values")
        assert task.regenerations_used == 0
        assert task.attempts == []
        assert task.last_failure is None

    def test_family_counters_are_not_on_the_base(self) -> None:
        # repair_rounds_used and pending live on PlanActTask, statements_used
        # on ReActTask, rewrites_used on CodeActTask.
        task = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "repair_rounds_used")
        assert not hasattr(task, "pending")
        assert not hasattr(task, "tool_calls_used")
        assert not hasattr(task, "statements_used")

    def test_the_old_statement_fields_are_gone(self) -> None:
        task = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")

        for removed in (
            "completed", "failed_statements", "round_failures",
            "running_blackboard", "executed_steps", "prepared_steps",
            "valid_cache_indices", "failed_cache_indices", "retries_used", "messages",
        ):
            assert not hasattr(task, removed)

    def test_default_factories_are_independent_per_instance(self) -> None:
        first = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")
        second = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")

        first.task_messages.append({"role": "user", "content": "hi"})
        first.attempts.append(ScriptAttempt(source="x = 1"))

        assert second.task_messages == []
        assert second.attempts == []

    def test_last_failure_is_the_last_attempt_only_when_it_failed(self) -> None:
        task = ToolAgentTask(turns=[], inputs={}, user_prompt="hi")
        failed = ScriptAttempt(source="boom()", error=RuntimeError("no"))
        task.attempts.append(failed)
        assert task.last_failure is failed

        task.attempts.append(ScriptAttempt(source="x = 1"))
        assert task.last_failure is None

    def test_last_failure_is_a_property_not_a_field(self) -> None:
        assert "last_failure" not in ToolAgentTask.__dataclass_fields__
        assert isinstance(ToolAgentTask.__dict__["last_failure"], property)

    def test_tool_statement_task_is_gone(self) -> None:
        from atomic_agentic.models.agents import tasks

        assert not hasattr(tasks, "ToolStatementTask")


class TestPlanActTask:
    def test_inherits_tool_agent_task_fields(self) -> None:
        task = PlanActTask(turns=[], inputs={}, user_prompt="hi")

        assert isinstance(task, ToolAgentTask)
        assert isinstance(task, AgentTask)

    def test_added_field_defaults(self) -> None:
        task = PlanActTask(turns=[], inputs={}, user_prompt="hi")

        assert task.pending == []
        assert task.repair_rounds_used == 0
        # Inherited from ToolAgentTask, not redeclared here.
        assert task.attempts == []
        assert task.regenerations_used == 0
        assert "repair_rounds_used" in PlanActTask.__dataclass_fields__
        assert "attempts" not in PlanActTask.__dict__.get("__annotations__", {})
        assert not hasattr(task, "cache")
        assert not hasattr(task, "constant_values")

    def test_pending_holds_statement_sources(self) -> None:
        task = PlanActTask(turns=[], inputs={}, user_prompt="hi", pending=["x = 1", "y = x"])

        assert task.pending == ["x = 1", "y = x"]

    def test_no_tool_budget_or_batch_fields(self) -> None:
        task = PlanActTask(turns=[], inputs={}, user_prompt="hi")

        for removed in (
            "tool_calls_used", "batch_counter", "resolved_args", "completed",
            "failed_statements", "round_failures", "planning_rounds_used",
            "continue_planning", "continuation_note", "not_run", "needs_repair",
            "repair_batch_start",
        ):
            assert not hasattr(task, removed)

    def test_default_factories_are_independent_per_instance(self) -> None:
        first = PlanActTask(turns=[], inputs={}, user_prompt="hi")
        second = PlanActTask(turns=[], inputs={}, user_prompt="hi")

        first.attempts.append(ScriptAttempt(source="x = 1"))
        first.pending.append("y = 2")

        assert second.attempts == []
        assert second.pending == []


class TestReActTask:
    def test_inherits_tool_agent_task_fields(self) -> None:
        task = ReActTask(turns=[], inputs={}, user_prompt="hi")

        assert isinstance(task, ToolAgentTask)

    def test_added_field_defaults(self) -> None:
        task = ReActTask(turns=[], inputs={}, user_prompt="hi")

        assert task.statement == ""
        assert task.attempts == []
        assert not hasattr(task, "failure_note")
        assert not hasattr(task, "tool_calls_used")
        assert not hasattr(task, "repair_rounds_used")
        assert task.statements_used == 0

    def test_statements_used_is_derived_not_stored(self) -> None:
        assert "statements_used" not in ReActTask.__dataclass_fields__
        assert isinstance(ReActTask.__dict__["statements_used"], property)

    def test_statements_used_counts_every_attempt(self) -> None:
        task = ReActTask(turns=[], inputs={}, user_prompt="hi")
        task.attempts.append(ScriptAttempt(source="y = 1"))
        task.attempts.append(ScriptAttempt(source="boom()", error=RuntimeError("no")))

        assert task.statements_used == 2
        assert not hasattr(task, "cache")
        assert not hasattr(task, "constant_values")

    def test_statement_holds_the_staged_source(self) -> None:
        task = ReActTask(turns=[], inputs={}, user_prompt="hi", statement="x = 1")

        assert task.statement == "x = 1"

    def test_no_json_only_fields(self) -> None:
        task = ReActTask(turns=[], inputs={}, user_prompt="hi")

        for removed in (
            "generated_step", "resolved_args", "last_call_failed", "pending", "source", "history",
        ):
            assert not hasattr(task, removed)

    def test_no_step_meta_or_next_step_index_fields(self) -> None:
        # No fixed-size preallocated board/observability-decay window.
        task = ReActTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "next_step_index")
        assert not hasattr(task, "step_meta")

    def test_attempts_are_independent_per_instance(self) -> None:
        first = ReActTask(turns=[], inputs={}, user_prompt="hi")
        second = ReActTask(turns=[], inputs={}, user_prompt="hi")

        first.attempts.append(ScriptAttempt(source="x = 1"))

        assert second.attempts == []


class TestThinkingTask:
    def test_inherits_agent_task_fields(self) -> None:
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert isinstance(task, AgentTask)

    def test_added_field_defaults(self) -> None:
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert task.thoughts == []

    def test_no_retries_or_rounds_used_fields(self) -> None:
        # No retry-budget field and no separate round counter: the base
        # keeps no budget or count (those, if any, belong to the strategy).
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "retries_used")
        assert not hasattr(task, "rounds_used")

    def test_no_thinking_rounds_field(self) -> None:
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "thinking_rounds")

    def test_no_phase_field(self) -> None:
        # The phase is the base ``thinking_complete`` flag, not a separate
        # ``phase`` field.
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "phase")

    def test_thoughts_holds_raw_values_directly(self) -> None:
        task = ThinkingTask(
            turns=[], inputs={}, user_prompt="hi",
            thoughts=["a raw thought", {"focus": "x"}, None, 3, [1, {"k": ["v"]}]],
        )

        assert task.thoughts == ["a raw thought", {"focus": "x"}, None, 3, [1, {"k": ["v"]}]]

    def test_default_factories_are_independent_per_instance(self) -> None:
        first = ThinkingTask(turns=[], inputs={}, user_prompt="hi")
        second = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        first.thoughts.append("x")

        assert second.thoughts == []


class TestScratchpadTask:
    def _make(self, **kwargs) -> ScratchpadTask:
        return ScratchpadTask(
            turns=[], inputs={}, user_prompt="hi", **kwargs
        )

    def test_is_a_thinking_task(self) -> None:
        assert isinstance(self._make(), ThinkingTask)

    def test_added_field_defaults_to_keep_thinking(self) -> None:
        task = self._make()

        assert task.more_thinking_required is True
        assert task.thoughts == []

    def test_flag_is_settable_and_independent_per_instance(self) -> None:
        first = self._make()
        second = self._make()

        first.more_thinking_required = False

        assert second.more_thinking_required is True

    def test_base_thinking_task_has_no_flag(self) -> None:
        task = ThinkingTask(turns=[], inputs={}, user_prompt="hi")

        assert not hasattr(task, "more_thinking_required")


class TestAgentTaskContextFields:
    def test_new_fields_default(self) -> None:
        task = AgentTask(turns=[], inputs={})

        assert task.user_prompt == ""
        assert task.conversation is None
        assert task.context == {}
        assert not hasattr(task, "changed_context")
        assert not hasattr(task, "pre_inputs")
        assert task.run_id is None
        assert not hasattr(task, "started_at")
        assert not hasattr(task, "ended_at")

    def test_new_mutable_fields_are_per_instance(self) -> None:
        first = AgentTask(turns=[], inputs={})
        second = AgentTask(turns=[], inputs={})

        first.context["x"] = ContextVariable(name="x", value=1)

        assert second.context == {}

    @pytest.mark.parametrize(
        "task_cls", [ToolAgentTask, PlanActTask, ReActTask, ThinkingTask]
    )
    def test_subclass_tasks_inherit_new_fields(self, task_cls: type[AgentTask]) -> None:
        task = task_cls(turns=[], inputs={})

        assert task.user_prompt == ""
        assert task.context == {}
        assert task.conversation is None
