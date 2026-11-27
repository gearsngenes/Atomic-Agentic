"""PlanActAgent on the statement core: one generated plan, run in conflict-free
batches.

Scripted replies are plain Python text; ``FakeLLMEngine`` returns them as the
engine result. The tools come from ``conftest.register_math_tools``:
``add(x, y)``, ``multiply(x, y)``, ``join_text(prefix, value)`` and
``fail_tool()``. ``make_planact_agent`` defaults to ``fail_fast=True`` and no
action limit.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.constants.prompts import ONESHOT_PLANNER_PROMPT
from atomic_agentic.exceptions import ToolAgentError, ToolInvocationError
from atomic_agentic.models.agents.blackboard_models import Statement
from atomic_agentic.models.agents.tasks import PlanActTask
from atomic_agentic.models.results.agents import PlanActAgentResult

from .conftest import FakeLLMEngine, make_planact_agent


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def new_task(agent: PlanActAgent, prompt: str = "run") -> PlanActTask:
    task = agent.create_task(agent.filter_inputs({"prompt": prompt}))
    task.user_prompt = prompt
    return task


def last_user(agent: PlanActAgent, call: int) -> str:
    return agent._llm_engine.calls[call][-1]["content"]


def steps_block(agent: PlanActAgent, call: int) -> str:
    return next(m["content"] for m in agent._llm_engine.calls[call] if m["role"] == "assistant")


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
class TestPlanActConstruction:
    def test_defaults(self) -> None:
        agent = PlanActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]))
        assert agent.fail_fast is False
        assert agent.tool_calls_limit is None
        assert agent.regeneration_limit == 5
        assert agent.replanning_limit == 2
        assert agent.statement_concurrency_limit == 1
        assert PlanActAgent.TOOL_INSTRUCTIONS is ONESHOT_PLANNER_PROMPT

    def test_fail_fast_forwarded_and_validated(self) -> None:
        assert make_planact_agent([], fail_fast=False).fail_fast is False
        with pytest.raises(ToolAgentError):
            PlanActAgent(
                name="tests", description=".", llm_engine=FakeLLMEngine([]),
                fail_fast="yes",  # type: ignore[arg-type]
            )

    def test_limits_forwarded(self) -> None:
        agent = make_planact_agent([], tool_calls_limit=3, regeneration_limit=2)
        assert agent.tool_calls_limit == 3
        assert agent.regeneration_limit == 2

    def test_instructions_forwarded(self) -> None:
        agent = make_planact_agent([], instructions="Be terse.")
        assert agent.instructions.template == "Be terse."

    @pytest.mark.parametrize("bad", [-1, None, "2", True, 1.5])
    def test_replanning_limit_validation(self, bad: Any) -> None:
        with pytest.raises(ToolAgentError, match="replanning_limit"):
            make_planact_agent([], replanning_limit=bad)

    def test_replanning_limit_zero_is_legal_and_settable(self) -> None:
        agent = make_planact_agent([], replanning_limit=0)
        assert agent.replanning_limit == 0
        agent.replanning_limit = 4
        assert agent.replanning_limit == 4

    @pytest.mark.parametrize("bad", [0, -1, "2", True, 1.5])
    def test_statement_concurrency_limit_validation(self, bad: Any) -> None:
        with pytest.raises(ToolAgentError, match="statement_concurrency_limit"):
            make_planact_agent([], statement_concurrency_limit=bad)

    def test_statement_concurrency_limit_accepts_none_and_ints(self) -> None:
        assert make_planact_agent([], statement_concurrency_limit=None).statement_concurrency_limit is None
        assert make_planact_agent([], statement_concurrency_limit=3).statement_concurrency_limit == 3

    @pytest.mark.parametrize(
        "removed", [{"constants": [1]}, {"tool_instructions": "x"}, {"tool_concurrency_limit": 1}]
    )
    def test_removed_constructor_arguments_raise_type_error(self, removed: dict[str, Any]) -> None:
        with pytest.raises(TypeError):
            PlanActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]), **removed)

    def test_to_dict_carries_the_knobs(self) -> None:
        d = make_planact_agent([], statement_concurrency_limit=2, replanning_limit=3).to_dict()
        assert d["statement_concurrency_limit"] == 2
        assert d["replanning_limit"] == 3
        assert "tool_concurrency_limit" not in d

    def test_python_grammar_hooks(self) -> None:
        agent = make_planact_agent([])
        assert agent.has_tool("add") and not agent.has_tool("return")
        with pytest.raises(Exception):
            agent.register_tool(lambda: None, name="len")


# --------------------------------------------------------------------------- #
# One-shot round trip
# --------------------------------------------------------------------------- #
class TestPlanActRoundTrip:
    PLAN = "a = add(2, 3)\nb = multiply(a, 10)\nreturn b"

    def test_assign_then_return(self) -> None:
        assert make_planact_agent([self.PLAN]).invoke({"prompt": "run"}).result == 50

    def test_async_invoke_matches(self) -> None:
        agent = make_planact_agent([self.PLAN])
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result == 50

    def test_fenced_plan_with_prose_is_accepted(self) -> None:
        agent = make_planact_agent([f"Here is the plan.\n{fenced(self.PLAN)}\nDone."])
        assert agent.invoke({"prompt": "run"}).result == 50

    def test_only_one_generation_for_a_whole_plan(self) -> None:
        agent = make_planact_agent([self.PLAN])
        agent.invoke({"prompt": "run"})
        assert agent._llm_engine.call_count == 1

    def test_plan_without_return_gives_none(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)"])
        assert agent.invoke({"prompt": "run"}).result is None

    def test_empty_plan_gives_none(self) -> None:
        agent = make_planact_agent([fenced("")])
        assert agent.invoke({"prompt": "run"}).result is None

    def test_bare_return_gives_none(self) -> None:
        assert make_planact_agent(["return"]).invoke({"prompt": "run"}).result is None

    def test_inert_leading_note_is_ignored(self) -> None:
        agent = make_planact_agent(['"thinking out loud"\nreturn 9'])
        assert agent.invoke({"prompt": "run"}).result == 9

    def test_empty_plan_async(self) -> None:
        agent = make_planact_agent([fenced("")])
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result is None

    def test_result_class(self) -> None:
        result = make_planact_agent([self.PLAN]).invoke({"prompt": "run"})
        assert isinstance(result, PlanActAgentResult)
        assert result.repair_rounds_used == 0


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
class TestPlanActBatching:
    INDEPENDENT = "a = add(1, 1)\nb = add(2, 2)\nc = add(3, 3)\nreturn [a, b, c]"

    def test_think_stages_the_whole_plan_without_running_it(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))

        assert all(isinstance(s, Statement) for s in task.pending)
        assert [s.source for s in task.pending][0] == "a = add(1, 1)"
        assert len(task.pending) == 4
        assert task.completed == [] and task.failed_statements == []

    def test_prepare_is_a_noop(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))
        assert agent.prepare(task) is task
        assert asyncio.run(agent.async_prepare(task)) is task

    def test_limit_one_runs_one_statement_per_act(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))
        task = agent.act(task)
        assert len(task.completed) == 1 and len(task.pending) == 3

    def test_independent_statements_run_in_one_batch_up_to_the_limit(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=2)
        task = agent.think(new_task(agent))
        task = agent.act(task)
        assert len(task.completed) == 2 and len(task.pending) == 2
        task = agent.act(task)
        assert len(task.completed) == 3 and len(task.pending) == 1

    def test_unlimited_concurrency_takes_every_independent_statement(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 3 and [s.kind for s in task.pending] == ["return"]
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=None)
        assert agent.invoke({"prompt": "run"}).result == [2, 4, 6]

    def test_same_target_statements_run_sequentially(self) -> None:
        agent = make_planact_agent(
            ["x = add(1, 1)\nx = add(x, 5)\nreturn x"], statement_concurrency_limit=None,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1
        agent = make_planact_agent(
            ["x = add(1, 1)\nx = add(x, 5)\nreturn x"], statement_concurrency_limit=None,
        )
        assert agent.invoke({"prompt": "run"}).result == 7

    def test_write_after_write_without_a_read_still_splits(self) -> None:
        agent = make_planact_agent(["x = add(1, 1)\nx = add(2, 2)"], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1 and len(task.pending) == 1

    def test_dependent_statement_waits_for_its_input(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\nreturn b"], statement_concurrency_limit=None,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\nreturn b"], statement_concurrency_limit=None,
        )
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_bare_call_is_a_barrier(self) -> None:
        seen: list[str] = []

        def note(text: str) -> None:
            seen.append(text)

        agent = make_planact_agent(
            ["a = add(1, 1)\nnote('mid')\nb = add(2, 2)"], statement_concurrency_limit=None,
        )
        agent.register_tool(note)
        task = agent.act(agent.think(new_task(agent)))
        assert [s.source for s in task.completed] == ["a = add(1, 1)"]
        task = agent.act(task)
        assert [s.source for s in task.completed][-1] == "note('mid')"
        assert seen == ["mid"]
        task = agent.act(task)
        assert task.complete and len(task.completed) == 3

    def test_a_return_runs_alone(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nreturn a"], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert task.complete is False and len(task.pending) == 1
        task = agent.act(task)
        assert task.complete and task.generated_response == 2

    def test_tool_calls_in_one_batch_overlap_in_time(self) -> None:
        barrier = threading.Barrier(2, timeout=5)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(
            ["a = meet('x')\nb = meet('y')\nreturn [a, b]"], statement_concurrency_limit=None,
        )
        agent.register_tool(meet)
        assert agent.invoke({"prompt": "run"}).result == ["x", "y"]

    def test_limit_one_never_overlaps(self) -> None:
        barrier = threading.Barrier(2, timeout=0.3)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(
            ["a = meet('x')\nb = meet('y')"], statement_concurrency_limit=1, fail_fast=True,
        )
        agent.register_tool(meet)
        with pytest.raises(Exception):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #
class TestPlanActContext:
    def test_targets_are_written_once_per_batch(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(2, 2)"], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["a"].value == 2 and task.context["b"].value == 4

    def test_hoisted_values_never_reach_the_context(self) -> None:
        agent = make_planact_agent(["x = add(multiply(2, 3), 4)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["x"].value == 10
        assert not [n for n in task.context if n.startswith("_SUB_")]
        assert len(task.completed[0].steps) == 2

    def test_bare_call_results_are_not_auto_named(self) -> None:
        agent = make_planact_agent(["add(1, 2)\nreturn 1"])
        task = agent.act(agent.think(new_task(agent)))
        assert not [n for n in task.context if n.startswith("__r")]

    def test_readonly_variable_resolves(self) -> None:
        agent = make_planact_agent(["a = add(limit, 1)\nreturn a"])
        agent.get_conversation().remember("limit", 10, readonly=True)
        assert agent.invoke({"prompt": "run"}).result == 11

    def test_writable_variable_updated_and_persisted(self) -> None:
        agent = make_planact_agent(["total = add(total, 2)\nreturn total"], record_enabled=True)
        agent.get_conversation().remember("total", 10, "Running total")
        assert agent.invoke({"prompt": "run"}).result == 12
        variable = agent.get_conversation().context["total"]
        assert variable.value == 12 and variable.description == "Running total"

    def test_assignment_to_a_readonly_variable_is_regenerated(self) -> None:
        agent = make_planact_agent(
            ["limit = add(1, 1)\nreturn limit", "a = add(1, 1)\nreturn a"], regeneration_limit=1,
        )
        agent.get_conversation().remember("limit", 10, readonly=True)
        assert agent.invoke({"prompt": "run"}).result == 2
        assert agent._llm_engine.call_count == 2

    def test_undeclared_new_name_is_not_persisted(self) -> None:
        agent = make_planact_agent(["scratch = add(2, 3)\nreturn scratch"], record_enabled=True)
        assert agent.invoke({"prompt": "run"}).result == 5
        assert agent.get_conversation().context == {}

    def test_prior_turn_result_resolves_by_task_result_name(self) -> None:
        agent = make_planact_agent(["return 42", "return task_result_0"], record_enabled=True)
        agent.invoke({"prompt": "first"})
        assert agent.invoke({"prompt": "second"}).result == 42

    def test_a_partly_failed_batch_keeps_its_successes_bound(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()", "return a"],
            statement_concurrency_limit=None, fail_fast=False,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert task.needs_repair and task.context["a"].value == 2 and "b" not in task.context


# --------------------------------------------------------------------------- #
# Generation retry
# --------------------------------------------------------------------------- #
class TestPlanActGenerationRetry:
    @pytest.mark.parametrize(
        "bad",
        [
            "for i in range(3): pass",  # parse error
            "x = nope(1)\nreturn x",  # unknown tool
            "x = add(missing, 1)\nreturn x",  # undefined name
            "x = add(1, 2, 3)\nreturn x",  # binding mismatch
        ],
    )
    def test_invalid_plan_regenerates_then_succeeds(self, bad: str) -> None:
        agent = make_planact_agent([bad, "return 7"])
        assert agent.invoke({"prompt": "run"}).result == 7
        assert agent._llm_engine.call_count == 2

    def test_regeneration_feedback_reaches_the_next_prompt(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "return 1"])
        agent.invoke({"prompt": "run"})
        messages = agent._llm_engine.calls[1]
        assert messages[-2] == {"role": "assistant", "content": "x = nope(1)"}
        assert "Your plan could not be used" in messages[-1]["content"]

    def test_regeneration_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["x = nope(1)"] * 3, regeneration_limit=1)
        with pytest.raises(ToolAgentError, match="regeneration budget exhausted"):
            agent.invoke({"prompt": "run"})

    def test_async_regeneration(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "return 3"])
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result == 3

    def test_async_regeneration_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["x = nope(1)"] * 3, regeneration_limit=1)
        with pytest.raises(ToolAgentError, match="regeneration budget exhausted"):
            asyncio.run(agent.async_invoke({"prompt": "run"}))

    def test_budget_overrun_is_checked_against_the_whole_plan(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\nreturn b", "a = add(1, 1)\nreturn a"],
            tool_calls_limit=1,
        )
        assert agent.invoke({"prompt": "run"}).result == 2
        assert "costs 2 action(s)" in last_user(agent, 1)

    def test_a_return_with_no_call_fits_a_zero_budget(self) -> None:
        agent = make_planact_agent(["return 5"], tool_calls_limit=0)
        assert agent.invoke({"prompt": "run"}).result == 5

    def test_call_free_assignment_costs_one(self) -> None:
        agent = make_planact_agent(["y = 1 + 1\nreturn y", "return 0"], tool_calls_limit=0)
        agent.invoke({"prompt": "run"})
        assert agent._llm_engine.call_count == 2

    def test_regeneration_budget_restarts_each_round(self) -> None:
        agent = make_planact_agent(
            ["x = nope(1)", "a = fail_tool()", "x = nope(1)", "return 1"],
            regeneration_limit=1, fail_fast=False,
        )
        assert agent.invoke({"prompt": "run"}).result == 1

    def test_regenerations_are_counted_on_the_task(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "return 1"])
        task = agent.think(new_task(agent))
        assert task.regenerations_used == 1


# --------------------------------------------------------------------------- #
# Failure and repair
# --------------------------------------------------------------------------- #
class TestPlanActFailureAndRepair:
    def test_failed_statement_is_recorded_with_its_ran_steps(self) -> None:
        agent = make_planact_agent(
            ["x = add(multiply(2, 3), fail_tool())\nreturn x", "return 1"],
            fail_fast=False, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 1
        record = agent.get_conversation().records[-1]
        failed = record.failed_statements[0]
        assert failed.status == "failed"
        assert [s.status for s in failed.steps] == ["ran", "failed", "not_run"]
        assert failed.steps[0].value == 6

    def test_the_rest_of_the_batch_finishes_and_later_statements_are_not_run(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\nc = add(2, 2)\nreturn c", "return 1"],
            statement_concurrency_limit=2, fail_fast=False,
        )
        task = agent.act(agent.think(new_task(agent)))

        assert [s.source for s in task.completed] == ["b = add(1, 1)"]
        assert [s.source for s in task.failed_statements] == ["a = fail_tool()"]
        assert [s.source for s in task.not_run] == ["c = add(2, 2)", "return c"]
        assert task.pending == [] and task.needs_repair
        assert all(s.status == "not_run" for s in task.not_run)

    def test_repair_block_shows_completed_then_this_rounds_failures_and_not_run(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\nc = add(a, 1)\nreturn c", "return 9"],
            fail_fast=False,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 1)

        assert "# WORK COMPLETED SO FAR:\na = add(1, 1)\n\n# THIS ROUND:" in block
        assert "\n\n# THIS ROUND:\n" in block
        this_round = block.split("# THIS ROUND:\n")[1]
        assert this_round.startswith("b = fail_tool()  # FAILED:")
        assert "c = add(a, 1)\n# NOT RUN" in this_round
        assert "return c\n# NOT RUN" in this_round

    def test_repair_block_with_nothing_completed(self) -> None:
        agent = make_planact_agent(["b = fail_tool()", "return 1"], fail_fast=False)
        agent.invoke({"prompt": "run"})
        assert "(nothing completed yet)" in steps_block(agent, 1)

    def test_not_run_statements_are_never_recorded_and_are_cleared(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\nreturn b", "return 4"], fail_fast=False, record_enabled=True,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.not_run) == 2
        task = agent.think(task)
        assert task.not_run == [] and task.needs_repair is False
        task = agent.act(task)
        assert task.complete
        record = agent.get_conversation().records
        assert not record  # nothing recorded until invoke finishes

    def test_the_recorded_run_has_only_ran_and_failed_statements(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\nreturn b", "return 4"], fail_fast=False, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert [s.source for s in record.failed_statements] == ["a = fail_tool()"]
        assert [s.source for s in record.statements] == ["return 4"]
        assert all(s.status != "not_run" for s in (*record.statements, *record.failed_statements))

    def test_a_second_failure_shows_only_its_own_round(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()", "return 1"], fail_fast=False, replanning_limit=2,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 2)
        assert "b = fail_tool()  # FAILED" in block and "a = fail_tool()" not in block

    def test_resolution_failure_behaves_like_a_tool_failure_and_costs_one_action(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a.nope, 1)\nreturn b", "return 1"],
            fail_fast=False, tool_calls_limit=5,
        )
        task = agent.act(agent.think(new_task(agent)))
        task = agent.act(task)
        assert task.needs_repair
        assert [s.source for s in task.failed_statements] == ["b = add(a.nope, 1)"]
        assert task.failed_statements[0].steps[0].status == "failed"
        assert task.tool_calls_used == 2

    def test_fail_fast_records_then_raises_the_tool_invocation_error_as_is(self) -> None:
        agent = make_planact_agent(["x = fail_tool()"], fail_fast=True)
        task = agent.think(new_task(agent))
        with pytest.raises(ToolInvocationError):
            agent.act(task)
        assert len(task.failed_statements) == 1

    def test_fail_fast_wraps_anything_else(self) -> None:
        agent = make_planact_agent(["x = add(a.nope, 1)", "return 1"], fail_fast=True)
        agent.get_conversation().remember("a", 1)
        task = agent.think(new_task(agent))
        with pytest.raises(ToolAgentError, match="fail_fast=True") as info:
            agent.act(task)
        assert not isinstance(info.value, ToolInvocationError)
        assert info.value.__cause__ is not None
        assert "x = add(a.nope, 1)" in str(info.value)

    def test_two_failures_in_one_batch_are_wrapped_not_raised_as_is(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = fail_tool()"], statement_concurrency_limit=2, fail_fast=True,
        )
        task = agent.think(new_task(agent))
        with pytest.raises(ToolAgentError, match="fail_fast=True") as info:
            agent.act(task)
        assert not isinstance(info.value, ToolInvocationError)
        assert len(task.failed_statements) == 2

    def test_repair_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()"], fail_fast=False, replanning_limit=1,
        )
        with pytest.raises(ToolInvocationError):
            agent.invoke({"prompt": "run"})

    def test_repair_budget_exhausted_wraps_a_non_tool_error(self) -> None:
        agent = make_planact_agent(
            ["x = add(a.nope, 1)"], fail_fast=False, replanning_limit=0,
        )
        agent.get_conversation().remember("a", 1)
        with pytest.raises(ToolAgentError, match="repair budget exhausted"):
            agent.invoke({"prompt": "run"})

    def test_replanning_limit_zero_raises_on_the_first_failure(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"], fail_fast=False, replanning_limit=0)
        with pytest.raises(ToolInvocationError):
            agent.invoke({"prompt": "run"})
        assert agent._llm_engine.call_count == 1

    def test_repair_rounds_are_counted_in_the_record_and_result(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()", "return 1"],
            fail_fast=False, replanning_limit=2, record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        assert result.repair_rounds_used == 2
        assert agent.get_conversation().records[-1].repair_rounds_used == 2

    def test_statement_ordinals_run_across_completed_and_failed(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\nreturn 0", "return 1"], fail_fast=False, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        ordered = sorted((*record.statements, *record.failed_statements), key=lambda s: s.ordinal)
        assert [s.ordinal for s in ordered] == [0, 1, 2]
        assert [s.source for s in ordered] == ["a = add(1, 1)", "b = fail_tool()", "return 1"]

    def test_async_repair_matches(self) -> None:
        agent = make_planact_agent(["a = fail_tool()\nreturn 0", "return 1"], fail_fast=False)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert result.result == 1 and result.repair_rounds_used == 1

    def test_async_fail_fast_raises(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"], fail_fast=True)
        with pytest.raises(ToolInvocationError):
            asyncio.run(agent.async_invoke({"prompt": "run"}))

    def test_keyboard_interrupt_in_a_tool_propagates(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        agent = make_planact_agent(["interrupt()"], fail_fast=False)
        agent.register_tool(interrupt)
        with pytest.raises(KeyboardInterrupt):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #
class TestPlanActBudget:
    def test_round_one_directive_states_the_limit(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nreturn a"], tool_calls_limit=3)
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 0).rstrip().endswith("You may spend at most 3 actions in total.")

    def test_no_limit_means_no_budget_line(self) -> None:
        agent = make_planact_agent(["return 1"])
        agent.invoke({"prompt": "run"})
        assert "actions" not in last_user(agent, 0).lower().split("write a plan")[1]

    def test_repair_directive_states_the_remainder(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\nreturn 0", "return 1"], fail_fast=False, tool_calls_limit=5,
        )
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 1).rstrip().endswith("Actions remaining: 3 of 5.")

    def test_repair_remainder_never_goes_below_zero(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "return 1"], fail_fast=False, tool_calls_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "Actions remaining: 0 of 1." in last_user(agent, 1)

    def test_a_repair_plan_must_fit_what_remains(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = add(1, 1)", "return 1"], fail_fast=False, tool_calls_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "costs 1 action(s), exceeding the remaining budget of 0" in last_user(agent, 2)

    def test_actions_used_counts_a_failed_call(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "return 1"], fail_fast=False, tool_calls_limit=2)
        task = agent.act(agent.think(new_task(agent)))
        assert task.tool_calls_used == 1


# --------------------------------------------------------------------------- #
# Record and result
# --------------------------------------------------------------------------- #
class TestPlanActRecordAndResult:
    def test_successful_run_records_statements(self) -> None:
        agent = make_planact_agent(
            ["a = add(2, 3)\nb = add(a, 1)\nreturn b"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]

        assert result.result == 6
        assert [s.source for s in record.statements] == ["a = add(2, 3)", "b = add(a, 1)", "return b"]
        assert record.failed_statements == ()
        assert record.repair_rounds_used == 0
        assert [s.ordinal for s in record.statements] == [0, 1, 2]

    def test_batched_statements_are_recorded_in_ordinal_order(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(2, 2)\nreturn a"], statement_concurrency_limit=None, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert [s.ordinal for s in record.statements] == [0, 1, 2]

    def test_failed_run_usage_counts_the_failed_call(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "return 1"], fail_fast=False)
        result = agent.invoke({"prompt": "run"})
        assert result.failed_call_count == 1

    def test_each_regeneration_adds_an_llm_record(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "return 1"], record_enabled=True)
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert len(record.llm_records) == 2 and record.regenerations_used == 1


# --------------------------------------------------------------------------- #
# Post-invoke routing
# --------------------------------------------------------------------------- #
def shout(result: Any) -> str:
    return f"{result}!"


def second_item(second: Any) -> str:
    return f"second={second}"


class TestPlanActPostInvokeRouting:
    def test_post_invoke_receives_the_whole_response(self) -> None:
        agent = make_planact_agent(
            ["a = add(2, 3)\nreturn a"], post_invoke=shout, response_to_post="result",
        )
        assert agent.invoke({"prompt": "go"}).result == "5!"

    def test_response_to_post_selector_slices_the_response(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\nreturn pair"], post_invoke=second_item, response_to_post={1: "second"},
        )
        assert agent.invoke({"prompt": "go"}).result == "second=5"

    def test_response_to_context_routes(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\nreturn pair"], record_enabled=True, response_to_context={0: "first"},
        )
        agent.invoke({"prompt": "go"})
        assert agent.get_conversation().context["first"].value == 4

    def test_async_post_invoke_routing(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\nreturn pair"], post_invoke=second_item, response_to_post={1: "second"},
        )
        assert asyncio.run(agent.async_invoke({"prompt": "go"})).result == "second=5"
