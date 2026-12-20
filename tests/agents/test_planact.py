"""PlanActAgent on the statement core: one generated plan, scheduled into
batches and run a batch at a time.

Scripted replies are plain Python text; ``FakeLLMEngine`` returns them as the
engine result. The tools come from ``conftest.register_math_tools``:
``add(x, y)``, ``multiply(x, y)``, ``join_text(prefix, value)`` and
``fail_tool()``. ``make_planact_agent`` uses the class defaults (no repair
rounds, no call limit) unless a test overrides them.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.constants.prompts import ONESHOT_PLANNER_PROMPT, SANDBOX_REFUSAL
from atomic_agentic.exceptions import (
    RegenerationBudgetError,
    ReplanningBudgetError,
    ToolInvocationError,
)
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.models.agents.statement_models import Statement
from atomic_agentic.models.agents.tasks import PlanActTask
from atomic_agentic.models.results.agents import PlanActAgentResult
from atomic_agentic.utils.script import parse_generation
from atomic_agentic.utils.statements import run_statement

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


def sources(batches: list[list[Statement]]) -> list[list[str]]:
    return [[s.source for s in batch] for batch in batches]


def run(agent: PlanActAgent, source: str) -> list[Statement]:
    statements = parse_generation(source, Sandbox())
    return [run_statement(s, {}, agent.sandbox.dispatch_tools) for s in statements]


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
class TestPlanActConstruction:
    def test_defaults(self) -> None:
        agent = PlanActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]))
        assert agent.tool_calls_limit is None
        assert agent.regeneration_limit == 5
        assert agent.replanning_limit == 0
        assert agent.statement_concurrency_limit == 1
        assert PlanActAgent.TOOL_INSTRUCTIONS is ONESHOT_PLANNER_PROMPT

    def test_fail_fast_and_statements_limit_are_not_parameters(self) -> None:
        for removed in ({"fail_fast": True}, {"statements_limit": 3}):
            with pytest.raises(TypeError):
                PlanActAgent(
                    name="tests", description=".", llm_engine=FakeLLMEngine([]), **removed,  # type: ignore[arg-type]
                )

    @pytest.mark.parametrize("value", [None, 0, 1, 5])
    def test_tool_calls_limit_accepts_none_and_non_negative_int(self, value: int | None) -> None:
        assert make_planact_agent([], tool_calls_limit=value).tool_calls_limit == value

    @pytest.mark.parametrize(
        ("value", "error"),
        [(-1, ValueError), ("1", TypeError), (1.5, TypeError), (True, TypeError)],
    )
    def test_tool_calls_limit_rejects_negative_or_non_int(self, value: Any, error: type[Exception]) -> None:
        with pytest.raises(error, match="tool_calls_limit"):
            make_planact_agent([], tool_calls_limit=value)

    def test_tool_calls_limit_setter_validates_after_construction(self) -> None:
        agent = make_planact_agent([], tool_calls_limit=2)
        agent.tool_calls_limit = 4
        assert agent.tool_calls_limit == 4
        agent.tool_calls_limit = None
        assert agent.tool_calls_limit is None
        with pytest.raises(ValueError, match="tool_calls_limit"):
            agent.tool_calls_limit = -1

    def test_limits_forwarded(self) -> None:
        agent = make_planact_agent([], tool_calls_limit=3, regeneration_limit=2)
        assert agent.tool_calls_limit == 3
        assert agent.regeneration_limit == 2

    def test_instructions_forwarded(self) -> None:
        agent = make_planact_agent([], instructions="Be terse.")
        assert agent.instructions.template == "Be terse."

    @pytest.mark.parametrize(
        ("bad", "error"),
        [(-1, ValueError), (None, TypeError), ("2", TypeError), (True, TypeError), (1.5, TypeError)],
    )
    def test_replanning_limit_validation(self, bad: Any, error: type[Exception]) -> None:
        with pytest.raises(error, match="replanning_limit"):
            make_planact_agent([], replanning_limit=bad)

    def test_replanning_limit_zero_is_legal_and_settable(self) -> None:
        agent = make_planact_agent([], replanning_limit=0)
        assert agent.replanning_limit == 0
        agent.replanning_limit = 4
        assert agent.replanning_limit == 4

    @pytest.mark.parametrize(
        ("bad", "error"),
        [(0, ValueError), (-1, ValueError), ("2", TypeError), (True, TypeError), (1.5, TypeError)],
    )
    def test_statement_concurrency_limit_validation(self, bad: Any, error: type[Exception]) -> None:
        with pytest.raises(error, match="statement_concurrency_limit"):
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

    def test_to_dict_carries_the_knobs_and_no_fail_fast(self) -> None:
        d = make_planact_agent(
            [], tool_calls_limit=4, statement_concurrency_limit=2, replanning_limit=3,
        ).to_dict()
        assert d["tool_calls_limit"] == 4
        assert d["statement_concurrency_limit"] == 2
        assert d["replanning_limit"] == 3
        assert "fail_fast" not in d
        assert "tool_concurrency_limit" not in d

    def test_python_grammar_hooks(self) -> None:
        agent = make_planact_agent([])
        assert "add" in agent.sandbox and not ("return" in agent.sandbox)
        with pytest.raises(Exception):
            agent.sandbox.register_tool(lambda: None, name="len")


# --------------------------------------------------------------------------- #
# One-shot round trip
# --------------------------------------------------------------------------- #
class TestPlanActRoundTrip:
    PLAN = "a = add(2, 3)\nb = multiply(a, 10)\n__result__ = b"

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
        assert make_planact_agent(["__result__ = None"]).invoke({"prompt": "run"}).result is None

    def test_inert_leading_note_is_ignored(self) -> None:
        agent = make_planact_agent(['"thinking out loud"\n__result__ = 9'])
        assert agent.invoke({"prompt": "run"}).result == 9

    def test_empty_plan_async(self) -> None:
        agent = make_planact_agent([fenced("")])
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result is None

    def test_empty_plan_finishes_in_act_with_none(self) -> None:
        agent = make_planact_agent([fenced("")])
        task = agent.think(new_task(agent))
        assert task.pending == [] and not task.complete
        task = agent.act(task)
        assert task.complete and task.generated_response is None

    def test_drained_plan_without_return_finishes_with_none(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.complete and task.generated_response is None

    def test_result_class(self) -> None:
        result = make_planact_agent([self.PLAN]).invoke({"prompt": "run"})
        assert isinstance(result, PlanActAgentResult)
        assert result.repair_rounds_used == 0


# --------------------------------------------------------------------------- #
# Scheduling and batches
# --------------------------------------------------------------------------- #
class TestPlanActBatching:
    INDEPENDENT = "a = add(1, 1)\nb = add(2, 2)\nc = add(3, 3)\n__result__ = [a, b, c]"

    def test_think_schedules_the_whole_plan_into_batches_without_running_it(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))

        assert all(isinstance(s, Statement) for batch in task.pending for s in batch)
        assert sources(task.pending) == [
            ["a = add(1, 1)"], ["b = add(2, 2)"], ["c = add(3, 3)"], ["__result__ = [a, b, c]"],
        ]
        assert task.completed == [] and task.failed_statements == []

    def test_think_is_a_noop_while_batches_are_pending(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))
        pending = task.pending
        assert agent.think(task).pending is pending
        assert agent._llm_engine.call_count == 1

    def test_limit_one_runs_one_statement_per_act(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT])
        task = agent.think(new_task(agent))
        task = agent.act(task)
        assert len(task.completed) == 1 and len(task.pending) == 3

    def test_independent_statements_share_a_batch_up_to_the_limit(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=2)
        task = agent.think(new_task(agent))
        assert [len(b) for b in task.pending] == [2, 1, 1]
        task = agent.act(task)
        assert len(task.completed) == 2 and len(task.pending) == 2
        task = agent.act(task)
        assert len(task.completed) == 3 and len(task.pending) == 1

    def test_unlimited_concurrency_takes_every_independent_statement(self) -> None:
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 3 and sources(task.pending) == [["__result__ = [a, b, c]"]]
        agent = make_planact_agent([self.INDEPENDENT], statement_concurrency_limit=None)
        assert agent.invoke({"prompt": "run"}).result == [2, 4, 6]

    def test_same_target_statements_run_sequentially(self) -> None:
        plan = "x = add(1, 1)\nx = add(x, 5)\n__result__ = x"
        agent = make_planact_agent([plan], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1
        agent = make_planact_agent([plan], statement_concurrency_limit=None)
        assert agent.invoke({"prompt": "run"}).result == 7

    def test_write_after_write_without_a_read_still_splits(self) -> None:
        agent = make_planact_agent(["x = add(1, 1)\nx = add(2, 2)"], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1 and len(task.pending) == 1

    def test_dependent_statement_waits_for_its_input(self) -> None:
        plan = "a = add(1, 1)\nb = add(a, 1)\n__result__ = b"
        agent = make_planact_agent([plan], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.completed) == 1
        agent = make_planact_agent([plan], statement_concurrency_limit=None)
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_packing_is_contiguous_in_source_order(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\nc = add(b, 1)\nd = add(9, 9)"],
            statement_concurrency_limit=None,
        )
        task = agent.think(new_task(agent))
        assert sources(task.pending) == [
            ["a = add(1, 1)"], ["b = add(a, 1)"], ["c = add(b, 1)", "d = add(9, 9)"],
        ]

    def test_bare_call_is_an_ordinary_statement(self) -> None:
        seen: list[str] = []

        def note(text: str) -> None:
            seen.append(text)

        agent = make_planact_agent(
            ["a = add(1, 1)\nnote('mid')\nb = add(2, 2)"], statement_concurrency_limit=None,
        )
        agent.sandbox.register_tool(note)
        task = agent.think(new_task(agent))
        assert len(task.pending) == 1 and len(task.pending[0]) == 3
        task = agent.act(task)
        assert task.complete and len(task.completed) == 3 and seen == ["mid"]

    def test_a_return_runs_alone_and_last(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"], statement_concurrency_limit=None)
        task = agent.act(agent.think(new_task(agent)))
        assert task.complete is False and sources(task.pending) == [["__result__ = a"]]
        task = agent.act(task)
        assert task.complete and task.generated_response == 2

    def test_return_finishes_the_run_with_its_value(self) -> None:
        agent = make_planact_agent(["__result__ = 3"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.complete and task.generated_response == 3 and task.pending == []

    def test_async_tool_calls_in_one_batch_overlap_in_time(self) -> None:
        barrier = threading.Barrier(2, timeout=5)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(
            ["a = meet('x')\nb = meet('y')\n__result__ = [a, b]"], statement_concurrency_limit=None,
        )
        agent.sandbox.register_tool(meet)
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result == ["x", "y"]

    def test_limit_one_never_overlaps(self) -> None:
        barrier = threading.Barrier(2, timeout=0.3)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(["a = meet('x')\nb = meet('y')"], statement_concurrency_limit=1)
        agent.sandbox.register_tool(meet)
        with pytest.raises(Exception):
            asyncio.run(agent.async_invoke({"prompt": "run"}))

    def test_sync_act_overlaps_a_batch_when_the_limit_allows(self) -> None:
        barrier = threading.Barrier(2, timeout=5)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(
            ["a = meet('x')\nb = meet('y')\n__result__ = [a, b]"], statement_concurrency_limit=None,
        )
        agent.sandbox.register_tool(meet)
        assert agent.invoke({"prompt": "run"}).result == ["x", "y"]

    def test_sync_limit_one_never_overlaps(self) -> None:
        barrier = threading.Barrier(2, timeout=0.3)

        def meet(tag: str) -> str:
            barrier.wait()
            return tag

        agent = make_planact_agent(["a = meet('x')\nb = meet('y')"], statement_concurrency_limit=1)
        agent.sandbox.register_tool(meet)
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

    def test_a_batch_commits_before_the_next_batch_runs(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a, 1)\n__result__ = b"])
        task = agent.think(new_task(agent))
        task = agent.act(task)
        assert task.context["a"].value == 2 and "b" not in task.context
        task = agent.act(task)
        assert task.context["b"].value == 3

    def test_an_alias_mutated_in_a_later_round_leaves_the_readonly_original_alone(self) -> None:
        agent = make_planact_agent(
            ["y = b[0]\nz = fail_tool()", "y.append(5)\n__result__ = y"], replanning_limit=1,
        )
        original = [[1]]
        agent.get_conversation().remember("b", original, "kept", readonly=True)

        assert agent.invoke({"prompt": "run"}).result == [1, 5]
        assert agent.get_conversation().context["b"].value is original
        assert original == [[1]]

    def test_hoisted_values_never_reach_the_context(self) -> None:
        agent = make_planact_agent(["x = add(multiply(2, 3), 4)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["x"].value == 10
        assert not [n for n in task.context if n.startswith("_SUB_")]
        assert len(task.completed[0].steps) == 2

    def test_bare_call_results_are_not_auto_named(self) -> None:
        agent = make_planact_agent(["add(1, 2)\n__result__ = 1"])
        task = agent.act(agent.think(new_task(agent)))
        assert not [n for n in task.context if n.startswith("__r")]

    def test_readonly_variable_resolves(self) -> None:
        agent = make_planact_agent(["a = add(limit, 1)\n__result__ = a"])
        agent.get_conversation().remember("limit", 10, readonly=True)
        assert agent.invoke({"prompt": "run"}).result == 11

    def test_writable_variable_updated_and_persisted(self) -> None:
        agent = make_planact_agent(
            ["total = add(total, 2)\n__result__ = total"], record_enabled=True, context_map=["total"]
        )
        agent.get_conversation().remember("total", 10, "Running total")
        assert agent.invoke({"prompt": "run"}).result == 12
        variable = agent.get_conversation().context["total"]
        assert variable.value == 12 and variable.description == "Running total"

    def test_assignment_to_a_readonly_variable_is_regenerated(self) -> None:
        agent = make_planact_agent(
            ["limit = add(1, 1)\n__result__ = limit", "a = add(1, 1)\n__result__ = a"], regeneration_limit=1,
        )
        agent.get_conversation().remember("limit", 10, readonly=True)
        assert agent.invoke({"prompt": "run"}).result == 2
        assert agent._llm_engine.call_count == 2

    def test_undeclared_new_name_is_not_persisted(self) -> None:
        agent = make_planact_agent(["scratch = add(2, 3)\n__result__ = scratch"], record_enabled=True)
        assert agent.invoke({"prompt": "run"}).result == 5
        assert agent.get_conversation().context == {}

    def test_prior_turn_result_resolves_by_task_result_name(self) -> None:
        agent = make_planact_agent(["__result__ = 42", "__result__ = task_result_0"], record_enabled=True)
        agent.invoke({"prompt": "first"})
        assert agent.invoke({"prompt": "second"}).result == 42

    def test_a_partly_failed_batch_keeps_its_successes_bound(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()", "__result__ = a"],
            statement_concurrency_limit=None, replanning_limit=1,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert task.round_failures and task.context["a"].value == 2 and "b" not in task.context


# --------------------------------------------------------------------------- #
# Generation retry
# --------------------------------------------------------------------------- #
class TestPlanActGenerationRetry:
    @pytest.mark.parametrize(
        "bad",
        [
            "for i in range(3): pass",  # parse error
            "x = nope(1)\n__result__ = x",  # unknown tool
            "x = add(missing, 1)\n__result__ = x",  # undefined name
            "x = add(1, 2, 3)\n__result__ = x",  # binding mismatch
        ],
    )
    def test_invalid_plan_regenerates_then_succeeds(self, bad: str) -> None:
        agent = make_planact_agent([bad, "__result__ = 7"])
        assert agent.invoke({"prompt": "run"}).result == 7
        assert agent._llm_engine.call_count == 2

    def test_regeneration_feedback_reaches_the_next_prompt(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "__result__ = 1"])
        agent.invoke({"prompt": "run"})
        messages = agent._llm_engine.calls[1]
        assert messages[-2] == {"role": "assistant", "content": "x = nope(1)"}
        assert "Your plan could not be used" in messages[-1]["content"]

    def test_a_rejected_draft_appends_exactly_one_feedback_pair_to_the_task_messages(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "y = nope(2)", "__result__ = 1"])
        task = new_task(agent)
        agent._llm_engine.invoke({"messages": agent.render_task(task)})  # build the frame
        frame = list(task.task_messages)

        agent._reject_draft(task, "x = nope(1)", "1. unknown tool", 0)

        assert task.task_messages[: len(frame)] == frame
        assert task.task_messages[len(frame):] == [
            {"role": "assistant", "content": "x = nope(1)"},
            {"role": "user", "content": (
                "Your plan could not be used:\n\n1. unknown tool\n\n"
                "Produce a corrected plan."
            )},
        ]
        assert task.regenerations_used == 1

    def test_the_engine_sees_the_accumulated_feedback_pairs(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "y = nope(2)", "__result__ = 1"])
        agent.invoke({"prompt": "run"})
        first, second, third = agent._llm_engine.calls
        assert len(second) == len(first) + 2
        assert len(third) == len(first) + 4
        assert third[: len(second)] == second
        assert third[-4]["content"] == "x = nope(1)" and third[-2]["content"] == "y = nope(2)"

    def test_regeneration_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["x = nope(1)"] * 3, regeneration_limit=1)
        with pytest.raises(RegenerationBudgetError, match="failed after 1 regeneration") as caught:
            agent.invoke({"prompt": "run"})
        assert caught.value.limit == 1

    def test_async_regeneration(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "__result__ = 3"])
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result == 3

    def test_async_regeneration_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["x = nope(1)"] * 3, regeneration_limit=1)
        with pytest.raises(RegenerationBudgetError, match="failed after 1 regeneration"):
            asyncio.run(agent.async_invoke({"prompt": "run"}))

    def test_regenerations_are_counted_on_the_task(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "__result__ = 1"])
        task = agent.think(new_task(agent))
        assert task.regenerations_used == 1

    def test_regeneration_budget_restarts_each_round_and_the_run_total_accumulates(self) -> None:
        agent = make_planact_agent(
            ["x = nope(1)", "a = fail_tool()", "x = nope(1)", "__result__ = 1"],
            regeneration_limit=1, replanning_limit=1, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 1
        assert agent.get_conversation().records[-1].regenerations_used == 2

    def test_round_failures_survive_an_invalid_repair_draft(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "x = nope(1)", "__result__ = 1"], replanning_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "# THIS ROUND:" in steps_block(agent, 1)
        assert "# THIS ROUND:" in steps_block(agent, 2)

    def test_think_clears_round_failures_after_an_accepted_plan(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.round_failures) == 1
        task = agent.think(task)
        assert task.round_failures == [] and task.task_messages == []
        assert sources(task.pending) == [["__result__ = 1"]]

    def test_each_regeneration_adds_an_llm_record(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "__result__ = 1"], record_enabled=True)
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert len(record.llm_records) == 2 and record.regenerations_used == 1


# --------------------------------------------------------------------------- #
# Failure and repair
# --------------------------------------------------------------------------- #
class TestPlanActFailureAndRepair:
    def test_failed_statement_is_recorded_with_its_ran_steps(self) -> None:
        agent = make_planact_agent(
            ["x = add(multiply(2, 3), fail_tool())\n__result__ = x", "__result__ = 1"],
            replanning_limit=1, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 1
        record = agent.get_conversation().records[-1]
        failed = record.failed_statements[0]
        assert failed.status == "failed"
        assert [s.status for s in failed.steps] == ["ran", "failed", "not_run"]
        assert failed.steps[0].value == 6

    def test_the_batch_finishes_and_the_rest_of_the_plan_is_dropped(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\nc = add(2, 2)\n__result__ = c", "__result__ = 1"],
            statement_concurrency_limit=2, replanning_limit=1,
        )
        task = agent.act(agent.think(new_task(agent)))

        assert [s.source for s in task.completed] == ["b = add(1, 1)"]
        assert [s.source for s in task.failed_statements] == ["a = fail_tool()"]
        assert [s.source for s in task.round_failures] == ["a = fail_tool()"]
        assert task.pending == []
        assert task.repair_rounds_used == 1

    def test_repair_block_shows_completed_and_this_rounds_failures_only(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\nc = add(a, 1)\n__result__ = c", "__result__ = 9"],
            replanning_limit=1,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 1)

        assert block.count("# WORK COMPLETED SO FAR:\na = add(1, 1)\n\n# THIS ROUND:\n") == 1
        this_round = block.split("# THIS ROUND:\n")[1]
        assert this_round.startswith("b = fail_tool()  # FAILED:")
        assert "NOT RUN" not in block
        assert "c = add(a, 1)" not in block and "__result__ = c" not in block

    def test_a_sandbox_refusal_failure_note_carries_the_refusal_suffix(self) -> None:
        agent = make_planact_agent(["r = n.strip()", "__result__ = 1"], replanning_limit=1)
        agent.get_conversation().remember("n", 1)
        agent.invoke({"prompt": "run"})

        assert SANDBOX_REFUSAL in steps_block(agent, 1)

    def test_repair_block_with_nothing_completed(self) -> None:
        agent = make_planact_agent(["b = fail_tool()", "__result__ = 1"], replanning_limit=1)
        agent.invoke({"prompt": "run"})
        assert "(nothing completed yet)" in steps_block(agent, 1)

    def test_the_repair_plan_covers_the_rest(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = b", "b = add(a, 5)\n__result__ = b"],
            replanning_limit=1,
        )
        assert agent.invoke({"prompt": "run"}).result == 7

    def test_the_recorded_run_has_only_ran_and_failed_statements(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\n__result__ = b", "__result__ = 4"],
            replanning_limit=1, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert [s.source for s in record.failed_statements] == ["a = fail_tool()"]
        assert [s.source for s in record.statements] == ["__result__ = 4"]
        assert all(s.status != "not_run" for s in (*record.statements, *record.failed_statements))

    def test_a_second_failure_shows_only_its_own_round(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()", "__result__ = 1"], replanning_limit=2,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 2)
        assert "b = fail_tool()  # FAILED" in block and "a = fail_tool()" not in block

    def test_resolution_failure_behaves_like_a_tool_failure_and_counts_a_call(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a['k'], 1)\n__result__ = b", "__result__ = 1"],
            replanning_limit=1, tool_calls_limit=5,
        )
        task = agent.act(agent.think(new_task(agent)))
        task = agent.act(task)
        assert task.round_failures
        assert [s.source for s in task.failed_statements] == ["b = add(a['k'], 1)"]
        assert task.failed_statements[0].steps[0].status == "failed"
        assert task.tool_calls_used == 2

    def test_default_budget_raises_a_replanning_budget_error_chained_from_the_tool_failure(self) -> None:
        agent = make_planact_agent(["x = fail_tool()"])
        task = agent.think(new_task(agent))
        with pytest.raises(ReplanningBudgetError, match=r"failed after 0 replan\(s\)") as info:
            agent.act(task)
        assert isinstance(info.value.__cause__, ToolInvocationError)
        assert info.value.limit == 0
        assert len(task.failed_statements) == 1

    def test_a_non_tool_error_is_the_cause_of_the_replanning_budget_error(self) -> None:
        agent = make_planact_agent(["x = add(a['k'], 1)", "__result__ = 1"])
        agent.get_conversation().remember("a", 1)
        task = agent.think(new_task(agent))
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as info:
            agent.act(task)
        assert not isinstance(info.value, ToolInvocationError)
        assert info.value.__cause__ is not None

    def test_two_failures_in_one_batch_raise_one_replanning_budget_error(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = fail_tool()"], statement_concurrency_limit=2,
        )
        task = agent.think(new_task(agent))
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as info:
            agent.act(task)
        assert isinstance(info.value.__cause__, ToolInvocationError)
        assert len(task.failed_statements) == 2

    def test_repair_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "b = fail_tool()"], replanning_limit=1)
        with pytest.raises(ReplanningBudgetError, match="failed after 1 replan") as info:
            agent.invoke({"prompt": "run"})
        assert info.value.limit == 1
        assert isinstance(info.value.__cause__, ToolInvocationError)
        assert agent._llm_engine.call_count == 2

    def test_replanning_limit_zero_raises_on_the_first_failure(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"], replanning_limit=0)
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as info:
            agent.invoke({"prompt": "run"})
        assert isinstance(info.value.__cause__, ToolInvocationError)
        assert agent._llm_engine.call_count == 1

    def test_repair_rounds_are_counted_in_the_record_and_result(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()", "__result__ = 1"],
            replanning_limit=2, record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        assert result.repair_rounds_used == 2
        assert agent.get_conversation().records[-1].repair_rounds_used == 2

    def test_statement_ordinals_run_across_completed_and_failed(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = 0", "__result__ = 1"],
            replanning_limit=1, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        ordered = sorted((*record.statements, *record.failed_statements), key=lambda s: s.ordinal)
        assert [s.ordinal for s in ordered] == [0, 1, 2]
        assert [s.source for s in ordered] == ["a = add(1, 1)", "b = fail_tool()", "__result__ = 1"]

    def test_async_repair_matches(self) -> None:
        agent = make_planact_agent(["a = fail_tool()\n__result__ = 0", "__result__ = 1"], replanning_limit=1)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert result.result == 1 and result.repair_rounds_used == 1

    def test_async_failure_raises(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"])
        with pytest.raises(ReplanningBudgetError) as info:
            asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert isinstance(info.value.__cause__, ToolInvocationError)

    def test_sync_and_async_act_reach_the_same_outcome(self) -> None:
        plan = "a = add(1, 1)\nb = add(a, 1)\n__result__ = b"
        sync_agent = make_planact_agent([plan])
        sync_task = sync_agent.think(new_task(sync_agent))
        async_agent = make_planact_agent([plan])
        async_task = async_agent.think(new_task(async_agent))
        while not sync_task.complete:
            sync_task = sync_agent.act(sync_task)
            async_task = asyncio.run(async_agent.async_act(async_task))
            assert sync_task.complete == async_task.complete
            assert sync_task.context["a"].value == async_task.context["a"].value
        assert sync_task.generated_response == async_task.generated_response == 3

    def test_sync_act_runs_natively_on_the_callers_thread(self) -> None:
        seen: list[int] = []

        def where() -> int:
            seen.append(threading.get_ident())
            return 1

        agent = make_planact_agent(["w = where()\n__result__ = w"])
        agent.sandbox.register_tool(where)
        assert agent.invoke({"prompt": "run"}).result == 1
        assert seen == [threading.get_ident()]

    def test_a_batch_of_several_runs_on_distinct_worker_threads(self) -> None:
        seen: list[int] = []
        barrier = threading.Barrier(2, timeout=5)

        def where(tag: str) -> str:
            barrier.wait()  # both workers must be alive at once
            seen.append(threading.get_ident())
            return tag

        agent = make_planact_agent(
            ["a = where('x')\nb = where('y')\n__result__ = [a, b]"], statement_concurrency_limit=2,
        )
        agent.sandbox.register_tool(where)
        task = agent.think(new_task(agent))
        assert [len(b) for b in task.pending] == [2, 1]
        task = agent.act(task)

        assert len(set(seen)) == 2 and threading.get_ident() not in seen
        assert [s.target for s in task.completed] == ["a", "b"]

    def test_sync_batch_results_stay_in_batch_order(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(2, 2)\nc = add(3, 3)"], statement_concurrency_limit=3,
        )
        task = agent.act(agent.think(new_task(agent)))
        assert [s.target for s in task.completed] == ["a", "b", "c"]

    def test_a_sync_tool_and_an_async_tool_in_one_batch_both_run(self) -> None:
        async def slow_add(x: int, y: int) -> int:
            return x + y

        agent = make_planact_agent(
            ["a = add(1, 2)\nb = slow_add(3, 4)\n__result__ = [a, b]"], statement_concurrency_limit=2,
        )
        agent.sandbox.register_tool(slow_add)
        task = agent.think(new_task(agent))
        assert [len(b) for b in task.pending] == [2, 1]
        task = agent.act(task)

        assert (task.context["a"].value, task.context["b"].value) == (3, 7)
        again = make_planact_agent(
            ["a = add(1, 2)\nb = slow_add(3, 4)\n__result__ = [a, b]"], statement_concurrency_limit=2,
        )
        again.sandbox.register_tool(slow_add)
        assert again.invoke({"prompt": "run"}).result == [3, 7]

    def test_a_batch_of_one_runs_inline_even_with_a_high_limit(self) -> None:
        seen: list[int] = []

        def where() -> int:
            seen.append(threading.get_ident())
            return 1

        agent = make_planact_agent(["w = where()\n__result__ = w"], statement_concurrency_limit=4)
        agent.sandbox.register_tool(where)
        agent.invoke({"prompt": "run"})
        assert seen == [threading.get_ident()]

    def test_sync_and_async_runs_of_the_same_plan_agree(self) -> None:
        plan = "a = add(1, 1)\nb = fail_tool()\nc = add(2, 2)\n__result__ = 0"
        views = []
        for run_invoke in (
            lambda agent: agent.invoke({"prompt": "run"}),
            lambda agent: asyncio.run(agent.async_invoke({"prompt": "run"})),
        ):
            agent = make_planact_agent(
                [plan, "__result__ = 7"], statement_concurrency_limit=3, replanning_limit=1, record_enabled=True,
            )
            result = run_invoke(agent)
            record = agent.get_conversation().records[-1]
            views.append((
                result.result, [s.source for s in record.statements],
                [s.source for s in record.failed_statements], record.repair_rounds_used,
            ))
        assert views[0] == views[1]
        assert views[0][0] == 7 and views[0][2] == ["b = fail_tool()"]

    def test_every_statement_of_a_batch_runs_after_a_failure(self) -> None:
        plan = "a = fail_tool()\nb = add(1, 1)\nc = add(2, 2)"
        outcomes = []
        for run_act in (
            lambda agent, task: agent.act(task),
            lambda agent, task: asyncio.run(agent.async_act(task)),
        ):
            agent = make_planact_agent([plan], statement_concurrency_limit=None, replanning_limit=1)
            task = agent.think(new_task(agent))
            assert [len(b) for b in task.pending] == [3]
            task = run_act(agent, task)
            assert [s.target for s in task.failed_statements] == ["a"]
            assert [s.target for s in task.completed] == ["b", "c"]
            assert (task.context["b"].value, task.context["c"].value) == (2, 4)
            outcomes.append((
                [s.source for s in task.completed], [s.source for s in task.failed_statements],
                task.repair_rounds_used, task.pending,
            ))
        assert outcomes[0] == outcomes[1]

    def test_sync_failure_raises_chained_without_wrapping_the_loop(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"])
        with pytest.raises(ReplanningBudgetError) as info:
            agent.invoke({"prompt": "run"})
        assert isinstance(info.value.__cause__, ToolInvocationError)

    def test_act_returns_the_task_it_was_given(self) -> None:
        agent = make_planact_agent(["__result__ = 1"])
        task = agent.think(new_task(agent))
        assert agent.act(task) is task
        assert asyncio.run(agent.async_act(task)) is task

    def test_async_act_runs_a_batch_and_settles(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"])
        task = agent.think(new_task(agent))
        task = asyncio.run(agent.async_act(task))
        assert task.context["a"].value == 2 and not task.complete
        task = asyncio.run(agent.async_act(task))
        assert task.complete and task.generated_response == 2

    def test_async_think_matches_think(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "a = add(1, 1)\n__result__ = a"])
        task = asyncio.run(agent.async_think(new_task(agent)))
        assert sources(task.pending) == [["a = add(1, 1)"], ["__result__ = a"]]
        assert task.regenerations_used == 1 and task.round_failures == []

    def test_keyboard_interrupt_in_a_tool_propagates(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        agent = make_planact_agent(["interrupt()"], replanning_limit=1)
        agent.sandbox.register_tool(interrupt)
        with pytest.raises(KeyboardInterrupt):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Budget: tool calls only
# --------------------------------------------------------------------------- #
class TestPlanActBudget:
    def test_round_one_directive_states_the_limit(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"], tool_calls_limit=3)
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 0).rstrip().endswith("You may spend at most 3 tool calls in total.")

    def test_no_limit_means_no_budget_line(self) -> None:
        agent = make_planact_agent(["__result__ = 1"])
        agent.invoke({"prompt": "run"})
        assert "tool calls" not in last_user(agent, 0).lower().split("write a plan")[1]

    def test_repair_directive_states_the_remainder(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = 0", "__result__ = 1"],
            replanning_limit=1, tool_calls_limit=5,
        )
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 1).rstrip().endswith("Tool calls remaining: 3 of 5.")

    def test_repair_remainder_never_goes_below_zero(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "__result__ = 1"], replanning_limit=1, tool_calls_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "Tool calls remaining: 0 of 1." in last_user(agent, 1)

    def test_a_repair_plan_must_fit_what_remains(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = add(1, 1)", "__result__ = 1"], replanning_limit=1, tool_calls_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "makes 1 tool call(s), exceeding the 0 remaining" in last_user(agent, 2)

    def test_budget_overrun_is_checked_against_the_whole_plan(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\n__result__ = b", "a = add(1, 1)\n__result__ = a"],
            tool_calls_limit=1,
        )
        assert agent.invoke({"prompt": "run"}).result == 2
        assert "makes 2 tool call(s)" in last_user(agent, 1)

    def test_a_return_with_no_call_fits_a_zero_budget(self) -> None:
        agent = make_planact_agent(["__result__ = 5"], tool_calls_limit=0)
        assert agent.invoke({"prompt": "run"}).result == 5

    def test_a_pure_assignment_spends_nothing(self) -> None:
        agent = make_planact_agent(["y = 1 + 1\n__result__ = y"], tool_calls_limit=0)
        assert agent.invoke({"prompt": "run"}).result == 2
        assert agent._llm_engine.call_count == 1

    def test_builtin_and_method_calls_are_free(self) -> None:
        agent = make_planact_agent(
            ["n = len('abc')\nu = 'ab'.upper()\n__result__ = f'{n}{u}'"], tool_calls_limit=0,
        )
        result = agent.invoke({"prompt": "run"})
        assert result.result == "3AB"
        assert result.usage_report.total_dispatched == 0

    def test_a_mixed_plan_counts_registered_tools_only(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 2)\nn = len('abc')\nu = 'ab'.upper()\n__result__ = a"], tool_calls_limit=1,
        )
        result = agent.invoke({"prompt": "run"})
        assert result.result == 3
        assert [(r.tool_name, r.call_count) for r in result.usage_report.by_tool] == [("add", 1)]

    def test_trace_tool_calls_off_drops_the_report_but_not_the_budget(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\n__result__ = a"], tool_calls_limit=1, trace_tool_calls=False)
        assert agent.invoke({"prompt": "run"}).usage_report is None
        agent = make_planact_agent(["x = add(multiply(2, 3), 4)", "__result__ = 1"], tool_calls_limit=1, trace_tool_calls=False)
        agent.invoke({"prompt": "run"})
        assert "makes 2 tool call(s)" in last_user(agent, 1)

    def test_nested_calls_each_count(self) -> None:
        agent = make_planact_agent(
            ["x = add(multiply(2, 3), 4)", "__result__ = 1"], tool_calls_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "makes 2 tool call(s)" in last_user(agent, 1)

    def test_calls_used_counts_a_failed_call(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1, tool_calls_limit=2)
        task = agent.act(agent.think(new_task(agent)))
        assert task.tool_calls_used == 1

    def test_the_budget_is_counted_across_rounds(self) -> None:
        agent = make_planact_agent(
            [
                "a = add(1, 1)\nb = fail_tool()\n__result__ = 0",
                "c = add(a, 1)\nd = add(c, 1)\n__result__ = d",
                "c = add(a, 1)\n__result__ = c",
            ],
            replanning_limit=1, tool_calls_limit=3,
        )
        assert agent.invoke({"prompt": "run"}).result == 3
        assert "makes 2 tool call(s), exceeding the 1 remaining" in last_user(agent, 2)


# --------------------------------------------------------------------------- #
# Record and result
# --------------------------------------------------------------------------- #
class TestPlanActRecordAndResult:
    def test_successful_run_records_statements(self) -> None:
        agent = make_planact_agent(
            ["a = add(2, 3)\nb = add(a, 1)\n__result__ = b"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]

        assert result.result == 6
        assert [s.source for s in record.statements] == ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"]
        assert record.failed_statements == ()
        assert record.repair_rounds_used == 0
        assert [s.ordinal for s in record.statements] == [0, 1, 2]

    def test_batched_statements_are_recorded_in_ordinal_order(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(2, 2)\n__result__ = a"], statement_concurrency_limit=None, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert [s.ordinal for s in record.statements] == [0, 1, 2]

    def test_failed_run_usage_counts_the_failed_call(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1)
        result = agent.invoke({"prompt": "run"})
        assert result.failed_call_count == 1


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
            ["a = add(2, 3)\n__result__ = a"], post_invoke=shout, response_to_post="result",
        )
        assert agent.invoke({"prompt": "go"}).result == "5!"

    def test_response_to_post_selector_slices_the_response(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\n__result__ = pair"], post_invoke=second_item, response_to_post={1: "second"},
        )
        assert agent.invoke({"prompt": "go"}).result == "second=5"

    def test_only_a_mapped_target_persists(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\nother = 1\n__result__ = pair"], record_enabled=True, context_map=["pair"],
        )
        agent.invoke({"prompt": "go"})
        context = agent.get_conversation().context
        assert context["pair"].value == [4, 5]
        assert "other" not in context

    def test_async_post_invoke_routing(self) -> None:
        agent = make_planact_agent(
            ["pair = [4, 5]\n__result__ = pair"], post_invoke=second_item, response_to_post={1: "second"},
        )
        assert asyncio.run(agent.async_invoke({"prompt": "go"})).result == "second=5"


# --------------------------------------------------------------------------- #
# Lifecycle steps: _vet / _commit / _recover / _conclude
# --------------------------------------------------------------------------- #
class TestPlanActVet:
    def test_a_value_error_from_the_parser_is_feedback_and_other_errors_propagate(self, monkeypatch) -> None:
        agent = make_planact_agent([])
        monkeypatch.setattr("atomic_agentic.agents.planact.parse_generation", lambda *a, **k: (_ for _ in ()).throw(ValueError("rejected")))
        assert agent._vet("anything", new_task(agent)) == "rejected"
        monkeypatch.setattr("atomic_agentic.agents.planact.parse_generation", lambda *a, **k: (_ for _ in ()).throw(TypeError("bug")))
        with pytest.raises(TypeError, match="bug"):
            agent._vet("anything", new_task(agent))

    def test_parse_error_returns_the_error_text(self) -> None:
        agent = make_planact_agent([])
        outcome = agent._vet("x = (", new_task(agent))
        assert isinstance(outcome, str) and outcome

    def test_bad_reference_returns_numbered_issues(self) -> None:
        agent = make_planact_agent([])
        outcome = agent._vet("x = add(missing, 1)\ny = nope(1)", new_task(agent))
        assert isinstance(outcome, str)
        assert outcome.startswith("1. ")
        assert "\n2. " in outcome

    def test_writing_a_readonly_context_name_is_rejected(self) -> None:
        agent = make_planact_agent([])
        agent.get_conversation().remember("limit", 10, readonly=True)
        outcome = agent._vet("limit = 1", new_task(agent))
        assert isinstance(outcome, str) and "limit" in outcome

    def test_success_returns_statements_numbered_after_the_run_so_far(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        task.completed.extend(run(agent, "a = add(1, 2)"))
        agent._write_context(task, {"a": 3}, create=True)
        outcome = agent._vet("b = add(a, 1)\n__result__ = b", task)
        assert [s.ordinal for s in outcome] == [1, 2]

    def test_the_budget_counts_tool_calls_only(self) -> None:
        agent = make_planact_agent([], tool_calls_limit=1)
        task = new_task(agent)
        by_calls = agent._vet("a = add(1, 2)\nb = add(a, 1)", task)
        assert isinstance(by_calls, str) and "makes 2 tool call(s)" in by_calls
        assert [s.ordinal for s in agent._vet("a = 1\nb = 2", task)] == [0, 1]

    def test_the_budget_is_what_remains_after_the_calls_already_used(self) -> None:
        agent = make_planact_agent([], tool_calls_limit=2)
        task = new_task(agent)
        task.failed_statements.extend(run(agent, "x = fail_tool()"))
        outcome = agent._vet("a = add(1, 2)\nb = add(a, 1)", task)
        assert isinstance(outcome, str) and "exceeding the 1 remaining" in outcome

    def test_no_limit_means_no_budget_check(self) -> None:
        agent = make_planact_agent([])
        assert isinstance(agent._vet("a = add(1, 2)\nb = add(a, 1)", new_task(agent)), list)


class TestPlanActVetProfile:
    def test_a_method_allowed_on_onesandbox_does_not_reach_another_agent(self) -> None:
        agent, other = make_planact_agent([]), make_planact_agent([])
        source = "z = 'ab'.zfill(5)"

        assert isinstance(agent._vet(source, new_task(agent)), str)
        agent.sandbox.allow(None, accessors=["zfill"])

        assert isinstance(agent._vet(source, new_task(agent)), list)
        assert isinstance(other._vet(source, new_task(other)), str)


class TestPlanActCommit:
    def test_splits_done_from_failed_and_writes_once(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        results = run(agent, "a = add(1, 2)\nb = fail_tool()\nc = add(4, 1)")
        failed = agent._commit(task, results)
        assert [s.target for s in failed] == ["b"]
        assert [s.target for s in task.completed] == ["a", "c"]
        assert task.failed_statements == failed

    def test_a_partly_failed_batch_keeps_its_successes_bound(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        agent._commit(task, run(agent, "a = add(1, 2)\nb = fail_tool()"))
        assert task.context["a"].value == 3
        assert "b" not in task.context

    def test_a_statement_without_a_target_binds_nothing(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        before = set(task.context)
        failed = agent._commit(task, run(agent, "add(1, 2)"))
        assert failed == []
        assert len(task.completed) == 1
        assert set(task.context) == before


class TestPlanActRecover:
    def test_a_lone_tool_failure_raises_a_replanning_budget_error_chained_from_it(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        failed = agent._commit(task, run(agent, "b = fail_tool()"))
        error = failed[0].steps[0].error
        task.pending = [[failed[0]]]

        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as raised:
            agent._recover(task, failed)

        assert raised.value.__cause__ is error and isinstance(error, ToolInvocationError)
        assert task.round_failures == failed
        assert task.pending == []

    def test_several_failures_raise_one_error_chained_from_the_first(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        failed = agent._commit(task, run(agent, "a = fail_tool()\nb = fail_tool()"))
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as raised:
            agent._recover(task, failed)
        assert raised.value.limit == 0
        assert isinstance(raised.value.__cause__, ToolInvocationError)

    def test_a_repair_is_granted_while_the_budget_lasts(self) -> None:
        agent = make_planact_agent([], replanning_limit=1)
        task = new_task(agent)
        failed = agent._commit(task, run(agent, "b = fail_tool()"))
        task.pending = [[failed[0]]]
        agent._recover(task, failed)
        assert task.repair_rounds_used == 1
        assert task.round_failures == failed
        assert task.pending == []

    def test_the_budget_runs_out_after_the_granted_repairs(self) -> None:
        agent = make_planact_agent([], replanning_limit=2)
        task = new_task(agent)
        task.repair_rounds_used = 2
        failed = agent._commit(task, run(agent, "b = fail_tool()"))
        with pytest.raises(ReplanningBudgetError, match="failed after 2 replan") as raised:
            agent._recover(task, failed)
        assert raised.value.limit == 2


class TestPlanActConclude:
    def test_a_return_finishes_with_its_value(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        agent._conclude(task, run(agent, "__result__ = 5"))
        assert task.complete and task.generated_response == 5

    def test_a_return_reply_is_a_repairable_parse_error(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\nreturn a", "a = add(1, 2)\n__result__ = a"])
        assert agent.invoke({"prompt": "run"}).result == 3
        assert agent._llm_engine.call_count == 2
        assert "__result__ =" in agent._llm_engine.calls[1][-1]["content"]

    def test_the_result_assignment_is_never_written_to_the_context(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\n__result__ = a"])
        task = agent.act(agent.think(new_task(agent)))
        task = agent.act(task)
        assert task.complete and task.generated_response == 3
        assert "__result__" not in task.context

    def test_a_drained_plan_finishes_with_none(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        agent._conclude(task, run(agent, "a = add(1, 2)"))
        assert task.complete and task.generated_response is None

    def test_pending_batches_leave_the_task_running(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        task.pending = [run(agent, "b = add(1, 2)")]
        agent._conclude(task, run(agent, "a = add(1, 2)"))
        assert not task.complete
        assert len(task.pending) == 1


# --------------------------------------------------------------------------- #
# Mutation by reference and the restricted-grammar safety corpus
# --------------------------------------------------------------------------- #
class TestMutationAndSafety:
    def test_method_call_mutates_the_tasks_copy_and_record_saves_it(self) -> None:
        agent = make_planact_agent(
            [fenced("x = items.append(99)\n__result__ = items")], record_enabled=True, context_map=["items"]
        )
        agent.get_conversation().remember("items", [1, 2, 3])

        result = agent.invoke({"prompt": "mutate"})

        assert result.result == [1, 2, 3, 99]
        # record's sweep writes the mapped destinations back: an in-place change persists
        assert agent.get_conversation().context["items"].value == [1, 2, 3, 99]

    def test_without_recording_the_conversations_value_is_untouched(self) -> None:
        agent = make_planact_agent([fenced("x = items.append(99)\n__result__ = items")])
        agent.get_conversation().remember("items", [1, 2, 3])

        assert agent.invoke({"prompt": "mutate"}).result == [1, 2, 3, 99]
        assert agent.get_conversation().context["items"].value == [1, 2, 3]

    def test_mutation_persists_across_a_repair_round(self) -> None:
        agent = make_planact_agent(
            [fenced("x = items.append(99)\nb = fail_tool()\n__result__ = items"), fenced("__result__ = items")],
            replanning_limit=1,
        )
        agent.get_conversation().remember("items", [1, 2, 3])

        assert agent.invoke({"prompt": "mutate"}).result == [1, 2, 3, 99]

    def test_mutating_a_copy_of_a_task_result_leaves_it_unchanged(self) -> None:
        agent = make_planact_agent(
            [
                fenced("__result__ = [1, 2, 3]"),
                fenced("c = list(task_result_0)\nx = c.append(99)\n__result__ = c"),
                fenced("__result__ = task_result_0"),
            ],
            record_enabled=True,
        )

        first = agent.invoke({"prompt": "make a list"})
        second = agent.invoke({"prompt": "mutate it"})
        third = agent.invoke({"prompt": "check again"})

        assert (first.result, second.result, third.result) == ([1, 2, 3], [1, 2, 3, 99], [1, 2, 3])

    def test_attribute_call_on_a_context_variable(self) -> None:
        agent = make_planact_agent([fenced("__result__ = mydict.get('a')")])
        agent.get_conversation().remember("mydict", {"a": 1})

        assert agent.invoke({"prompt": "get a"}).result == 1

    def test_mutator_on_a_readonly_variable_runs_on_the_copy(self) -> None:
        agent = make_planact_agent([fenced("items.append(99)\n__result__ = items")])
        agent.get_conversation().remember("items", [1], readonly=True)

        assert agent.invoke({"prompt": "go"}).result == [1, 99]
        assert agent.get_conversation().context["items"].value == [1]

    def test_copying_a_readonly_variable_then_mutating_the_copy_works(self) -> None:
        agent = make_planact_agent([fenced("c = list(items)\nx = c.append(99)\n__result__ = c")])
        agent.get_conversation().remember("items", [1], readonly=True)

        assert agent.invoke({"prompt": "go"}).result == [1, 99]
        assert agent.get_conversation().context["items"].value == [1]

    def test_loader_escape_script_is_rejected_with_feedback(self) -> None:
        script = fenced(
            "l = __loader__()\nm = l.load_module('nt')\nout = m.system('echo hi')\n__result__ = out"
        )
        agent = make_planact_agent([script], regeneration_limit=0)

        with pytest.raises(RegenerationBudgetError, match="not in the currently available sandbox"):
            agent.invoke({"prompt": "go"})

    @pytest.mark.parametrize(
        "script, expected",
        [
            ("m = map(s.format, items)\n__result__ = list(m)", "not in the currently available sandbox"),
            ("r = sorted(items, key=s.format)\n__result__ = r", "not in the currently available sandbox"),
            ("t = type(x)\nm = t.mro()\n__result__ = m", "not in the currently available sandbox"),
            ("r = s.format(x)\n__result__ = r", "not in the currently available sandbox"),
            ('r = f"{x.__class__}"\n__result__ = r', "dunder"),
            ("r = getattr(x, 'y')\n__result__ = r", "not in the currently available sandbox"),
            ("r = vars(x)\n__result__ = r", "not in the currently available sandbox"),
            ("r = globals()\n__result__ = r", "not in the currently available sandbox"),
            ("r = x.__class__.__bases__\n__result__ = r", "dunder"),
            ("r = open('f')\n__result__ = r", "not in the currently available sandbox"),
        ],
    )
    def test_adversarial_corpus_is_rejected(self, script: str, expected: str) -> None:
        agent = make_planact_agent([fenced(script)], regeneration_limit=0)
        agent.get_conversation().remember("s", "{0.__globals__}")
        agent.get_conversation().remember("x", 1)
        agent.get_conversation().remember("items", [1])

        with pytest.raises(RegenerationBudgetError, match=expected):
            agent.invoke({"prompt": "go"})
