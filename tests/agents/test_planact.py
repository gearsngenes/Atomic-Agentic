"""PlanActAgent on ``Sandbox.run``: one generated plan, vetted as a whole, split
into statements by ``ast`` and run one statement at a time.

Scripted replies are plain Python text; ``FakeLLMEngine`` returns them as the
engine result. The tools come from ``conftest.register_math_tools``:
``add(x, y)``, ``multiply(x, y)``, ``join_text(prefix, value)`` and
``fail_tool()``. ``make_planact_agent`` uses the class defaults (no repair
rounds, no statement cap) unless a test overrides them.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.constants.prompts import (
    NOTHING_COMPLETED,
    ONESHOT_PLANNER_PROMPT,
    PLAN_COMPLETED_HEADING,
    PLAN_DIRECTIVE,
    PLAN_REPAIR_DIRECTIVE,
    PLAN_ROUND_HEADING,
    SANDBOX_REFUSAL,
)
from atomic_agentic.exceptions import (
    RegenerationBudgetError,
    ReplanningBudgetError,
)
from atomic_agentic.models.agents.records import PlanActAgentRecord
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.models.agents.tasks import PlanActTask
from atomic_agentic.models.results.agents import PlanActAgentResult

from .conftest import FakeLLMEngine, fenced, make_planact_agent, new_task, second_item, shout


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
        assert agent.statements_limit is None
        assert agent.regeneration_limit == 5
        assert agent.replanning_limit == 0
        assert PlanActAgent.TOOL_INSTRUCTIONS is ONESHOT_PLANNER_PROMPT

    @pytest.mark.parametrize(
        "removed",
        [
            {"fail_fast": True}, {"tool_calls_limit": 3}, {"statement_concurrency_limit": 2},
            {"constants": [1]}, {"tool_instructions": "x"}, {"tool_concurrency_limit": 1},
        ],
    )
    def test_removed_constructor_arguments_raise_type_error(self, removed: dict[str, Any]) -> None:
        with pytest.raises(TypeError):
            PlanActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]), **removed)

    def test_the_removed_knobs_are_not_attributes(self) -> None:
        agent = make_planact_agent([])
        assert not hasattr(agent, "tool_calls_limit")
        assert not hasattr(agent, "statement_concurrency_limit")

    @pytest.mark.parametrize("value", [None, 1, 5])
    def test_statements_limit_accepts_none_and_positive_int(self, value: int | None) -> None:
        assert make_planact_agent([], statements_limit=value).statements_limit == value

    @pytest.mark.parametrize(
        ("value", "error"),
        [(0, ValueError), (-1, ValueError), ("1", TypeError), (1.5, TypeError), (True, TypeError)],
    )
    def test_statements_limit_rejects_bad_values(self, value: Any, error: type[Exception]) -> None:
        with pytest.raises(error, match="statements_limit"):
            make_planact_agent([], statements_limit=value)

    def test_statements_limit_setter_validates_after_construction(self) -> None:
        agent = make_planact_agent([], statements_limit=2)
        agent.statements_limit = 4
        assert agent.statements_limit == 4
        agent.statements_limit = None
        assert agent.statements_limit is None
        with pytest.raises(ValueError, match="statements_limit"):
            agent.statements_limit = 0

    def test_limits_forwarded(self) -> None:
        agent = make_planact_agent([], statements_limit=3, regeneration_limit=2)
        assert agent.statements_limit == 3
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

    def test_to_config_carries_the_knobs(self) -> None:
        d = make_planact_agent([], statements_limit=4, replanning_limit=3).to_config()
        assert d["statements_limit"] == 4
        assert d["replanning_limit"] == 3
        for gone in ("fail_fast", "tool_calls_limit", "statement_concurrency_limit"):
            assert gone not in d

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

    def test_bare_return_gives_none(self) -> None:
        assert make_planact_agent(["__result__ = None"]).invoke({"prompt": "run"}).result is None

    def test_result_class(self) -> None:
        result = make_planact_agent([self.PLAN]).invoke({"prompt": "run"})
        assert isinstance(result, PlanActAgentResult)
        assert result.repair_rounds_used == 0


# --------------------------------------------------------------------------- #
# The plan: whole-plan vet, split into pending sources, one attempt per statement
# --------------------------------------------------------------------------- #
class TestPlanActPlanAndSplit:
    def test_an_accepted_plan_splits_into_pending_sources(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a,\n    1)\n__result__ = b"])
        task = agent.think(new_task(agent))
        assert task.pending == ["a = add(1, 1)", "b = add(a,\n    1)", "__result__ = b"]
        assert task.attempts == [] and not task.complete

    def test_bare_string_notes_are_dropped_from_the_split(self) -> None:
        agent = make_planact_agent(['"first I add"\na = add(1, 1)\n"then I return"\n__result__ = a'])
        task = agent.think(new_task(agent))
        assert task.pending == ["a = add(1, 1)", "__result__ = a"]

    def test_the_fence_is_stripped_before_the_split(self) -> None:
        agent = make_planact_agent([fenced("a = add(1, 1)\n__result__ = a")])
        assert agent.think(new_task(agent)).pending == ["a = add(1, 1)", "__result__ = a"]

    def test_names_bound_earlier_in_the_plan_count_as_bound_at_vet(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a, 1)"])
        task = agent.think(new_task(agent))
        assert task.regenerations_used == 0 and len(task.pending) == 2

    def test_think_is_a_no_op_while_statements_are_pending(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a, 1)"])
        task = agent.think(new_task(agent))
        again = agent.think(task)
        assert again is task and agent._llm_engine.call_count == 1

    def test_think_clears_the_task_messages(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "a = add(1, 1)"])
        task = agent.think(new_task(agent))
        assert task.task_messages == [] and task.regenerations_used == 1

    @pytest.mark.parametrize("reply", ["", fenced(""), "# only a comment", '"only a note"'])
    def test_a_plan_with_no_statement_is_rejected_and_regenerated(self, reply: str) -> None:
        agent = make_planact_agent([reply, "__result__ = 4"])
        assert agent.invoke({"prompt": "run"}).result == 4
        assert agent._llm_engine.call_count == 2
        assert "no statement found" in last_user(agent, 1)

    def test_an_empty_plan_with_no_regeneration_left_raises(self) -> None:
        agent = make_planact_agent([fenced("")], regeneration_limit=0)
        with pytest.raises(RegenerationBudgetError, match="no statement found"):
            agent.invoke({"prompt": "run"})

    def test_async_think_matches_think(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "a = add(1, 1)\n__result__ = a"])
        task = asyncio.run(agent.async_think(new_task(agent)))
        assert task.pending == ["a = add(1, 1)", "__result__ = a"]
        assert task.regenerations_used == 1 and task.task_messages == []


class TestPlanActRun:
    def test_each_act_runs_exactly_one_statement_and_files_one_attempt(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a, 1)\n__result__ = b"])
        task = agent.think(new_task(agent))

        task = agent.act(task)
        assert [x.source for x in task.attempts] == ["a = add(1, 1)"]
        assert task.pending == ["b = add(a, 1)", "__result__ = b"] and not task.complete

        task = agent.act(task)
        assert [x.source for x in task.attempts] == ["a = add(1, 1)", "b = add(a, 1)"]

        task = agent.act(task)
        assert len(task.attempts) == 3 and task.complete and task.generated_response == 3
        assert all(x.error is None for x in task.attempts)

    def test_later_statements_see_what_earlier_ones_bound(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = add(a, 1)\n__result__ = b"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["a"].value == 2 and "b" not in task.context
        task = agent.act(task)
        assert task.context["b"].value == 3

    def test_a_result_statement_stops_the_plan_and_drops_the_rest(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a\nb = add(2, 2)"], record_enabled=True)
        result = agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert result.result == 2
        assert [x.source for x in record.attempts] == ["a = add(1, 1)", "__result__ = a"]

    def test_a_drained_plan_without_a_result_finishes_with_none(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.complete and task.generated_response is None

    def test_the_result_assignment_is_never_written_to_the_context(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\n__result__ = a"])
        task = agent.act(agent.act(agent.think(new_task(agent))))
        assert task.complete and task.generated_response == 3
        assert "__result__" not in task.context

    def test_a_bare_call_runs_and_its_value_is_discarded(self) -> None:
        agent = make_planact_agent(["add(1, 2)\n__result__ = 1"])
        task = agent.act(agent.think(new_task(agent)))
        assert [x.source for x in task.attempts] == ["add(1, 2)"]
        assert not task.context

    def test_calls_are_traced_on_the_attempts(self) -> None:
        agent = make_planact_agent(["x = add(multiply(2, 3), 4)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["x"].value == 10
        assert sorted(c.tool for c in task.attempts[0].calls) == ["add", "multiply"]

    def test_act_returns_the_task_it_was_given(self) -> None:
        agent = make_planact_agent(["__result__ = 1"])
        task = agent.think(new_task(agent))
        assert agent.act(task) is task

    def test_async_act_runs_one_statement_and_settles(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"])
        task = agent.think(new_task(agent))
        task = asyncio.run(agent.async_act(task))
        assert task.context["a"].value == 2 and not task.complete
        task = asyncio.run(agent.async_act(task))
        assert task.complete and task.generated_response == 2

    def test_sync_act_runs_on_the_callers_thread(self) -> None:
        seen: list[int] = []

        def where() -> int:
            seen.append(threading.get_ident())
            return 1

        agent = make_planact_agent(["w = where()\n__result__ = w"])
        agent.sandbox.register_tool(where)
        assert agent.invoke({"prompt": "run"}).result == 1
        assert seen == [threading.get_ident()]

    def test_async_act_runs_in_a_worker_thread(self) -> None:
        seen: list[int] = []

        def where() -> int:
            seen.append(threading.get_ident())
            return 1

        agent = make_planact_agent(["w = where()\n__result__ = w"])
        agent.sandbox.register_tool(where)
        assert asyncio.run(agent.async_invoke({"prompt": "run"})).result == 1
        assert len(seen) == 1 and seen[0] != threading.get_ident()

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
            assert sync_task.pending == async_task.pending
            assert [x.source for x in sync_task.attempts] == [x.source for x in async_task.attempts]
        assert sync_task.generated_response == async_task.generated_response == 3

    def test_keyboard_interrupt_in_a_tool_propagates(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        agent = make_planact_agent(["interrupt()"], replanning_limit=1)
        agent.sandbox.register_tool(interrupt)
        with pytest.raises(KeyboardInterrupt):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #
class TestPlanActContext:
    def test_an_alias_mutated_in_a_later_round_leaves_the_readonly_original_alone(self) -> None:
        agent = make_planact_agent(
            ["y = b[0]\nz = fail_tool()", "y.append(5)\n__result__ = y"], replanning_limit=1,
        )
        original = [[1]]
        agent.get_conversation().remember("b", original, "kept", readonly=True)

        assert agent.invoke({"prompt": "run"}).result == [1, 5]
        assert agent.get_conversation().context["b"].value is original
        assert original == [[1]]

    def test_a_nested_call_binds_only_its_target(self) -> None:
        agent = make_planact_agent(["x = add(multiply(2, 3), 4)"])
        task = agent.act(agent.think(new_task(agent)))
        assert task.context["x"].value == 10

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

    def test_a_failed_statement_keeps_the_earlier_successes_bound(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\nb = fail_tool()", "__result__ = a"], replanning_limit=1)
        task = agent.act(agent.act(agent.think(new_task(agent))))
        assert task.last_failure is not None
        assert task.context["a"].value == 2 and "b" not in task.context


# --------------------------------------------------------------------------- #
# Generation retry
# --------------------------------------------------------------------------- #
class TestPlanActGenerationRetry:
    @pytest.mark.parametrize(
        "bad",
        [
            "for i in range(3): pass",  # statement grammar
            "x = (",  # syntax error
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

    def test_regeneration_budget_restarts_each_round_and_the_run_total_accumulates(self) -> None:
        agent = make_planact_agent(
            ["x = nope(1)", "a = fail_tool()", "x = nope(1)", "__result__ = 1"],
            regeneration_limit=1, replanning_limit=1, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 1
        assert agent.get_conversation().records[-1].regenerations_used == 2

    def test_the_failure_note_survives_an_invalid_repair_draft(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "x = nope(1)", "__result__ = 1"], replanning_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert PLAN_ROUND_HEADING in steps_block(agent, 1)
        assert PLAN_ROUND_HEADING in steps_block(agent, 2)

    def test_each_regeneration_adds_an_llm_record(self) -> None:
        agent = make_planact_agent(["x = nope(1)", "__result__ = 1"], record_enabled=True)
        agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]
        assert len(record.llm_records) == 2 and record.regenerations_used == 1


# --------------------------------------------------------------------------- #
# Failure and repair
# --------------------------------------------------------------------------- #
class TestPlanActFailureAndRepair:
    def test_a_failed_statement_is_filed_with_its_error_and_stops_the_plan(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()\nb = add(1, 1)\n__result__ = b", "__result__ = 1"], replanning_limit=1,
        )
        task = agent.act(agent.think(new_task(agent)))

        assert [x.source for x in task.attempts] == ["a = fail_tool()"]
        assert isinstance(task.attempts[0].error, RuntimeError)
        assert task.last_failure is task.attempts[0]
        assert task.pending == []
        assert task.repair_rounds_used == 1

    def test_the_failed_statement_and_the_completed_ones_are_recorded(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = 0", "__result__ = 1"],
            replanning_limit=1, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 1
        record = agent.get_conversation().records[-1]
        assert [x.source for x in record.attempts] == ["a = add(1, 1)", "b = fail_tool()", "__result__ = 1"]
        assert [x.error is not None for x in record.attempts] == [False, True, False]
        assert record.repair_rounds_used == 1

    def test_repair_block_shows_completed_sources_and_the_failure_only(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\nc = add(a, 1)\n__result__ = c", "__result__ = 9"],
            replanning_limit=1,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 1)

        assert f"{PLAN_COMPLETED_HEADING}\na = add(1, 1)\n\n{PLAN_ROUND_HEADING}\n" in block
        assert block.split(f"{PLAN_ROUND_HEADING}\n")[1].startswith("b = fail_tool()  # FAILED:")
        assert "c = add(a, 1)" not in block and "__result__ = c" not in block
        assert last_user(agent, 1).startswith(PLAN_REPAIR_DIRECTIVE)

    def test_the_first_round_directive_is_the_plan_directive(self) -> None:
        agent = make_planact_agent(["__result__ = 1"])
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 0).endswith(PLAN_DIRECTIVE)

    def test_a_sandbox_refusal_failure_note_carries_the_refusal_suffix(self) -> None:
        agent = make_planact_agent(["r = n.strip()", "__result__ = 1"], replanning_limit=1)
        agent.get_conversation().remember("n", 1)
        agent.invoke({"prompt": "run"})

        assert SANDBOX_REFUSAL in steps_block(agent, 1)

    def test_repair_block_with_nothing_completed(self) -> None:
        agent = make_planact_agent(["b = fail_tool()", "__result__ = 1"], replanning_limit=1)
        agent.invoke({"prompt": "run"})
        assert NOTHING_COMPLETED in steps_block(agent, 1)

    def test_the_repair_plan_is_vetted_over_the_completed_names_and_never_reruns_them(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = b", "b = add(a, 5)\n__result__ = b"],
            replanning_limit=1, record_enabled=True,
        )
        assert agent.invoke({"prompt": "run"}).result == 7
        record = agent.get_conversation().records[-1]
        assert [x.source for x in record.attempts].count("a = add(1, 1)") == 1
        assert record.regenerations_used == 0

    def test_a_repair_plan_naming_something_never_bound_is_rejected(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = add(a, 5)", "__result__ = 1"], replanning_limit=1,
        )
        agent.invoke({"prompt": "run"})
        assert "name 'a' is not defined" in last_user(agent, 2)

    def test_a_second_failure_shows_only_the_latest_one_with_everything_completed(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = add(1, 1)\nc = fail_tool()", "__result__ = 1"], replanning_limit=2,
        )
        agent.invoke({"prompt": "run"})
        block = steps_block(agent, 2)
        assert f"{PLAN_COMPLETED_HEADING}\nb = add(1, 1)\n" in block
        assert "c = fail_tool()  # FAILED" in block and "a = fail_tool()" not in block

    def test_a_resolution_failure_behaves_like_a_tool_failure(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a['k'], 1)\n__result__ = b", "__result__ = 1"], replanning_limit=1,
        )
        task = agent.act(agent.act(agent.think(new_task(agent))))
        assert [x.source for x in task.attempts] == ["a = add(1, 1)", "b = add(a['k'], 1)"]
        assert isinstance(task.attempts[1].error, TypeError)
        assert task.repair_rounds_used == 1

    def test_default_budget_raises_a_replanning_budget_error_chained_from_the_failure(self) -> None:
        agent = make_planact_agent(["x = fail_tool()"])
        task = agent.think(new_task(agent))
        with pytest.raises(ReplanningBudgetError, match=r"failed after 0 replan\(s\)") as info:
            agent.act(task)
        assert isinstance(info.value.__cause__, RuntimeError)
        assert info.value.__cause__ is task.attempts[0].error
        assert info.value.limit == 0
        assert task.pending == []

    def test_a_non_tool_error_is_the_cause_of_the_replanning_budget_error(self) -> None:
        agent = make_planact_agent(["x = add(a['k'], 1)", "__result__ = 1"])
        agent.get_conversation().remember("a", 1)
        task = agent.think(new_task(agent))
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as info:
            agent.act(task)
        assert isinstance(info.value.__cause__, TypeError)

    def test_repair_budget_exhausted_raises(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "b = fail_tool()"], replanning_limit=1)
        with pytest.raises(ReplanningBudgetError, match="failed after 1 replan") as info:
            agent.invoke({"prompt": "run"})
        assert info.value.limit == 1
        assert isinstance(info.value.__cause__, RuntimeError)
        assert agent._llm_engine.call_count == 2

    def test_replanning_limit_zero_raises_on_the_first_failure(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"], replanning_limit=0)
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as info:
            agent.invoke({"prompt": "run"})
        assert isinstance(info.value.__cause__, RuntimeError)
        assert agent._llm_engine.call_count == 1

    def test_no_statement_left_raises_even_with_repairs_available(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=3, statements_limit=1)
        with pytest.raises(ReplanningBudgetError, match=r"no statements left \(statements_limit=1\)") as info:
            agent.invoke({"prompt": "run"})
        assert info.value.limit == 1
        assert isinstance(info.value.__cause__, RuntimeError)
        assert agent._llm_engine.call_count == 1

    def test_repairs_spent_wins_the_message_when_both_causes_hold(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"], replanning_limit=0, statements_limit=1)
        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan"):
            agent.invoke({"prompt": "run"})

    def test_repair_rounds_are_counted_in_the_record_and_result(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "b = fail_tool()", "__result__ = 1"],
            replanning_limit=2, record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        assert result.repair_rounds_used == 2
        assert agent.get_conversation().records[-1].repair_rounds_used == 2

    def test_think_after_a_failure_plans_the_repair_and_clears_the_frame(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1)
        task = agent.act(agent.think(new_task(agent)))
        assert task.last_failure is not None
        task = agent.think(task)
        assert task.task_messages == [] and task.pending == ["__result__ = 1"]

    def test_async_repair_matches(self) -> None:
        agent = make_planact_agent(["a = fail_tool()\n__result__ = 0", "__result__ = 1"], replanning_limit=1)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert result.result == 1 and result.repair_rounds_used == 1

    def test_async_failure_raises(self) -> None:
        agent = make_planact_agent(["a = fail_tool()"])
        with pytest.raises(ReplanningBudgetError) as info:
            asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert isinstance(info.value.__cause__, RuntimeError)

    def test_sync_and_async_runs_of_the_same_plan_agree(self) -> None:
        plan = "a = add(1, 1)\nb = fail_tool()\nc = add(2, 2)\n__result__ = 0"
        views = []
        for run_invoke in (
            lambda agent: agent.invoke({"prompt": "run"}),
            lambda agent: asyncio.run(agent.async_invoke({"prompt": "run"})),
        ):
            agent = make_planact_agent(
                [plan, "__result__ = 7"], replanning_limit=1, record_enabled=True,
            )
            result = run_invoke(agent)
            record = agent.get_conversation().records[-1]
            views.append((
                result.result, [(x.source, x.error is not None) for x in record.attempts],
                record.repair_rounds_used,
            ))
        assert views[0] == views[1]
        assert views[0][0] == 7
        assert views[0][1] == [("a = add(1, 1)", False), ("b = fail_tool()", True), ("__result__ = 7", False)]


# --------------------------------------------------------------------------- #
# Budget: statements_limit
# --------------------------------------------------------------------------- #
class TestPlanActBudget:
    def test_round_one_directive_states_the_limit(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"], statements_limit=3)
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 0).rstrip().endswith("You may run at most 3 statements in total.")

    def test_no_limit_means_no_budget_line(self) -> None:
        agent = make_planact_agent(["__result__ = 1"])
        agent.invoke({"prompt": "run"})
        assert "statements" not in last_user(agent, 0).lower().split("write a plan")[1]

    def test_repair_directive_states_the_remainder(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = fail_tool()\n__result__ = 0", "__result__ = 1"],
            replanning_limit=1, statements_limit=5,
        )
        agent.invoke({"prompt": "run"})
        assert last_user(agent, 1).rstrip().endswith("Statements remaining: 3 of 5.")

    def test_repair_remainder_never_goes_below_zero(self) -> None:
        agent = make_planact_agent(
            ["a = fail_tool()", "__result__ = 1"], replanning_limit=1, statements_limit=2,
        )
        agent.invoke({"prompt": "run"})
        assert "Statements remaining: 1 of 2." in last_user(agent, 1)

    def test_a_plan_longer_than_what_remains_is_rejected(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\n__result__ = b", "a = add(1, 1)\n__result__ = a"],
            statements_limit=2,
        )
        assert agent.invoke({"prompt": "run"}).result == 2
        assert "the plan has 3 statements but only 2 remain (statements_limit=2)" in last_user(agent, 1)

    def test_a_repair_plan_must_fit_what_remains_across_rounds(self) -> None:
        agent = make_planact_agent(
            [
                "a = add(1, 1)\nb = fail_tool()\n__result__ = 0",
                "c = add(a, 1)\nd = add(c, 1)\n__result__ = d",
                "c = add(a, 1)",
            ],
            replanning_limit=1, statements_limit=3,
        )
        agent.invoke({"prompt": "run"})
        assert "the plan has 3 statements but only 1 remain (statements_limit=3)" in last_user(agent, 2)

    def test_a_plan_exactly_the_size_of_the_limit_is_accepted(self) -> None:
        agent = make_planact_agent(["a = add(1, 1)\n__result__ = a"], statements_limit=2)
        task = agent.think(new_task(agent))
        assert task.regenerations_used == 0 and len(task.pending) == 2

    def test_no_limit_means_no_length_check(self) -> None:
        agent = make_planact_agent([])
        sources, issues = agent._vet("\n".join(f"v{i} = add(1, 1)" for i in range(30)), new_task(agent))
        assert issues is None and len(sources) == 30

    def test_notes_do_not_count_toward_the_limit(self) -> None:
        agent = make_planact_agent([], statements_limit=2)
        sources, issues = agent._vet('"one"\n"two"\na = add(1, 1)\n"three"\n__result__ = a', new_task(agent))
        assert issues is None and len(sources) == 2

    def test_every_statement_counts_failed_ones_too(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1, statements_limit=3)
        task = agent.act(agent.think(new_task(agent)))
        assert len(task.attempts) == 1
        assert agent._vet("a = add(1, 1)\nb = add(a, 1)\n__result__ = b", task)[1] is not None

    def test_trace_tool_calls_off_drops_the_report_but_not_the_budget(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\n__result__ = a"], statements_limit=2, trace_tool_calls=False)
        assert agent.invoke({"prompt": "run"}).usage_report is None
        agent = make_planact_agent(
            ["a = add(1, 2)\nb = add(a, 1)\n__result__ = b", "__result__ = 1"],
            statements_limit=2, trace_tool_calls=False,
        )
        agent.invoke({"prompt": "run"})
        assert "the plan has 3 statements but only 2 remain" in last_user(agent, 1)


# --------------------------------------------------------------------------- #
# Record and result
# --------------------------------------------------------------------------- #
class TestPlanActRecordAndResult:
    def test_successful_run_records_one_attempt_per_statement(self) -> None:
        agent = make_planact_agent(
            ["a = add(2, 3)\nb = add(a, 1)\n__result__ = b"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        record = agent.get_conversation().records[-1]

        assert result.result == 6
        assert isinstance(record, PlanActAgentRecord)
        assert [x.source for x in record.attempts] == ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"]
        assert all(isinstance(x, ScriptAttempt) and x.error is None for x in record.attempts)
        assert record.repair_rounds_used == 0
        assert record.render_as_code() == "a = add(2, 3)\nb = add(a, 1)\n__result__ = b"

    def test_the_usage_report_counts_the_traced_calls_of_every_attempt(self) -> None:
        agent = make_planact_agent(
            ["a = add(1, 1)\nb = add(a, 1)\nc = fail_tool()", "__result__ = 1"], replanning_limit=1,
            record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})
        assert [(r.tool_name, r.call_count) for r in result.usage_report.by_tool if r.tool_name == "add"] == [("add", 2)]
        assert result.usage_report.total_failed == 1
        assert agent.get_conversation().records[-1].usage_report() == result.usage_report

    def test_failed_run_counts_the_failed_statement(self) -> None:
        agent = make_planact_agent(["a = fail_tool()", "__result__ = 1"], replanning_limit=1)
        result = agent.invoke({"prompt": "run"})
        assert result.failed_call_count == 1

    def test_a_bare_builtin_plan_has_an_empty_usage_report(self) -> None:
        result = make_planact_agent(["n = len('abc')\n__result__ = n"]).invoke({"prompt": "run"})
        assert result.result == 3
        assert result.usage_report.total_dispatched == 0


# --------------------------------------------------------------------------- #
# Post-invoke routing
# --------------------------------------------------------------------------- #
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
# Lifecycle steps: _vet / _recover / _conclude
# --------------------------------------------------------------------------- #
class TestPlanActVet:
    def test_a_clean_plan_returns_its_sources(self) -> None:
        agent = make_planact_agent([])
        sources, issues = agent._vet("a = add(1, 2)\nb = add(a, 1)\n__result__ = b", new_task(agent))
        assert issues is None
        assert sources == ["a = add(1, 2)", "b = add(a, 1)", "__result__ = b"]

    def test_a_parse_error_is_the_issue_text(self) -> None:
        agent = make_planact_agent([])
        sources, issues = agent._vet("x = (", new_task(agent))
        assert sources == [] and issues.startswith("line 1: ")

    def test_no_statement_is_the_issue_text(self) -> None:
        agent = make_planact_agent([])
        sources, issues = agent._vet('"just a note"', new_task(agent))
        assert sources == [] and "no statement found in the reply" in issues

    def test_the_whole_text_is_vetted_once_and_the_issues_are_numbered(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        sources, issues = agent._vet("x = add(missing, 1)\ny = nope(1)", task)
        assert sources == []
        assert issues == "\n".join(
            f"{i + 1}. {m}"
            for i, m in enumerate(agent.sandbox.vet("x = add(missing, 1)\ny = nope(1)", task.context))
        )
        assert issues.startswith("1. ") and "\n2. " in issues

    def test_writing_a_readonly_context_name_is_rejected(self) -> None:
        agent = make_planact_agent([])
        agent.get_conversation().remember("limit", 10, readonly=True)
        sources, issues = agent._vet("limit = 1", new_task(agent))
        assert sources == [] and "limit" in issues

    def test_the_vet_reads_the_current_context(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        assert agent._vet("b = add(a, 1)", task)[1] is not None
        agent._write_context(task, {"a": 3}, create=True)
        assert agent._vet("b = add(a, 1)", task) == (["b = add(a, 1)"], None)

    def test_a_limit_issue_joins_the_sandbox_issues(self) -> None:
        agent = make_planact_agent([], statements_limit=1)
        _, issues = agent._vet("a = add(missing, 1)\nb = add(1, 1)", new_task(agent))
        assert issues.startswith("1. line 1: name 'missing' is not defined.")
        assert issues.endswith("2. the plan has 2 statements but only 1 remain (statements_limit=1)")

    def test_a_loader_escape_is_rejected(self) -> None:
        agent = make_planact_agent([])
        assert agent._vet("l = __loader__()", new_task(agent))[1] is not None


class TestPlanActVetProfile:
    def test_a_method_allowed_on_one_sandbox_does_not_reach_another_agent(self) -> None:
        agent, other = make_planact_agent([]), make_planact_agent([])
        source = "z = 'ab'.zfill(5)"

        assert agent._vet(source, new_task(agent))[1] is not None
        agent.sandbox.set_member_access("str", accept=["zfill"])

        assert agent._vet(source, new_task(agent))[1] is None
        assert other._vet(source, new_task(other))[1] is not None


class TestPlanActRecover:
    @staticmethod
    def _failed(agent: PlanActAgent, task: PlanActTask, source: str = "b = fail_tool()") -> ScriptAttempt:
        attempt, _ = agent._run_statement(task, source)
        assert attempt.error is not None
        return attempt

    def test_it_clears_the_rest_of_the_plan(self) -> None:
        agent = make_planact_agent([], replanning_limit=1)
        task = new_task(agent)
        task.pending = ["c = add(1, 1)"]
        agent._recover(task, self._failed(agent, task))
        assert task.pending == []

    def test_a_lone_failure_raises_chained_from_the_attempts_error(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        attempt = self._failed(agent, task)

        with pytest.raises(ReplanningBudgetError, match="failed after 0 replan") as raised:
            agent._recover(task, attempt)

        assert raised.value.__cause__ is attempt.error
        assert raised.value.limit == 0
        assert task.repair_rounds_used == 0

    def test_a_repair_is_granted_while_the_budget_lasts(self) -> None:
        agent = make_planact_agent([], replanning_limit=1)
        task = new_task(agent)
        agent._recover(task, self._failed(agent, task))
        assert task.repair_rounds_used == 1

    def test_the_budget_runs_out_after_the_granted_repairs(self) -> None:
        agent = make_planact_agent([], replanning_limit=2)
        task = new_task(agent)
        task.repair_rounds_used = 2
        with pytest.raises(ReplanningBudgetError, match="failed after 2 replan") as raised:
            agent._recover(task, self._failed(agent, task))
        assert raised.value.limit == 2

    def test_no_statement_left_raises_with_its_own_message(self) -> None:
        agent = make_planact_agent([], replanning_limit=2, statements_limit=1)
        task = new_task(agent)
        attempt = self._failed(agent, task)
        with pytest.raises(ReplanningBudgetError, match=r"no statements left \(statements_limit=1\)") as raised:
            agent._recover(task, attempt)
        assert raised.value.limit == 1 and raised.value.__cause__ is attempt.error
        assert task.repair_rounds_used == 0

    def test_a_statement_left_still_grants_the_repair(self) -> None:
        agent = make_planact_agent([], replanning_limit=2, statements_limit=2)
        task = new_task(agent)
        agent._recover(task, self._failed(agent, task))
        assert task.repair_rounds_used == 1


class TestPlanActConclude:
    def test_a_result_in_the_namespace_finishes_with_its_value(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        task.pending = ["never = add(1, 1)"]
        agent._conclude(task, {"__result__": 5})
        assert task.complete and task.generated_response == 5

    def test_a_falsy_result_still_finishes_with_it(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        agent._conclude(task, {"__result__": 0})
        assert task.complete and task.generated_response == 0

    def test_a_drained_plan_finishes_with_none(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        agent._conclude(task, {"a": 3})
        assert task.complete and task.generated_response is None

    def test_pending_statements_leave_the_task_running(self) -> None:
        agent = make_planact_agent([])
        task = new_task(agent)
        task.pending = ["b = add(1, 2)"]
        agent._conclude(task, {"a": 3})
        assert not task.complete and task.pending == ["b = add(1, 2)"]

    def test_a_return_reply_is_a_repairable_parse_error(self) -> None:
        agent = make_planact_agent(["a = add(1, 2)\nreturn a", "a = add(1, 2)\n__result__ = a"])
        assert agent.invoke({"prompt": "run"}).result == 3
        assert agent._llm_engine.call_count == 2
        assert "'return' outside function" in agent._llm_engine.calls[1][-1]["content"]


# --------------------------------------------------------------------------- #
# Mutation by reference and the restricted-grammar safety corpus
# --------------------------------------------------------------------------- #
class TestAliasStatements:
    def test_a_tool_alias_completes_and_is_not_saved_to_the_conversation(self) -> None:
        agent = make_planact_agent([fenced("f = add\nr = f\n__result__ = 5")], context_map=["f"])

        assert agent.invoke({"prompt": "go"}).result == 5
        assert "f" not in agent.get_conversation().context

    def test_calling_the_alias_is_rejected_by_vet(self) -> None:
        agent = make_planact_agent([fenced("f = add\nr = f(1, 2)")], regeneration_limit=0)

        with pytest.raises(RegenerationBudgetError, match="which is not a builtin"):
            agent.invoke({"prompt": "go"})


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

    def test_a_mutator_on_a_readonly_variable_is_discarded(self) -> None:
        agent = make_planact_agent([fenced("items.append(99)\n__result__ = items")])
        agent.get_conversation().remember("items", [1], readonly=True)

        assert agent.invoke({"prompt": "go"}).result == [1]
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
            ('r = f"{x.__class__}"\n__result__ = r', "not in the currently available sandbox"),
            ("r = getattr(x, 'y')\n__result__ = r", "not in the currently available sandbox"),
            ("r = vars(x)\n__result__ = r", "not in the currently available sandbox"),
            ("r = globals()\n__result__ = r", "not in the currently available sandbox"),
            ("r = x.__class__.__bases__\n__result__ = r", "not in the currently available sandbox"),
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
