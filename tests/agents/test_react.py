"""ReActAgent on the statement core: one Python statement per round.

Scripted replies are plain Python text; ``FakeLLMEngine`` returns them as the
engine result. The tools come from ``conftest.register_math_tools``:
``add(x, y)``, ``multiply(x, y)``, ``join_text(prefix, value)`` and
``fail_tool()``. ``make_react_agent`` uses ``statements_limit=20`` unless a
test overrides it; the last available statement must assign ``__result__``, so a
test with a small limit ends its script with one.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.constants.prompts import REACTOR_PROMPT, SANDBOX_REFUSAL
from atomic_agentic.exceptions import RegenerationBudgetError, ToolAgentError, ToolInvocationError
from atomic_agentic.models.agents.statement_models import Statement
from atomic_agentic.models.results.agents import ToolStatementAgentResult

from .conftest import FakeLLMEngine, make_react_agent


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def run_round(agent: ReActAgent, task: Any) -> Any:
    return agent.act(agent.think(task))


def new_task(agent: ReActAgent, prompt: str = "run") -> Any:
    task = agent.create_task(agent.filter_inputs({"prompt": prompt}))
    task.user_prompt = prompt
    return task


def prompt_text(agent: ReActAgent, call: int) -> str:
    """Every non-system message the engine saw on one call, joined."""
    return "\n".join(m["content"] for m in agent._llm_engine.calls[call] if m["role"] != "system")


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
class TestReActConstruction:
    def test_instructions_forwarded(self) -> None:
        agent = make_react_agent([], instructions="Be terse.")
        assert agent.instructions.template == "Be terse."

    @pytest.mark.parametrize(
        "removed",
        [
            {"constants": [1]},
            {"tool_instructions": "x"},
            {"tool_concurrency_limit": 1},
            {"fail_fast": False},
            {"tool_calls_limit": 3},
            {"replanning_limit": 1},
        ],
    )
    def test_removed_constructor_arguments_raise_type_error(self, removed: dict[str, Any]) -> None:
        with pytest.raises(TypeError):
            ReActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]), **removed)

    def test_statements_limit_defaults_to_20(self) -> None:
        agent = ReActAgent(name="tests", description=".", llm_engine=FakeLLMEngine([]))
        assert agent.statements_limit == 20

    @pytest.mark.parametrize("value", [None, 1, 5])
    def test_statements_limit_accepts_none_and_positive_int(self, value: int | None) -> None:
        assert make_react_agent([], statements_limit=value).statements_limit == value

    @pytest.mark.parametrize(
        ("value", "error"),
        [(0, ValueError), (-1, ValueError), ("2", TypeError), (True, TypeError), (1.5, TypeError)],
    )
    def test_statements_limit_rejects_everything_else(self, value: Any, error: type[Exception]) -> None:
        with pytest.raises(error, match="statements_limit"):
            make_react_agent([], statements_limit=value)

    def test_statements_limit_setter_validates_after_construction(self) -> None:
        agent = make_react_agent([], statements_limit=2)
        agent.statements_limit = 7
        assert agent.statements_limit == 7
        agent.statements_limit = None
        assert agent.statements_limit is None
        with pytest.raises(ValueError, match="statements_limit"):
            agent.statements_limit = 0

    def test_limits_forwarded(self) -> None:
        agent = make_react_agent([], statements_limit=3, regeneration_limit=2)
        assert agent.statements_limit == 3
        assert agent.regeneration_limit == 2

    def test_the_family_has_no_other_budget_knobs(self) -> None:
        agent = make_react_agent([])
        for removed in ("fail_fast", "tool_calls_limit", "replanning_limit"):
            assert not hasattr(agent, removed)

    def test_to_dict_carries_statements_limit_only(self) -> None:
        d = make_react_agent([], statements_limit=4, regeneration_limit=2).to_dict()
        assert d["statements_limit"] == 4
        assert d["regeneration_limit"] == 2
        for removed in ("fail_fast", "tool_calls_limit", "replanning_limit"):
            assert removed not in d

    def test_prompt_and_python_grammar_hooks(self) -> None:
        assert ReActAgent.TOOL_INSTRUCTIONS is REACTOR_PROMPT
        agent = make_react_agent([])
        assert "add" in agent.sandbox and not ("return" in agent.sandbox)
        with pytest.raises(Exception):
            agent.sandbox.register_tool(lambda: None, name="len")

    def test_rejection_notice_is_the_statement_wording(self) -> None:
        assert "{issues}" in ReActAgent._REJECTION_NOTICE
        assert "Your statement could not be used" in ReActAgent._REJECTION_NOTICE


# --------------------------------------------------------------------------- #
# Full invoke() round trip
# --------------------------------------------------------------------------- #
class TestReActInvokeRoundTrip:
    @staticmethod
    def _agent() -> ReActAgent:
        return make_react_agent(
            ["a = add(2, 3)", "b = multiply(a, 10)", "__result__ = b"], statements_limit=3,
        )

    def test_multi_round_invoke_runs_then_returns(self) -> None:
        assert self._agent().invoke({"prompt": "run"}).result == 50

    def test_async_invoke_matches(self) -> None:
        assert asyncio.run(self._agent().async_invoke({"prompt": "run"})).result == 50

    def test_fenced_reply_is_accepted(self) -> None:
        agent = make_react_agent([fenced("__result__ = 42")])
        assert agent.invoke({"prompt": "run"}).result == 42

    def test_return_none_is_a_legitimate_result(self) -> None:
        assert make_react_agent(["__result__ = None"]).invoke({"prompt": "run"}).result is None

    def test_only_the_first_statement_is_used(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)\nb = add(a, 3)", "__result__ = a"], statements_limit=2,
        )
        assert agent.invoke({"prompt": "run"}).result == 3
        assert agent._llm_engine.call_count == 2

    def test_inert_leading_note_is_ignored(self) -> None:
        agent = make_react_agent(['"thinking out loud"\n__result__ = 9'])
        assert agent.invoke({"prompt": "run"}).result == 9


# --------------------------------------------------------------------------- #
# think() / act() handoff
# --------------------------------------------------------------------------- #
class TestReActThinkActHandoff:
    def test_think_compiles_one_statement_without_running_it(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = agent.think(new_task(agent))

        assert isinstance(task.statement, Statement)
        assert task.statement.status == "not_run"
        assert task.statement.target == "x"
        assert task.completed == [] and task.failed_statements == []

    def test_think_clears_the_round_frame(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = agent.think(new_task(agent))
        assert task.task_messages == []

    def test_act_commits_the_statement_and_clears_it(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = run_round(agent, new_task(agent))

        assert task.statement is None
        assert [s.source for s in task.completed] == ["x = add(1, 2)"]
        assert task.completed[0].status == "done"
        assert task.context["x"].value == 3
        assert task.complete is False

    def test_ordinals_run_across_completed_and_failed(self) -> None:
        agent = make_react_agent(["fail_tool()", "x = add(1, 2)"])
        task = run_round(agent, new_task(agent))
        task = run_round(agent, task)

        assert task.failed_statements[0].ordinal == 0
        assert task.completed[0].ordinal == 1

    def test_return_sets_response_and_completes(self) -> None:
        agent = make_react_agent(["__result__ = add(2, 2)"], statements_limit=1)
        task = run_round(agent, new_task(agent))

        assert task.complete is True
        assert task.generated_response == 4

    def test_act_returns_the_task_it_was_given(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = agent.think(new_task(agent))
        assert agent.act(task) is task

    def test_async_round_matches(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = new_task(agent)

        async def go() -> Any:
            task_ = await agent.async_think(task)
            return await agent.async_act(task_)

        task = asyncio.run(go())
        assert task.context["x"].value == 3
        assert task.statement is None
        assert [s.source for s in task.completed] == ["x = add(1, 2)"]


# --------------------------------------------------------------------------- #
# Composed statements
# --------------------------------------------------------------------------- #
class TestReActComposedStatements:
    def test_composed_call_runs_innermost_first_and_binds_only_the_target(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), 4)"])
        task = run_round(agent, new_task(agent))

        statement = task.completed[0]
        assert [s.status for s in statement.steps] == ["ran", "ran"]
        assert statement.steps[0].value == 6 and statement.value == 10
        assert task.context["x"].value == 10
        assert not any(name.startswith("_SUB_") for name in task.context)

    def test_failing_inner_call_records_what_ran_and_skips_the_rest(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), fail_tool())"])
        task = run_round(agent, new_task(agent))

        failed = task.failed_statements[0]
        assert failed.status == "failed"
        assert [s.status for s in failed.steps] == ["ran", "failed", "not_run"]
        assert failed.steps[0].value == 6
        assert "x" not in task.context
        assert task.round_failures == [failed]

    def test_a_statement_with_many_calls_costs_one_round(self) -> None:
        agent = make_react_agent(["x = add(multiply(1, 2), add(3, 4))", "__result__ = x"], statements_limit=2)
        assert agent.invoke({"prompt": "run"}).result == 9

    def test_call_free_assignment_costs_one_round(self) -> None:
        agent = make_react_agent(["y = 1 + 1", "__result__ = y"], statements_limit=2)
        assert agent.invoke({"prompt": "run"}).result == 2


# --------------------------------------------------------------------------- #
# A bare call's value is discarded
# --------------------------------------------------------------------------- #
class TestReActBareCall:
    def test_a_bare_call_binds_nothing(self) -> None:
        agent = make_react_agent(["add(2, 3)"])
        task = run_round(agent, new_task(agent))

        assert task.completed[0].value == 5
        assert not any(name.startswith("__r") for name in task.context)

    def test_a_later_statement_cannot_read_the_old_auto_name(self) -> None:
        agent = make_react_agent(["add(1, 2)", "__result__ = __r0__", "__result__ = 0"], regeneration_limit=1)

        assert agent.invoke({"prompt": "run"}).result == 0
        assert "undefined name '__r0__'" in agent._llm_engine.calls[2][-1]["content"]

    def test_assign_to_keep_the_value(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"])
        task = run_round(agent, new_task(agent))
        assert task.context["a"].value == 3


# --------------------------------------------------------------------------- #
# Regeneration (rejected before anything runs)
# --------------------------------------------------------------------------- #
class TestReActGenerationRetry:
    @pytest.mark.parametrize(
        "bad",
        [
            "__result__ = missing",                       # undefined name
            "x = nonexistent_tool(1)",              # unknown tool
            "x = add(1, zzz=2)",                    # bind mismatch
            "x = 1 if flag else add(1, 2)",       # rejected form
            "for i in y: pass",                     # not a statement form
            "x = (",                                # syntax error
            "add = 3",                              # assignment to a tool name
        ],
    )
    def test_invalid_statement_regenerates_then_succeeds(self, bad: str) -> None:
        agent = make_react_agent([bad, "__result__ = 7"], regeneration_limit=1, record_enabled=True)

        assert agent.invoke({"prompt": "run"}).result == 7
        record = agent.get_conversation().records[-1]
        assert record.regenerations_used == 1
        assert record.failed_statements == ()
        assert len(record.llm_records) == 2

    def test_budget_exhausted_raises(self) -> None:
        agent = make_react_agent(["__result__ = missing"], regeneration_limit=0)
        with pytest.raises(RegenerationBudgetError, match="failed after 0 regeneration") as caught:
            agent.invoke({"prompt": "run"})
        assert caught.value.limit == 0

    def test_regeneration_feedback_reaches_the_next_prompt(self) -> None:
        agent = make_react_agent(["__result__ = missing", "__result__ = 1"], regeneration_limit=1)
        agent.invoke({"prompt": "run"})

        retry = agent._llm_engine.calls[1]
        assert retry[-2]["role"] == "assistant" and retry[-2]["content"] == "__result__ = missing"
        assert retry[-1]["content"].startswith("Your statement could not be used:")
        assert "undefined name 'missing'" in retry[-1]["content"]
        assert retry[-1]["content"].endswith("Write a corrected statement.")

    def test_several_issues_are_numbered(self) -> None:
        agent = make_react_agent(["x = nope(missing)", "__result__ = 1"], regeneration_limit=1)
        agent.invoke({"prompt": "run"})

        feedback = agent._llm_engine.calls[1][-1]["content"]
        assert "1. " in feedback and "2. " in feedback

    def test_a_regeneration_does_not_spend_a_round(self) -> None:
        agent = make_react_agent(
            ["x = (", "a = add(1, 1)", "__result__ = a"], statements_limit=2, regeneration_limit=1,
        )

        assert agent.invoke({"prompt": "run"}).result == 2
        assert "Statements remaining: 2 of 2." in prompt_text(agent, 0)
        assert "Statements remaining: 2 of 2." in prompt_text(agent, 1)
        assert "Statements remaining: 1 of 2." in prompt_text(agent, 2)

    def test_regeneration_budget_restarts_each_round(self) -> None:
        agent = make_react_agent(
            ["x = add(1, zzz=2)", "a = add(1, 2)", "__result__ = missing", "__result__ = a"],
            statements_limit=3,
            regeneration_limit=1,
            record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})

        assert result.result == 3
        assert result.regenerations_used == 2

    def test_async_retry_loop_regenerates_then_succeeds(self) -> None:
        agent = make_react_agent(
            ["__result__ = missing", "__result__ = 7"], regeneration_limit=1, record_enabled=True,
        )
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))

        assert result.result == 7
        assert agent.get_conversation().records[-1].regenerations_used == 1

    def test_async_retry_loop_budget_exhausted_raises(self) -> None:
        agent = make_react_agent(["__result__ = missing"], regeneration_limit=0)
        with pytest.raises(RegenerationBudgetError, match="failed after 0 regeneration"):
            asyncio.run(agent.async_invoke({"prompt": "run"}))


# --------------------------------------------------------------------------- #
# The last available statement must assign __result__
# --------------------------------------------------------------------------- #
class TestReActLastRound:
    def test_a_non_result_on_the_last_round_is_regenerated(self) -> None:
        agent = make_react_agent(
            ["x = add(1, 2)", "__result__ = 5"], statements_limit=1, regeneration_limit=1, record_enabled=True,
        )

        assert agent.invoke({"prompt": "run"}).result == 5
        record = agent.get_conversation().records[-1]
        assert record.regenerations_used == 1
        assert record.statements[0].source == "__result__ = 5" and record.failed_statements == ()
        assert "this is your last statement: assign `__result__`" in agent._llm_engine.calls[1][-1]["content"]

    def test_a_non_result_on_the_last_round_raises_at_the_regeneration_limit(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"] * 3, statements_limit=1, regeneration_limit=2)

        with pytest.raises(RegenerationBudgetError, match="failed after 2 regeneration"):
            agent.invoke({"prompt": "run"})
        assert agent._llm_engine.call_count == 3

    def test_a_return_reply_is_a_repairable_parse_error(self) -> None:
        agent = make_react_agent(["return 1", "__result__ = 1"], regeneration_limit=1)

        assert agent.invoke({"prompt": "run"}).result == 1
        assert agent._llm_engine.call_count == 2
        assert "__result__ =" in agent._llm_engine.calls[1][-1]["content"]

    def test_the_result_assignment_ends_the_run_and_is_never_written_to_the_context(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"])
        task = run_round(agent, new_task(agent))
        task = run_round(agent, task)

        assert task.complete and task.generated_response == 3
        assert "__result__" not in task.context

    def test_a_bare_call_on_the_last_round_is_rejected_too(self) -> None:
        agent = make_react_agent(["add(1, 2)", "__result__ = 0"], statements_limit=1, regeneration_limit=1)
        assert agent.invoke({"prompt": "run"}).result == 0

    def test_the_last_return_may_contain_calls(self) -> None:
        agent = make_react_agent(["__result__ = add(1, 2)"], statements_limit=1)
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_a_bare_return_is_enough_on_the_last_round(self) -> None:
        agent = make_react_agent(["__result__ = None"], statements_limit=1)
        assert agent.invoke({"prompt": "run"}).result is None

    def test_the_rule_applies_after_earlier_rounds(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)", "b = add(a, 1)", "__result__ = b"], statements_limit=3, regeneration_limit=1,
        )

        assert agent.invoke({"prompt": "run"}).result == 4
        # rounds one and two have statements left after them, so no rejection
        assert agent._llm_engine.call_count == 3

    def test_the_round_before_the_last_is_free_and_the_last_is_forced(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)", "b = add(a, 1)", "__result__ = a"], statements_limit=2, regeneration_limit=1,
        )

        assert agent.invoke({"prompt": "run"}).result == 3
        assert agent._llm_engine.call_count == 3
        assert "this is your last statement" in agent._llm_engine.calls[2][-1]["content"]

    def test_the_directive_announces_the_last_statement(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"], statements_limit=2)
        agent.invoke({"prompt": "run"})

        assert "Statements remaining: 2 of 2." in agent._llm_engine.calls[0][-1]["content"]
        assert "must assign `__result__`" not in agent._llm_engine.calls[0][-1]["content"]
        assert agent._llm_engine.calls[1][-1]["content"].endswith(
            "Statements remaining: 1 of 2. This is your last statement: it must assign `__result__`."
        )

    def test_a_failed_statement_spends_the_round_that_makes_the_next_one_last(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], statements_limit=2)

        assert agent.invoke({"prompt": "run"}).result == 1
        assert "This is your last statement" in agent._llm_engine.calls[1][-1]["content"]

    def test_none_means_no_forced_result(self) -> None:
        script = ["x = add(1, 1)"] * 25 + ["__result__ = 1"]
        agent = make_react_agent(script, statements_limit=None)

        assert agent.invoke({"prompt": "run"}).result == 1
        assert agent._llm_engine.call_count == 26
        assert "Statements remaining" not in prompt_text(agent, 0)
        assert "last statement" not in prompt_text(agent, 25)

    def test_none_has_no_exhaustion_check(self) -> None:
        agent = make_react_agent(["fail_tool()"] * 4 + ["__result__ = 1"], statements_limit=None)
        assert agent.invoke({"prompt": "run"}).result == 1


class TestReActVetAndBudget:
    def test_a_value_error_from_the_parser_is_feedback_and_other_errors_propagate(self, monkeypatch) -> None:
        agent = make_react_agent([])
        monkeypatch.setattr("atomic_agentic.agents.react.parse_first_statement", lambda *a, **k: (_ for _ in ()).throw(ValueError("rejected")))
        assert agent._vet("anything", new_task(agent)) == "rejected"
        monkeypatch.setattr("atomic_agentic.agents.react.parse_first_statement", lambda *a, **k: (_ for _ in ()).throw(TypeError("bug")))
        with pytest.raises(TypeError, match="bug"):
            agent._vet("anything", new_task(agent))

    def test_statements_remaining(self) -> None:
        agent = make_react_agent([], statements_limit=3)
        task = new_task(agent)
        assert agent._statements_remaining(task) == 3
        task.completed.append(agent._vet("a = add(1, 2)", task))
        task.completed.append(agent._vet("b = add(1, 2)", task))
        assert agent._statements_remaining(task) == 1
        task.failed_statements.append(agent._vet("__result__ = 1", task))
        assert agent._statements_remaining(task) == 0

    def test_statements_remaining_is_none_without_a_limit(self) -> None:
        agent = make_react_agent([], statements_limit=None)
        assert agent._statements_remaining(new_task(agent)) is None

    def test_vet_returns_a_statement_numbered_after_the_run_so_far(self) -> None:
        agent = make_react_agent([])
        task = new_task(agent)
        task.completed.append(agent._vet("a = add(1, 2)", task))
        statement = agent._vet("b = add(1, 2)", task)

        assert isinstance(statement, Statement) and statement.ordinal == 1

    def test_vet_keeps_only_the_first_statement(self) -> None:
        agent = make_react_agent([])
        statement = agent._vet("a = add(1, 2)\nb = nonexistent(1)", new_task(agent))
        assert isinstance(statement, Statement) and statement.source == "a = add(1, 2)"

    def test_vet_rejects_a_non_result_on_the_last_round_with_text(self) -> None:
        agent = make_react_agent([], statements_limit=1)
        task = new_task(agent)

        outcome = agent._vet("x = add(1, 2)", task)
        assert isinstance(outcome, str) and "last statement" in outcome
        assert isinstance(agent._vet("__result__ = add(1, 2)", task), Statement)

    def test_vet_numbers_the_issues(self) -> None:
        agent = make_react_agent([])
        outcome = agent._vet("x = nope(missing)", new_task(agent))
        assert isinstance(outcome, str) and outcome.startswith("1. ")

    def test_vet_rejects_a_readonly_write(self) -> None:
        agent = make_react_agent([])
        agent.get_conversation().remember("limit", 10, readonly=True)
        outcome = agent._vet("limit = add(1, 1)", new_task(agent))
        assert isinstance(outcome, str) and "readonly variable" in outcome


# --------------------------------------------------------------------------- #
# Execution failure
# --------------------------------------------------------------------------- #
class TestReActVetProfile:
    def test_a_method_allowed_on_onesandbox_does_not_reach_another_agent(self) -> None:
        agent, other = make_react_agent([]), make_react_agent([])
        source = "z = 'ab'.zfill(5)"

        assert isinstance(agent._vet(source, new_task(agent)), str)
        agent.sandbox.allow(None, accessors=["zfill"])

        assert isinstance(agent._vet(source, new_task(agent)), Statement)
        assert isinstance(other._vet(source, new_task(other)), str)


class TestReActExecutionFailure:
    def test_failure_is_recorded_whole_and_the_run_continues(self) -> None:
        agent = make_react_agent(["x = fail_tool()", "__result__ = 1"], record_enabled=True)
        result = agent.invoke({"prompt": "run"})

        assert result.result == 1
        assert result.failed_call_count == 1
        record = agent.get_conversation().records[-1]
        assert len(record.failed_statements) == 1
        failed = record.failed_statements[0]
        assert failed.status == "failed" and failed.steps[0].error is not None
        assert [s.source for s in record.statements] == ["__result__ = 1"]

    def test_a_failure_is_shown_next_round_then_cleared_on_acceptance(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"])
        task = run_round(agent, new_task(agent))

        assert [s.source for s in task.round_failures] == ["fail_tool()"]
        assert "YOUR LAST STATEMENT FAILED" in agent._render_steps(task)

        task = agent.think(task)
        assert task.round_failures == []
        assert task.statement.source == "__result__ = 1"

    def test_a_sandbox_refusal_failure_note_carries_the_refusal_suffix(self) -> None:
        agent = make_react_agent(["r = n.strip()", "__result__ = 1"])
        agent.get_conversation().remember("n", 1)
        agent.invoke({"prompt": "run"})

        assert SANDBOX_REFUSAL in prompt_text(agent, 1)

    def test_the_failure_persists_through_a_regeneration_of_the_next_round(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = missing", "__result__ = 1"], regeneration_limit=1)
        agent.invoke({"prompt": "run"})

        assert "YOUR LAST STATEMENT FAILED" in prompt_text(agent, 1)
        assert "YOUR LAST STATEMENT FAILED" in prompt_text(agent, 2)

    def test_a_failed_statement_does_not_bind_its_target(self) -> None:
        agent = make_react_agent(["x = fail_tool()", "__result__ = 1"])
        task = run_round(agent, new_task(agent))
        assert "x" not in task.context

    def test_a_failed_return_with_rounds_left_redirects(self) -> None:
        agent = make_react_agent(["__result__ = fail_tool()", "__result__ = 1"], statements_limit=None)
        assert agent.invoke({"prompt": "run"}).result == 1

    def test_a_failed_return_on_the_last_round_raises_chained_from_the_step_error(self) -> None:
        agent = make_react_agent(["a = add(1, 1)", "__result__ = fail_tool()"], statements_limit=2)

        with pytest.raises(ToolAgentError) as info:
            agent.invoke({"prompt": "run"})
        assert "no statements remain (statements_limit=2)" in str(info.value)
        assert "__result__ = fail_tool()" in str(info.value)
        assert isinstance(info.value.__cause__, ToolInvocationError)

    def test_failure_with_no_rounds_left_keeps_the_state_for_inspection(self) -> None:
        agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1)
        task = new_task(agent)

        with pytest.raises(ToolAgentError):
            run_round(agent, task)
        assert [s.source for s in task.failed_statements] == ["__result__ = fail_tool()"]
        assert task.round_failures == task.failed_statements
        assert task.statement is None and task.complete is False

    def test_a_failure_with_a_round_left_does_not_raise(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], statements_limit=2)
        task = run_round(agent, new_task(agent))
        assert task.complete is False and agent._statements_remaining(task) == 1

    def test_the_error_is_never_a_bare_tool_invocation_error(self) -> None:
        agent = make_react_agent(["__result__ = missing_value + 1"], statements_limit=1)
        agent.get_conversation().remember("missing_value", 1)
        task = new_task(agent)
        task = agent.think(task)
        del task.context["missing_value"]

        with pytest.raises(ToolAgentError) as info:
            agent.act(task)
        assert type(info.value) is ToolAgentError
        assert info.value.__cause__ is not None

    def test_async_failure_is_tolerated_with_rounds_left(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], record_enabled=True)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))

        assert result.result == 1
        assert result.failed_call_count == 1

    def test_async_failure_with_no_rounds_left_raises(self) -> None:
        agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1)
        with pytest.raises(ToolAgentError) as info:
            asyncio.run(agent.async_invoke({"prompt": "run"}))
        assert isinstance(info.value.__cause__, ToolInvocationError)

    def test_failed_statement_does_not_update_a_writable_variable(self) -> None:
        agent = make_react_agent(["total = fail_tool()", "__result__ = total"], record_enabled=True)
        agent.get_conversation().remember("total", 7)

        result = agent.invoke({"prompt": "run"})

        assert result.result == 7
        assert agent.get_conversation().context["total"].value == 7

    def test_failed_statement_spends_a_round(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], statements_limit=3)
        agent.invoke({"prompt": "run"})

        assert "Statements remaining: 2 of 3." in agent._llm_engine.calls[1][-1]["content"]

    def test_partial_failure_spends_exactly_one_round(self) -> None:
        agent = make_react_agent(
            ["x = add(multiply(2, 3), fail_tool())", "__result__ = 1"], statements_limit=5,
        )
        agent.invoke({"prompt": "run"})

        assert "Statements remaining: 4 of 5." in agent._llm_engine.calls[1][-1]["content"]

    def test_keyboard_interrupt_in_a_tool_propagates(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        agent = make_react_agent(["interrupt()"])
        agent.sandbox.register_tool(interrupt)

        with pytest.raises(KeyboardInterrupt):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Sync and async parity
# --------------------------------------------------------------------------- #
class TestReActSyncAsyncParity:
    SCRIPT = ["x = nope(1)", "a = add(1, 2)", "fail_tool()", "b = multiply(a, 2)", "__result__ = b"]

    @staticmethod
    def _view(agent: ReActAgent) -> tuple[Any, ...]:
        record = agent.get_conversation().records[-1]
        return (
            [s.source for s in record.statements],
            [s.source for s in record.failed_statements],
            record.regenerations_used,
            len(record.llm_records),
        )

    def test_same_result_and_same_record(self) -> None:
        sync_agent = make_react_agent(self.SCRIPT, regeneration_limit=1, record_enabled=True)
        async_agent = make_react_agent(self.SCRIPT, regeneration_limit=1, record_enabled=True)

        sync_result = sync_agent.invoke({"prompt": "run"})
        async_result = asyncio.run(async_agent.async_invoke({"prompt": "run"}))

        assert sync_result.result == async_result.result == 6
        assert sync_result.failed_call_count == async_result.failed_call_count == 1
        assert self._view(sync_agent) == self._view(async_agent)
        assert sync_agent._llm_engine.calls == async_agent._llm_engine.calls

    def test_same_failure_with_no_rounds_left(self) -> None:
        sync_agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1)
        async_agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1)

        with pytest.raises(ToolAgentError) as sync_info:
            sync_agent.invoke({"prompt": "run"})
        with pytest.raises(ToolAgentError) as async_info:
            asyncio.run(async_agent.async_invoke({"prompt": "run"}))

        assert str(sync_info.value) == str(async_info.value)
        assert type(sync_info.value.__cause__) is type(async_info.value.__cause__)

    def test_same_last_round_rejection(self) -> None:
        sync_agent = make_react_agent(["x = add(1, 2)"] * 2, statements_limit=1, regeneration_limit=1)
        async_agent = make_react_agent(["x = add(1, 2)"] * 2, statements_limit=1, regeneration_limit=1)

        with pytest.raises(RegenerationBudgetError) as sync_info:
            sync_agent.invoke({"prompt": "run"})
        with pytest.raises(RegenerationBudgetError) as async_info:
            asyncio.run(async_agent.async_invoke({"prompt": "run"}))

        assert str(sync_info.value) == str(async_info.value)

    def test_sync_act_runs_the_tool_on_the_callers_thread(self) -> None:
        seen: list[int] = []

        def where() -> int:
            seen.append(threading.get_ident())
            return 1

        agent = make_react_agent(["w = where()", "__result__ = w"])
        agent.sandbox.register_tool(where)

        assert agent.invoke({"prompt": "run"}).result == 1
        assert seen == [threading.get_ident()]


# --------------------------------------------------------------------------- #
# Record and result
# --------------------------------------------------------------------------- #
class TestReActRecordAndResult:
    def test_successful_run_records_statements_and_usage(self) -> None:
        agent = make_react_agent(
            ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})

        assert result.result == 6
        record = agent.get_conversation().records[-1]
        assert [s.source for s in record.statements] == ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"]
        assert all(isinstance(s, Statement) and s.status == "done" for s in record.statements)
        assert record.failed_statements == ()

        by_tool = {u.tool_name: u.call_count for u in result.usage_report.by_tool}
        assert by_tool == {"add": 2}
        assert result.usage_report.total_dispatched == 2
        assert result.usage_report.total_failed == 0
        assert result.failed_call_count == 0

    def test_failed_run_usage_counts_the_failed_call(self) -> None:
        agent = make_react_agent(
            ["fail_tool()", "add(1, 2)", "__result__ = 3"], statements_limit=3, record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})

        assert result.result == 3
        assert result.failed_call_count == 1
        assert result.usage_report.total_failed == 1
        assert result.usage_report.total_dispatched == 2

    def test_builtin_and_method_steps_run_but_are_not_counted(self) -> None:
        agent = make_react_agent(
            ["n = len('abcd')", "u = 'ab'.upper()", "__result__ = n"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})

        assert result.result == 4
        assert result.usage_report.by_tool == () and result.usage_report.total_dispatched == 0
        steps = [s for st in agent.get_conversation().records[-1].statements for s in st.steps]
        assert {s.tool for s in steps} >= {"py_builtin", "__attr__"}

    def test_trace_tool_calls_off_drops_the_report(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"], trace_tool_calls=False)
        result = agent.invoke({"prompt": "run"})

        assert result.result == 3 and result.usage_report is None

    def test_record_renders_as_code_in_source_order(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)", "fail_tool()", "__result__ = a"], statements_limit=3, record_enabled=True,
        )
        agent.invoke({"prompt": "run"})

        code = agent.get_conversation().records[-1].render_as_code().split("\n")
        assert code[0] == "a = add(1, 2)"
        assert code[1].startswith("fail_tool()  # FAILED")
        assert code[-1] == "__result__ = a"

    def test_result_class_and_run_id(self) -> None:
        agent = make_react_agent(["__result__ = 42"], record_enabled=True)
        result = agent.invoke({"prompt": "go"})

        assert ReActAgent.result_cls is ToolStatementAgentResult
        assert type(result) is ToolStatementAgentResult
        assert result.run_id == agent.get_conversation().records[-1].run_id

    def test_zero_action_run_has_an_empty_usage_report(self) -> None:
        result = make_react_agent(["__result__ = 1"]).invoke({"prompt": "go"})
        assert result.usage_report.by_tool == ()


# --------------------------------------------------------------------------- #
# Context binding
# --------------------------------------------------------------------------- #
class TestReActContextBinding:
    def test_readonly_context_variable_resolves(self) -> None:
        agent = make_react_agent(["a = add(limit, 1)", "__result__ = a"])
        agent.get_conversation().remember("limit", 10, readonly=True)

        assert agent.invoke({"prompt": "run"}).result == 11

    def test_writable_context_variable_resolves(self) -> None:
        agent = make_react_agent(["__result__ = notes"])
        agent.get_conversation().remember("notes", "draft")

        assert agent.invoke({"prompt": "run"}).result == "draft"

    def test_prior_turn_result_resolves_by_task_result_name(self) -> None:
        agent = make_react_agent(["__result__ = 42", "__result__ = task_result_0"], record_enabled=True)
        agent.invoke({"prompt": "first"})

        assert agent.invoke({"prompt": "second"}).result == 42

    def test_undeclared_new_name_is_not_persisted(self) -> None:
        agent = make_react_agent(["scratch = add(2, 3)", "__result__ = scratch"], record_enabled=True)

        assert agent.invoke({"prompt": "run"}).result == 5
        assert agent.get_conversation().context == {}

    def test_writable_variable_updated_by_assignment_is_persisted(self) -> None:
        agent = make_react_agent(
            ["total = add(2, 3)", "__result__ = total"], record_enabled=True, context_map=["total"]
        )
        agent.get_conversation().remember("total", 0, "Running total")

        agent.invoke({"prompt": "run"})

        variable = agent.get_conversation().context["total"]
        assert variable.value == 5
        assert variable.description == "Running total"

    def test_writable_variable_may_be_read_by_the_statement_that_updates_it(self) -> None:
        agent = make_react_agent(["total = add(total, 1)", "__result__ = total"])
        agent.get_conversation().remember("total", 10)

        assert agent.invoke({"prompt": "run"}).result == 11

    def test_assignment_to_a_readonly_variable_is_regenerated(self) -> None:
        agent = make_react_agent(["limit = add(1, 1)", "__result__ = limit"], regeneration_limit=1)
        agent.get_conversation().remember("limit", 10, readonly=True)

        agent.invoke({"prompt": "run"})
        assert "readonly variable" in agent._llm_engine.calls[1][-1]["content"]

    def test_context_name_that_is_a_tool_id_is_rejected_at_task_creation(self) -> None:
        agent = make_react_agent(["__result__ = 1"])
        agent.get_conversation().remember("add", 1)

        with pytest.raises(Exception, match="unusable in a script"):
            agent.invoke({"prompt": "run"})


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
class TestReActRendering:
    @staticmethod
    def _two_round_agent(**kwargs: Any) -> ReActAgent:
        agent = make_react_agent(["a = add(2, 3)", "__result__ = a"], **kwargs)
        agent.invoke({"prompt": "do the thing"})
        return agent

    def test_round_one_is_one_user_message_ending_with_the_directive(self) -> None:
        agent = self._two_round_agent(statements_limit=3, record_enabled=True)
        messages = agent._llm_engine.calls[0]

        users = [m for m in messages if m["role"] == "user"]
        assert len(users) == 1
        assert "USER TASK PROMPT" in users[0]["content"]
        assert "STATEMENTS COMPLETED" not in users[0]["content"]
        assert users[0]["content"].rstrip().endswith("Statements remaining: 3 of 3.")

    def test_round_two_has_the_task_block_steps_and_directive(self) -> None:
        agent = self._two_round_agent(statements_limit=3)
        messages = [m for m in agent._llm_engine.calls[1] if m["role"] != "system"]

        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert "# STATEMENTS COMPLETED SO FAR:\na = add(2, 3)" in messages[1]["content"]
        assert "Statements remaining: 2 of 3." in messages[2]["content"]

    def test_steps_list_the_sources_of_completed_statements_in_order(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "b = add(a, 1)", "__result__ = b"], statements_limit=3)
        agent.invoke({"prompt": "run"})

        steps = [m for m in agent._llm_engine.calls[2] if m["role"] == "assistant"][0]["content"]
        assert "a = add(1, 2)\nb = add(a, 1)" in steps

    def test_bound_result_appears_in_the_round_two_context_block(self) -> None:
        agent = self._two_round_agent(statements_limit=3)
        task_block = next(m["content"] for m in agent._llm_engine.calls[1] if m["role"] == "user")

        assert "RUNTIME CONTEXT" in task_block
        assert "name: a" in task_block
        assert "value:\n5" in task_block

    def test_hidden_context_limit_shows_value_hidden(self) -> None:
        agent = make_react_agent(["a = add(2, 3)", "__result__ = a"])
        agent.get_conversation().context_preview_limit = 0
        agent.invoke({"prompt": "run"})

        task_block = next(m["content"] for m in agent._llm_engine.calls[1] if m["role"] == "user")
        assert "name: a" in task_block and "value hidden" in task_block

    def test_render_steps_is_empty_in_round_one(self) -> None:
        agent = make_react_agent([])
        assert agent._render_steps(new_task(agent)) == ""

    def test_failure_with_nothing_completed_says_so(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"])
        task = run_round(agent, new_task(agent))

        assert agent._render_steps(task).startswith(
            "# STATEMENTS COMPLETED SO FAR:\n(nothing completed yet)\n\n# YOUR LAST STATEMENT FAILED:\n"
        )

    def test_failure_shows_in_steps_and_directive_then_clears(self) -> None:
        agent = make_react_agent(["fail_tool()", "add(1, 2)", "__result__ = 3"])
        agent.invoke({"prompt": "run"})

        second = [m for m in agent._llm_engine.calls[1] if m["role"] != "system"]
        assert "YOUR LAST STATEMENT FAILED" in second[1]["content"]
        assert "fail_tool()  # FAILED" in second[1]["content"]
        assert "intentional failure" in second[1]["content"]
        assert "Your last statement failed" in second[2]["content"]
        third = "\n".join(m["content"] for m in agent._llm_engine.calls[2] if m["role"] != "system")
        assert "YOUR LAST STATEMENT FAILED" not in third
        assert "Your last statement failed" not in third

    def test_multi_step_failure_note_names_the_substep_and_what_ran(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), fail_tool())", "__result__ = 1"])
        agent.invoke({"prompt": "run"})

        steps = [m for m in agent._llm_engine.calls[1] if m["role"] == "assistant"][0]["content"]
        assert "# sub-step `fail_tool()` failed:" in steps
        assert "`multiply(2, 3)` -> 6" in steps

    def test_budget_line_is_absent_without_a_limit(self) -> None:
        agent = self._two_round_agent(statements_limit=None)
        assert "Statements remaining" not in agent._llm_engine.calls[0][-1]["content"]
        assert "Statements remaining" not in agent._llm_engine.calls[1][-1]["content"]

    def test_no_actions_wording_remains(self) -> None:
        agent = self._two_round_agent(statements_limit=3)
        assert "Actions remaining" not in prompt_text(agent, 0)

    def test_context_variable_renders_by_name(self) -> None:
        agent = make_react_agent(["__result__ = 1"])
        agent.get_conversation().remember("limit", 10, "A fixed limit.", readonly=True)
        agent.invoke({"prompt": "run"})

        user = agent._llm_engine.calls[0][-1]["content"]
        assert "name: limit" in user and "RUNTIME CONTEXT" in user

    def test_system_message_frames_tools_builtins_and_user_instructions(self) -> None:
        agent = make_react_agent(["__result__ = 1"], instructions="Be terse.")
        agent.invoke({"prompt": "run"})

        system = next(m["content"] for m in agent._llm_engine.calls[0] if m["role"] == "system")
        assert "TOOL-CALLING INSTRUCTIONS" in system
        assert "PYTHON SANDBOX" in system
        assert "USER-DEFINED INSTRUCTIONS" in system and "Be terse." in system

    def test_instructions_slot_runs_once_across_a_multi_round_run(self) -> None:
        calls: list[str] = []

        def guidance() -> str:
            calls.append("called")
            return "Be terse."

        agent = make_react_agent(
            ["a = add(2, 3)", "b = add(1, 1)", "__result__ = 1"], instructions=guidance,
        )
        agent.invoke({"prompt": "run"})

        assert len(agent._llm_engine.calls) == 3 and calls == ["called"]


# --------------------------------------------------------------------------- #
# post_invoke / response_to_post / context_map routing
# --------------------------------------------------------------------------- #
def shout(result: Any) -> str:
    return f"{result}!"


def second_item(second: Any) -> str:
    return f"second={second}"


class TestReActPostInvokeRouting:
    def test_post_invoke_receives_the_whole_response(self) -> None:
        agent = make_react_agent(
            ["a = add(2, 3)", "__result__ = a"], post_invoke=shout, response_to_post="result",
        )
        assert agent.invoke({"prompt": "go"}).result == "5!"

    def test_response_to_post_selector_slices_the_response(self) -> None:
        agent = make_react_agent(
            ["pair = [4, 5]", "__result__ = pair"],
            post_invoke=second_item, response_to_post={1: "second"},
        )
        assert agent.invoke({"prompt": "go"}).result == "second=5"

    def test_response_to_post_and_a_mapped_target_can_work_together(self) -> None:
        agent = make_react_agent(
            ["pair = [4, 5]", "__result__ = pair"], record_enabled=True,
            post_invoke=second_item, response_to_post={1: "second"}, context_map=["pair"],
        )
        result = agent.invoke({"prompt": "go"})

        assert result.result == "second=5"
        assert agent.get_conversation().context["pair"].value == [4, 5]

    def test_async_post_invoke_routing(self) -> None:
        agent = make_react_agent(
            ["pair = [4, 5]", "__result__ = pair"],
            post_invoke=second_item, response_to_post={1: "second"},
        )
        assert asyncio.run(agent.async_invoke({"prompt": "go"})).result == "second=5"
