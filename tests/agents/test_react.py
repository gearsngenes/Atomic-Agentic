"""ReActAgent on ``Sandbox.vet`` and ``Sandbox.run``: one Python statement per round.

Scripted replies are plain Python text; ``FakeLLMEngine`` returns them as the
engine result. The tools come from ``conftest.register_math_tools``:
``add(x, y)``, ``multiply(x, y)``, ``join_text(prefix, value)`` and
``fail_tool()``. ``make_react_agent`` uses ``statements_limit=20`` unless a
test overrides it; the last statement is a soft hint, so a run that spends its
last round without ``__result__`` ends with ``None``.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.constants.prompts import REACTOR_PROMPT, SANDBOX_REFUSAL
from atomic_agentic.constants.prompts import LAST_STATEMENT_NOTICE
from atomic_agentic.exceptions import RegenerationBudgetError
from atomic_agentic.models.agents.script_models import ScriptAttempt
from atomic_agentic.models.results.agents import ToolStatementAgentResult

from .conftest import FakeLLMEngine, fenced, make_react_agent, new_task, second_item, shout


def run_round(agent: ReActAgent, task: Any) -> Any:
    return agent.act(agent.think(task))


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

    def test_to_config_carries_statements_limit_only(self) -> None:
        d = make_react_agent([], statements_limit=4, regeneration_limit=2).to_config()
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
    def test_think_stages_one_statement_without_running_it(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = agent.think(new_task(agent))

        assert task.statement == "x = add(1, 2)"
        assert task.attempts == []
        assert "x" not in task.context
    def test_think_clears_the_round_frame(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = agent.think(new_task(agent))
        assert task.task_messages == []

    def test_act_files_an_attempt_commits_and_clears_the_statement(self) -> None:
        agent = make_react_agent(["x = add(1, 2)"])
        task = run_round(agent, new_task(agent))

        assert task.statement == ""
        assert [a.source for a in task.attempts] == ["x = add(1, 2)"]
        assert isinstance(task.attempts[0], ScriptAttempt) and task.attempts[0].status == "done"
        assert task.context["x"].value == 3
        assert task.last_failure is None
        assert task.complete is False
    def test_failed_and_done_runs_file_in_run_order(self) -> None:
        agent = make_react_agent(["fail_tool()", "x = add(1, 2)"])
        task = run_round(agent, new_task(agent))
        assert [a.status for a in task.attempts] == ["failed"]
        assert task.last_failure is task.attempts[0]

        task = run_round(agent, task)
        assert [a.status for a in task.attempts] == ["failed", "done"]
        assert task.last_failure is None
        assert len(task.attempts) == 2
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
        assert task.statement == ""
        assert [a.source for a in task.attempts] == ["x = add(1, 2)"]


# --------------------------------------------------------------------------- #
# Composed statements (every call traced on the attempt)
# --------------------------------------------------------------------------- #
class TestReActComposedStatements:
    def test_composed_call_runs_innermost_first_and_binds_only_the_target(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), 4)"])
        task = run_round(agent, new_task(agent))

        attempt = task.attempts[0]
        assert [c.tool for c in attempt.calls] == ["multiply", "add"]
        assert [c.value for c in attempt.calls] == [6, 10]
        assert task.context["x"].value == 10
    def test_failing_inner_call_records_what_ran_and_skips_the_rest(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), fail_tool())"])
        task = run_round(agent, new_task(agent))

        failed = task.attempts[0]
        assert failed.status == "failed" and isinstance(failed.error, RuntimeError)
        assert [(c.tool, c.status) for c in failed.calls] == [("multiply", "ran"), ("fail_tool", "failed")]
        assert "x" not in task.context
        assert task.last_failure is failed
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

        assert task.attempts[0].status == "done"
        assert task.context == {}
    def test_a_later_statement_cannot_read_the_old_auto_name(self) -> None:
        agent = make_react_agent(["add(1, 2)", "__result__ = __r0__", "__result__ = 0"], regeneration_limit=1)

        assert agent.invoke({"prompt": "run"}).result == 0
        assert "name '__r0__' is not defined" in agent._llm_engine.calls[2][-1]["content"]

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
        assert [a.status for a in record.attempts] == ["done"]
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
        assert "name 'missing' is not defined" in retry[-1]["content"]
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
# The last statement is a soft hint, not a rule
# --------------------------------------------------------------------------- #
class TestReActLastRound:
    def test_a_non_result_on_the_last_round_ends_the_run_with_none_and_a_warning(self, caplog) -> None:
        agent = make_react_agent(["x = add(1, 2)"], statements_limit=1, record_enabled=True)

        with caplog.at_level("WARNING"):
            result = agent.invoke({"prompt": "run"})

        assert result.result is None
        assert agent._llm_engine.call_count == 1
        assert [a.source for a in agent.get_conversation().records[-1].attempts] == ["x = add(1, 2)"]
        assert "statements_limit=1" in caplog.text
    def test_a_result_before_the_cap_stops_early_and_does_not_warn(self, caplog) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"], statements_limit=5)

        with caplog.at_level("WARNING"):
            assert agent.invoke({"prompt": "run"}).result == 3

        assert agent._llm_engine.call_count == 2
        assert "statements_limit" not in caplog.text

    def test_a_return_reply_is_a_repairable_vet_issue(self) -> None:
        agent = make_react_agent(["return 1", "__result__ = 1"], regeneration_limit=1)

        assert agent.invoke({"prompt": "run"}).result == 1
        assert agent._llm_engine.call_count == 2
        assert "'return' outside function" in agent._llm_engine.calls[1][-1]["content"]

    def test_the_result_assignment_ends_the_run_and_is_never_written_to_the_context(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"])
        task = run_round(agent, new_task(agent))
        task = run_round(agent, task)

        assert task.complete and task.generated_response == 3
        assert "__result__" not in task.context

    def test_the_last_return_may_contain_calls(self) -> None:
        agent = make_react_agent(["__result__ = add(1, 2)"], statements_limit=1)
        assert agent.invoke({"prompt": "run"}).result == 3

    def test_a_bare_return_is_enough_on_the_last_round(self) -> None:
        agent = make_react_agent(["__result__ = None"], statements_limit=1)
        assert agent.invoke({"prompt": "run"}).result is None

    def test_earlier_rounds_are_unconstrained(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)", "b = add(a, 1)", "__result__ = b"], statements_limit=3, regeneration_limit=1,
        )

        assert agent.invoke({"prompt": "run"}).result == 4
        # rounds one and two have statements left after them, so no rejection
        assert agent._llm_engine.call_count == 3

    def test_the_last_round_gets_the_hint(self) -> None:
        agent = make_react_agent(
            ["a = add(1, 2)", "b = add(a, 1)", "__result__ = a"], statements_limit=2, regeneration_limit=1,
        )

        assert agent.invoke({"prompt": "run"}).result is None
        assert agent._llm_engine.call_count == 2
        assert LAST_STATEMENT_NOTICE.strip() in agent._llm_engine.calls[1][-1]["content"]

    def test_the_directive_announces_the_last_statement(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "__result__ = a"], statements_limit=2)
        agent.invoke({"prompt": "run"})

        assert "Statements remaining: 2 of 2." in agent._llm_engine.calls[0][-1]["content"]
        assert LAST_STATEMENT_NOTICE.strip() not in agent._llm_engine.calls[0][-1]["content"]
        assert agent._llm_engine.calls[1][-1]["content"].endswith(
            "Statements remaining: 1 of 2." + LAST_STATEMENT_NOTICE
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
    def test_a_syntax_error_is_feedback_with_its_line(self) -> None:
        agent = make_react_agent([])
        source, issues = agent._vet("x = (", new_task(agent))
        assert source == "" and issues.startswith("line 1:")

    def test_no_statement_is_feedback(self) -> None:
        agent = make_react_agent([])
        source, issues = agent._vet('"just a note"', new_task(agent))
        assert source == "" and "no statement found" in issues

    def test_the_directive_counts_the_statements_remaining_and_floors_at_zero(self) -> None:
        from atomic_agentic.constants.prompts import STATEMENTS_REMAINING_LINE

        agent = make_react_agent([], statements_limit=3)
        task = new_task(agent)
        assert STATEMENTS_REMAINING_LINE.format(remaining=3, limit=3) in agent._render_directive(task)
        task.attempts.append(ScriptAttempt(source="a = 1"))
        task.attempts.append(ScriptAttempt(source="b = 1"))
        assert STATEMENTS_REMAINING_LINE.format(remaining=1, limit=3) in agent._render_directive(task)
        task.attempts.append(ScriptAttempt(source="c = 1", error=RuntimeError("x")))
        task.attempts.append(ScriptAttempt(source="d = 1"))
        assert STATEMENTS_REMAINING_LINE.format(remaining=0, limit=3) in agent._render_directive(task)

    def test_the_directive_has_no_remaining_line_without_a_limit(self) -> None:
        from atomic_agentic.constants.prompts import STATEMENTS_REMAINING_LINE

        agent = make_react_agent([], statements_limit=None)
        directive = agent._render_directive(new_task(agent))
        assert STATEMENTS_REMAINING_LINE.split("{")[0] not in directive

    def test_vet_returns_the_source_as_written(self) -> None:
        agent = make_react_agent([])
        assert agent._vet("a   =   add(1,2)", new_task(agent)) == ("a   =   add(1,2)", None)

    def test_vet_keeps_only_the_first_statement(self) -> None:
        agent = make_react_agent([])
        assert agent._vet("a = add(1, 2)\nb = nonexistent(1)", new_task(agent)) == ("a = add(1, 2)", None)

    def test_vet_logs_the_dropped_statements(self, caplog) -> None:
        agent = make_react_agent([])
        with caplog.at_level("DEBUG"):
            agent._vet("a = 1\nb = 2\nc = 3", new_task(agent))
        assert "ignored 2 statement(s)" in caplog.text

    def test_vet_accepts_a_non_result_on_the_last_round(self) -> None:
        agent = make_react_agent([], statements_limit=1)
        task = new_task(agent)

        assert agent._vet("x = add(1, 2)", task)[1] is None
        assert agent._vet("__result__ = add(1, 2)", task)[1] is None

    def test_vet_numbers_the_issues(self) -> None:
        agent = make_react_agent([])
        source, issues = agent._vet("x = nope(missing)", new_task(agent))
        assert source == "" and issues.startswith("1. ") and "\n2. " in issues

    def test_vet_rejects_a_readonly_write(self) -> None:
        agent = make_react_agent([])
        agent.get_conversation().remember("limit", 10, readonly=True)
        _, issues = agent._vet("limit = add(1, 1)", new_task(agent))
        assert "readonly" in issues


# --------------------------------------------------------------------------- #
# Execution failure
# --------------------------------------------------------------------------- #
class TestReActVetProfile:
    def test_a_method_allowed_on_onesandbox_does_not_reach_another_agent(self) -> None:
        agent, other = make_react_agent([]), make_react_agent([])
        source = "z = 'ab'.zfill(5)"

        assert agent._vet(source, new_task(agent))[1] is not None
        agent.sandbox.set_member_access("str", accept=["zfill"])

        assert agent._vet(source, new_task(agent)) == (source, None)
        assert other._vet(source, new_task(other))[1] is not None


class TestReActExecutionFailure:
    def test_failure_is_recorded_whole_and_the_run_continues(self) -> None:
        agent = make_react_agent(["x = fail_tool()", "__result__ = 1"], record_enabled=True)
        result = agent.invoke({"prompt": "run"})

        assert result.result == 1
        assert result.failed_call_count == 1
        record = agent.get_conversation().records[-1]
        assert [a.status for a in record.attempts] == ["failed", "done"]
        failed = record.attempts[0]
        assert isinstance(failed.error, RuntimeError) and failed.calls[0].error is not None
        assert record.attempts[1].source == "__result__ = 1"
    def test_a_failure_is_shown_next_round_until_the_next_run(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"])
        task = run_round(agent, new_task(agent))

        assert task.last_failure is task.attempts[0]
        assert "YOUR LAST STATEMENT FAILED" in agent._render_steps(task)

        task = agent.think(task)  # accepting a draft does not clear it; the next run does
        assert task.last_failure is task.attempts[0]
        assert task.statement == "__result__ = 1"
        task = agent.act(task)
        assert task.last_failure is None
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

    def test_a_failed_return_on_the_last_round_ends_with_none_and_records_the_failure(self, caplog) -> None:
        agent = make_react_agent(
            ["a = add(1, 1)", "__result__ = fail_tool()"], statements_limit=2, record_enabled=True,
        )

        with caplog.at_level("WARNING"):
            result = agent.invoke({"prompt": "run"})

        assert result.result is None
        assert result.failed_call_count == 1
        assert "statements_limit=2" in caplog.text

    def test_failure_with_no_rounds_left_keeps_the_state_for_inspection(self) -> None:
        agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1)
        task = run_round(agent, new_task(agent))

        assert task.complete is True and task.generated_response is None
        assert [a.source for a in task.attempts] == ["__result__ = fail_tool()"]
        assert task.last_failure is task.attempts[0]
        assert task.statement == ""
        assert isinstance(task.attempts[0].error, RuntimeError)
    def test_a_failure_with_a_round_left_does_not_raise(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], statements_limit=2)
        task = run_round(agent, new_task(agent))
        assert task.complete is False and len(task.attempts) == 1

    def test_async_failure_is_tolerated_with_rounds_left(self) -> None:
        agent = make_react_agent(["fail_tool()", "__result__ = 1"], record_enabled=True)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))

        assert result.result == 1
        assert result.failed_call_count == 1

    def test_async_failure_with_no_rounds_left_ends_with_none(self) -> None:
        agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1, record_enabled=True)
        result = asyncio.run(agent.async_invoke({"prompt": "run"}))

        assert result.result is None and result.failed_call_count == 1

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
            [(a.source, a.status) for a in record.attempts],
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
        sync_agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1, record_enabled=True)
        async_agent = make_react_agent(["__result__ = fail_tool()"], statements_limit=1, record_enabled=True)

        sync_result = sync_agent.invoke({"prompt": "run"})
        async_result = asyncio.run(async_agent.async_invoke({"prompt": "run"}))

        assert sync_result.result is None and async_result.result is None
        assert sync_result.failed_call_count == async_result.failed_call_count == 1
        assert sync_agent._llm_engine.calls == async_agent._llm_engine.calls

    def test_same_cap_without_a_result(self) -> None:
        sync_agent = make_react_agent(["x = add(1, 2)"], statements_limit=1)
        async_agent = make_react_agent(["x = add(1, 2)"], statements_limit=1)

        assert sync_agent.invoke({"prompt": "run"}).result is None
        assert asyncio.run(async_agent.async_invoke({"prompt": "run"})).result is None
        assert sync_agent._llm_engine.calls == async_agent._llm_engine.calls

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
    def test_successful_run_records_attempts_and_usage(self) -> None:
        agent = make_react_agent(
            ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"], record_enabled=True,
        )
        result = agent.invoke({"prompt": "run"})

        assert result.result == 6
        record = agent.get_conversation().records[-1]
        assert [a.source for a in record.attempts] == ["a = add(2, 3)", "b = add(a, 1)", "__result__ = b"]
        assert all(a.status == "done" for a in record.attempts)
        assert record.usage_report() == result.usage_report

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
# Namespace commit
# --------------------------------------------------------------------------- #
class TestReActNamespaceCommit:
    def test_a_new_name_is_created_in_the_task_context(self) -> None:
        agent = make_react_agent(["y = add(1, 2)"])
        task = run_round(agent, new_task(agent))
        assert task.context["y"].value == 3 and not task.context["y"].readonly

    def test_a_writable_name_is_rebound_and_a_readonly_one_is_left_alone(self) -> None:
        agent = make_react_agent(["total = add(total, limit)"])
        agent.get_conversation().remember("total", 1)
        agent.get_conversation().remember("limit", 10, readonly=True)
        task = run_round(agent, new_task(agent))

        assert task.context["total"].value == 11
        assert task.context["limit"].value == 10 and task.context["limit"].readonly

    def test_result_ends_the_run_and_is_not_saved(self) -> None:
        agent = make_react_agent(["__result__ = add(1, 2)"])
        task = run_round(agent, new_task(agent))
        assert task.complete and task.generated_response == 3
        assert "__result__" not in task.context

    def test_an_in_place_change_persists_through_the_shared_object(self) -> None:
        agent = make_react_agent(["notes.append(add(1, 1))"])
        agent.get_conversation().remember("notes", [])
        task = new_task(agent)
        shared = task.context["notes"].value
        task = run_round(agent, task)
        assert shared == [2] and task.context["notes"].value == [2]

    def test_a_failed_run_commits_without_restoring_or_losing_anything(self) -> None:
        agent = make_react_agent(["notes.append(fail_tool())", "__result__ = notes"], statements_limit=3)
        agent.get_conversation().remember("notes", [])
        task = run_round(agent, new_task(agent))
        assert task.last_failure is not None
        assert task.context["notes"].value == []  # nothing was restored or lost

    def test_the_start_of_round_values_are_what_a_statement_runs_against(self) -> None:
        agent = make_react_agent(["a = add(1, 2)", "b = add(a, 1)", "__result__ = b"])
        assert agent.invoke({"prompt": "run"}).result == 4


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

    def test_failure_note_is_the_source_and_the_error(self) -> None:
        agent = make_react_agent(["x = add(multiply(2, 3), fail_tool())", "__result__ = 1"])
        agent.invoke({"prompt": "run"})

        steps = [m for m in agent._llm_engine.calls[1] if m["role"] == "assistant"][0]["content"]
        assert "x = add(multiply(2, 3), fail_tool())  # FAILED: RuntimeError('intentional failure')" in steps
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
class TestAliasStatements:
    def test_a_tool_alias_lives_across_rounds_and_is_not_saved_to_the_conversation(self) -> None:
        agent = make_react_agent(["f = add", "r = f", "__result__ = 5"], context_map=["f"])

        assert agent.invoke({"prompt": "go"}).result == 5
        assert "f" not in agent.get_conversation().context

    def test_calling_the_alias_is_rejected_by_vet(self) -> None:
        agent = make_react_agent(["f = add", "r = f(1, 2)"], regeneration_limit=0)

        with pytest.raises(RegenerationBudgetError, match="which is not a builtin"):
            agent.invoke({"prompt": "go"})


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
