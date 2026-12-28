from __future__ import annotations

from typing import Any

import pytest

from atomic_agentic.models.agents.context import WorkingVariable
from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.agents.toolagent import ToolAgent
from atomic_agentic.agents.toolstatementagent import ToolStatementAgent
from atomic_agentic.constants.prompts import (
    NOTHING_COMPLETED,
    PLAN_COMPLETED_HEADING,
    PLAN_ROUND_HEADING,
    STATEMENT_COMPLETED_HEADING,
    STATEMENT_FAILED_HEADING,
)
from atomic_agentic.models.agents.records import AgentRecord, ToolStatementAgentRecord
from atomic_agentic.models.agents.tasks import ToolAgentTask
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.models.agents.script_models import ScriptAttempt

from ..fake_engines import FakeLLMEngine
from .conftest import StubToolStatementAgent, add, fail_tool, make_stub_tool_statement_agent

_HOOKS = ("think", "async_think", "act", "async_act", "_render_directive")


def _new_task(agent: ToolAgent, prompt: str = "next", **extra_inputs: Any) -> Any:
    task = agent.create_task(agent.filter_inputs({"prompt": prompt, **extra_inputs}))
    task.user_prompt = prompt
    return task


class Point:
    """A class a sandbox can define, to test that its name is never committed."""


class TestToolStatementAgentContract:
    def test_cannot_be_instantiated_directly(self) -> None:
        with pytest.raises(TypeError):
            ToolStatementAgent(  # type: ignore[abstract]
                name="a", description="d", llm_engine=FakeLLMEngine([]),
            )

    def test_abstract_set_is_exactly_the_five_hooks(self) -> None:
        assert ToolStatementAgent.__abstractmethods__ == frozenset(_HOOKS)

    def test_the_stub_implements_every_hook(self) -> None:
        assert StubToolStatementAgent.__abstractmethods__ == frozenset()

    def test_planact_and_react_are_subclasses(self) -> None:
        assert issubclass(PlanActAgent, ToolStatementAgent)
        assert issubclass(ReActAgent, ToolStatementAgent)

    def test_it_defines_no_constructor_of_its_own(self) -> None:
        assert "__init__" not in vars(ToolStatementAgent)


class TestStatementsLimit:
    def test_the_base_default_is_unbounded(self) -> None:
        assert make_stub_tool_statement_agent().statements_limit is None

    def test_the_setter_validates(self) -> None:
        agent = make_stub_tool_statement_agent()
        agent.statements_limit = 3
        assert agent.statements_limit == 3
        agent.statements_limit = None
        assert agent.statements_limit is None
        with pytest.raises(ValueError, match="statements_limit must be >= 1"):
            agent.statements_limit = 0
        for bad in (True, 1.5, "2"):
            with pytest.raises(TypeError, match="statements_limit must be None or an int"):
                agent.statements_limit = bad

    def test_it_appears_in_to_dict(self) -> None:
        agent = make_stub_tool_statement_agent()
        agent.statements_limit = 4
        assert agent.to_dict()["statements_limit"] == 4

    def test_the_family_hooks_are_the_shared_defaults(self) -> None:
        assert ToolStatementAgent._RECORD_CLS is ToolStatementAgentRecord
        assert "_namespace" not in vars(ToolStatementAgent)
        assert "_issues" not in vars(ToolStatementAgent)
        assert "_statements_remaining" not in vars(ToolStatementAgent)


class _Headed(ToolStatementAgent):
    """Concrete statement agent that keeps the shared ``_render_steps``."""

    _TASK_CLS = ToolAgentTask
    TOOL_INSTRUCTIONS = "You are a stub."
    _REJECTION_NOTICE = "Rejected:\n\n{issues}"
    _COMPLETED_HEADING = "DONE:"
    _FAILED_HEADING = "FAILED:"

    def think(self, task):
        return task

    async def async_think(self, task):
        return task

    def act(self, task):
        return task

    async def async_act(self, task):
        return task

    def _render_directive(self, task) -> str:
        return "Proceed."


def _headed() -> _Headed:
    return _Headed(name="h", description="d", llm_engine=FakeLLMEngine([]), sandbox=[add, fail_tool])


class TestRenderSteps:
    def test_no_attempts_render_nothing(self) -> None:
        agent = _headed()
        assert agent._render_steps(_new_task(agent)) == ""

    def test_the_sources_that_ran_sit_under_the_completed_heading(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        task.attempts.extend([ScriptAttempt(source="a = 1"), ScriptAttempt(source="b = 2")])

        assert agent._render_steps(task) == "DONE:\na = 1\nb = 2"

    def test_a_last_failure_gets_its_own_block_and_is_not_listed_as_completed(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        task.attempts.extend([
            ScriptAttempt(source="a = 1"),
            ScriptAttempt(source="boom()", error=RuntimeError("no")),
        ])

        assert agent._render_steps(task) == (
            "DONE:\na = 1\n\nFAILED:\nboom()  # FAILED: RuntimeError('no')"
        )

    def test_nothing_completed_is_named_when_the_only_attempt_failed(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        task.attempts.append(ScriptAttempt(source="boom()", error=RuntimeError("no")))

        steps = agent._render_steps(task)

        assert steps.startswith(f"DONE:\n{NOTHING_COMPLETED}\n\nFAILED:\n")

    def test_an_earlier_failure_is_not_shown_once_a_later_statement_ran(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        task.attempts.extend([
            ScriptAttempt(source="boom()", error=RuntimeError("no")),
            ScriptAttempt(source="a = 1"),
        ])

        assert agent._render_steps(task) == "DONE:\na = 1"

    def test_planact_and_react_set_their_own_headings(self) -> None:
        assert ReActAgent._COMPLETED_HEADING == STATEMENT_COMPLETED_HEADING
        assert ReActAgent._FAILED_HEADING == STATEMENT_FAILED_HEADING
        assert PlanActAgent._COMPLETED_HEADING == PLAN_COMPLETED_HEADING
        assert PlanActAgent._FAILED_HEADING == PLAN_ROUND_HEADING
        assert "_render_steps" not in vars(ReActAgent) and "_render_steps" not in vars(PlanActAgent)


class TestRunStatement:
    def test_it_runs_the_source_files_the_attempt_and_commits_the_namespace(self) -> None:
        agent = _headed()
        task = _new_task(agent)

        attempt, namespace = agent._run_statement(task, "total = add(1, 2)")

        assert attempt.error is None and attempt.source == "total = add(1, 2)"
        assert namespace["total"] == 3
        assert task.attempts == [attempt]
        assert task.context["total"].value == 3

    def test_a_failed_statement_is_still_filed_and_its_namespace_committed(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        _, _ = agent._run_statement(task, "x = 5")

        attempt, _ = agent._run_statement(task, "y = fail_tool()")

        assert isinstance(attempt.error, Exception)
        assert [a.source for a in task.attempts] == ["x = 5", "y = fail_tool()"]
        assert task.context["x"].value == 5

    def test_a_later_statement_sees_what_an_earlier_one_bound(self) -> None:
        agent = _headed()
        task = _new_task(agent)
        agent._run_statement(task, "a = add(1, 2)")

        _, namespace = agent._run_statement(task, "b = add(a, 10)")

        assert namespace["b"] == 13 and task.context["b"].value == 13

    def test_calls_are_traced_unless_tracing_is_off(self) -> None:
        agent = _headed()
        attempt, _ = agent._run_statement(_new_task(agent), "a = add(1, 2)")
        assert [c.tool for c in attempt.calls] == ["add"]

        agent.trace_tool_calls = False
        attempt, _ = agent._run_statement(_new_task(agent), "a = add(1, 2)")
        assert attempt.calls == ()

    def test_the_context_value_is_shared_not_copied(self) -> None:
        agent = _headed()
        agent.get_conversation().remember("items", [1, 2])
        task = _new_task(agent)

        agent._run_statement(task, "items.append(3)")

        assert task.context["items"].value == [1, 2, 3]



class TestSeedTask:
    def test_a_context_name_that_is_a_registered_tool_id_is_rejected(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], context_map={"prompt": "add"})

        with pytest.raises(ValueError, match="add"):
            _new_task(agent)

    def test_the_clash_message_names_the_clashing_tool_id(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], context_map={"prompt": "add"})

        with pytest.raises(ValueError, match=r"\['add'\] are also registered tool ids"):
            _new_task(agent)

    @pytest.mark.parametrize(
        "name", ["__attr__", "py_builtin", "__builtins__", "len", "id", "input", "_SUB_0", "_SUB_x"]
    )
    def test_a_reserved_context_name_is_rejected(self, name: str) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], context_map={"prompt": name})

        with pytest.raises(ValueError, match="are reserved"):
            _new_task(agent)

    @pytest.mark.parametrize("name", ["_hidden", "__random_name__"])
    def test_a_non_reserved_context_name_is_allowed(self, name: str) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], context_map={"prompt": name})

        _new_task(agent)

    def test_task_result_seeding_still_happens_before_the_clash_check(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        agent.get_conversation().commit(
            AgentRecord(user_prompt="q", generated_response="earlier", run_id="run-0"), {}
        )

        task = _new_task(agent)

        assert task.context["task_result_0"].value == "earlier"
        assert task.context["task_result_0"].readonly is True


class TestCommit:
    @staticmethod
    def _agent() -> StubToolStatementAgent:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        agent.sandbox.define(Point)
        agent.sandbox.add_import("import math")
        return agent

    def test_a_new_name_is_created_as_a_working_variable(self) -> None:
        agent = self._agent()
        task = _new_task(agent)

        agent._commit(task, {"x": 3})

        assert type(task.context["x"]) is WorkingVariable and task.context["x"].value == 3

    def test_an_existing_writable_name_is_rebound_keeping_its_description(self) -> None:
        agent = self._agent()
        agent.get_conversation().remember("total", 1, "Running total")
        task = _new_task(agent)

        agent._commit(task, {"total": 5})

        assert task.context["total"].value == 5
        assert task.context["total"].description == "Running total"

    def test_an_existing_readonly_name_is_skipped(self) -> None:
        agent = self._agent()
        agent.get_conversation().remember("limit", 10, readonly=True)
        task = _new_task(agent)

        agent._commit(task, {"limit": 99})

        assert task.context["limit"].value == 10

    def test_tool_defined_class_and_import_names_are_skipped(self) -> None:
        agent = self._agent()
        task = _new_task(agent)

        agent._commit(task, {"add": 1, "Point": 2, "math": 3, "kept": 4})

        assert "add" not in task.context and "Point" not in task.context and "math" not in task.context
        assert task.context["kept"].value == 4

    def test_callable_values_are_skipped(self) -> None:
        agent = self._agent()
        task = _new_task(agent)

        agent._commit(task, {"f": len, "g": lambda: 1, "cls": int, "n": 1})

        assert set(task.context) - {"prompt"} == {"n"}

    def test_dunders_are_skipped(self) -> None:
        agent = self._agent()
        task = _new_task(agent)

        agent._commit(task, {"__builtins__": {}, "__name__": "x", "__result__": 1, "n": 1})

        assert not any(name.startswith("__") for name in task.context)
        assert task.context["n"].value == 1

    def test_one_write_binds_the_whole_namespace(self) -> None:
        agent = self._agent()
        task = _new_task(agent)
        calls: list[dict[str, Any]] = []
        original = agent._write_context
        agent._write_context = lambda t, values, **kw: (calls.append(dict(values)), original(t, values, **kw))[1]  # type: ignore[method-assign]

        agent._commit(task, {"a": 1, "b": 2, "__result__": 3})

        assert calls == [{"a": 1, "b": 2}]


class TestCommitBindsNonData:
    def test_a_non_data_bind_is_held_for_the_run_but_not_offered_to_the_conversation(self) -> None:
        agent = make_stub_tool_statement_agent()
        agent.get_conversation().remember("m", 1)
        task = _new_task(agent)

        agent._commit(task, {"m": iter([1])})

        assert type(task.context["m"]) is WorkingVariable
        assert agent._context_to_commit(task, agent.get_conversation()) == {}

    def test_planact_answers_with_non_data_and_the_next_turn_still_runs(self) -> None:
        engine = FakeLLMEngine(["__result__ = iter([1])", "__result__ = 2"])
        agent = PlanActAgent(name="p", description="d", llm_engine=engine)

        assert list(agent.invoke({"prompt": "go"}).result) == [1]
        assert agent.invoke({"prompt": "again"}).result == 2

    def test_react_binds_a_non_data_value_and_uses_it_next_round(self) -> None:
        engine = FakeLLMEngine(["m = iter([1, 2])", "__result__ = list(m)"])
        agent = ReActAgent(name="r", description="d", llm_engine=engine)

        result = agent.invoke({"prompt": "go"})

        assert result.result == [1, 2]
        assert result.failed_call_count == 0


class TestInPlaceChangesPersist:
    @pytest.mark.parametrize("agent_cls", [PlanActAgent, ReActAgent])
    def test_an_in_place_change_to_a_held_variable_is_saved(self, agent_cls: Any) -> None:
        replies = ["items.append(4)\n__result__ = len(items)"] if agent_cls is PlanActAgent else [
            "items.append(4)", "__result__ = len(items)"
        ]
        engine = FakeLLMEngine(replies)
        agent = agent_cls(name="a", description="d", llm_engine=engine, context_map=["items"])
        agent.get_conversation().remember("items", [1, 2])

        assert agent.invoke({"prompt": "go"}).result == 3
        assert agent.get_conversation().context["items"].value == [1, 2, 4]

    def test_a_scratch_name_is_not_saved(self) -> None:
        engine = FakeLLMEngine(["tmp = [1]", "__result__ = len(tmp)"])
        agent = ReActAgent(name="r", description="d", llm_engine=engine)

        assert agent.invoke({"prompt": "go"}).result == 1
        assert "tmp" not in agent.get_conversation().context


class TestResultPayload:
    def test_failed_call_count_is_the_attempts_with_an_error(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add, fail_tool])
        task = _new_task(agent)
        for source in ("a = add(1, 2)", "b = add(1, fail_tool())"):
            _, attempt = agent.sandbox.run(source, {}, trace=True)
            task.attempts.append(attempt)

        payload = agent.result_payload_from_task(task, "done")

        assert payload["failed_call_count"] == 1
        assert payload["usage_report"].total_failed == 1  # the shared ToolAgent payload

    def test_a_task_with_no_attempts_has_zero_failures(self) -> None:
        agent = make_stub_tool_statement_agent()

        assert agent.result_payload_from_task(_new_task(agent), "done")["failed_call_count"] == 0

    def test_the_record_is_the_statement_record_over_attempts(self) -> None:
        agent = make_stub_tool_statement_agent()
        task = _new_task(agent)
        task.attempts.append(ScriptAttempt(source="a = 1"))
        task.regenerations_used = 1
        task.generated_response = "done"

        record = agent._build_record_from_task(task)

        assert type(record) is ToolStatementAgentRecord
        assert record.attempts == tuple(task.attempts) and record.regenerations_used == 1
