from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.agents.toolagent import ToolAgent
from atomic_agentic.agents.toolstatementagent import ToolStatementAgent
from atomic_agentic.exceptions import AgentInvocationError, ToolAgentError
from atomic_agentic.models.agents.records import AgentRecord
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.utils.statements import compile_statements, run_statement

from ..fake_engines import FakeLLMEngine
from .conftest import StubToolStatementAgent, add, make_stub_tool_statement_agent

_HOOKS = (
    "think", "async_think", "act", "async_act",
    "_render_steps", "_render_directive",
)


def _new_task(agent: ToolAgent, prompt: str = "next", **extra_inputs: Any) -> Any:
    task = agent.create_task(agent.filter_inputs({"prompt": prompt, **extra_inputs}))
    task.user_prompt = prompt
    return task


def _statement(source: str, agent: ToolAgent) -> Any:
    """Compile one statement and run it against the agent's own tools."""
    statement = compile_statements(source, Sandbox(), limit=1)[0][0]
    return run_statement(statement, {}, agent.sandbox.dispatch_tools)


class TestToolStatementAgentContract:
    def test_cannot_be_instantiated_directly(self) -> None:
        with pytest.raises(TypeError):
            ToolStatementAgent(  # type: ignore[abstract]
                name="a", description="d", llm_engine=FakeLLMEngine([]),
            )

    def test_abstract_set_is_exactly_the_six_hooks(self) -> None:
        assert ToolStatementAgent.__abstractmethods__ == frozenset(_HOOKS)

    def test_prepare_defaults_to_a_no_op(self) -> None:
        agent = make_stub_tool_statement_agent()
        task = _new_task(agent)

        assert agent.prepare(task) is task

    def test_the_stub_implements_every_hook(self) -> None:
        assert StubToolStatementAgent.__abstractmethods__ == frozenset()

    def test_planact_and_react_are_subclasses(self) -> None:
        assert issubclass(PlanActAgent, ToolStatementAgent)
        assert issubclass(ReActAgent, ToolStatementAgent)

    def test_it_defines_no_constructor_of_its_own(self) -> None:
        assert "__init__" not in vars(ToolStatementAgent)


class TestNamespace:
    def test_namespace_reads_the_context_values(self) -> None:
        agent = make_stub_tool_statement_agent()
        fake = SimpleNamespace(context={"a": SimpleNamespace(value=1), "b": SimpleNamespace(value="z")})
        assert agent._namespace(fake) == {"a": 1, "b": "z"}



class TestSeedTask:
    def test_a_context_name_that_is_a_registered_tool_id_is_rejected(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], inputs_to_context={"prompt": "add"})

        with pytest.raises(AgentInvocationError, match="add"):
            _new_task(agent)

    def test_the_clash_message_names_the_clashing_tool_id(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], inputs_to_context={"prompt": "add"})

        with pytest.raises(AgentInvocationError, match=r"\['add'\] are also registered tool ids"):
            _new_task(agent)

    @pytest.mark.parametrize(
        "name", ["__attr__", "py_builtin", "__result__", "__builtins__", "len", "id", "input", "_SUB_0", "_SUB_x"]
    )
    def test_a_reserved_context_name_is_rejected(self, name: str) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], inputs_to_context={"prompt": name})

        with pytest.raises(AgentInvocationError, match="are reserved"):
            _new_task(agent)

    @pytest.mark.parametrize("name", ["_hidden", "__random_name__"])
    def test_a_non_reserved_context_name_is_allowed(self, name: str) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], inputs_to_context={"prompt": name})

        _new_task(agent)

    def test_task_result_seeding_still_happens_before_the_clash_check(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        agent.get_conversation().commit(
            AgentRecord(user_prompt="q", generated_response="earlier", run_id="run-0"), {}
        )

        task = _new_task(agent)

        assert task.context["task_result_0"].value == "earlier"
        assert task.context["task_result_0"].readonly is True


class TestExhaustionDetail:
    def test_empty_with_no_round_failures(self) -> None:
        agent = make_stub_tool_statement_agent()

        assert agent._exhaustion_detail(_new_task(agent)) == ""

    def test_renders_the_round_failures(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)
        task.round_failures.append(_statement("x = add(1, 'a', 3)", agent))

        detail = agent._exhaustion_detail(task)

        assert detail.startswith("Failures this round:\n")
        assert "x = add(1, 'a', 3)" in detail

    def test_the_exhaustion_message_ends_with_the_detail_after_the_feedback(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add], regeneration_limit=0)
        task = _new_task(agent)
        task.round_failures.append(_statement("x = add(1, 'a', 3)", agent))

        with pytest.raises(ToolAgentError) as caught:
            agent._reject_draft(task, "d", "issue", 0)

        message = str(caught.value)
        assert "Last feedback: issue\n\nFailures this round:\n" in message
        assert "x = add(1, 'a', 3)" in message.split("Failures this round:\n", 1)[1]

    def test_no_failures_leaves_the_message_at_the_feedback(self) -> None:
        agent = make_stub_tool_statement_agent(regeneration_limit=0)

        with pytest.raises(ToolAgentError) as caught:
            agent._reject_draft(_new_task(agent), "d", "issue", 0)

        assert str(caught.value).endswith("Last feedback: issue")


class TestCommit:
    def test_success_is_filed_and_its_target_bound(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)

        failed = agent._commit(task, [_statement("x = add(1, 2)", agent)])

        assert failed == []
        assert [s.source for s in task.completed] == ["x = add(1, 2)"]
        assert task.context["x"].value == 3
        assert task.changed_context == {"x"}

    def test_failure_is_filed_and_returned_without_binding(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)

        failed = agent._commit(task, [_statement("x = add(1, 'a', 3)", agent)])

        assert [s.source for s in failed] == ["x = add(1, 'a', 3)"]
        assert task.failed_statements == failed
        assert task.completed == []
        assert "x" not in task.context

    def test_a_bare_call_value_is_discarded(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)

        agent._commit(task, [_statement("add(1, 2)", agent)])

        assert len(task.completed) == 1
        assert task.changed_context == set()
        assert not any(name.startswith("__r") for name in task.context)

    def test_a_batch_binds_every_success_even_when_another_failed(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)
        results = [
            _statement("a = add(1, 2)", agent),
            _statement("b = add(1, 'x', 3)", agent),
            _statement("c = add(4, 5)", agent),
        ]

        failed = agent._commit(task, results)

        assert [s.target for s in failed] == ["b"]
        assert [s.target for s in task.completed] == ["a", "c"]
        assert (task.context["a"].value, task.context["c"].value) == (3, 9)
        assert task.changed_context == {"a", "c"}

    def test_writes_the_context_once_per_commit(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)
        calls: list[dict[str, Any]] = []
        original = agent._write_context
        agent._write_context = lambda t, values, **kw: (calls.append(dict(values)), original(t, values, **kw))[1]  # type: ignore[method-assign]

        agent._commit(task, [_statement("a = add(1, 2)", agent), _statement("b = add(3, 4)", agent)])

        assert calls == [{"a": 3, "b": 7}]


class TestCommitRefusesNonData:
    @pytest.mark.parametrize("source", ["m = iter([1, 2])", "m = zip([1], [2])"])
    def test_a_non_data_bind_is_a_failed_statement(self, source: str) -> None:
        agent = make_stub_tool_statement_agent()
        task = _new_task(agent)

        failed = agent._commit(task, [_statement(source, agent)])

        assert [s.source for s in failed] == [source]
        assert failed[0].status == "failed"
        assert isinstance(failed[0].steps[-1].error, TypeError)
        assert "one-shot iterator" in str(failed[0].steps[-1].error)
        assert task.failed_statements == failed
        assert task.completed == [] and task.changed_context == set()

    def test_the_other_successes_of_the_batch_still_bind(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)

        failed = agent._commit(
            task, [_statement("a = add(1, 2)", agent), _statement("m = iter([1])", agent)]
        )

        assert [s.target for s in failed] == ["m"]
        assert task.changed_context == {"a"}

    @pytest.mark.parametrize(
        "source", ["iter([1])", "t = type(1)", "d = dict(zip([1], [2]))", "r = range(3)"]
    )
    def test_discarded_class_and_nested_values_are_fine(self, source: str) -> None:
        agent = make_stub_tool_statement_agent()

        assert agent._commit(_new_task(agent), [_statement(source, agent)]) == []

    def test_a_non_data_return_is_kept(self) -> None:
        agent = make_stub_tool_statement_agent()
        task = _new_task(agent)

        assert agent._commit(task, [_statement("return zip([1], [2])", agent)]) == []
        assert list(task.completed[0].value) == [(1, 2)]

    def test_planact_answers_with_non_data_and_the_next_turn_still_runs(self) -> None:
        engine = FakeLLMEngine(["return iter([1])", "return 2"])
        agent = PlanActAgent(name="p", description="d", llm_engine=engine)

        assert list(agent.invoke({"prompt": "go"}).result) == [1]
        assert agent.invoke({"prompt": "again"}).result == 2

    def test_react_sees_the_note_and_recovers(self) -> None:
        engine = FakeLLMEngine(["m = iter([1, 2])", "return list(iter([1, 2]))"])
        agent = ReActAgent(name="r", description="d", llm_engine=engine)

        result = agent.invoke({"prompt": "go"})

        assert result.result == [1, 2]
        assert result.failed_call_count == 1

    def test_planact_without_repairs_raises_chained_from_the_type_error(self) -> None:
        agent = PlanActAgent(
            name="p", description="d", llm_engine=FakeLLMEngine(["x = iter([1])"])
        )

        with pytest.raises(ToolAgentError) as caught:
            agent.invoke({"prompt": "go"})

        assert isinstance(caught.value.__cause__, TypeError)


class TestResultPayload:
    def test_a_completed_and_a_failed_statement_fill_the_statement_fields(self) -> None:
        agent = make_stub_tool_statement_agent(sandbox=[add])
        task = _new_task(agent)
        agent._commit(task, [_statement("a = add(1, 2)", agent), _statement("b = add(1, 'x', 3)", agent)])
        task.regenerations_used = 2

        payload = agent.result_payload_from_task(task, "done")

        report = payload["usage_report"]
        assert [(r.tool_name, r.call_count) for r in report.by_tool] == [("add", 2)]
        assert payload["failed_call_count"] == 1
        assert payload["regenerations_used"] == 2

    def test_a_task_with_no_statements_has_an_empty_report_and_zero_failures(self) -> None:
        agent = make_stub_tool_statement_agent()

        payload = agent.result_payload_from_task(_new_task(agent), "done")

        assert payload["usage_report"].by_tool == ()
        assert payload["usage_report"].total_dispatched == 0
        assert payload["failed_call_count"] == 0
        assert payload["regenerations_used"] == 0
