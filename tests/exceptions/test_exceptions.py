from __future__ import annotations

import pytest

from atomic_agentic.exceptions import (
    AgentError,
    AgentInvocationError,
    BlackboardParseError,
    DependencyFailedError,
    LLMCallBudgetError,
    LLMEngineError,
    RegenerationBudgetError,
    RemoteInvocationError,
    ReplanningBudgetError,
    RewriteBudgetError,
    SchemaError,
    ScriptTimeoutError,
    ToolAgentError,
    ToolDefinitionError,
    ToolError,
    ToolInvocationError,
    ToolRegistrationError,
    TraversalLimitError,
)
import atomic_agentic.exceptions as exceptions_pkg
import atomic_agentic.exceptions.core as exceptions_core
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.utils.script import parse_statement


class TestLLMEngineErrors:
    def test_llm_engine_error_is_runtime_error(self) -> None:
        assert issubclass(LLMEngineError, RuntimeError)

    def test_llm_engine_error_can_be_raised_and_caught(self) -> None:
        with pytest.raises(LLMEngineError):
            raise LLMEngineError("engine failed")


class TestToolErrors:
    def test_tool_definition_error_inherits_tool_error(self) -> None:
        assert issubclass(ToolDefinitionError, ToolError)

    def test_tool_invocation_error_inherits_tool_error(self) -> None:
        assert issubclass(ToolInvocationError, ToolError)

    @pytest.mark.parametrize(
        "error_type",
        [
            ToolDefinitionError,
            ToolInvocationError,
        ],
    )
    def test_tool_errors_can_be_caught_as_tool_error(
        self,
        error_type: type[Exception],
    ) -> None:
        with pytest.raises(ToolError):
            raise error_type("tool error")


class TestAgentErrors:
    def test_agent_invocation_error_inherits_agent_error(self) -> None:
        assert issubclass(AgentInvocationError, AgentError)

    def test_agent_error_inherits_runtime_error(self) -> None:
        assert issubclass(AgentError, RuntimeError)

    def test_agent_invocation_error_can_be_caught_as_agent_error(self) -> None:
        with pytest.raises(AgentError):
            raise AgentInvocationError("agent invocation failed")


class TestToolAgentErrors:
    def test_tool_registration_error_inherits_tool_agent_error(self) -> None:
        assert issubclass(ToolRegistrationError, ToolAgentError)

    def test_tool_agent_error_inherits_runtime_error(self) -> None:
        assert issubclass(ToolAgentError, RuntimeError)

    def test_tool_registration_error_can_be_caught_as_tool_agent_error(self) -> None:
        with pytest.raises(ToolAgentError):
            raise ToolRegistrationError("registration failed")


class TestSchemaError:
    def test_schema_error_inherits_value_error(self) -> None:
        assert issubclass(SchemaError, ValueError)

    def test_schema_error_can_be_caught_as_value_error(self) -> None:
        with pytest.raises(ValueError):
            raise SchemaError("bad schema")


class TestRemoteInvocationError:
    def test_remote_invocation_error_is_exception(self) -> None:
        assert issubclass(RemoteInvocationError, Exception)

    def test_carries_message_error_type_and_function_name(self) -> None:
        exc = RemoteInvocationError(
            "something went wrong",
            error_type="ToolInvocationError",
            function_name="my_tool",
        )

        assert str(exc) == "something went wrong"
        assert exc.error_type == "ToolInvocationError"
        assert exc.function_name == "my_tool"

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(RemoteInvocationError) as exc_info:
            raise RemoteInvocationError(
                "remote failure",
                error_type="AgentError",
                function_name="run_agent",
            )

        assert exc_info.value.error_type == "AgentError"
        assert exc_info.value.function_name == "run_agent"


class TestBlackboardParseError:
    def test_is_a_runtime_error_not_a_tool_agent_error(self) -> None:
        # Sibling to ToolAgentError, not a subclass -- ScriptAgent is a new
        # sibling family, not a ToolAgent subclass.
        assert issubclass(BlackboardParseError, RuntimeError)
        assert not issubclass(BlackboardParseError, ToolAgentError)

    def test_can_be_raised_and_caught_with_message(self) -> None:
        with pytest.raises(BlackboardParseError, match="boom"):
            raise BlackboardParseError("boom")

    def test_chains_the_original_exception_via_cause(self) -> None:
        with pytest.raises(BlackboardParseError) as exc_info:
            parse_statement("x = 1 / 0", Sandbox())

        assert isinstance(exc_info.value.__cause__, ZeroDivisionError)


class TestDependencyFailedError:
    """
    Standalone coverage only -- this class is exported but not wired into
    any live ScriptAgent code path yet (see its own docstring: not raised anywhere in
    ``src``). No
    test here asserts it's triggered by a real parse/resolve/dispatch call.
    """

    def test_message_format(self) -> None:
        cause = ValueError("boom")
        exc = DependencyFailedError("arg_name", "dep_id", cause)

        assert str(exc) == "argument 'arg_name' depends on 'dep_id', which failed: ValueError('boom')"

    def test_stores_arg_name_dependency_identifier_and_cause_unstringified(self) -> None:
        cause = ValueError("boom")
        exc = DependencyFailedError("arg_name", "dep_id", cause)

        assert exc.arg_name == "arg_name"
        assert exc.dependency_identifier == "dep_id"
        assert exc.cause is cause

    def test_cause_chaining_bottoms_out_at_the_real_originating_exception(self) -> None:
        root = ValueError("root")
        inner = DependencyFailedError("c", "d", root)
        outer = DependencyFailedError("a", "b", inner)

        assert outer.cause is inner
        assert outer.cause.cause is root


_BUDGET_SUBCLASSES = [
    RegenerationBudgetError,
    ReplanningBudgetError,
    RewriteBudgetError,
]


class TestLLMCallBudgetErrors:
    @pytest.mark.parametrize("error_type", [LLMCallBudgetError, *_BUDGET_SUBCLASSES])
    def test_is_a_runtime_error(self, error_type: type[Exception]) -> None:
        assert issubclass(error_type, RuntimeError)

    @pytest.mark.parametrize("error_type", _BUDGET_SUBCLASSES)
    def test_subclasses_derive_from_the_base(self, error_type: type[Exception]) -> None:
        assert issubclass(error_type, LLMCallBudgetError)

    def test_subclasses_are_distinct_siblings(self) -> None:
        for first in _BUDGET_SUBCLASSES:
            for second in _BUDGET_SUBCLASSES:
                if first is not second:
                    assert not issubclass(first, second)

    @pytest.mark.parametrize("error_type", [LLMCallBudgetError, *_BUDGET_SUBCLASSES])
    def test_carries_message_and_limit(self, error_type: type[LLMCallBudgetError]) -> None:
        exc = error_type("failed after 3", limit=3)

        assert str(exc) == "failed after 3"
        assert exc.limit == 3

    @pytest.mark.parametrize("error_type", _BUDGET_SUBCLASSES)
    def test_caught_by_base_and_by_own_class(self, error_type: type[LLMCallBudgetError]) -> None:
        with pytest.raises(LLMCallBudgetError):
            raise error_type("spent", limit=1)
        with pytest.raises(error_type):
            raise error_type("spent", limit=1)

    def test_not_caught_by_a_sibling(self) -> None:
        with pytest.raises(RewriteBudgetError):
            with pytest.raises(ReplanningBudgetError):
                raise RewriteBudgetError("spent", limit=1)

    @pytest.mark.parametrize("error_type", [LLMCallBudgetError, *_BUDGET_SUBCLASSES])
    def test_limit_is_keyword_only(self, error_type: type[LLMCallBudgetError]) -> None:
        with pytest.raises(TypeError):
            error_type("spent", 3)  # type: ignore[misc]

    @pytest.mark.parametrize("error_type", [LLMCallBudgetError, *_BUDGET_SUBCLASSES])
    def test_not_a_tool_agent_error(self, error_type: type[Exception]) -> None:
        assert not issubclass(error_type, ToolAgentError)


class TestTraversalLimitError:
    def test_is_a_runtime_error_outside_the_budget_family(self) -> None:
        assert issubclass(TraversalLimitError, RuntimeError)
        assert not issubclass(TraversalLimitError, LLMCallBudgetError)

    def test_carries_message_limit_and_pending(self) -> None:
        exc = TraversalLimitError("cap reached", limit=50, pending=("a", "b"))

        assert str(exc) == "cap reached"
        assert exc.limit == 50
        assert exc.pending == ("a", "b")

    def test_limit_and_pending_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            TraversalLimitError("cap reached", 50, pending=("a",))  # type: ignore[misc]
        with pytest.raises(TypeError):
            TraversalLimitError("cap reached", 50, ("a",))  # type: ignore[misc]

    def test_can_be_caught_as_runtime_error(self) -> None:
        with pytest.raises(RuntimeError):
            raise TraversalLimitError("cap reached", limit=1, pending=())


class TestExceptionExports:
    @pytest.mark.parametrize(
        "name",
        [
            "LLMCallBudgetError",
            "RegenerationBudgetError",
            "ReplanningBudgetError",
            "RewriteBudgetError",
            "TraversalLimitError",
            "ScriptTimeoutError",
        ],
    )
    def test_exported_from_package_and_core(self, name: str) -> None:
        assert name in exceptions_pkg.__all__
        assert name in exceptions_core.__all__
        assert getattr(exceptions_pkg, name) is getattr(exceptions_core, name)

    def test_script_timeout_error_is_a_base_exception(self) -> None:
        assert issubclass(ScriptTimeoutError, BaseException)
        assert not issubclass(ScriptTimeoutError, Exception)
