from __future__ import annotations

import pytest

from atomic_agentic.exceptions import (
    LLMCallBudgetError,
    RegenerationBudgetError,
    ReplanningBudgetError,
    RewriteBudgetError,
    ScriptContainmentError,
    ScriptTimeoutError,
    TraversalLimitError,
)
import atomic_agentic.exceptions as exceptions_pkg
import atomic_agentic.exceptions.core as exceptions_core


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
            "ScriptContainmentError",
        ],
    )
    def test_exported_from_package_and_core(self, name: str) -> None:
        assert name in exceptions_pkg.__all__
        assert name in exceptions_core.__all__
        assert getattr(exceptions_pkg, name) is getattr(exceptions_core, name)

    def test_script_containment_error_is_an_ordinary_exception(self) -> None:
        assert issubclass(ScriptContainmentError, RuntimeError)
        assert not issubclass(ScriptContainmentError, ScriptTimeoutError)

    def test_script_timeout_error_is_a_base_exception(self) -> None:
        assert issubclass(ScriptTimeoutError, BaseException)
        assert not issubclass(ScriptTimeoutError, Exception)
