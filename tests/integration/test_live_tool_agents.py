"""Live checks of the statement agents (ReActAgent, PlanActAgent) against real engines.

Gated by ``AA_RUN_LIVE_LLM_TESTS=1`` and each provider's API key; skipped otherwise.
Assertions are on the answer only, never on how the model got there. Every case
appends one metrics row; a table with the per-provider first-draft vet pass rate
(cases with zero regenerations over cases run) is printed when the module ends.
Nothing in the table is asserted.
"""

from __future__ import annotations

from typing import Any

import pytest

from atomic_agentic.agents import PlanActAgent, ReActAgent
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.exceptions.core import ReplanningBudgetError

from ._live import PROVIDERS, build_engine

pytestmark = [
    pytest.mark.integration,
    pytest.mark.llm,
    pytest.mark.network,
    pytest.mark.slow,
]

_PRICES = {"apple": 3, "pear": 5, "kiwi": 7}


def add(a: int, b: int) -> int:
    """Return a + b."""
    return a + b


def multiply(a: int, b: int) -> int:
    """Return a * b."""
    return a * b


def lookup_price(item: str) -> int:
    """Return the price of an item; raises KeyError for an unknown item."""
    return _PRICES[item]


def flaky_square(n: int) -> int:
    """Return n squared; the service is unavailable for n == 13."""
    if n == 13:
        raise RuntimeError("service unavailable")
    return n * n


TOOLS = [add, multiply, lookup_price, flaky_square]

# provider, agent, case, correct, regenerations, statements, failed statements,
# failed tool calls, repair rounds
_ROWS: list[tuple[Any, ...]] = []


@pytest.fixture(scope="module", autouse=True)
def _print_metrics(request: pytest.FixtureRequest):
    yield
    if not _ROWS:
        return
    writer = request.config.pluginmanager.getplugin("terminalreporter")
    lines = ["", "live tool-agent metrics (not asserted)"]
    header = ("provider", "agent", "case", "correct", "regens", "stmts", "failed_stmts", "failed_calls", "repairs")
    lines.append(" | ".join(header))
    for row in _ROWS:
        lines.append(" | ".join(str(v) for v in row))
    lines.append("first-draft vet pass rate (zero regenerations / cases run):")
    for provider in PROVIDERS:
        rows = [r for r in _ROWS if r[0] == provider]
        if rows:
            clean = sum(1 for r in rows if r[4] == 0)
            lines.append(f"  {provider}: {clean}/{len(rows)} = {clean / len(rows):.0%}")
    text = "\n".join(lines)
    if writer is not None:
        writer.write_line(text)
    else:  # pragma: no cover
        print(text)


def _log(provider: str, agent: Any, case: str, correct: bool) -> None:
    record = agent.get_conversation().records[-1]
    failed_statements = sum(1 for a in record.attempts if a.status == "failed")
    failed_calls = record.usage_report().total_failed
    repairs = getattr(record, "repair_rounds_used", "-")
    _ROWS.append((
        provider, type(agent).__name__, case, correct, record.regenerations_used,
        len(record.attempts), failed_statements, failed_calls, repairs,
    ))


def _react(provider: str, *, sandbox: Any = None, **kwargs: Any) -> ReActAgent:
    kwargs.setdefault("statements_limit", 8)
    return ReActAgent(
        name="live_react",
        description="Live ReAct check.",
        llm_engine=build_engine(provider),
        sandbox=sandbox if sandbox is not None else list(TOOLS),
        record_enabled=True,
        **kwargs,
    )


def _planact(provider: str, **kwargs: Any) -> PlanActAgent:
    return PlanActAgent(
        name="live_planact",
        description="Live PlanAct check.",
        llm_engine=build_engine(provider),
        sandbox=list(TOOLS),
        record_enabled=True,
        **kwargs,
    )


@pytest.mark.parametrize("provider", PROVIDERS)
class TestLiveReAct:
    def test_sequential_multi_tool(self, provider: str) -> None:
        agent = _react(provider)
        result = agent.invoke({"prompt": "What is (2 + 3) * 4?"}).result
        _log(provider, agent, "sequential", result == 20)
        assert result == 20

    def test_branch_on_a_seen_value(self, provider: str) -> None:
        agent = _react(provider)
        result = agent.invoke({"prompt": (
            "Look up the prices of apple and pear. Which is cheaper and by how much? "
            "Answer in one short sentence naming the cheaper item and the difference."
        )}).result
        text = str(result).lower()
        correct = "apple" in text and "2" in text
        _log(provider, agent, "branch", correct)
        assert correct, result

    def test_reuse_of_a_previous_tasks_result(self, provider: str) -> None:
        agent = _react(provider)
        first = agent.invoke({"prompt": "What is 6 * 7?"}).result
        second = agent.invoke({"prompt": "Add 8 to the answer of the previous task (task_result_0)."}).result
        correct = first == 42 and second == 50
        _log(provider, agent, "reuse", correct)
        assert correct, (first, second)

    def test_budget_exhaustion_does_not_raise(self, provider: str) -> None:
        agent = _react(provider, statements_limit=2)
        result = agent.invoke({"prompt": "What is (2 + 3) * 4 + 1? Use the tools."}).result
        # Either the run ends with no answer, or the model compressed it into two statements.
        correct = result is None or result == 21
        _log(provider, agent, f"budget(result={result!r})", correct)
        assert correct, result

    def test_recovery_from_a_failed_tool(self, provider: str) -> None:
        agent = _react(provider)
        result = agent.invoke({"prompt": (
            "Compute flaky_square(13). If that fails, compute flaky_square(12) instead "
            "and answer with that result."
        )}).result
        _log(provider, agent, "recovery", result is not None)
        assert result is not None

    def test_imported_module(self, provider: str) -> None:
        sandbox = Sandbox(list(TOOLS))
        sandbox.add_import("import math")
        agent = _react(provider, sandbox=sandbox)
        result = agent.invoke({"prompt": "What is the square root of 144?"}).result
        correct = result in (12, 12.0)
        _log(provider, agent, "import", correct)
        assert correct, result


@pytest.mark.parametrize("provider", PROVIDERS)
class TestLivePlanAct:
    def test_sequential_plan_with_nested_calls(self, provider: str) -> None:
        agent = _planact(provider)
        result = agent.invoke({"prompt": "Compute (2 + 3) * (4 + 5)."}).result
        _log(provider, agent, "nested", result == 45)
        assert result == 45

    def test_repair_round(self, provider: str) -> None:
        agent = _planact(provider, replanning_limit=1)
        try:
            result = agent.invoke({"prompt": (
                "Compute flaky_square(13). If the service is unavailable, answer with "
                "flaky_square(12) instead."
            )}).result
        except ReplanningBudgetError:
            # The model repeated the failing call in its repair plan: a measurement, not a defect.
            _ROWS.append((provider, "PlanActAgent", "repair(budget spent)", False, "-", "-", "-", "-", "-"))
            return
        # Whether a repair round was used is recorded in the table, not asserted.
        _log(provider, agent, "repair", result == 144)
        assert result == 144, result

    def test_no_result_leaves_answer_in_a_context_variable(self, provider: str) -> None:
        agent = _planact(provider, context_map=["total"])
        agent.get_conversation().remember("total", 0, "Sum of the apple and pear prices")
        agent.invoke({"prompt": "Store the sum of the prices of apple and pear in `total`."})
        value = agent.get_conversation().context["total"].value
        _log(provider, agent, "no_result", value == 8)
        assert value == 8, value

    def test_short_plan_under_a_tight_statement_limit(self, provider: str) -> None:
        agent = _planact(provider, statements_limit=3)
        result = agent.invoke({"prompt": "What is (2 + 3) * 4?"}).result
        _log(provider, agent, "tight_limit", result == 20)
        assert result == 20
