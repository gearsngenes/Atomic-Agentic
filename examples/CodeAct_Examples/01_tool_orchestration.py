"""01_tool_orchestration.py

CodeActAgent: the model writes one Python script that calls your tools as plain
functions, with loops, conditionals and its own helpers, and the script runs in
a restricted sandbox. The answer is whatever the script puts in ``__result__``.

``exchange_rate`` returns a sentence, not a number, and its docstring does not
say so. A first script often fails on it; with ``rewrite_limit`` the model is
shown the failed script, its traceback and what it printed, and writes a new
one. The printout shows every script that ran.

The sandbox runs in this process and is not OS-level isolation: see "Limits" in
the README before giving it untrusted input.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import CodeActAgent

from shared_engine import llm_engine


def list_orders() -> list[dict]:
    """Today's orders, each {"customer": str, "items": list of item names}.
    A customer may have several orders."""
    return [
        {"customer": "ana", "items": ["coffee", "bagel"]},
        {"customer": "bo", "items": ["tea", "muffin"]},
        {"customer": "ana", "items": ["tea"]},
    ]


def price_of(item: str) -> float:
    """Price in USD of one menu item. Raises for an item not on the menu."""
    return {"coffee": 4.0, "tea": 3.0, "bagel": 2.5}[item]


def exchange_rate(currency: str) -> str:
    """The current rate from USD to the given currency."""
    return f"rate: 0.9 {currency} per USD"


agent = CodeActAgent(
    name="Cafe_Analyst",
    description="Answers questions about the cafe's orders by writing a script.",
    llm_engine=llm_engine,
    sandbox=[list_orders, price_of, exchange_rate],
    rewrite_limit=2,
)

task = (
    "What did each customer spend today, in euros? Also list any ordered item "
    "that has no price."
)
result = agent.invoke({"prompt": task})
record = agent.get_conversation().records[-1]

print(f"TASK: {task}")
print(f"ATTEMPTS: {len(record.attempts)} (rewrites used: {result.rewrites_used} of 2)")
for number, attempt in enumerate(record.attempts, start=1):
    print(f"\n--- script {number} of {len(record.attempts)} ({attempt.status}) ---")
    print(attempt.source.rstrip())
    if attempt.error is not None:
        print(f"--- failed with: {attempt.error}")

print(f"\nRESULT: {result.result}")
print(f"REWRITES USED: {result.rewrites_used}")
print(f"TOOL CALLS: {result.usage_report.total_dispatched}")
