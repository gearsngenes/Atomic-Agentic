"""08_replanning_demo.py

Demonstrates PlanActAgent's opt-in repair round live: a task deliberately
shaped so the model is coerced -- unknowingly, not as a "handle this edge
case" test -- into making a call that raises, forcing a real repair round,
then recovers on its own using nothing but the failure feedback it is shown.

The trap: `divide(numerator, denominator)` is an ordinary, unguarded `a / b`.
The task hands the model three same-shaped rows of exam data to average via
`divide(total_points, number_of_students)` -- one row just happens to have
`number_of_students=0` (nobody in that class took the quiz). Nothing in the
task calls out that row as special, so the most natural first plan calls
`divide(0, 0)` for it exactly like the other two, raising `ZeroDivisionError`.

A repair is opt-in (`replanning_limit`, default 0). When the batch fails, the
agent shows the model a repair round: the statements that already completed
(their values stay bound) and the failure of this round. The repair plan
covers only what is left, so the model has no reason to special-case the row
until it has seen the failure.

After the run, prints `result.repair_rounds_used` / `result.regenerations_used`
alongside the reconstructed script and the failed statement(s), so the result,
the record and the raised failure all agree.
"""
import logging

from atomic_agentic.agents import PlanActAgent

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared_engine import llm_engine

logging.basicConfig(level=logging.INFO)

print("Testing PlanActAgent's repair round")


def divide(numerator: int, denominator: int) -> float:
    """Divide numerator by denominator. No zero-check -- a genuine
    unguarded division, the way a first draft of this function usually
    looks before anyone hits the edge case."""
    return numerator / denominator


# ──────────────────────────  SET-UP  ───────────────────────────
agent = PlanActAgent(
    name="Test_PlanActAgent",
    description="Testing repair rounds via a coerced divide-by-zero.",
    llm_engine=llm_engine,
    record_enabled=True,
    replanning_limit=2,
)
agent.sandbox.register_tool(divide)

# ──────────────────────────  TASK  ─────────────────────────────
# Class C's row is presented exactly like A and B's -- same shape, same
# wording -- so nothing hints it needs different handling. Whatever the
# model does about it happens only in the repair round, driven by the
# actual ZeroDivisionError it is shown, not a rule it was handed in advance.
task_prompt = """
Three classes took a pop quiz. For each class, compute its average score
as divide(total_points, number_of_students), then print each result as
'<class>: <average>'.

- Class A: total_points=170, number_of_students=2
- Class B: total_points=240, number_of_students=3
- Class C: total_points=0, number_of_students=0
"""

print("\n⇢ Executing quiz-average demo …")
result = agent.invoke({"prompt": task_prompt})

print("\n=== FINAL AGENT RESULT ===")
print(result.result)

print("\n=== BUDGET ACCOUNTING ===")
print(f"regenerations_used: {result.regenerations_used}")
print(f"repair_rounds_used: {result.repair_rounds_used}")

record = agent.get_conversation().records[-1]
print("\n=== EXECUTED SCRIPT (successful statements only) ===")
print(record.render_as_code())

if record.failed_statements:
    print("\n=== WHAT ACTUALLY FAILED (triggered the repair round) ===")
    for statement in record.failed_statements:
        for step in statement.steps:
            if step.error is not None:
                print(f"{statement.source}  ->  {step.error!r}")
else:
    print("\n(No failure recorded -- the model somehow avoided the trap on round 1.)")
