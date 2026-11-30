"""01_builtin_test.py

Basic decomposition test with no tools registered at all: only a readonly PI
context variable. The whole three-part math task below is solvable with bare
arithmetic (power and square root via `**`) plus allowed Python builtins
(`print`), so this shows that PlanActAgent's builtin-call grammar covers basic
math without a tool list.

After the run, prints the reconstructed source via the record's
render_as_code(), showing exactly what the agent executed, not just its final
answer.
"""
import logging
import math

from atomic_agentic.agents import PlanActAgent

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared_engine import llm_engine

logging.basicConfig(level=logging.INFO)

print("Testing builtin calls with PlanActAgent's one-shot planning")

# ──────────────────────────  SET-UP  ───────────────────────────
agent = PlanActAgent(
    name="Test_PlanActAgent",
    description="Testing builtin-only planning and execution.",
    llm_engine=llm_engine,
    record_enabled=True,
    replanning_limit=2,
)

# No tools registered -- the task below is solvable via bare arithmetic and
# Python builtins alone (see the module docstring).

# pi as a readonly context variable: the model sees it in its context block and
# can use it by name, but a plan cannot reassign it.
agent.get_conversation().remember(
    "PI", math.pi, "The mathematical constant pi.", readonly=True
)

# ──────────────────────────  TASK  ─────────────────────────────
task_prompt = """
Answer ONLY these questions and call 'print' on their results as
'<question #>) <question>: <answer>' format:
1) Compute the area of a circle with a radius of 5.
2) Compute the length of the hypotenuse of a triangle with legs a=3, b=4
3) Compute the volume of a cylinder with radius of 2 and height of 10.
"""

print("\n⇢ Executing math demo …")
result = agent.invoke({"prompt": task_prompt})

print("\n=== FINAL AGENT RESULT ===")
print(result.result)

record = agent.get_conversation().records[-1]
print("\n=== EXECUTED SCRIPT ===")
print(record.render_as_code())
