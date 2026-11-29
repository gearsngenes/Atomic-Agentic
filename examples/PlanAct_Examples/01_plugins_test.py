import logging
import math

from atomic_agentic.agents import PlanActAgent

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prebuilt_tools import EXPONENT_TOOLS, BASIC_MATH_TOOLS, CONSOLE_TOOLS

from shared_engine import llm_engine

logging.basicConfig(level=logging.INFO)

print("Testing Task Decomposition and Printing capabilities")

# ──────────────────────────  SET-UP  ───────────────────────────
agent = PlanActAgent(
    name="Test_PlanAct",
    description="Testing the prebuilt plugins with one-shot planning + execution.",
    llm_engine=llm_engine,
    record_enabled=True,
    replanning_limit=2,
)

# Register tool lists
# agent.register_tools(EXPONENT_TOOLS)
# agent.register_tools(BASIC_MATH_TOOLS)
# agent.register_tools(CONSOLE_TOOLS)

# pi as a readonly context variable: the model sees it in its context block and
# can reference it as PI, but a plan cannot reassign it.
agent.get_conversation().remember("PI", math.pi, "The mathematical constant pi.", readonly=True)

# ──────────────────────────  TASK  ─────────────────────────────
task_prompt = """
1) Compute the area of a circle with a radius of 5 [A(r) = pi * r^2].
2) Compute the length of the hypotenuse of a triangle with legs a=3, b=4
3) Compute the volume of a cylinder with radius of 2 and height of 10 [V(r, h) = pi * r^2 * h].

Print each result as #) <question>: <answer> and print them IN THE ORDER GIVEN ORDER ABOVE.
"""

print("\n⇢ Executing math demo …")
result = agent.invoke({"prompt": task_prompt})
from pprint import pprint
print("\n=== FINAL AGENT RESULT ===")
pprint(result)
print("EXECUTED CALLS AFTER MATH DEMO:")
print(agent.get_conversation().records[-1].render_as_code())
agent.clear_memory()
