"""01_tool_orchestrator_test.py

ReActAgent iteratively orchestrating math + console tools to solve a
multi-step arithmetic task: one Python statement generated, checked and
run per round, reacting to each result before deciding the next.

Analogous to PlanAct_Examples/01_builtin_test.py, but no upfront plan is ever
written -- each round's single best next statement is decided fresh against
everything completed so far this run.
"""
import logging
import math

from atomic_agentic.agents import ReActAgent

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prebuilt_tools import BASIC_MATH_TOOLS, CONSOLE_TOOLS, EXPONENT_TOOLS

from shared_engine import llm_engine

logging.basicConfig(level=logging.INFO)

orchestrator = ReActAgent(
    name="MathOrchestrator",
    description="Orchestrates math + console tools to solve multi-step arithmetic tasks.",
    llm_engine=llm_engine,
    records_window=20,    # send-window (turns) to the model
    statements_limit=15,  # max statements (rounds) per run; the last one must be a return
    record_enabled=True,
    
)

orchestrator.sandbox.register_tools(BASIC_MATH_TOOLS)
orchestrator.sandbox.register_tools(CONSOLE_TOOLS)
orchestrator.sandbox.register_tools(EXPONENT_TOOLS)  # power/sqrt -- the task below needs both

# A fixed value the model may reference as PI: a readonly context variable
# on the agent's conversation.
orchestrator.get_conversation().remember(
    "PI", math.pi, "The mathematical constant pi.", readonly=True,
)

task = """
Solve EACH question and print its result:
1) The area of a circle with a radius of 5 (pi * r^2).
2) The hypotenuse length of a triangle with legs a=3, b=4
3) The volume of a cylinder with radius of 2 and height of 10 (pi * r^2 * h).

Print each question-answer pair after solving it in the format:
"<question>: <calculated_answer>\n"

Stop once you've answered each question. Return None.
"""

final_result = orchestrator.invoke({"prompt": task})

print(f"\nFinal Result: {final_result.result}")

print("\nExecuted statements:\n")
print(orchestrator.get_conversation().records[-1].render_as_code())
