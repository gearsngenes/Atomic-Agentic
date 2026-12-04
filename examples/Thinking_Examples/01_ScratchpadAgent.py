"""01_ScratchpadAgent.py

ScratchpadAgent: free-form thinking rounds, then a reply.

Each round the model adds one thought that builds on the earlier ones, then
the agent answers from them. This example shows two things:

- A ``{placeholder}`` in ``thinking_instructions`` becomes an input of the
  agent, supplied at call time (here ``focus``).
- ``stop_early=True`` lets the model end thinking before the cap; the result
  reports how many thoughts it actually used.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import ScratchpadAgent

from shared_engine import llm_engine

planner = ScratchpadAgent(
    name="Schedule_Planner",
    description="Plans work schedules by thinking through the dependencies first.",
    llm_engine=llm_engine,
    thinking_rounds=6,
    stop_early=True,
    instructions=(
        "You are a careful planner. State the minimum total time and which "
        "worker does which task, in a few sentences."
    ),
    thinking_instructions=(
        "You are working through a scheduling puzzle. Each round, add one "
        "focused thought that builds on the earlier ones. Focus on {focus}. "
        "Stop once the schedule is checked."
    ),
)

task = (
    "Two workers share these tasks. A takes 3 hours. B takes 2 hours and "
    "needs A finished. C takes 4 hours. D takes 1 hour and needs both B and "
    "C finished. A worker does one task at a time. What is the shortest "
    "total time, and who does what?"
)
result = planner.invoke({"prompt": task, "focus": "which tasks depend on which"})
record = planner.get_conversation().records[-1]

print(f"TASK: {task}\n")
for number, thought in enumerate(record.thoughts, start=1):
    print(f"THOUGHT {number}: {thought}\n")
print(f"THOUGHTS PRODUCED: {result.thoughts_produced} (cap: {planner.thinking_rounds})")
print(f"REPLY: {result.result}")
