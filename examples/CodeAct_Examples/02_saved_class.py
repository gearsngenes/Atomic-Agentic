"""02_saved_class.py

A class the model writes in one turn, reused in a later one.

Turn 1: the agent defines ``Tab``, a running bill, and the class is saved in the
conversation because the context holds a variable of that name.

Between turns, you decide what a later script may touch. A script from another
run is not recognized as your own code, so it can construct a saved class but
can use only the attributes you register with ``sandbox.allow``.
Registering also lists them in the sandbox section of the prompt. Describing the
variable tells the model how to use it.

Turn 2: a new script builds a new ``Tab`` from the saved class.

A saved class keeps the tools of the run that defined it: anyone who shares the
conversation and calls it can reach them.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import CodeActAgent

from shared_engine import llm_engine


def price_of(item: str) -> float:
    """Price in USD of one menu item: coffee, tea or bagel."""
    return {"coffee": 4.0, "tea": 3.0, "bagel": 2.5}[item]


agent = CodeActAgent(
    name="Cafe_Builder",
    description="Writes and reuses small classes for the cafe.",
    llm_engine=llm_engine,
    sandbox=[price_of],
    rewrite_limit=2,
)

# The context holds the name first, so the class the script defines is kept
conversation = agent.get_conversation()
conversation.remember("Tab", None, "The cafe's running-bill class, once written.")

first = agent.invoke({"prompt": (
    "Define a class named Tab at top level. Tab(customer) starts an empty tab; "
    "add(item) records one item; total() returns what is owed, using the tool "
    "for prices. Then try it on one coffee and answer with that total."
)})
tab_class = conversation.context["Tab"].value
attempts = conversation.records[-1].attempts
print(f"TURN 1 ATTEMPTS: {len(attempts)} (rewrites used: {first.rewrites_used} of 2)")
print(attempts[-1].source.rstrip())
print(f"\nTURN 1 RESULT: {first.result}")

# You choose which attributes a later script may use
agent.sandbox.allow(tab_class, mutators=["add"], accessors=["total"])
conversation.describe("Tab", (
    "Running-bill class: Tab(customer), then add(item) for each item, then total()."
))

second = agent.invoke({"prompt": (
    "Using the saved Tab class, work out what Bo owes for two teas and a bagel."
)})
attempts = conversation.records[-1].attempts
print(f"\nTURN 2 ATTEMPTS: {len(attempts)} (rewrites used: {second.rewrites_used} of 2)")
print(attempts[-1].source.rstrip())
print(f"\nTURN 2 RESULT: {second.result}")
