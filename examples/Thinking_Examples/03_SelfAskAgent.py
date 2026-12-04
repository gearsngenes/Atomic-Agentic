"""03_SelfAskAgent.py

SelfAskAgent: the model asks itself questions, one after another, then replies.

You supply only the first question. After each answer the model writes the
next question itself, so the questions follow what it just learned. Here the
first question is passed at call time (``opening_question`` is an input of the
agent) and ``thinking_rounds`` caps the number of questions. With
``stop_early=True`` the model ends thinking as soon as nothing more is needed,
so a task usually uses fewer rounds than the cap; the printout shows how many.

Every thinking round asks for a structured reply (an answer and the next
question), so the provider must support structured output.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import SelfAskAgent

from shared_engine import llm_engine

assistant = SelfAskAgent(
    name="Shop_Assistant",
    description="Works out a price by asking itself what it still needs to know.",
    llm_engine=llm_engine,
    thinking_rounds=6,
    stop_early=True,
    instructions="You are a helpful assistant. Give the total and the change in one or two sentences.",
    thinking_instructions=(
        "You are a careful assistant. Answer each question briefly. Ask a "
        "next question only if its answer would change the final answer; "
        "otherwise stop."
    ),
)

task = (
    "A shop sells pens at $1.20 each, with 10% off the whole order when you "
    "buy 10 or more. How much do 12 pens cost, and how much change do you "
    "get from $20?"
)
result = assistant.invoke({
    "prompt": task,
    "opening_question": "What does the task ask for, and what quantities are given?",
})
record = assistant.get_conversation().records[-1]

print(f"TASK: {task}\n")
for number, thought in enumerate(record.thoughts, start=1):
    print(f"Q{number}: {thought.question}\nA{number}: {thought.answer}\n")
print(f"THOUGHTS PRODUCED: {result.thoughts_produced} (cap: {assistant.thinking_rounds})")
print(f"REPLY: {result.result}")
