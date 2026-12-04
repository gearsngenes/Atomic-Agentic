"""03_SelfAskAgent.py

SelfAskAgent: the model asks itself questions, one after another, then replies.

You supply only the first question. After each answer the model writes the
next question itself, so the questions follow what it just learned. Here the
first question is passed at call time (``opening_question`` is an input of the
agent), ``thinking_rounds`` caps the number of questions and ``stop_early``
lets the model end sooner by returning no followup.

Every thinking round asks for a structured reply (an answer and the next
question), so the provider must support structured output.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import SelfAskAgent

from shared_engine import llm_engine

lead = SelfAskAgent(
    name="Engineering_Lead",
    description="Decides between engineering options by questioning itself first.",
    llm_engine=llm_engine,
    thinking_rounds=4,
    stop_early=True,
    instructions="You are an engineering lead. Recommend one option in three sentences.",
    thinking_instructions=(
        "You are a careful engineering lead. Answer each question in at most "
        "three sentences. For the next question, ask what would most change "
        "the decision."
    ),
)

task = (
    "Our team of five must choose between rewriting a slow legacy billing "
    "service and wrapping it with a cache. We ship to customers in two weeks. "
    "Which should we do?"
)
result = lead.invoke({
    "prompt": task,
    "opening_question": "What exactly is being decided, and what would a good answer need to cover?",
})
record = lead.get_conversation().records[-1]

print(f"TASK: {task}\n")
for number, thought in enumerate(record.thoughts, start=1):
    print(f"Q{number}: {thought.question}\nA{number}: {thought.answer}\n")
print(f"THOUGHTS PRODUCED: {result.thoughts_produced} (cap: {lead.thinking_rounds})")
print(f"REPLY: {result.result}")
