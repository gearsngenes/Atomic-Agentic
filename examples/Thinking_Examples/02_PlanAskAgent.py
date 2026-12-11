"""02_PlanAskAgent.py

PlanAskAgent: ask a fixed set of questions, then reply.

The questions are settled before thinking starts, and each is answered once, in
order. Every answer joins the context the final reply is written from. The
questions come from ``questions_supplier``, either:

1. a fixed list, or
2. an agent, run once per call; here a second agent writes the questions for
   the task at hand.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import BasicAgent, PlanAskAgent

from shared_engine import llm_engine

task = (
    "A neighborhood cafe with three staff and about 120 customers a day is "
    "thinking about adding home delivery. Should it? Recommend yes or no in "
    "three sentences."
)


def show(agent: PlanAskAgent, result) -> None:
    record = agent.get_conversation().records[-1]
    for thought in record.thoughts:
        print(f"Q: {thought.question}\nA: {thought.answer}\n")
    print(f"THOUGHTS PRODUCED: {result.thoughts_produced}")
    print(f"REPLY: {result.result}\n")


# --- 1. a fixed list of questions ---
fixed_agent = PlanAskAgent(
    name="Cafe_Advisor",
    description="Advises a small cafe after answering a fixed set of questions.",
    llm_engine=llm_engine,
    questions_supplier=[
        "What new costs and extra work would delivery add?",
        "Which customers would delivery reach that the cafe does not serve now?",
        "What could go wrong, and how would the cafe notice early?",
    ],
    instructions="You are a pragmatic small-business advisor.",
    thinking_instructions=(
        "You are a pragmatic small-business advisor. Answer each question in "
        "two or three sentences."
    ),
)
print("== 1. Fixed questions ==\n")
show(fixed_agent, fixed_agent.invoke({"prompt": task}))

# --- 2. questions written by another agent ---
# The writer's reply is an object, because OpenAI's structured output needs an
# object at the top level. ``response_to_post`` slices the questions out of it
# and ``post_invoke`` hands them on as the writer's result, so the writer
# itself is a valid ``questions_supplier``.
def pass_questions(questions: list[str]) -> list[str]:
    """Make the questions list the writer's result."""
    return questions


question_writer = BasicAgent(
    name="Question_Writer",
    description="Writes preparatory questions for a decision.",
    llm_engine=llm_engine,
    instructions=(
        "Given a decision, write exactly three short questions whose answers "
        "would help someone make it. Do not answer them."
    ),
    response_schema={
        "type": "object",
        "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
        "required": ["questions"],
        "additionalProperties": False,
    },
    post_invoke=pass_questions,
    response_to_post=["questions"],
)


generated_agent = PlanAskAgent(
    name="Cafe_Advisor_Generated",
    description="Advises a small cafe after answering questions another agent wrote.",
    llm_engine=llm_engine,
    questions_supplier=question_writer,
    instructions="You are a pragmatic small-business advisor.",
    thinking_instructions=(
        "You are a pragmatic small-business advisor. Answer each question "
        "in two or three sentences."
    ),
)
print("== 2. Questions written by another agent ==\n")
show(generated_agent, generated_agent.invoke({"prompt": task}))
