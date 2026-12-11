"""03_CodeActAgent.py

CodeActAgent: the model writes one Python script per attempt. It calls your
tools as plain functions and may use loops, conditionals and its own helpers,
and the script runs in a restricted sandbox. The answer is whatever the script
puts in ``__result__``. If a script fails, ``rewrite_limit`` lets the model
see the script, its traceback and what it printed, and write a new one.

Plans (PlanAct) have no loops or branches, so a task whose size depends on
data (one pass per chapter, retry until a reviewer approves) is where a
script earns its keep.

The sandbox runs in this process and is not OS-level isolation: see "Limits"
in the README before giving it untrusted input.

Run a case by name (the first one runs by default):

    python 03_CodeActAgent.py                 # story
    python 03_CodeActAgent.py orchestration class

Cases
-----
story          The PlanAct story builder, as a script: the same outliner, writer
               and reviewer are tools, and one script outlines an idea, writes a
               first draft, then loops review-and-revise as many times as you ask.
               A plan has to write every cycle out as separate statements; a script
               loops. Asks for the story idea and the cycle count; Enter takes the
               default. The outline, latest draft and latest review are context
               variables, saved after the run. The sub-agents need OPENAI_API_KEY
               (see ``story_agents``).
orchestration  A library's late-fee report. One tool lists overdue loans, one gives
               a book's daily fee (it fails for a book missing from the catalogue),
               and ``exchange_rate`` returns text, not a number. A first script
               often trips on one of them and the rewrite fixes it. Prints every
               script that ran.
class          A class the model writes in one turn and reuses in a later one.
               You choose which attributes a later script may use with
               ``sandbox.allow``.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import CodeActAgent

from shared_engine import llm_engine
from shared_helpers import run_cases
from story_agents import (
    DIRECTOR_INSTRUCTIONS,
    ask_story_inputs,
    build_story_agents,
    print_story_state,
    save_story,
    seed_story_state,
)

logging.basicConfig(level=logging.WARNING)


def show_attempts(agent: CodeActAgent, result) -> None:
    record = agent.get_conversation().records[-1]
    print(f"\nATTEMPTS: {len(record.attempts)} (rewrites used: {result.rewrites_used})")
    for number, attempt in enumerate(record.attempts, start=1):
        print(f"\n--- script {number} of {len(record.attempts)} ({attempt.status}) ---")
        print(attempt.source.rstrip())
        if attempt.error is not None:
            print(f"--- failed with: {attempt.error}")
    print(f"\nTOOL CALLS: {result.usage_report.total_dispatched}")


# ---------------------------------------------------------------------- #
# story
# ---------------------------------------------------------------------- #
def story() -> None:
    story_idea, loops = ask_story_inputs()
    outliner, writer, reviewer = build_story_agents()

    director = CodeActAgent(
        name="StoryDirector",
        description="Directs an outliner, a writer and a reviewer to turn a story idea into a polished story.",
        llm_engine=llm_engine,
        sandbox=[outliner, writer, reviewer],
        record_enabled=True,
        rewrite_limit=1,
        timeout=600,
        pre_invoke=lambda story_idea: f"Write a story based on the following idea: {story_idea!r}",
        instructions=DIRECTOR_INSTRUCTIONS,
    )
    conversation = director.get_conversation()
    seed_story_state(conversation)

    result = director.invoke({"story_idea": story_idea, "loops": loops})
    show_attempts(director, result)
    print_story_state(conversation)
    save_story(str(result.result), "codeact_story.md")


# ---------------------------------------------------------------------- #
# orchestration
# ---------------------------------------------------------------------- #
_CATALOGUE_FEES = {"978-1": 0.25, "978-2": 0.50, "978-3": 0.10}  # USD per day, by ISBN


def list_loans() -> list[dict]:
    """Today's overdue loans, each {"member": str, "books": list of {"isbn": str, "days_late": int}}.
    A member may have several loans."""
    return [
        {"member": "ana", "books": [{"isbn": "978-1", "days_late": 5}, {"isbn": "978-2", "days_late": 2}]},
        {"member": "bo", "books": [{"isbn": "978-3", "days_late": 7}, {"isbn": "978-9", "days_late": 3}]},
        {"member": "ana", "books": [{"isbn": "978-3", "days_late": 1}]},
    ]


def fee_per_day(isbn: str) -> float:
    """The daily late fee in USD for the book with this ISBN."""
    return _CATALOGUE_FEES[isbn]


def exchange_rate(currency: str) -> str:
    """The current USD exchange rate for a currency, as text."""
    return f"rate: 0.9 {currency} per USD"


def orchestration() -> None:
    agent = CodeActAgent(
        name="Library_Analyst",
        description="Answers questions about the library's overdue loans.",
        llm_engine=llm_engine,
        sandbox=[list_loans, fee_per_day, exchange_rate],
        rewrite_limit=2,
    )
    task = "How much does each member owe in late fees today, in euros?"
    result = agent.invoke({"prompt": task})
    print(f"TASK: {task}")
    show_attempts(agent, result)
    print(f"\nRESULT: {result.result}")


# ---------------------------------------------------------------------- #
# class
# ---------------------------------------------------------------------- #
def saved_class() -> None:
    agent = CodeActAgent(
        name="Library_Builder",
        description="Writes and reuses small classes for the library.",
        llm_engine=llm_engine,
        sandbox=[fee_per_day],
        rewrite_limit=2,
    )
    conversation = agent.get_conversation()
    # The context holds the name first, so the class the script defines is kept.
    conversation.remember("LateFees", None, "The library's late-fee class, once written.")

    first = agent.invoke({"prompt": (
        "Define a class named LateFees at top level. LateFees(member) starts with no loans; "
        "add(isbn, days_late) records one overdue book; total() returns what is owed in USD, using "
        "the tool for the daily fee. Then try it on book 978-1, 3 days late, and answer with that total."
    )})
    print("TURN 1")
    show_attempts(agent, first)
    print(f"\nTURN 1 RESULT: {first.result}")

    saved = conversation.context["LateFees"].value
    if not isinstance(saved, type):
        sys.exit("Turn 1 did not save a LateFees class, so there is nothing to reuse; run the case again.")
    # You choose which attributes a later script may use.
    agent.sandbox.allow(saved, mutators=["add"], accessors=["total"])
    conversation.describe("LateFees", "Late-fee class: LateFees(member), then add(isbn, days_late) for each book, then total().")

    second = agent.invoke({"prompt": "Using the saved LateFees class, work out what Bo owes for 978-2 (4 days late) and 978-3 (10 days late)."})
    print("\nTURN 2")
    show_attempts(agent, second)
    print(f"\nTURN 2 RESULT: {second.result}")


CASES = {"story": story, "orchestration": orchestration, "class": saved_class}

if __name__ == "__main__":
    run_cases(CASES, "story")
