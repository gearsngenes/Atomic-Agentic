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
class          A class you write in Python (``LateFees``) and give the sandbox with
               ``sandbox.define``. The model is shown its source, builds it by name
               and uses its methods in one script.
imports        Date arithmetic with the standard library. ``sandbox.add_import`` hands
               the script ``date`` and ``timedelta`` without an import statement, and
               importing a class also opens its public methods and attributes, on the
               class and on the values it produces. Prints the sandbox's text, which
               lists what is imported.
retain         ``instance_level="retain"``: one invoke has the script write a class
               and save an instance of it; the class then becomes a defined class
               (the printed sandbox lists it) and a second invoke uses the instance's
               methods. Under the default ``forget`` the first run would fail.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import CodeActAgent, Sandbox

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
        context_map=["outline", "latest_review", "latest_draft"],  # only mapped names are saved after the call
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
class LateFees:
    """What one member owes for overdue books."""

    def __init__(self, member: str) -> None:
        self.member = member
        self.loans: list[tuple[str, int]] = []

    def add(self, isbn: str, days_late: int) -> None:
        """Record one overdue book."""
        self.loans.append((isbn, days_late))

    def total(self) -> float:
        """What is owed in USD, from each book's daily fee."""
        return sum(fee_per_day(isbn) * days for isbn, days in self.loans)


def defined_class() -> None:
    sandbox = Sandbox([list_loans, fee_per_day], is_codeact=True)
    sandbox.define(LateFees)
    agent = CodeActAgent(
        name="Library_Builder",
        description="Totals late fees with the library's LateFees class.",
        llm_engine=llm_engine,
        sandbox=sandbox,
        rewrite_limit=2,
    )
    print(sandbox.render())

    result = agent.invoke({"prompt": (
        "Using the LateFees class, work out what Bo owes for 978-2 (4 days late) and 978-3 (10 days late)."
    )})
    show_attempts(agent, result)
    print(f"\nRESULT: {result.result}")


# ---------------------------------------------------------------------- #
# imports
# ---------------------------------------------------------------------- #
def imports() -> None:
    sandbox = Sandbox([list_loans], is_codeact=True)
    sandbox.add_import("from datetime import date, timedelta")  # also opens their methods and attributes
    agent = CodeActAgent(
        name="Library_Calendar",
        description="Answers calendar questions about the library's overdue loans.",
        llm_engine=llm_engine,
        sandbox=sandbox,
        rewrite_limit=2,
    )
    print(sandbox.render())

    result = agent.invoke({"prompt": (
        "Today is 2026-12-24. Each overdue loan's days_late counts back from today. "
        "For each member, give the ISO date their oldest overdue book was due."
    )})
    show_attempts(agent, result)
    print(f"\nRESULT: {result.result}")


# ---------------------------------------------------------------------- #
# retain
# ---------------------------------------------------------------------- #
def retained() -> None:
    sandbox = Sandbox([list_loans], is_codeact=True, instance_level="retain")
    agent = CodeActAgent(
        name="Library_Keeper",
        description="Keeps a small tally object between turns.",
        llm_engine=llm_engine,
        sandbox=sandbox,
        context_map=["tally"],  # only mapped names are saved, so the second invoke can see tally
        rewrite_limit=2,
    )

    first = agent.invoke({"prompt": (
        "Write a class Tally with an add(amount) method and a total() method, make an instance in a "
        "variable called tally, add 5 and 7 to it, and return its total()."
    )})
    show_attempts(agent, first)
    print(f"\nFIRST: {first.result}  defined: {sorted(sandbox.defined)}")

    second = agent.invoke({"prompt": "Add 10 to the variable tally and return its total()."})
    show_attempts(agent, second)
    print(f"\nSECOND: {second.result}")


CASES = {
    "story": story, "orchestration": orchestration, "class": defined_class, "imports": imports,
    "retain": retained,
}

if __name__ == "__main__":
    run_cases(CASES, "imports")
