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
story          The PlanAct story builder, as a script: an outliner, a writer and a
               reviewer are tools, and one script outlines an idea, writes a first
               draft, then loops review-and-revise ``loops`` times. A plan has to
               write every cycle out as separate statements; a script loops. The
               outline, latest draft and latest review are context variables that
               are saved after the run.
orchestration  A cafe analyst. ``exchange_rate`` returns a sentence, not a
               number, and its docstring does not say so. A first script often
               fails on it; the rewrite fixes it. Prints every script that ran.
class          A class the model writes in one turn and reuses in a later one.
               You choose which attributes a later script may use with
               ``sandbox.allow``.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import BasicAgent, CodeActAgent
from atomic_agentic.llm import OpenAIEngine

from shared_engine import llm_engine

logging.basicConfig(level=logging.WARNING)

# Sub-agents are tools here, not the agent under test: their engine is fixed so
# switching the provider under test never also switches them.
sub_agent_llm = OpenAIEngine(model="gpt-4o-mini")

OUT_DIR = Path(__file__).resolve().parent.parent / "output_markdowns"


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
OUTLINER_PROMPT = """
You are the *Story Outliner*.
Input: story_idea (one sentence).
Output: **JSON only** with keys:
  working_title, premise,
  characters [ {{name, motivation, conflict}} ... ],
  scenes     [ {{title, purpose}} ... ]
""".strip()

WRITER_PROMPT = """
You are the *Story Writer*.
Write a coherent, engaging story with purposeful scenes, believable
characters, controlled pacing, clear and vivid prose, and an earned ending.
When revising, preserve what works and maintain continuity. Avoid distracting
repetition, cliches, and unnecessary exposition.

Return ONLY markdown for the story draft.
Break the story up into sections, where logical, with ## headings.
Max 1000 words. Never include the outline or revision notes verbatim.
""".strip()

REVIEWER_PROMPT = """
You are the *Reviewer* / test audience.
Input: draft_md (markdown).
Assess coherence and payoff, character motivation and change, scene purpose
and pacing, prose and dialogue, and emotional impact and resolution. Judge
only the draft; don't assume an unseen brief or outline.

Prioritize useful strengths to preserve and the biggest issues to fix. Tie
each suggested revision to a specific moment, its reader impact, and a concise
action. Don't force criticism when something works.

Output: bullet-point critique ONLY (max 8 bullets). No rewriting.
""".strip()

# Standing instructions: the role and the process, with the cycle count as a
# placeholder filled from this call's own inputs. The working state lives in
# three context variables the model sees and assigns to; they are saved after
# the run. PlanAct writes every review-and-revise cycle out as its own
# statements, so its tool-call budget has to grow with `loops`; a script just
# writes a `for` loop.
DIRECTOR_INSTRUCTIONS = """
You are the *Story Director*, a managing editor who turns a one-sentence idea
into a polished story by directing three specialists: an outliner, a writer
and a reviewer.

How you work: outline the idea once, have the writer produce a first draft
from that outline, then run exactly {loops} review-and-revise cycle(s) as a
loop. Each cycle sends the current draft to the reviewer and hands ONLY the
reviewer's notes to the writer, who remembers its own draft: never resend the
outline, the idea or the draft. Keep `outline`, `latest_review` and
`latest_draft` current as you go, and give `latest_draft` as your final response,
never the outline, the critique or a summary of the process.
""".strip()


DEFAULT_IDEA = "A lighthouse keeper discovers the light has been guiding something other than ships."


def ask_story_inputs() -> tuple[str, int]:
    """Ask for the story idea and the number of review cycles; Enter takes the default.
    With no input available (a piped or scheduled run) the defaults are used."""
    try:
        idea = input(f"{chr(10)}Story idea [{DEFAULT_IDEA}]: ").strip() or DEFAULT_IDEA
        loops_raw = input("How many review/revision cycles? [2]: ").strip()
    except EOFError:
        return DEFAULT_IDEA, 2
    loops = int(loops_raw) if loops_raw else 2
    if loops <= 0:
        raise ValueError("loops must be > 0")
    return idea, loops


def story() -> None:
    story_idea, loops = ask_story_inputs()
    outliner = BasicAgent(
        name="StoryOutliner",
        description="Generate a structured outline from a one-sentence idea.",
        llm_engine=sub_agent_llm,
        instructions=OUTLINER_PROMPT,
    )

    def writer_pre(outline: str | None = None, revision_notes: str | None = None) -> str:
        if outline:
            return f"Here is the story outline to use for your first draft: {outline}"
        if revision_notes:
            return f"Here are the revision notes to apply to your last draft: {revision_notes}"
        raise ValueError("Either outline or revision_notes must be provided.")

    writer = BasicAgent(
        name="StoryWriter",
        description="Writes a first draft from an outline, then revises using only reviewer notes.",
        llm_engine=sub_agent_llm,
        instructions=WRITER_PROMPT,
        record_enabled=True,  # remembers its own draft between calls
        pre_invoke=writer_pre,
    )

    reviewer = BasicAgent(
        name="DraftReviewer",
        description="Reviews drafts and provides revision notes.",
        llm_engine=sub_agent_llm,
        instructions=REVIEWER_PROMPT,
        pre_invoke=lambda draft: f"Review & edit the below draft:\n```\n{draft}\n```",
    )

    director = CodeActAgent(
        name="StoryDirector",
        description="One script that orchestrates outliner, writer and reviewer.",
        llm_engine=llm_engine,
        sandbox=[outliner, writer, reviewer],
        record_enabled=True,
        rewrite_limit=1,
        timeout=600,
        pre_invoke=lambda story_idea: (
            f"Write a story based on the following idea: {story_idea!r}\n"
            "Return the writer's final draft string as output."
        ),
        instructions=DIRECTOR_INSTRUCTIONS,
    )

    # Working state, seeded empty. Held by the conversation, so the script's
    # assignments to these names are saved after the call.
    conversation = director.get_conversation()
    conversation.remember("latest_draft", "", "Latest story draft (the writer's most recent output)")
    conversation.remember("latest_review", "", "Latest critique of the draft (the reviewer's most recent output)")
    conversation.remember("outline", "", "Story outline that breaks down the idea (the outliner's most recent output)")

    result = director.invoke({"story_idea": story_idea, "loops": loops})
    show_attempts(director, result)

    print("\n=== STORY OUTLINE (context variable) ===\n")
    print(conversation.context["outline"].value)
    print("\n=== LATEST REVIEW (context variable) ===\n")
    print(conversation.context["latest_review"].value)
    print("\n=== LATEST DRAFT (context variable) ===\n")
    print(conversation.context["latest_draft"].value)
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "codeact_story.md"
    path.write_text(str(result.result), encoding="utf-8")
    print(f"\nStory saved to: {path}")


# ---------------------------------------------------------------------- #
# orchestration
# ---------------------------------------------------------------------- #
def list_orders() -> list[dict]:
    """Today's orders, each {"customer": str, "items": list of item names}.
    A customer may have several orders."""
    return [
        {"customer": "ana", "items": ["coffee", "bagel"]},
        {"customer": "bo", "items": ["tea", "muffin"]},
        {"customer": "ana", "items": ["tea"]},
    ]


def price_of(item: str) -> float:
    """Price in USD of one menu item. Raises for an item not on the menu."""
    return {"coffee": 4.0, "tea": 3.0, "bagel": 2.5}[item]


def exchange_rate(currency: str) -> str:
    """The current rate from USD to the given currency."""
    return f"rate: 0.9 {currency} per USD"


def orchestration() -> None:
    agent = CodeActAgent(
        name="Cafe_Analyst",
        description="Answers questions about the cafe's orders by writing a script.",
        llm_engine=llm_engine,
        sandbox=[list_orders, price_of, exchange_rate],
        rewrite_limit=2,
    )
    task = "What did each customer spend today, in euros? Also list any ordered item that has no price."
    result = agent.invoke({"prompt": task})
    print(f"TASK: {task}")
    show_attempts(agent, result)
    print(f"\nRESULT: {result.result}")


# ---------------------------------------------------------------------- #
# class
# ---------------------------------------------------------------------- #
def saved_class() -> None:
    agent = CodeActAgent(
        name="Cafe_Builder",
        description="Writes and reuses small classes for the cafe.",
        llm_engine=llm_engine,
        sandbox=[price_of],
        rewrite_limit=2,
    )
    conversation = agent.get_conversation()
    # The context holds the name first, so the class the script defines is kept.
    conversation.remember("Tab", None, "The cafe's running-bill class, once written.")

    first = agent.invoke({"prompt": (
        "Define a class named Tab at top level. Tab(customer) starts an empty tab; add(item) records "
        "one item; total() returns what is owed, using the tool for prices. Then try it on one coffee "
        "and answer with that total."
    )})
    print("TURN 1")
    show_attempts(agent, first)
    print(f"\nTURN 1 RESULT: {first.result}")

    # You choose which attributes a later script may use.
    agent.sandbox.allow(conversation.context["Tab"].value, mutators=["add"], accessors=["total"])
    conversation.describe("Tab", "Running-bill class: Tab(customer), then add(item) for each item, then total().")

    second = agent.invoke({"prompt": "Using the saved Tab class, work out what Bo owes for two teas and a bagel."})
    print("\nTURN 2")
    show_attempts(agent, second)
    print(f"\nTURN 2 RESULT: {second.result}")


CASES = {"story": story, "orchestration": orchestration, "class": saved_class}

if __name__ == "__main__":
    for name in sys.argv[1:] or ["story"]:
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        CASES[name]()
