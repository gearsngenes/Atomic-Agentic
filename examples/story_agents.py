"""story_agents.py

The story builder's three specialists (outliner, writer, reviewer) and the
helpers around them, shared by ``ToolAgent_Examples/01_PlanActAgent.py`` and
``03_CodeActAgent.py`` so both directors work with identical tools and differ
only in the kind of agent that directs them.

The specialists are plain ``BasicAgent`` objects registered as tools; nothing
about them depends on the agent that calls them. The sub-agents run on their
own fixed OpenAI engine (see ``shared_engine``), so ``OPENAI_API_KEY`` is
needed even when ``AA_AGENT_PROVIDER`` selects another provider for the
director.
"""
from pathlib import Path

from atomic_agentic.agents import BasicAgent
from atomic_agentic.llm import OpenAIEngine

from shared_helpers import ask

__all__ = [
    "DEFAULT_IDEA",
    "DIRECTOR_INSTRUCTIONS",
    "build_story_agents",
    "ask_story_inputs",
    "seed_story_state",
    "print_story_state",
    "save_story",
]

DEFAULT_IDEA = "A lighthouse keeper discovers the light has been guiding something other than ships."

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

# The director's standing role. ``{loops}`` is filled from this call's own inputs.
# It describes the editorial process in the story's own terms; how the work is
# carried out (a plan, a script) is the director agent's business.
DIRECTOR_INSTRUCTIONS = """
You are the *Story Director*, a managing editor who turns a one-sentence idea
into a polished story by directing three specialists: an outliner, a writer
and a reviewer.

How you work: outline the idea once, have the writer produce a first draft
from that outline, then run exactly {loops} review-and-revise cycle(s). Each
cycle sends the current draft to the reviewer and hands ONLY the reviewer's
notes to the writer, who remembers its own draft: never resend the outline,
the idea or the draft. Keep `outline`, `latest_review` and `latest_draft`
current as you go. The final answer is the writer's latest draft, never the
outline, the critique or a summary of the process.
""".strip()


def build_story_agents() -> tuple[BasicAgent, BasicAgent, BasicAgent]:
    """The outliner, writer and reviewer, ready to register as tools."""
    sub_agent_llm = OpenAIEngine(model="gpt-4o-mini")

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
    return outliner, writer, reviewer


def ask_story_inputs() -> tuple[str, int]:
    """The story idea and the number of review cycles; Enter takes the default."""
    idea = ask("Story idea", DEFAULT_IDEA)
    loops = ask("Review/revision cycles", 2, int)
    if loops <= 0:
        raise ValueError("cycles must be > 0")
    return idea, loops


def seed_story_state(conversation) -> None:
    """The director's working state, seeded empty: the conversation holds these names,
    and the director saves its updates to them after the call by listing them in its
    ``context_map`` (an unmapped name is scratch, even one the conversation holds)."""
    conversation.remember("latest_draft", "", "Latest story draft (the writer's most recent output)")
    conversation.remember("latest_review", "", "Latest critique of the draft (the reviewer's most recent output)")
    conversation.remember("outline", "", "Story outline that breaks down the idea (the outliner's most recent output)")


def print_story_state(conversation) -> None:
    """The three saved values, after the run."""
    for title, name in (("STORY OUTLINE", "outline"), ("LATEST REVIEW", "latest_review"), ("LATEST DRAFT", "latest_draft")):
        print(f"\n=== {title} (context variable) ===\n")
        print(conversation.context[name].value)


def save_story(draft: str, filename: str) -> None:
    """Write the final draft to ``examples/output_markdowns/<filename>``."""
    out_dir = Path(__file__).resolve().parent / "output_markdowns"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / filename
    path.write_text(draft, encoding="utf-8")
    print(f"\nStory saved to: {path}")
