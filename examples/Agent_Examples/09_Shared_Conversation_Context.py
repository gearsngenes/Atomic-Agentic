# 09_Shared_Conversation_Context.py
"""
A writer and a reviewer share ONE Conversation and keep separate context.

  * ``writer`` (plain text) binds its response to the ``draft`` variable.
  * ``reviewer`` (structured response) binds two fields of its response to two
    variables, ``verdict`` and ``critique``.

Both agents are ``BasicAgent`` instances, so ``import_conversation`` can
register the writer's Conversation object under the reviewer's key (a share,
not a copy). Consequences shown below:

  * The agents inform each other two ways: through the shared HISTORY (each
    agent's turns are replayed into the other's prompt) and through the shared
    CONTEXT (the current ``draft``, ``verdict`` and ``critique`` appear in each
    agent's task block).
  * The reviewer's structured response lands in context variables via
    ``context_map`` (``verdict`` and ``critique``), and the caller stores the
    writer's text with ``remember``, so after every call the latest draft,
    critique and verdict can be read separately from the conversation.
  * Each record carries the ``agent_name`` of the agent that wrote it.

A ``context_map`` destination persists: if the conversation lacks it, the call
creates it. The variables are still ``remember``-ed up front
here only to give them descriptions (a created variable has none).
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from atomic_agentic.agents import BasicAgent
from atomic_agentic.llm import OpenAIEngine

load_dotenv()

MAX_ROUNDS = 3

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "critique": {"type": "string"},
    },
    "required": ["verdict", "critique"],
    "additionalProperties": False,
}


def main() -> None:
    engine = OpenAIEngine(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-5-mini")

    writer = BasicAgent(
        name="writer",
        description="Writes and revises a short story draft.",
        llm_engine=engine,
        instructions=(
            "You are a fiction writer. Reply with ONLY the story text, at most "
            "100 words. When the conversation contains a reviewer critique, "
            "revise your latest draft to address it."
        ),
    )
    reviewer = BasicAgent(
        name="reviewer",
        description="Critiques the latest story draft in the conversation.",
        llm_engine=engine,
        instructions=(
            "You are a strict editor. Review the writer's LATEST draft in this "
            "conversation. Approve only if it has a clear arc and a strong "
            "ending; otherwise ask for a revision with one specific critique."
        ),
        response_schema=REVIEW_SCHEMA,
        context_map=["verdict", "critique"],
    )

    # -- Shared context, defined once on the writer's conversation ---------
    conv = writer.get_conversation()
    conv.remember("draft", "", "Latest story draft (writer)")
    conv.remember("verdict", "", "Latest review verdict (reviewer)")
    conv.remember("critique", "", "Latest critique (reviewer)")

    # -- Share the SAME conversation object with the reviewer --------------
    reviewer.import_conversation(conv, name="shared")
    reviewer.switch_conversation("shared")
    assert reviewer.get_conversation() is conv

    prompt = "Write a short story about a lighthouse keeper who finds a message in a bottle."
    for round_no in range(1, MAX_ROUNDS + 1):
        draft = writer.invoke({"prompt": prompt})
        conv.remember("draft", draft.result, "Latest story draft (writer)")
        print(f"\n--- Round {round_no} ---")
        print(f"draft    : {conv.context['draft'].value}")

        review = reviewer.invoke({"prompt": "Review the latest draft."})
        print(f"verdict  : {conv.context['verdict'].value}")
        print(f"critique : {conv.context['critique'].value}")
        print(f"(reviewer returned: {review.result})")

        if conv.context["verdict"].value == "approve":
            break
        prompt = "Revise your latest draft to address the reviewer's critique."

    print("\n=== Shared history ===")
    for i, record in enumerate(conv.records):
        who = record.agent_name.split(";")[0]
        print(f"[{i}] {who}: {str(record.generated_response)[:90]!r}")


if __name__ == "__main__":
    main()
