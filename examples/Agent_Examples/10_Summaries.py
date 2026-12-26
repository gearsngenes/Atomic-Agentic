"""10_Summaries.py

Keeping a long conversation inside a model's window by summarizing it.

The agent below reads its last three turns (``records_window=3``). Give it
``summary_instructions`` and, once those three turns hold no summary, the next
call first asks the agent's own model for one, stores it on that call's record,
and sends the history as that summary followed by the turns from it on. Nothing
is deleted: every record stays in the conversation.

The last question can only be answered from the summary, because the turns
that held the facts are no longer in the window.

    python 10_Summaries.py
"""
from __future__ import annotations

from dotenv import load_dotenv

from atomic_agentic.agents import BasicAgent
from atomic_agentic.llm import OpenAIEngine

load_dotenv()  # load OPENAI_API_KEY from .env

PROMPTS = [
    "My name is Priya and I am planning a trip to Lisbon.",
    "The trip is for 9 days starting on March 3rd.",
    "My budget is 2400 euros in total.",
    "Suggest one neighbourhood to stay in.",
    "What is my name, how long is the trip and what is the budget?",
]


def show_next_history(agent: BasicAgent) -> None:
    """Print the history the next call would send (this also writes a summary if one is due)."""
    task = agent.create_task(agent.filter_inputs({"prompt": "<next question>"}))
    agent.summarize(task)
    for message in task.historic_messages:
        print(f"  [{message['role']}] {message['content']}")


def main() -> None:
    agent = BasicAgent(
        name="summary_demo_agent",
        description="Remembers what it is told, through summaries.",
        llm_engine=OpenAIEngine("gpt-4o-mini"),
        instructions="You are a concise assistant. Answer in one short sentence.",
        records_window=3,  # the history the agent reads, and the span it summarizes
        summary_instructions=(
            "Summarize the earlier work in at most three sentences. Keep every name, "
            "number, place and decision the user gave. Reply with the summary only."
        ),
    )

    for i, prompt in enumerate(PROMPTS, start=1):
        result = agent.invoke({"prompt": prompt})
        record = agent.get_conversation().records[-1]
        print(f"\ncall {i}: {prompt}\n  -> {result.result}")
        if record.summary:
            print(f"  [summary written on this call]\n  {record.summary}")

    print("\n=== History the next call would send ===")
    show_next_history(agent)

    # Toggles (assign, then call show_next_history again to see the difference):
    #   agent.read_summaries = False  -> still writes summaries, but shows the plain window
    #   agent.get_conversation().summary_preview_limit = 120  -> cuts a shown summary; the record keeps all of it

    print(f"\nrecords stored: {len(agent.get_conversation().records)} (none were deleted)")


if __name__ == "__main__":
    main()
