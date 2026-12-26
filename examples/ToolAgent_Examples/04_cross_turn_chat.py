"""04_cross_turn_chat.py

A chat-style conversation with a tool agent of your choice: PlanActAgent,
ReActAgent or CodeActAgent. The same tools and the same turns work for all
three, so you can watch each one handle memory its own way.

With ``record_enabled=True`` every turn is stored in the agent's conversation,
and a later turn can use what an earlier one produced:

* an earlier answer, by name: each past turn's result is a readonly variable
  ``task_result_0``, ``task_result_1``, ... (it is also shown in the history; with
  ``summary_instructions`` set, a turn the summary covers is still stored and
  still reachable by the same name, its position in the window);
* a variable you put in the conversation's context (``scores``): a change to
  it, even an in-place one like ``scores.append(90)``, is saved for the next turn;
* a variable you add between turns (``passing_mark``): the next turn sees it.

After each turn the script shows what the agent actually ran, so reuse of
an earlier result is visible, not just a matching number.

    python 04_cross_turn_chat.py                 # the default agent below
    python 04_cross_turn_chat.py react
    python 04_cross_turn_chat.py codeact --interactive   # type your own turns
"""
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import CodeActAgent, PlanActAgent, ReActAgent

from prebuilt_tools import BASIC_MATH_TOOLS, EXPONENT_TOOLS, STAT_TOOLS, TRIG_TOOLS
from shared_engine import llm_engine

logging.basicConfig(level=logging.WARNING)

AGENT = "react"  # planact, react or codeact; a command-line word overrides it

# The six primary trig functions are enough; the hyperbolic ones add prompt
# size without adding anything these turns test.
_trig = {fn.__name__: fn for fn in TRIG_TOOLS}
TOOLS = [_trig[n] for n in ("sin", "cos", "tan", "asin", "acos", "atan")] + BASIC_MATH_TOOLS + EXPONENT_TOOLS + STAT_TOOLS


def build(kind: str):
    common = dict(description="Answers short math questions, using earlier turns.", llm_engine=llm_engine, record_enabled=True)
    if kind == "planact":
        agent = PlanActAgent(name="Chat_PlanAct", tool_calls_limit=8, replanning_limit=1, **common)
    elif kind == "react":
        agent = ReActAgent(name="Chat_ReAct", statements_limit=12, **common)
    elif kind == "codeact":
        agent = CodeActAgent(name="Chat_CodeAct", rewrite_limit=1, **common)
    else:
        raise SystemExit(f"unknown agent {kind!r}: use planact, react or codeact")
    agent.sandbox.register_tools(TOOLS)
    conversation = agent.get_conversation()
    conversation.remember("PI", math.pi, "The mathematical constant pi.", readonly=True)
    conversation.remember("scores", [72.0, 88.0, 65.0], "Quiz scores so far; add new scores to this list.")
    return agent


def executed(agent) -> str:
    record = agent.get_conversation().records[-1]
    if hasattr(record, "attempts"):  # CodeAct: the scripts that ran
        return record.attempts[-1].source.rstrip()
    return record.render_as_code()


# (turn text, optional action run before the turn)
TURNS = [
    ("What is the sine of PI/6?", None),
    ("Now square that result.", None),
    ("Add my first answer to my second answer.", None),
    ("Add the score 90 to the list scores.", None),
    ("What is the mean of scores now?", None),
    (
        "Is that mean at or above passing_mark?",
        lambda conv: conv.remember("passing_mark", 75.0, "The mark a class mean must reach to pass."),
    ),
    ("How many scores are in scores now?", None),
    ("What was the very first question I asked you, and its answer? Format it as '<q>: <a>'.", None),
]


def run_turn(agent, text: str) -> None:
    result = agent.invoke({"prompt": text})
    print(f"Bot: {result.result}")
    print("--- ran this turn ---")
    print(executed(agent))


def main() -> None:
    args = sys.argv[1:]
    interactive = "--interactive" in args
    words = [a for a in args if not a.startswith("--")]
    agent = build(words[0] if words else AGENT)
    conversation = agent.get_conversation()
    print(f"Agent: {type(agent).__name__}")

    if interactive:
        while True:
            text = input("\nYou (q to quit): ").strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            if text:
                run_turn(agent, text)
        return

    for number, (text, before) in enumerate(TURNS):
        if before is not None:
            before(conversation)
        print(f"\n{'=' * 60}\nTurn {number}: {text}")
        run_turn(agent, text)
    print(f"\nscores after the chat: {conversation.context['scores'].value}")


if __name__ == "__main__":
    main()
