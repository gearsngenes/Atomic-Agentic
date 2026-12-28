"""01_PlanActAgent.py

PlanActAgent: the model writes the whole plan once, as Python-style
statements, then the plan runs. Nothing is decided mid-run, so the task has to
be one whose steps are known before anything runs. That makes it a good fit
for decomposition: split a big task into parts and hand each part to the
agent or tool built for it.

Run a case by name (the first one runs by default):

    python 01_PlanActAgent.py                 # delegator
    python 01_PlanActAgent.py builtin async   # several cases in a row

Cases
-----
delegator  One task, two kinds of work. A haiku planner and a math planner, each
           with its own tools, are registered as tools of a super planner, which
           routes each part of the task to the right one.
story      An outliner, a writer and a reviewer are tools of a story director.
           The plan spells out every review-and-revise cycle, so the tool-call
           budget grows with the number of cycles (2 * cycles + 2). Asks for the
           story idea and the cycle count; Enter takes the default. Prints the
           executed plan.
builtin    No tools at all: the task is solved with arithmetic and the allowed
           builtins. Prints the executed script (``record.render_as_code()``).
async      Independent statements may run at the same time
           (``statement_concurrency_limit``). Five 3-second calls take about 3
           seconds, or about 15 when limited to one at a time.
repair     A tool raises inside the plan. With ``replanning_limit`` the model is
           shown what completed and what failed, and writes a plan for the rest.

The sub-agents of ``delegator`` and ``story`` run on a fixed OpenAI engine, so
OPENAI_API_KEY is needed even when AA_AGENT_PROVIDER selects another provider
for the agent under test.
"""
import logging
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.adapters import to_tool
from atomic_agentic.agents import BasicAgent, PlanActAgent
from atomic_agentic.llm import OpenAIEngine

from prebuilt_tools import BASIC_MATH_TOOLS, EXPONENT_TOOLS, STAT_TOOLS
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

# Sub-agents are delegation targets, not the agent under test, so they stay on
# their own fixed engine: switching the provider under test never also
# switches them.
sub_agent_llm = OpenAIEngine(model="gpt-4o-mini")


def delegator() -> None:
    haiku_writer = BasicAgent(
        name="HaikuWriter",
        description="Writes a haiku when given a topic.",
        llm_engine=sub_agent_llm,
        instructions=(
            "You are a master of writing haiku. Given a topic, write a 3-line "
            "haiku about it, following a 5-7-5 syllable structure. Be creative; "
            "do not just restate the topic."
        ),
    )

    haiku_planner = PlanActAgent(
        name="BatchHaikuPlanner",
        description="Writes a haiku for each topic it is given and returns them.",
        llm_engine=sub_agent_llm,
        replanning_limit=2,
    )
    haiku_planner.sandbox.register_tool(haiku_writer)

    math_planner = PlanActAgent(
        name="BatchMathPlanner",
        description="Solves each math problem it is given with the math tools and returns the solutions.",
        llm_engine=sub_agent_llm,
        replanning_limit=2,
    )
    for tools in (BASIC_MATH_TOOLS, EXPONENT_TOOLS, STAT_TOOLS):
        math_planner.sandbox.register_tools(tools)

    # The agent under test: it never writes a haiku or solves a sum itself; it
    # routes each part of the task to the sub-planner that can do it.
    super_planner = PlanActAgent(
        name="SuperPlanner",
        description="Handles a request that mixes creative writing and math.",
        llm_engine=llm_engine,
        replanning_limit=2,
    )
    super_planner.sandbox.register_tool(haiku_planner)
    super_planner.sandbox.register_tool(math_planner)

    topics = ["A frog jumps in a pond", "Autumn leaves falling", "Snow on a mountain peak"]
    problems = ["12 * 8 + 5", "(3 + 4) * 2", "maximum of [3, 7, 2, 9, 4]"]
    task = (
        f"Write a haiku for each of these topics: {topics}\n"
        f"Solve each of these math problems: {problems}\n"
        "Give me all of the results."
    )
    result = super_planner.invoke({"prompt": task})
    print(f"\nResult: {result.result}")
    print(f"\nDone in {result.elapsed_time:.1f}s. The super planner's plan:")
    print(super_planner.get_conversation().records[-1].render_as_code())
    for planner in (haiku_planner, math_planner):
        print(f"\n{planner.name}'s plan:")
        print(planner.get_conversation().records[-1].render_as_code())


def story() -> None:
    story_idea, loops = ask_story_inputs()
    outliner, writer, reviewer = build_story_agents()

    director = PlanActAgent(
        name="StoryDirector",
        description="Directs an outliner, a writer and a reviewer to turn a story idea into a polished story.",
        llm_engine=llm_engine,
        record_enabled=True,
        context_map=["outline", "latest_review", "latest_draft"],  # only mapped names are saved after the call
        replanning_limit=1,
        tool_calls_limit=2 * loops + 2,  # outline + first draft + cycles * (review + rewrite)
        pre_invoke=lambda story_idea: f"Write a story based on the following idea: {story_idea!r}",
        instructions=DIRECTOR_INSTRUCTIONS,
    )
    for tool in (outliner, writer, reviewer):
        director.sandbox.register_tool(tool)
    conversation = director.get_conversation()
    seed_story_state(conversation)

    result = director.invoke({"story_idea": story_idea, "loops": loops})
    print(f"\nExecuted plan ({loops} cycle(s), {result.usage_report.total_dispatched} tool calls):")
    print(conversation.records[-1].render_as_code())
    print_story_state(conversation)
    save_story(str(result.result), "planact_story.md")


def builtin() -> None:
    agent = PlanActAgent(
        name="Builtin_Planner",
        description="Solves math with arithmetic and builtins only.",
        llm_engine=llm_engine,
        record_enabled=True,
        replanning_limit=2,
    )
    # A readonly context variable: the model sees it and uses it by name, but a
    # plan cannot change it.
    agent.get_conversation().remember("PI", math.pi, "The mathematical constant pi.", readonly=True)
    task = (
        "Answer ONLY these questions and print each result as '<question #>) <answer>':\n"
        "1) The area of a circle with radius 5.\n"
        "2) The hypotenuse of a triangle with legs 3 and 4.\n"
        "3) The volume of a cylinder with radius 2 and height 10."
    )
    result = agent.invoke({"prompt": task})
    print(f"\nResult: {result.result}\n\nExecuted script:")
    print(agent.get_conversation().records[-1].render_as_code())


def async_dispatch() -> None:
    def delay_print() -> None:
        print("Called, now waiting 3 seconds...")
        time.sleep(3)

    agent = PlanActAgent(
        name="Async_Delay_Tester",
        description="Runs independent statements at the same time.",
        llm_engine=llm_engine,
        replanning_limit=2,
    )
    agent.sandbox.register_tool(to_tool(delay_print, name="DelayPrint", description="Delay for 3 seconds."))
    prompt = "Call 'DelayPrint' five times."
    for label, limit in (("one at a time", 1), ("concurrent", None)):
        agent.statement_concurrency_limit = limit
        start = time.time()
        agent.invoke({"prompt": prompt})
        print(f"{label}: {time.time() - start:.1f}s")


def divide(numerator: int, denominator: int) -> float:
    """Divide numerator by denominator. No zero check: a first draft of this
    function before anyone hit the edge case."""
    return numerator / denominator


def repair() -> None:
    agent = PlanActAgent(
        name="Repair_Planner",
        description="Recovers from a failed call by planning the rest.",
        llm_engine=llm_engine,
        record_enabled=True,
        replanning_limit=2,
    )
    agent.sandbox.register_tool(divide)
    # Class C's row looks like the others, so nothing hints it needs care.
    # Whatever the model does about it happens in the repair round, driven by
    # the ZeroDivisionError it is shown.
    task = (
        "Three classes took a pop quiz. For each class, compute its average as "
        "divide(total_points, number_of_students), then print '<class>: <average>'.\n"
        "- Class A: total_points=170, number_of_students=2\n"
        "- Class B: total_points=240, number_of_students=3\n"
        "- Class C: total_points=0, number_of_students=0"
    )
    result = agent.invoke({"prompt": task})
    record = agent.get_conversation().records[-1]
    print(f"\nResult: {result.result}")
    print(f"repair_rounds_used: {result.repair_rounds_used}, regenerations_used: {result.regenerations_used}")
    print("\nExecuted script (successful statements):")
    print(record.render_as_code())
    for statement in record.failed_statements:
        failed = next(step for step in statement.steps if step.status == "failed")
        print(f"Failed: {statement.source}  ->  {failed.error!r}")


CASES = {"delegator": delegator, "story": story, "builtin": builtin, "async": async_dispatch, "repair": repair}

if __name__ == "__main__":
    run_cases(CASES, "delegator")
