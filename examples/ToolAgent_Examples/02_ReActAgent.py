"""02_ReActAgent.py

ReActAgent: one Python statement per round. The model writes a statement, it
runs, and the outcome comes back before the next statement is chosen. Use it
when the next step depends on what the last one returned, so no plan can be
written up front.

Run a case by name (the first one runs by default):

    python 02_ReActAgent.py                  # code_review
    python 02_ReActAgent.py incident math    # several cases in a row

Cases
-----
code_review  A builder agent writes code and a reviewer returns a grade and a
             critique. ReAct reads each critique and decides what happens next:
             rebuild with the critique, or stop once the grade clears the bar.
             The number of rounds is not known in advance. That is the
             contrast with PlanAct's delegator, whose steps are fixed up front.
incident     An on-call responder investigates an outage against a small mock
             backend. A restart is refused (the service is cooling down), and
             the model reacts by paging a person instead of retrying.
math         The shortest case: a few math and console tools, one statement at
             a time, with a readonly context variable.
"""
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import BasicAgent, ReActAgent
from atomic_agentic.llm import OpenAIEngine

from prebuilt_tools import BASIC_MATH_TOOLS, CONSOLE_TOOLS, EXPONENT_TOOLS
from shared_engine import llm_engine

logging.basicConfig(level=logging.WARNING)

# Sub-agents are delegation targets, not the agent under test: their engine is
# fixed so switching the provider under test never also switches them.
sub_agent_llm = OpenAIEngine(model="gpt-5-mini")

OUT_DIR = Path(__file__).resolve().parent.parent / "output_markdowns"


# ---------------------------------------------------------------------- #
# code_review
# ---------------------------------------------------------------------- #
def code_review() -> None:
    def builder_pre(task_description: str | None = None, *, review_feedback: dict | None = None) -> str:
        if review_feedback is not None:
            return (
                "Read the review feedback on your last draft, then rebuild it: "
                f"{json.dumps(review_feedback)}\n\nProvide the updated code."
            )
        if task_description:
            return f"Implement code so that it meets the user's request:\n{task_description}"
        raise ValueError("Either task_description or review_feedback must be provided.")

    builder = BasicAgent(
        name="CodeBuilderAgent",
        description="Returns complete Python source for a task, or a revision of its last draft from review feedback.",
        llm_engine=sub_agent_llm,
        instructions=(
            "You are a senior software engineer. Produce complete, cohesive Python code "
            "that fulfills the task, with no stubs. Return ONLY source code: no "
            "explanation and no Markdown fences."
        ),
        record_enabled=True,
        pre_invoke=builder_pre,
        records_window=10,
    )

    def reviewer_pre(draft_code: str, criteria: str) -> str:
        return f"Review the code against these criteria:\n{criteria}\n\nCode:\n```python\n{draft_code}\n```"

    reviewer = BasicAgent(
        name="CodeReviewer",
        description=(
            'Inputs: draft_code and criteria (a string). Returns {"approval_status": "Rebuild"|"Acceptable"|'
            '"Outstanding", "feedback": <critique>}. On "Rebuild", pass the whole result to '
            "CodeBuilderAgent's review_feedback argument. Acceptable or Outstanding means stop."
        ),
        llm_engine=sub_agent_llm,
        instructions=(
            "You are an expert Python reviewer. Judge the code against every stated criterion and "
            "against correctness and readability. Grade it:\n"
            "- 'Rebuild': a criterion is unmet or a significant issue remains.\n"
            "- 'Acceptable': no blocking issues.\n"
            "- 'Outstanding': clean and idiomatic, nothing left to fix.\n"
            "In 'feedback', give only specific critiques that justify the grade, no rewriting."
        ),
        record_enabled=True,
        pre_invoke=reviewer_pre,
        records_window=10,
        # The grade is the first key, so the model commits to it before writing the critique.
        response_schema={
            "type": "object",
            "properties": {
                "approval_status": {"type": "string", "enum": ["Rebuild", "Acceptable", "Outstanding"]},
                "feedback": {"type": "string"},
            },
            "required": ["approval_status", "feedback"],
            "additionalProperties": False,
        },
    )

    orchestrator = ReActAgent(
        name="AgenticOrchestrator",
        description="Runs a build, review, revise loop between a code builder and a code reviewer.",
        llm_engine=llm_engine,
        statements_limit=10,
        record_enabled=True,
        instructions=(
            "You run a build and review loop with the provided tools.\n"
            "1. Strictly alternate: builder, reviewer, builder, reviewer. Never call one twice in a row.\n"
            "2. Call CodeReviewer with the latest draft as draft_code and a criteria string capturing "
            "every requirement of the user's task. Keep the criteria the same each round.\n"
            "3. If approval_status is 'Acceptable' or 'Outstanding', return the latest draft.\n"
            "4. Otherwise call CodeBuilderAgent with the reviewer's whole result as review_feedback.\n"
            "Only approval_status decides whether to continue; never judge the code yourself."
        ),
    )
    # Truncated previews push the model to refer to a result by name instead of retyping it.
    orchestrator.get_conversation().context_preview_limit = 200
    orchestrator.sandbox.register_tool(builder)
    orchestrator.sandbox.register_tool(reviewer)

    task = (
        "Write a Python module with a class LRUCache(capacity, ttl_seconds=None). get(key) returns None "
        "when the key is missing or expired and otherwise marks it most recently used; put(key, value) "
        "evicts the least recently used key when over capacity; __contains__ must not change recency; "
        "__len__ counts only unexpired keys. Raise ValueError for a capacity below 1. Every operation "
        "must be O(1) and safe to call from several threads. Include type hints and docstrings, and end "
        "with a short self-check under `if __name__ == '__main__'`."
    )
    result = orchestrator.invoke({"prompt": task})
    record = orchestrator.get_conversation().records[-1]

    print(f"\nRounds (statements) used: {len(record.statements)}")
    print("\nExecuted statements:")
    print(record.render_as_code())
    OUT_DIR.mkdir(exist_ok=True)
    if isinstance(result.result, str):
        path = OUT_DIR / "ReAct_LRUCache.py"
        path.write_text(result.result, encoding="utf-8")
        print(f"\nFinal draft saved to: {path}")
    else:
        print(f"\nThe orchestrator did not return code (got {result.result!r}).")


# ---------------------------------------------------------------------- #
# incident
# ---------------------------------------------------------------------- #
_SERVICES: dict[str, dict] = {
    "checkout-api": {"status": "down", "latency_ms": None, "error_rate": 1.0, "depends_on": ["payments-gateway"]},
    "payments-gateway": {"status": "degraded", "latency_ms": 2400, "error_rate": 0.35, "depends_on": []},
    "auth-service": {"status": "healthy", "latency_ms": 80, "error_rate": 0.0, "depends_on": []},
}
_RESTART_COOLDOWNS = {"payments-gateway"}  # restarted 4 minutes ago: a restart now is refused
_HEALTH_CHECKED: set[str] = set()


def check_service_health(service: str) -> dict:
    """Return {"status": "healthy"|"degraded"|"down", "latency_ms": int|None, "error_rate": float}
    for a monitored service. Raises KeyError for an unknown service."""
    if service not in _SERVICES:
        raise KeyError(f"{service!r} is not a monitored service.")
    _HEALTH_CHECKED.add(service)
    info = _SERVICES[service]
    return {"status": info["status"], "latency_ms": info["latency_ms"], "error_rate": info["error_rate"]}


def check_dependencies(service: str) -> list:
    """Return the upstream services this service depends on (empty if none). Check the health of
    EACH one too: the real root cause may be upstream, not the service you started with."""
    if service not in _SERVICES:
        raise KeyError(f"{service!r} is not a monitored service.")
    return list(_SERVICES[service]["depends_on"])


def restart_service(service: str) -> str:
    """Restart a service. Raises RuntimeError when: its own health or a dependency's health has
    not been checked this run, or it was restarted too recently and is cooling down."""
    if service not in _SERVICES:
        raise KeyError(f"{service!r} is not a monitored service.")
    unchecked = [s for s in [service, *_SERVICES[service]["depends_on"]] if s not in _HEALTH_CHECKED]
    if unchecked:
        raise RuntimeError(f"Check the health of {unchecked!r} before restarting {service!r}.")
    if service in _RESTART_COOLDOWNS:
        raise RuntimeError(f"{service!r} was restarted within the last 10 minutes; restart refused.")
    _SERVICES[service].update(status="healthy", latency_ms=90, error_rate=0.0)
    return f"{service} restarted successfully and is now healthy."


def page_oncall(message: str) -> str:
    """Page the on-call engineer when a service cannot be fixed directly."""
    return f"On-call paged: {message}"


def incident() -> None:
    responder = ReActAgent(
        name="IncidentResponder",
        description="Investigates service incidents and escalates what it cannot fix.",
        llm_engine=llm_engine,
        # A refused restart is information, not a mistake: it goes back to the
        # model and redirects the next statement instead of aborting the run.
        statements_limit=8,
        record_enabled=True,
    )
    responder.sandbox.register_tools([check_service_health, check_dependencies, restart_service, page_oncall])
    task = (
        "The service 'checkout-api' is reporting errors. Investigate and resolve the issue if you can, "
        "or escalate to the on-call engineer if you can't.\n"
        "Check the reported service's health first. If it is not healthy, check EACH DEPENDENCY: the "
        "real problem may be upstream. Restart a service only once you know which one is unhealthy. "
        "If a restart fails, do not retry it: page the on-call engineer with what you found.\n"
        "When done, `return` one plain sentence of your own summarizing what was wrong and what you did."
    )
    result = responder.invoke({"prompt": task})
    record = responder.get_conversation().records[-1]
    print(f"\nIncident summary: {result.result}\n\nStatements run:")
    print(record.render_as_code())
    for statement in record.failed_statements:
        failed = next(step for step in statement.steps if step.status == "failed")
        print(f"Failed and reacted to, not retried: {statement.source}  # {failed.error!r}")


# ---------------------------------------------------------------------- #
# math
# ---------------------------------------------------------------------- #
def math_case() -> None:
    agent = ReActAgent(
        name="MathOrchestrator",
        description="Solves multi-step arithmetic with math and console tools.",
        llm_engine=llm_engine,
        statements_limit=15,  # the last statement must be a return
        record_enabled=True,
    )
    for tools in (BASIC_MATH_TOOLS, CONSOLE_TOOLS, EXPONENT_TOOLS):
        agent.sandbox.register_tools(tools)
    agent.get_conversation().remember("PI", math.pi, "The mathematical constant pi.", readonly=True)
    task = (
        "Solve EACH question and print '<question>: <answer>' after solving it:\n"
        "1) The area of a circle with radius 5 (pi * r^2).\n"
        "2) The hypotenuse of a triangle with legs 3 and 4.\n"
        "3) The volume of a cylinder with radius 2 and height 10.\n"
        "Stop once all three are answered. Return None."
    )
    agent.invoke({"prompt": task})
    print("\nExecuted statements:\n")
    print(agent.get_conversation().records[-1].render_as_code())


CASES = {"code_review": code_review, "incident": incident, "math": math_case}

if __name__ == "__main__":
    for name in sys.argv[1:] or ["code_review"]:
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        CASES[name]()
