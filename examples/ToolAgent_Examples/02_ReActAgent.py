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
             critique. The orchestrator reads each critique to decide what
             happens next: rebuild with it, or stop once the reviewer accepts.
             The number of rounds is not known in advance. That is the
             contrast with PlanAct's delegator, whose steps are fixed up front.
             Asks for the feature request; Enter takes the default (an LRU cache).
incident     An on-call responder investigates an outage against a small mock
             backend. A restart can be refused (a health check is missing, or
             the service is cooling down); the refusal comes back as the next
             round's input and what the responder does about it is up to it: it
             may check more, retry once the refusal is explained, or page a person.
math         The shortest case: a few math tools, one statement at a time, with
             a readonly context variable.

The builder and reviewer of ``code_review`` run on a fixed OpenAI engine (a
stronger model, so the reviewer asks for real revisions), so OPENAI_API_KEY is
needed even when AA_AGENT_PROVIDER selects another provider for the agent under test.
"""
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atomic_agentic.agents import BasicAgent, ReActAgent
from atomic_agentic.llm import OpenAIEngine

from prebuilt_tools import BASIC_MATH_TOOLS, EXPONENT_TOOLS
from shared_engine import llm_engine
from shared_helpers import ask, run_cases

logging.basicConfig(level=logging.WARNING)

# Sub-agents are delegation targets, not the agent under test: their engine is
# fixed so switching the provider under test never also switches them. This one
# is a stronger model than the other examples use, so the reviewer asks for revisions.
sub_agent_llm = OpenAIEngine(model="gpt-5.1")

OUT_DIR = Path(__file__).resolve().parent.parent / "output_markdowns"


# ---------------------------------------------------------------------- #
# code_review
# ---------------------------------------------------------------------- #
DEFAULT_REQUEST = (
    "Write a Python module with a class LRUCache(capacity, ttl_seconds=None). get(key) returns None "
    "when the key is missing or expired and otherwise marks it most recently used; put(key, value) "
    "evicts the least recently used key when over capacity; __contains__ must not change recency; "
    "__len__ counts only unexpired keys. Raise ValueError for a capacity below 1. Every operation "
    "must be O(1) and safe to call from several threads. Include type hints and docstrings, and end "
    "with a short self-check under `if __name__ == '__main__'`."
)


def code_review() -> None:
    request = ask("Feature request", DEFAULT_REQUEST)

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
            "Reviews a code draft against a set of criteria. Returns an approval_status "
            '("Rebuild", "Acceptable" or "Outstanding") and written feedback.'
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
        description="Gets code built to a request and reviewed until the reviewer accepts it.",
        llm_engine=llm_engine,
        statements_limit=10,
        record_enabled=True,
        instructions=(
            "You manage a build-and-review loop between a code builder and a code reviewer. The reviewer "
            "checks each draft against every requirement of the user's request, the same ones each time. "
            "When the reviewer asks for a rebuild, the builder gets the reviewer's whole critique; when "
            "the reviewer accepts, the accepted code is your final answer. Only the reviewer decides "
            "whether the code is good enough; never judge it yourself."
        ),
    )
    # Truncated previews push the model to refer to a result by name instead of retyping it.
    orchestrator.get_conversation().context_preview_limit = 200
    orchestrator.sandbox.register_tool(builder)
    orchestrator.sandbox.register_tool(reviewer)

    result = orchestrator.invoke({"prompt": request})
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
    """Return the upstream services this service depends on (empty if none)."""
    if service not in _SERVICES:
        raise KeyError(f"{service!r} is not a monitored service.")
    return list(_SERVICES[service]["depends_on"])


def restart_service(service: str) -> str:
    """Restart a service. Raises RuntimeError if the restart is refused."""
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
        "or escalate to the on-call engineer if you can't. When you are done, answer with one plain "
        "sentence summarizing what was wrong and what you did."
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
        description="Solves multi-step arithmetic with math tools.",
        llm_engine=llm_engine,
        statements_limit=15,  # the run ends here with None if no __result__ was assigned
        record_enabled=True,
    )
    for tools in (BASIC_MATH_TOOLS, EXPONENT_TOOLS):
        agent.sandbox.register_tools(tools)
    agent.get_conversation().remember("PI", math.pi, "The mathematical constant pi.", readonly=True)
    task = (
        "Answer ONLY these questions and print each result as '<question #>) <answer>':\n"
        "1) The area of a circle with radius 5.\n"
        "2) The hypotenuse of a triangle with legs 3 and 4.\n"
        "3) The volume of a cylinder with radius 2 and height 10."
    )
    agent.invoke({"prompt": task})
    print("\nExecuted statements:\n")
    print(agent.get_conversation().records[-1].render_as_code())


CASES = {"code_review": code_review, "incident": incident, "math": math_case}

if __name__ == "__main__":
    run_cases(CASES, "code_review")
