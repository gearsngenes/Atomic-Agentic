from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
import json

from atomic_agentic.agents.planact import PlanActAgent
from atomic_agentic.agents.planask import PlanAskAgent
from atomic_agentic.agents.selfask import SelfAskAgent
from atomic_agentic.agents.react import ReActAgent
from atomic_agentic.agents.thinking import ThinkingAgent
from atomic_agentic.agents.toolagent import ToolAgent
from atomic_agentic.agents.toolstatementagent import ToolStatementAgent
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.parameters import ParamSpec
from atomic_agentic.adapters import to_tool
from atomic_agentic.models.agents.records import LLMRecord
from atomic_agentic.models.agents.sandbox import STATEMENT_STRICT
from atomic_agentic.models.agents.tasks import ThinkingTask, ToolAgentTask, ToolStatementTask
from atomic_agentic.models.results import LLMModelData, LLMResult, TokenUsage, ToolResult
from ..fake_engines import FakeLLMEngine


def param_source(name: str, params: list[str | ParamSpec]) -> AtomicInvokable:
    """A parameter source (an invokable whose declared parameters join an
    agent's signature) named ``name``, for tests that override
    ``_extra_parameter_sources``.

    ``params`` holds names and/or ``ParamSpec`` objects. Returns a
    ``PromptTemplate`` whose template is one ``{n}`` placeholder per name. A
    variadic ``ParamSpec`` is not allowed in a ``PromptTemplate``, so then a
    ``Tool`` over a generated function with that signature is returned (names
    and kinds only; the types are not carried over).
    """
    names = [p if isinstance(p, str) else p.name for p in params]
    if not any(
        isinstance(p, ParamSpec)
        and p.kind in (ParamSpec.VAR_POSITIONAL, ParamSpec.VAR_KEYWORD)
        for p in params
    ):
        return PromptTemplate(
            template=" ".join(f"{{{n}}}" for n in names),
            name=name,
            description=f"Parameter source {name}",
            parameters=params,
        )
    pieces: list[str] = []
    keyword_only_open = False
    for p in params:
        if isinstance(p, str):
            pieces.append(p)
        elif p.kind == ParamSpec.VAR_POSITIONAL:
            pieces.append(f"*{p.name}")
            keyword_only_open = True
        elif p.kind == ParamSpec.VAR_KEYWORD:
            pieces.append(f"**{p.name}")
        else:
            if p.kind == ParamSpec.KEYWORD_ONLY and not keyword_only_open:
                pieces.append("*")
                keyword_only_open = True
            pieces.append(p.name)
    namespace: dict[str, Any] = {}
    exec(f"def _source({', '.join(pieces)}):\n    return ''\n", namespace)
    return to_tool(namespace["_source"], name=name, description=f"Parameter source {name}")


def add(x: int, y: int) -> int:
    return x + y


def multiply(x: int, y: int) -> int:
    return x * y


def join_text(prefix: str, value: Any) -> str:
    return f"{prefix}:{value}"


def fail_tool() -> str:
    raise RuntimeError("intentional failure")


def package_tool_result(result: Any, label: str) -> dict[str, Any]:
    return {"label": label, "result": result}


def register_math_tools(agent: PlanActAgent | ReActAgent) -> dict[str, str]:
    """Register add/multiply/join_text/fail_tool and return their tool names --
    each is just the function's own __name__."""
    for tool in (add, multiply, join_text, fail_tool):
        agent.toolbox.register_tool(tool)
    return {"add": "add", "multiply": "multiply", "join_text": "join_text", "fail_tool": "fail_tool"}


def make_planact_agent(
    responses: list[str],
    *,
    record_enabled: bool = False,
    tool_calls_limit: int | None = None,
    regeneration_limit: int = 5,
    post_invoke: Any = None,
    response_to_post: Any = (),
    instructions: Any = None,
    **overrides: Any,
) -> PlanActAgent:
    agent = PlanActAgent(
        name="tests",
        description="PlanAct agent under test.",
        llm_engine=FakeLLMEngine(responses),
        record_enabled=record_enabled,
        tool_calls_limit=tool_calls_limit,
        regeneration_limit=regeneration_limit,
        post_invoke=post_invoke,
        response_to_post=response_to_post,
        instructions=instructions,
        **overrides,
    )
    register_math_tools(agent)
    return agent


def make_react_agent(
    responses: list[Any],
    *,
    record_enabled: bool = False,
    statements_limit: int | None = 20,
    regeneration_limit: int = 5,
    post_invoke: Any = None,
    response_to_post: Any = (),
    instructions: Any = None,
    **overrides: Any,
) -> ReActAgent:
    agent = ReActAgent(
        name="tests",
        description="ReAct agent under test.",
        llm_engine=FakeLLMEngine(responses),
        record_enabled=record_enabled,
        statements_limit=statements_limit,
        regeneration_limit=regeneration_limit,
        post_invoke=post_invoke,
        response_to_post=response_to_post,
        instructions=instructions,
        **overrides,
    )
    register_math_tools(agent)
    return agent


def planact_plan_json(
    *,
    plan: list[dict[str, Any]],
    return_value: Any = None,
    summary: str = "Running the plan.",
) -> str:
    """Build one PlanActAgent-schema generation: {summary, plan, return}.
    Each `plan` item is {"call": str, "arguments": [{"name", "value"}, ...],
    "result_name": str | None} -- the current sigil-grammar wire shape
    (PLANACT_OUTPUT_SCHEMA), not the retired step/tool/args/await/duration
    shape."""
    return json.dumps({"summary": summary, "plan": plan, "return": return_value})


def react_step_json(
    *,
    call: str,
    arguments: list[dict[str, Any]],
    result_name: str | None = None,
    summary: str = "Running the next tool call needed for the current test task.",
) -> str:
    """Build one ReActAgent-schema generation: {summary, call, arguments,
    result_name} -- the current sigil-grammar wire shape (REACT_OUTPUT_SCHEMA),
    not the retired step/tool/args/await/duration shape."""
    return json.dumps(
        {"summary": summary, "call": call, "arguments": arguments, "result_name": result_name}
    )


def arg(name: str | None, value: Any) -> dict[str, Any]:
    """One `arguments[]` entry in the current wire schema."""
    return {"name": name, "value": value}


def make_llm_result(*, text: str = "generated text", invoker_id: str = "engine-1") -> LLMResult:
    started_at = datetime.now(timezone.utc)
    return LLMResult(
        result=text,
        invoker_id=invoker_id,
        started_at=started_at,
        ended_at=started_at + timedelta(seconds=1),
        token_usage=TokenUsage(
            input_tokens=10, generated_tokens=5, total_tokens=15, response_tokens=5
        ),
        model_data=LLMModelData(provider="test"),
    )


def make_llm_record(*, text: str = "generated text") -> LLMRecord:
    return LLMRecord(
        messages=({"role": "user", "content": "generate a response"},),
        llm_result=make_llm_result(text=text),
    )


def make_tool_result(value: Any, *, invoker_id: str = "tool-1") -> ToolResult:
    started_at = datetime.now(timezone.utc)
    return ToolResult(
        result=value,
        invoker_id=invoker_id,
        started_at=started_at,
        ended_at=started_at + timedelta(seconds=1),
    )


class StubThinker(ThinkingAgent):
    """Test-only concrete ThinkingAgent: thinks until it holds ``done_after``
    thoughts. Reference implementation of the hook contracts."""

    def __init__(
        self,
        *,
        done_after: int = 1,
        thinking_prompt: str = "You are thinking.",
        **kwargs: Any,
    ) -> None:
        self._done_after = done_after
        self._thinking_prompt = thinking_prompt
        super().__init__(**kwargs)

    def _render_system_message(self, task: ThinkingTask) -> list[dict[str, str]]:
        if task.thinking_complete:
            return super()._render_system_message(task)
        return [{"role": "system", "content": self._thinking_prompt}]

    def _thinking_done(self, task: ThinkingTask) -> bool:
        return len(task.thoughts) >= self._done_after

    def _generate_thoughts(self, task: ThinkingTask) -> None:
        messages = self.render_task(task)
        result = self._llm_engine.invoke({"messages": messages})
        task.llm_records.append(
            LLMRecord(
                messages=list(task.task_messages),
                llm_result=result,
            )
        )
        task.thoughts.append(result.result)

    async def _agenerate_thoughts(self, task: ThinkingTask) -> None:
        messages = self.render_task(task)
        result = await self._llm_engine.async_invoke({"messages": messages})
        task.llm_records.append(
            LLMRecord(
                messages=list(task.task_messages),
                llm_result=result,
            )
        )
        task.thoughts.append(result.result)

    def _render_thoughts(self, task: ThinkingTask) -> str:
        return "\n".join(str(t) for t in task.thoughts)


def make_stub_thinker(
    responses: list[Any],
    *,
    done_after: int = 1,
    instructions: Any = "You are a careful assistant.",
    record_enabled: bool = False,
    **kwargs: Any,
) -> StubThinker:
    """name="tests", engine=FakeLLMEngine(responses); the
    scripted responses are consumed thinking-first, then the reply."""
    return StubThinker(
        name="tests",
        description="StubThinker under test.",
        llm_engine=FakeLLMEngine(responses),
        instructions=instructions,
        record_enabled=record_enabled,
        done_after=done_after,
        **kwargs,
    )


class _StubFamily:
    """Shared stub body: no engine call, completes in ``act`` with the
    response ``"done"``. ``steps_text``/``directive_text`` feed the two frame
    hooks; a test may reassign them between renders. Listed first in each
    stub's bases so its concrete hooks satisfy the abstract ones."""

    SANDBOX_PROFILE = STATEMENT_STRICT
    _REJECTION_NOTICE = "Stub rejected this draft:\n\n{issues}\n\nTry again."

    def __init__(
        self,
        *,
        steps_text: str = "",
        directive_text: str = "Proceed.",
        prompt: str = "You are a stub.",
        **kwargs: Any,
    ) -> None:
        self.steps_text = steps_text
        self.directive_text = directive_text
        self.TOOL_INSTRUCTIONS = prompt
        super().__init__(**kwargs)

    def think(self, task):
        return task

    async def async_think(self, task):
        return task

    def prepare(self, task):
        return task

    async def async_prepare(self, task):
        return task

    def act(self, task):
        task.generated_response = "done"
        task.complete = True
        return task

    async def async_act(self, task):
        return self.act(task)

    def _render_steps(self, task) -> str:
        return self.steps_text

    def _render_directive(self, task) -> str:
        return self.directive_text


class StubToolAgent(_StubFamily, ToolAgent):
    """Test-only concrete ToolAgent (generic task class)."""

    _TASK_CLS = ToolAgentTask


class StubToolStatementAgent(_StubFamily, ToolStatementAgent):
    """Test-only concrete ToolStatementAgent (statement task class)."""

    _TASK_CLS = ToolStatementTask


def make_stub_tool_agent(**overrides: Any) -> StubToolAgent:
    """name="tests", engine=FakeLLMEngine([]); any keyword
    (``record_enabled``, ``tools``, ``instructions``, ``steps_text``, ...)
    overrides or extends the defaults."""
    kwargs: dict[str, Any] = {
        "name": "tests",
        "description": "StubToolAgent under test.",
        "llm_engine": FakeLLMEngine([]),
    }
    kwargs.update(overrides)
    return StubToolAgent(**kwargs)


def make_stub_tool_statement_agent(**overrides: Any) -> StubToolStatementAgent:
    """Same defaults as ``make_stub_tool_agent``, for the statement family."""
    kwargs: dict[str, Any] = {
        "name": "tests",
        "description": "StubToolStatementAgent under test.",
        "llm_engine": FakeLLMEngine([]),
    }
    kwargs.update(overrides)
    return StubToolStatementAgent(**kwargs)


ROLE = "You are a careful assistant."
THINK = "Think hard."
NO_FOLLOWUP = object()  # sentinel: leave "followup" out of a scripted reply


def qa_step(response: Any, followup: Any = NO_FOLLOWUP) -> dict[str, Any]:
    """One scripted ``SelfAskAgent`` engine result; ``followup`` may be ``None``."""
    step: dict[str, Any] = {"response": response}
    if followup is not NO_FOLLOWUP:
        step["followup"] = followup
    return step


def make_planask_agent(
    responses: list[Any] | None = None,
    *,
    questions: Any = ("Q1?", "Q2?"),
    instructions: Any = ROLE,
    thinking_instructions: Any = THINK,
    record_enabled: bool = False,
    cls: type[PlanAskAgent] = PlanAskAgent,
    **kwargs: Any,
) -> PlanAskAgent:
    """name="tests", engine=FakeLLMEngine(responses); scripted responses are
    consumed one per question, then the reply."""
    return cls(
        name="tests",
        description="PlanAskAgent under test.",
        llm_engine=FakeLLMEngine(responses if responses is not None else []),
        questions_supplier=questions,
        instructions=instructions,
        thinking_instructions=thinking_instructions,
        record_enabled=record_enabled,
        **kwargs,
    )


def make_selfask_agent(
    responses: list[Any] | None = None,
    *,
    opening_question: Any = "Open?",
    thinking_rounds: int = 3,
    stop_early: bool = False,
    instructions: Any = ROLE,
    thinking_instructions: Any = THINK,
    record_enabled: bool = False,
    cls: type[SelfAskAgent] = SelfAskAgent,
    **kwargs: Any,
) -> SelfAskAgent:
    """As ``make_planask_agent``, for ``SelfAskAgent``."""
    return cls(
        name="tests",
        description="SelfAskAgent under test.",
        llm_engine=FakeLLMEngine(responses if responses is not None else []),
        opening_question=opening_question,
        instructions=instructions,
        thinking_instructions=thinking_instructions,
        thinking_rounds=thinking_rounds,
        stop_early=stop_early,
        record_enabled=record_enabled,
        **kwargs,
    )


TASK_START = "==== USER TASK PROMPT [START] ===="
TASK_END = "==== USER TASK PROMPT [END] ===="
THOUGHTS_START = "==== THOUGHTS [START] ===="
THOUGHTS_END = "==== THOUGHTS [END] ===="
USER_THINKING_START = "==== USER-DEFINED THINKING INSTRUCTIONS [START] ===="
USER_THINKING_END = "==== USER-DEFINED THINKING INSTRUCTIONS [END] ===="


def wrap(prompt: str) -> str:
    """The task block ``render_task`` builds for a prompt with no context."""
    return f"{TASK_START}\n{prompt}\n{TASK_END}"


class _SpyMixin:
    """Keeps every task ``_thinking_done`` sees in ``self.tasks``."""

    def _thinking_done(self, task: Any) -> bool:
        self.tasks.append(task)
        return super()._thinking_done(task)


class SpyPlanAsk(_SpyMixin, PlanAskAgent):
    pass


class SpySelfAsk(_SpyMixin, SelfAskAgent):
    pass


def spy_planask_agent(responses: list[Any], **kwargs: Any) -> SpyPlanAsk:
    agent = make_planask_agent(responses, cls=SpyPlanAsk, **kwargs)
    agent.tasks = []
    return agent


def spy_selfask_agent(responses: list[Any], **kwargs: Any) -> SpySelfAsk:
    agent = make_selfask_agent(responses, cls=SpySelfAsk, **kwargs)
    agent.tasks = []
    return agent


def engine_calls(agent: Any) -> list[list[dict[str, str]]]:
    return agent._llm_engine.calls


def engine_structures(agent: Any) -> list[Any]:
    """The ``output_structure`` each engine call was made with."""
    return [p["output_structure"] for p in agent._llm_engine.payloads]


def last_record(agent: Any) -> Any:
    return agent.get_conversation().records[-1]
