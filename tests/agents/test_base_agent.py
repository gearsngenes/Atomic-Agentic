from __future__ import annotations

import dataclasses
import inspect
import json
from typing import Annotated, Any, Mapping
import warnings

import pytest
import asyncio

from atomic_agentic.tools import Tool
from atomic_agentic.agents.base import Agent
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.results import AgentResult
from atomic_agentic.exceptions import AgentError, AgentInvocationError, ToolDefinitionError, ToolInvocationError
from atomic_agentic.constants.core import NO_VAL
from atomic_agentic.models.agents.records import AgentRecord, LLMRecord
from atomic_agentic.models.agents.conversations import Conversation
from atomic_agentic.models.agents.context import ContextVariable
from atomic_agentic.models.agents.tasks import AgentTask
from atomic_agentic.constants.agents import RUNTIME_PARAM
from atomic_agentic.constants.prompts import EMPTY_MESSAGE
from atomic_agentic.models.parameters import ParamSpec
from ..fake_engines import FakeLLMEngine, echo_latest_user
from .conftest import param_source


ROLE_PROMPT = "You are a deterministic test writer."

# ─────────────────────────────────────────────────────────────────────────────
# Minimal concrete Agent fixture (for abstract-API tests)
# ─────────────────────────────────────────────────────────────────────────────
class _MinimalAgent(Agent):
    """Trivial concrete Agent used to test abstract Agent construction and API.

    ``act`` performs a single engine call and completes the task; tests
    that never call invoke() don't need this to run. No ``create_task``
    override -- Agent's concrete base implementation (bare AgentTask) is
    sufficient. ``think``/``prepare`` stay inherited no-ops.
    """

    def __init__(self, *, sources: Any = (), **kwargs: Any) -> None:
        self._test_sources = list(sources)
        super().__init__(**kwargs)

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        return [*super()._extra_parameter_sources(), *self._test_sources]

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        return [{"role": "system", "content": "minimal"}]

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        if not task.task_messages:
            task.task_messages = [{"role": "user", "content": task.user_prompt}]
        return task.task_messages

    def act(self, task: AgentTask) -> AgentTask:
        engine_result = self._llm_engine.invoke({
            "messages": [
                {"role": "system", "content": "minimal"},
                {"role": "user", "content": task.user_prompt},
            ]
        })
        llm_record = LLMRecord(
            messages=({"role": "user", "content": task.user_prompt},),
            llm_result=engine_result,
        )
        task.llm_records.append(llm_record)
        task.generated_response = engine_result.result
        task.complete = True
        return task

    async def async_act(self, task: AgentTask) -> AgentTask:
        engine_result = await self._llm_engine.async_invoke({
            "messages": [
                {"role": "system", "content": "minimal"},
                {"role": "user", "content": task.user_prompt},
            ]
        })
        llm_record = LLMRecord(
            messages=({"role": "user", "content": task.user_prompt},),
            llm_result=engine_result,
        )
        task.llm_records.append(llm_record)
        task.generated_response = engine_result.result
        task.complete = True
        return task


class _EchoAgent(Agent):
    """Concrete Agent fixture with a fixed system prompt and a real
    single-LLM-call ``act`` path. Used in place of ``BasicAgent`` for
    invoke-lifecycle tests in this file for fixture independence.

    ``act``/``async_act`` build the message list directly from
    ``self._echo_system_prompt`` -- a deliberate bypass of the
    ``render_task``/``_render_system_message`` pipeline (unchanged from the
    pre-1a design), so ``_render_task_messages`` below is never actually
    exercised by the main lifecycle; it exists only to satisfy the abstract
    contract.
    """

    def __init__(self, *, system_prompt: str = ROLE_PROMPT, sources: Any = (), **kwargs: Any) -> None:
        self._echo_system_prompt = system_prompt
        self._test_sources = list(sources)
        super().__init__(**kwargs)

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        return [*super()._extra_parameter_sources(), *self._test_sources]

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        return [{"role": "system", "content": self._echo_system_prompt}]

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        if not task.task_messages:
            task.task_messages = [{"role": "user", "content": task.user_prompt}]
        return task.task_messages

    def act(self, task: AgentTask) -> AgentTask:
        messages = [
            {"role": "system", "content": self._echo_system_prompt},
            *task.historic_messages,
            {"role": "user", "content": task.user_prompt},
        ]
        engine_result = self._llm_engine.invoke({"messages": messages})
        text = engine_result.result
        if not isinstance(text, str):
            raise AgentInvocationError(
                f"LLM engine returned non-string result (type={type(text).__name__})."
            )
        llm_record = LLMRecord(messages=(messages[-1],), llm_result=engine_result)
        task.llm_records.append(llm_record)
        task.generated_response = text
        task.complete = True
        return task

    async def async_act(self, task: AgentTask) -> AgentTask:
        messages = [
            {"role": "system", "content": self._echo_system_prompt},
            *task.historic_messages,
            {"role": "user", "content": task.user_prompt},
        ]
        engine_result = await self._llm_engine.async_invoke({"messages": messages})
        text = engine_result.result
        if not isinstance(text, str):
            raise AgentInvocationError(
                f"LLM engine returned non-string result (type={type(text).__name__})."
            )
        llm_record = LLMRecord(messages=(messages[-1],), llm_result=engine_result)
        task.llm_records.append(llm_record)
        task.generated_response = text
        task.complete = True
        return task


class _LifecycleOrderAgent(Agent):
    """Stub instrumenting think/prepare/act separately to verify the base
    loop's exact per-round call order and repeat-until-complete behavior --
    something a single old-style ``_progress`` override could never
    express, since it fused all three phases into one call."""

    def __init__(self, *, rounds: int, **kwargs: Any) -> None:
        self._rounds_remaining = rounds
        self.call_log: list[str] = []
        super().__init__(**kwargs)

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        return []

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        if not task.task_messages:
            task.task_messages = [{"role": "user", "content": task.user_prompt}]
        return task.task_messages

    def think(self, task: AgentTask) -> AgentTask:
        self.call_log.append("think")
        return task

    def prepare(self, task: AgentTask) -> AgentTask:
        self.call_log.append("prepare")
        return task

    async def async_think(self, task: AgentTask) -> AgentTask:
        return self.think(task)

    async def async_prepare(self, task: AgentTask) -> AgentTask:
        return self.prepare(task)

    def act(self, task: AgentTask) -> AgentTask:
        self.call_log.append("act")
        self._rounds_remaining -= 1
        if self._rounds_remaining <= 0:
            engine_result = self._llm_engine.invoke({
                "messages": [{"role": "user", "content": task.user_prompt}]
            })
            task.llm_records.append(LLMRecord(
                messages=({"role": "user", "content": task.user_prompt},),
                llm_result=engine_result,
            ))
            task.generated_response = "done"
            task.complete = True
        return task

    async def async_act(self, task: AgentTask) -> AgentTask:
        return self.act(task)


# ─────────────────────────────────────────────────────────────────────────────
# Test engine and helper functions
# ─────────────────────────────────────────────────────────────────────────────
def build_prompt(topic: str, tone: str = "neutral") -> str:
    return f"Write about {topic} in a {tone} tone."


def package_response(result: str) -> dict[str, Any]:
    return {
        "final": result,
        "length": len(result),
        "was_postprocessed": True,
    }


def bad_pre_invoke(topic: str) -> Any:
    return {"topic": topic}


def defaulted_post_invoke(result: str = "default") -> str:
    return result.upper()


def bad_post_two_required_args(result: str, suffix: str) -> str:
    return f"{result}{suffix}"


def pre_with_two_fields(subject: str, style: str = "plain") -> str:
    return f"{subject}:{style}"


def pre_returns_int(prompt: str) -> int:
    return 123


def post_zero_args() -> str:
    return "bad"


def post_one_required_plus_default(result: str, suffix: str = "!") -> str:
    return f"{result}{suffix}"


def post_with_suffix(result: str, suffix: str) -> str:
    return f"{result}{suffix}"


def post_with_custom_key(raw: str, suffix: str = "!") -> str:
    return f"{raw}{suffix}"


def post_with_overlap(result: str, tone: str = "post-default") -> dict[str, str]:
    return {"result": result, "tone": tone}


def post_with_type_mismatch(result: str, tone: int) -> str:
    return f"{result}|tone={tone}"


def post_with_args(*items: Any) -> tuple[Any, ...]:
    return items


def post_with_kwargs(**items: Any) -> dict[str, Any]:
    return dict(items)


def post_with_post_only_args(result: str, *extras: Any) -> str:
    return f"{result}|extras={extras!r}"


class _NonStringEngineEnvelope:
    """Stub mimicking AtomicResult `.result` access without LLMResult's str constraint."""

    def __init__(self, result: Any) -> None:
        self.result = result


class NonStringAsyncLLMEngine(FakeLLMEngine):
    async def async_invoke(self, inputs: Mapping[str, Any]) -> Any:
        return _NonStringEngineEnvelope(123)


_DEFAULT_POST_BINDING = object()


def make_agent(
    *,
    engine: FakeLLMEngine | None = None,
    record_enabled: bool = False,
    records_window: int | None = None,
    pre_invoke: Any = build_prompt,
    post_invoke: Any = package_response,
    response_to_post: Any = _DEFAULT_POST_BINDING,
    response_to_context: Any = (),
    inputs_to_context: Any = (),
    system_prompt: str = ROLE_PROMPT,
    agent_cls: type[_EchoAgent] = _EchoAgent,
    name: str = "writer_agent",
    sources: Any = (),
) -> _EchoAgent:
    # Default binding "result" matches the first parameter of the default
    # post (package_response) and most helper posts below; it applies only
    # when the post actually declares a ``result`` parameter (a binding must
    # name a post parameter). Tests whose post names its response parameter
    # differently pass response_to_post.
    if response_to_post is _DEFAULT_POST_BINDING:
        names = (
            set()
            if post_invoke is None
            else {p.name for p in post_invoke.parameters}
            if hasattr(post_invoke, "parameters")
            else set(inspect.signature(post_invoke).parameters)
        )
        response_to_post = "result" if "result" in names else ()
    return agent_cls(
        name=name,
        description="Deterministic writer test agent.",
        llm_engine=engine or FakeLLMEngine(response_fn=echo_latest_user()),
        system_prompt=system_prompt,
        record_enabled=record_enabled,
        records_window=records_window,
        pre_invoke=pre_invoke,
        post_invoke=post_invoke,
        response_to_post=response_to_post,
        response_to_context=response_to_context,
        inputs_to_context=inputs_to_context,
        sources=sources,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test classes
# ─────────────────────────────────────────────────────────────────────────────
class TestBaseLoopOrder:
    """New 1f coverage: think/prepare/act are called in strict order, every
    round, unconditionally, until task.complete -- the shape 1a introduced
    to replace the old single ``_progress`` hook. A single fused hook could
    never express "was think called before prepare, before act" as a
    separate assertion; instrumenting all three separately is the point."""

    def test_think_prepare_act_called_in_order_each_round_until_complete(self) -> None:
        agent = _LifecycleOrderAgent(
            rounds=3,
            name="a", description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        agent.invoke({"prompt": "hi"})

        assert agent.call_log == ["think", "prepare", "act"] * 3

    def test_async_think_prepare_act_called_in_order_each_round_until_complete(self) -> None:
        agent = _LifecycleOrderAgent(
            rounds=2,
            name="a", description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        asyncio.run(agent.async_invoke({"prompt": "hi"}))

        assert agent.call_log == ["think", "prepare", "act"] * 2


class TestAgentPipeline:
    def test_pre_invoke_shapes_prompt_and_post_invoke_packages_result(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine)

        result = agent.invoke({"topic": "pytest", "tone": "strict"})

        expected_prompt = "Write about pytest in a strict tone."
        expected_raw = f"ECHO: {expected_prompt}"

        assert result.result == {
            "final": expected_raw,
            "length": len(expected_raw),
            "was_postprocessed": True,
        }
        assert engine.calls == [
            [
                {"role": "system", "content": ROLE_PROMPT},
                {"role": "user", "content": expected_prompt},
            ]
        ]

    def test_engine_receives_system_and_current_user_message(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine)

        agent.invoke({"topic": "agents", "tone": "concise"})

        assert engine.calls[0] == [
            {"role": "system", "content": ROLE_PROMPT},
            {"role": "user", "content": "Write about agents in a concise tone."},
        ]

    def test_default_no_pre_and_no_post_path(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _EchoAgent(
            name="identity_agent",
            description="Identity agent.",
            llm_engine=engine,
            system_prompt=ROLE_PROMPT,
            record_enabled=False,
        )

        result = agent.invoke({"prompt": "Hello from identity."})

        assert result.result == "ECHO: Hello from identity."
        assert engine.calls[0] == [
            {"role": "system", "content": ROLE_PROMPT},
            {"role": "user", "content": "Hello from identity."},
        ]

    def test_agent_schema_defaults_to_pre_invoke_parameters(self) -> None:
        agent = make_agent()

        assert [(param.name, param.kind, param.default) for param in agent.parameters] == [
            ("topic", "POSITIONAL_OR_KEYWORD", NO_VAL),
            ("tone", "POSITIONAL_OR_KEYWORD", "neutral"),
        ]
        assert agent.return_type == ("dict[str, Any]",)


class TestAgentSchemaComposition:
    def test_post_only_non_result_param_preserves_its_declared_kind(self) -> None:
        # suffix is POSITIONAL_OR_KEYWORD in post_with_suffix's own signature --
        # no forced KEYWORD_ONLY coercion (dropped this pass). Since suffix is
        # required (no default) it sorts ahead of the defaulted "tone" within
        # the POSITIONAL_OR_KEYWORD category (insert_by_category's required-
        # before-defaulted ordering rule).
        agent = make_agent(post_invoke=post_with_suffix)

        assert [(param.name, param.kind, param.default) for param in agent.parameters] == [
            ("topic", "POSITIONAL_OR_KEYWORD", NO_VAL),
            ("suffix", "POSITIONAL_OR_KEYWORD", NO_VAL),
            ("tone", "POSITIONAL_OR_KEYWORD", "neutral"),
        ]

    def test_auto_grafted_param_preserves_post_default(self) -> None:
        agent = make_agent(post_invoke=post_one_required_plus_default)

        suffix_param = next(param for param in agent.parameters if param.name == "suffix")

        # Declared kind preserved (POSITIONAL_OR_KEYWORD, not forced KEYWORD_ONLY).
        assert suffix_param.kind == "POSITIONAL_OR_KEYWORD"
        assert suffix_param.default == "!"

    def test_overlapping_param_pre_wins_in_schema(self) -> None:
        agent = make_agent(post_invoke=post_with_overlap)

        tone_param = next(param for param in agent.parameters if param.name == "tone")

        assert tone_param.kind == "POSITIONAL_OR_KEYWORD"
        assert tone_param.default == "neutral"

    def test_overlapping_param_pre_value_reaches_post_invoke(self) -> None:
        agent = make_agent(post_invoke=post_with_overlap)

        result = agent.invoke({"topic": "pytest"})

        assert result.result == {
            "result": "ECHO: Write about pytest in a neutral tone.",
            "tone": "neutral",
        }

    def test_variadic_post_only_param_is_grafted_preserving_its_kind(self) -> None:
        # Dropped this pass: post-only VAR_POSITIONAL/VAR_KEYWORD params are no
        # longer excluded from grafting -- insert_by_category places them in
        # their own valid ordering slot (after POSITIONAL_OR_KEYWORD, before
        # KEYWORD_ONLY) like any other kind.
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            pre_invoke=build_prompt,
            post_invoke=post_with_post_only_args,
            response_to_post="result",
        )

        names = [p.name for p in agent.parameters]
        assert names == ["topic", "tone", "extras"]
        extras_param = next(p for p in agent.parameters if p.name == "extras")
        assert extras_param.kind == "VAR_POSITIONAL"

    def test_overlapping_param_with_type_mismatch_raises_at_construction(self) -> None:
        # "tone" overlaps pre_invoke's own "tone: str" param but is declared
        # "int" here -- an incompatible collision, caught by the N-way
        # peer-report traversal (empty witness_types for "tone").
        with pytest.raises(AgentError, match="no compatible reconciliation"):
            make_agent(post_invoke=post_with_type_mismatch)

    def test_truly_post_only_param_with_any_type_routes_correctly(self) -> None:
        # A post-only param that does NOT overlap any pre_invoke name is free
        # to declare any type -- only overlapping names are cross-checked.
        agent = make_agent(post_invoke=post_with_suffix)

        result = agent.invoke({"topic": "pytest", "tone": "strict", "suffix": "!"})

        assert result.result == "ECHO: Write about pytest in a strict tone.!"


class TestAgentPostInvokeRouting:
    def test_auto_grafted_required_param_reached_by_caller(self) -> None:
        agent = make_agent(post_invoke=post_with_suffix)

        result = agent.invoke({"topic": "pytest", "tone": "strict", "suffix": "!"})

        assert result.result == "ECHO: Write about pytest in a strict tone.!"

    def test_missing_required_auto_grafted_param_fails_at_invoke_time(self) -> None:
        agent = make_agent(post_invoke=post_with_suffix)

        with pytest.raises(TypeError, match="missing required"):
            agent.invoke({"topic": "pytest", "tone": "strict"})

    def test_custom_response_to_post_routes_raw_result(self) -> None:
        agent = make_agent(
            post_invoke=post_with_custom_key,
            response_to_post="raw",
        )

        result = agent.invoke({"topic": "pytest", "tone": "strict"})

        assert agent._response_to_post == "raw"
        assert result.result == "ECHO: Write about pytest in a strict tone.!"

    def test_response_to_post_args_parameter_is_allowed(self) -> None:
        agent = make_agent(
            post_invoke=post_with_args,
            response_to_post="items",
        )

        assert agent._response_to_post == "items"

    def test_response_to_post_matching_pre_invoke_name_is_allowed(self) -> None:
        # A destination that pre_invoke also declares stays in the public
        # signature (pre wins); the response still overlays the caller value.
        def post_with_topic_key(topic: str) -> str:
            return topic

        agent = make_agent(post_invoke=post_with_topic_key, response_to_post="topic")
        assert agent._response_to_post == "topic"


class TestAgentContext:
    def test_record_disabled_does_not_store_records(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=False)

        first = agent.invoke({"topic": "pytest", "tone": "strict"})
        second = agent.invoke({"topic": "agents", "tone": "concise"})

        assert first.result["final"] == "ECHO: Write about pytest in a strict tone."
        assert second.result["final"] == "ECHO: Write about agents in a concise tone."

        # record_enabled=False means nothing is stored in any conversation,
        # regardless of records_window.
        assert agent.get_conversation().records == []

        assert len(engine.calls) == 2
        assert [message["role"] for message in engine.calls[0]] == ["system", "user"]
        assert [message["role"] for message in engine.calls[1]] == ["system", "user"]
        assert engine.calls[0][-1]["content"] == "Write about pytest in a strict tone."
        assert engine.calls[1][-1]["content"] == "Write about agents in a concise tone."

    def test_record_enabled_stores_history(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)

        first = agent.invoke({"topic": "pytest", "tone": "strict"})
        second = agent.invoke({"topic": "agents", "tone": "concise"})

        assert first.result["final"] == "ECHO: Write about pytest in a strict tone."
        assert second.result["final"] == "ECHO: Write about agents in a concise tone."

        rendered = agent.render_turn(agent.get_conversation().records[0])
        assert [m["role"] for m in rendered] == ["user", "assistant"]
        assert rendered[0]["content"] == "Write about pytest in a strict tone."
        assert rendered[1]["content"] == "ECHO: Write about pytest in a strict tone."

    @pytest.mark.parametrize("blank", ["", "   \t "])
    def test_render_turn_never_returns_a_blank_message(self, blank: str) -> None:
        engine = FakeLLMEngine(response_fn=lambda messages: blank or " ")
        agent = make_agent(engine=engine, record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})
        record = dataclasses.replace(
            agent.get_conversation().records[0], user_prompt=blank, generated_response=blank
        )

        rendered = agent.render_turn(record)

        assert [m["content"] for m in rendered] == [EMPTY_MESSAGE, EMPTY_MESSAGE]

    def test_render_turn_stringifies_non_str_generated_response_as_json(self) -> None:
        # Regression guard: a structured (response_schema-produced)
        # generated_response can round-trip back into history as valid JSON
        # when the conversation's render_mode is "j" (the default "s" gives
        # Python str syntax) -- see utils.rendering.stringify_value.
        agent = make_agent(engine=FakeLLMEngine([]), record_enabled=True)
        value = {"summary": "ok", "confident": True, "score": None}
        record = AgentRecord(user_prompt="hello", generated_response=value, run_id="run-0")

        as_json = agent.render_turn(record, render_mode="j")
        as_str = agent.render_turn(record)

        assert json.loads(as_json[1]["content"]) == value
        assert as_str[1]["content"] == str(value)

    def test_record_enabled_resends_prior_history_on_second_call(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)

        agent.invoke({"topic": "pytest", "tone": "strict"})
        agent.invoke({"topic": "agents", "tone": "concise"})

        second_call_messages = engine.calls[1]

        assert [message["role"] for message in second_call_messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert second_call_messages[0]["content"] == ROLE_PROMPT
        assert second_call_messages[1]["content"] == "Write about pytest in a strict tone."
        assert second_call_messages[2]["content"] == "ECHO: Write about pytest in a strict tone."
        assert second_call_messages[3]["content"] == "Write about agents in a concise tone."

    def test_records_window_none_sends_all_prior_turns(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(
            engine=engine,
            record_enabled=True,
            records_window=None,
        )

        agent.invoke({"topic": "first topic", "tone": "plain"})
        agent.invoke({"topic": "second topic", "tone": "plain"})
        agent.invoke({"topic": "third topic", "tone": "plain"})

        third_call_messages = engine.calls[2]
        joined_contents = "\n".join(message["content"] for message in third_call_messages)

        assert [message["role"] for message in third_call_messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert "first topic" in joined_contents
        assert "second topic" in joined_contents
        assert "third topic" in joined_contents

    def test_records_window_one_sends_only_last_prior_turn(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(
            engine=engine,
            record_enabled=True,
            records_window=1,
        )

        agent.invoke({"topic": "first topic", "tone": "plain"})
        agent.invoke({"topic": "second topic", "tone": "plain"})
        agent.invoke({"topic": "third topic", "tone": "plain"})

        third_call_messages = engine.calls[2]
        joined_contents = "\n".join(message["content"] for message in third_call_messages)

        assert [message["role"] for message in third_call_messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert "first topic" not in joined_contents
        assert "second topic" in joined_contents
        assert "third topic" in joined_contents

    def test_records_window_zero_sends_no_prior_turns_but_still_stores_when_record_enabled(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(
            engine=engine,
            record_enabled=True,
            records_window=0,
        )

        agent.invoke({"topic": "first topic", "tone": "plain"})
        agent.invoke({"topic": "second topic", "tone": "plain"})

        second_call_messages = engine.calls[1]

        assert [message["role"] for message in second_call_messages] == [
            "system",
            "user",
        ]
        assert second_call_messages[-1]["content"] == "Write about second topic in a plain tone."

        # records_window == 0 only gates reads now -- record_enabled=True
        # (the default here) still persists both turns.
        assert len(agent.get_conversation().records) == 2

    def test_record_disabled_reads_full_history_without_storing(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)  # seed one turn
        agent.invoke({"topic": "first topic", "tone": "plain"})

        agent.record_enabled = False
        agent.invoke({"topic": "second topic", "tone": "plain"})

        second_call_messages = engine.calls[1]
        joined_contents = "\n".join(m["content"] for m in second_call_messages)
        assert "first topic" in joined_contents  # read still happens
        assert len(agent.get_conversation().records) == 1  # second turn not persisted

    def test_clear_memory_removes_stored_history(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)

        agent.invoke({"topic": "pytest", "tone": "strict"})

        assert agent.get_conversation().records

        agent.clear_memory()

        assert agent.get_conversation().records == []


class TestConversationManagement:
    """Named-conversation branching: create/import/remove/switch. Invoking in a
    conversation always appends to it in place -- there is no implicit fork,
    even when the record it continues from already has children elsewhere."""

    def test_fresh_agent_has_single_default_active_conversation(self) -> None:
        agent = make_agent()

        assert agent.conversation_names == ["default"]
        assert agent.active_conversation == "default"
        assert agent.get_conversation().records == []

    def test_import_conversation_registers_on_fresh_name(self) -> None:
        agent = make_agent()
        created = Conversation()

        assert agent.import_conversation(created, name="scratch") is None

        assert "scratch" in agent.conversation_names
        assert agent.get_conversation("scratch") is created
        assert agent.get_conversation("scratch").records == []
        # import_conversation never auto-activates.
        assert agent.active_conversation == "default"

    def test_import_conversation_raises_on_existing_name_no_mutation(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.import_conversation(Conversation(), name="scratch")
        agent.switch_conversation("scratch")
        agent.invoke({"topic": "pytest", "tone": "strict"})

        with pytest.raises(ValueError, match="conversation 'scratch' already exists"):
            agent.import_conversation(Conversation(), name="scratch")
        # The existing conversation's history survives the rejected collision.
        assert len(agent.get_conversation("scratch").records) == 1

    @pytest.mark.parametrize("bad_name", ["bad name", "1bad", ""])
    def test_import_conversation_rejects_invalid_name_shape(self, bad_name: str) -> None:
        agent = make_agent()

        with pytest.raises(ValueError):
            agent.import_conversation(Conversation(), name=bad_name)

    def test_switch_conversation_switches_active(self) -> None:
        agent = make_agent()
        agent.import_conversation(Conversation(), name="scratch")

        agent.switch_conversation("scratch")

        assert agent.active_conversation == "scratch"

    def test_switch_conversation_unknown_key_raises(self) -> None:
        agent = make_agent()

        with pytest.raises(AgentInvocationError):
            agent.switch_conversation("nope")

    def test_get_conversation_unknown_key_raises(self) -> None:
        agent = make_agent()

        with pytest.raises(AgentInvocationError):
            agent.get_conversation("nope").records

    def test_get_conversation_returns_tagged_snapshot(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "first", "tone": "strict"})
        agent.invoke({"topic": "second", "tone": "strict"})

        snap = agent.get_conversation()

        assert isinstance(snap, Conversation)
        assert [r.inputs["topic"] for r in snap.records[-1:]] == ["second"]

    def test_get_conversation_returns_the_stored_object(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})

        stored = agent.get_conversation()
        stored.remember("x", 1)

        assert agent.get_conversation() is stored
        assert agent.get_conversation("default") is stored
        assert len(stored.records) == 1
        assert "x" in agent.get_conversation().context

    def test_imported_conversation_keeps_its_limits(self) -> None:
        agent = make_agent()

        conv = Conversation(
            response_preview_limit=5,
            prompt_preview_limit=0,
            context_preview_limit=9,
        )
        agent.import_conversation(conv, name="scratch")

        assert agent.get_conversation("scratch") is conv
        assert (
            conv.response_preview_limit,
            conv.prompt_preview_limit,
            conv.context_preview_limit,
        ) == (5, 0, 9)
        assert agent.active_conversation == "default"

    def test_import_conversation_bad_shape_message(self) -> None:
        with pytest.raises(ValueError, match="import_conversation: conversation name must be a valid Python identifier"):
            make_agent().import_conversation(Conversation(), name="bad name")

    def test_import_conversation_non_str_name_is_a_type_error(self) -> None:
        with pytest.raises(TypeError):
            make_agent().import_conversation(Conversation(), name=5)  # type: ignore[arg-type]

    def test_trailing_digits_names_are_valid(self) -> None:
        agent = make_agent()

        agent.import_conversation(Conversation(), name="branch_5")

        assert "branch_5" in agent.conversation_names

    def test_name_is_required(self) -> None:
        agent = make_agent()

        with pytest.raises(TypeError):
            agent.import_conversation(agent.get_conversation())  # type: ignore[call-arg]

    def test_limits_are_edited_directly_on_the_conversation(self) -> None:
        agent = make_agent()
        conv = agent.get_conversation()

        conv.response_preview_limit = 500
        conv.prompt_preview_limit = 0
        assert agent.get_conversation().response_preview_limit == 500
        assert agent.get_conversation().prompt_preview_limit == 0
        assert agent.get_conversation().context_preview_limit is None

        with pytest.raises(ValueError, match="response_preview_limit"):
            conv.response_preview_limit = -1
        assert conv.response_preview_limit == 500

    def test_remove_conversation_unknown_key_raises(self) -> None:
        agent = make_agent()

        with pytest.raises(AgentInvocationError):
            agent.remove_conversation("nope")

    def test_remove_conversation_refuses_active_conversation(self) -> None:
        agent = make_agent()
        agent.import_conversation(Conversation(), name="scratch")
        agent.switch_conversation("scratch")

        with pytest.raises(AgentInvocationError):
            agent.remove_conversation("scratch")
        assert "scratch" in agent.conversation_names

    def test_remove_conversation_returns_the_popped_non_active_conversation(self) -> None:
        agent = make_agent(record_enabled=True)
        scratch = Conversation()
        agent.import_conversation(scratch, name="scratch")
        agent.switch_conversation("scratch")
        agent.invoke({"topic": "pytest", "tone": "strict"})
        agent.switch_conversation("default")

        removed = agent.remove_conversation("scratch")

        assert removed is scratch
        assert len(removed.records) == 1
        assert "scratch" not in agent.conversation_names

    def test_remove_default_rebuilds_a_fresh_default(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})
        old = agent.get_conversation()
        old.response_preview_limit = 5

        removed = agent.remove_conversation("default")

        assert removed is old
        assert len(removed.records) == 1
        fresh = agent.get_conversation("default")
        assert fresh is not old
        assert fresh.records == []
        assert fresh.response_preview_limit is None
        assert agent.active_conversation == "default"

    def test_remove_default_while_another_is_active_keeps_active_key(self) -> None:
        agent = make_agent()
        agent.import_conversation(Conversation(), name="scratch")
        agent.switch_conversation("scratch")

        agent.remove_conversation("default")

        assert agent.active_conversation == "scratch"
        assert agent.conversation_names == ["default", "scratch"]


class _OtherEchoAgent(_EchoAgent):
    pass


class TestConversationContext:
    """Context is changed through the conversation object itself."""

    def test_mutators_through_get_conversation(self) -> None:
        agent = make_agent()
        agent.import_conversation(Conversation(), name="scratch")
        scratch = agent.get_conversation("scratch")

        scratch.remember("x", 1, "one")
        scratch.describe("x", "uno")
        scratch.remember_many([ContextVariable(name="y", value=2)])

        assert scratch.context["x"].value == 1 and scratch.context["x"].description == "uno"
        assert scratch.context["y"].value == 2
        assert len(agent.get_conversation("default").context) == 0

        scratch.forget("x")
        scratch.forget_many(["y"])
        assert len(scratch.context) == 0

    def test_agent_has_no_context_wrappers(self) -> None:
        agent = make_agent()

        for attr in ("remember", "describe", "forget", "remember_many", "forget_many"):
            assert not hasattr(agent, attr)

    def test_remove_default_and_clear_memory_reset_context_and_keep_tag(self) -> None:
        agent = make_agent()
        agent.get_conversation().remember("x", 1)

        agent.remove_conversation("default")
        assert len(agent.get_conversation().context) == 0

        agent.get_conversation().remember("y", 1)
        agent.clear_memory()
        assert len(agent.get_conversation().context) == 0


class TestImportConversation:
    def _source(self) -> tuple[_EchoAgent, list[str]]:
        agent = make_agent(record_enabled=True)
        ids = [
            agent.invoke({"topic": t, "tone": "strict"}).run_id
            for t in ("a", "b", "c")
        ]
        agent.get_conversation().remember("k", [1], "kay")
        return agent, ids

    def test_registers_the_same_object_and_returns_none(self) -> None:
        source, _ = self._source()
        target = make_agent()

        result = target.import_conversation(source.get_conversation(), name="imp")

        assert result is None
        assert target.get_conversation("imp") is source.get_conversation()
        assert target.active_conversation == "default"
        assert "imp" in target.conversation_names

    def test_same_object_may_sit_under_different_keys_in_different_agents(self) -> None:
        source, _ = self._source()
        target = make_agent()

        target.import_conversation(source.get_conversation(), name="other_key")

        assert source.conversation_names == ["default"]
        assert target.get_conversation("other_key") is source.get_conversation("default")

    def test_slice_import_is_independent_and_carries_latest_context(self) -> None:
        source, ids = self._source()
        target = make_agent()

        target.import_conversation(source.get_conversation().slice(1, 3), name="imp")
        imported = target.get_conversation("imp")

        assert [r.run_id for r in imported.records] == ids[1:]
        assert imported.context["k"] is source.get_conversation().context["k"]
        imported.remember("only_target", 1)
        source.get_conversation().forget("k")
        assert "only_target" not in source.get_conversation().context
        assert "k" in imported.context

    def test_slice_import_carries_limits_and_render_mode(self) -> None:
        source, _ = self._source()
        conv = source.get_conversation()
        conv.response_preview_limit = 4
        conv.prompt_preview_limit = 0
        conv.context_preview_limit = 8
        conv.render_mode = "j"
        target = make_agent()

        target.import_conversation(conv.slice(), name="imp")
        imported = target.get_conversation("imp")

        assert (
            imported.response_preview_limit,
            imported.prompt_preview_limit,
            imported.context_preview_limit,
        ) == (4, 0, 8)
        assert imported.render_mode == "j"

    def test_name_rules(self) -> None:
        source, _ = self._source()
        conv = source.get_conversation()
        target = make_agent()
        target.import_conversation(Conversation(), name="taken")

        with pytest.raises(ValueError, match="conversation name must be a valid Python identifier; got 'bad name'"):
            target.import_conversation(conv, name="bad name")
        with pytest.raises(ValueError, match="conversation 'taken' already exists"):
            target.import_conversation(conv, name="taken")
        assert target.conversation_names == ["default", "taken"]

    def test_other_agent_type_can_share(self) -> None:
        source, _ = self._source()
        other = make_agent(agent_cls=_OtherEchoAgent)

        other.import_conversation(source.get_conversation(), name="imp")
        assert other.get_conversation("imp") is source.get_conversation()

    def test_non_conversation_raises(self) -> None:
        with pytest.raises(TypeError):
            make_agent().import_conversation(make_agent(), name="imp")  # type: ignore[arg-type]

    def test_same_object_twice_in_one_agent_raises(self) -> None:
        source, _ = self._source()
        target = make_agent()
        target.import_conversation(source.get_conversation(), name="imp")

        with pytest.raises(ValueError, match="already registered here"):
            target.import_conversation(source.get_conversation(), name="again")
        with pytest.raises(ValueError, match="already registered here"):
            source.import_conversation(source.get_conversation(), name="alias")
        assert target.conversation_names == ["default", "imp"]

    def test_continuing_a_slice_appends_in_place_and_keeps_its_context(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "a", "tone": "strict"})
        agent.get_conversation().remember("k", 1)
        agent.invoke({"topic": "b", "tone": "strict"})
        agent.import_conversation(agent.get_conversation().slice(0, 1), name="back")
        agent.switch_conversation("back")

        agent.invoke({"topic": "c", "tone": "strict"})
        agent.invoke({"topic": "d", "tone": "strict"})

        assert set(agent.conversation_names) == {"default", "back"}
        assert len(agent.get_conversation("back").records) == 3
        assert len(agent.get_conversation("default").records) == 2
        assert agent.get_conversation("back").context["k"].value == 1

    def test_slice_of_whole_conversation_continues_after_original_advances(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke(_INPUTS)
        agent.import_conversation(agent.get_conversation().slice(), name="whole")
        agent.invoke(_INPUTS)  # the original advances past the shared tail

        agent.switch_conversation("whole")
        agent.invoke(_INPUTS)

        assert len(agent.get_conversation("whole").records) == 2
        assert len(agent.get_conversation("default").records) == 2


class TestSharedConversation:
    def _pair(self) -> tuple[_EchoAgent, _EchoAgent]:
        a = make_agent(record_enabled=True)
        b = make_agent(record_enabled=True)
        b.import_conversation(a.get_conversation(), name="default_alias")
        b.switch_conversation("default_alias")
        return a, b

    def test_agents_see_each_others_records_in_commit_order(self) -> None:
        a, b = self._pair()

        ra = a.invoke({"topic": "a", "tone": "strict"})
        rb = b.invoke({"topic": "b", "tone": "strict"})
        rc = a.invoke({"topic": "c", "tone": "strict"})

        shared = a.get_conversation()
        assert b.get_conversation() is shared
        assert [r.run_id for r in shared.records] == [ra.run_id, rb.run_id, rc.run_id]
        assert shared.records[1].prev is shared.records[0]
        assert shared.records[2].prev is shared.records[1]

    def test_agent_name_differs_per_writer(self) -> None:
        a = make_agent(record_enabled=True, name="first_writer")
        b = make_agent(record_enabled=True, name="second_writer")
        b.import_conversation(a.get_conversation(), name="default_alias")
        b.switch_conversation("default_alias")

        a.invoke(_INPUTS)
        b.invoke(_INPUTS)

        first, second = a.get_conversation().records
        assert first.agent_name == a.full_name
        assert second.agent_name == b.full_name
        assert first.agent_name != second.agent_name

    def test_context_is_shared(self) -> None:
        a, b = self._pair()

        a.get_conversation().remember("k", 1)

        assert b.get_conversation().context["k"].value == 1

    def test_context_write_back_keeps_variables_in_the_shared_conversation(self) -> None:
        a, b = self._pair()
        a.get_conversation().remember("k", 1)

        b.invoke(_INPUTS)

        assert a.get_conversation().context["k"].value == 1
        assert len(a.get_conversation().records) == 1

    def test_removing_on_one_agent_leaves_the_other_intact(self) -> None:
        a, b = self._pair()
        a.invoke(_INPUTS)
        b.switch_conversation("default")

        removed = b.remove_conversation("default_alias")

        assert removed is a.get_conversation()
        assert len(a.get_conversation().records) == 1
        a.invoke(_INPUTS)
        assert len(a.get_conversation().records) == 2

    def test_clear_memory_on_one_agent_leaves_the_other_intact(self) -> None:
        a, b = self._pair()
        a.invoke(_INPUTS)

        b.clear_memory()

        assert len(a.get_conversation().records) == 1


class TestAgentName:
    def test_format_and_serialization(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke(_INPUTS)

        record = agent.get_conversation().records[0]

        assert record.agent_name == agent.full_name
        assert record.to_dict()["agent_name"] == record.agent_name

    def test_distinct_names_get_distinct_ids(self) -> None:
        a = make_agent(record_enabled=True, name="agent_a")
        b = make_agent(record_enabled=True, name="agent_b")
        a.invoke(_INPUTS)
        b.invoke(_INPUTS)

        assert a.get_conversation().records[0].agent_name != b.get_conversation().records[0].agent_name


class TestRemovedConversationHelpers:
    def test_create_conversation_and_get_record_are_gone_from_agent(self) -> None:
        assert not hasattr(Agent, "create_conversation")
        assert not hasattr(Agent, "get_record")


class TestAgentValidation:
    def test_invoke_rejects_non_mapping_inputs(self) -> None:
        agent = make_agent()

        with pytest.raises(TypeError):
            agent.invoke(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_pre_invoke_returning_non_string_raises_at_invoke_time(self) -> None:
        agent = make_agent(pre_invoke=bad_pre_invoke)

        with pytest.raises(TypeError, match=r"writer_agent_pre_invoke.*dict"):
            agent.invoke({"topic": "pytest"})

    def test_post_invoke_with_one_defaulted_parameter_is_allowed(self) -> None:
        agent = make_agent(post_invoke=defaulted_post_invoke)

        result = agent.invoke({"topic": "pytest", "tone": "strict"})

        assert result.result == "ECHO: WRITE ABOUT PYTEST IN A STRICT TONE."

    def test_post_invoke_two_required_args_auto_grafts_second(self) -> None:
        agent = make_agent(post_invoke=bad_post_two_required_args)

        result = agent.invoke({"topic": "pytest", "tone": "strict", "suffix": "!"})

        assert result.result == "ECHO: Write about pytest in a strict tone.!"

    def test_record_enabled_setter_rejects_non_bool(self) -> None:
        agent = make_agent()

        with pytest.raises(ValueError, match="record_enabled"):
            agent.record_enabled = "yes"  # type: ignore[assignment]

    def test_records_window_setter_rejects_negative_values(self) -> None:
        agent = make_agent()

        with pytest.raises(ValueError, match="records_window"):
            agent.records_window = -1

    def test_constructor_rejects_negative_records_window(self) -> None:
        with pytest.raises(ValueError, match="records_window"):
            make_agent(records_window=-1)

    def test_llm_engine_setter_rejects_non_llm_engine(self) -> None:
        agent = make_agent()

        with pytest.raises(TypeError, match="llm_engine"):
            agent.llm_engine = object()  # type: ignore[assignment]


class TestAgentSerialization:
    def test_to_dict_includes_agent_configuration(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(
            engine=engine,
            record_enabled=True,
            records_window=1,
        )

        agent.invoke({"topic": "pytest", "tone": "strict"})

        data = agent.to_dict()

        assert data["type"] == "_EchoAgent"
        assert data["name"] == "writer_agent"
        assert data["description"] == "Deterministic writer test agent."
        assert data["record_enabled"] is True
        assert data["records_window"] == 1
        assert "conversations" not in data
        assert "system_prompts" not in data
        assert data["pre_invoke"]["name"] == "writer_agent_pre_invoke"
        assert data["post_invoke"]["name"] == "writer_agent_post_invoke"
        assert data["response_to_post"] == agent._response_to_post == "result"
        assert "post_result_key" not in data
        assert data["llm"]["type"] == "FakeLLMEngine"
        assert "secret" not in str(data)

    def test_to_dict_has_no_system_prompts_key(self) -> None:
        data = make_agent().to_dict()

        assert "system_prompts" not in data

    def test_to_dict_excludes_passthrough_inputs(self) -> None:
        agent = make_agent()

        data = agent.to_dict()

        assert "passthrough_inputs" not in data


class TestAgentAsyncInvoke:
    def test_async_invoke_shapes_prompt_and_post_invoke_packages_result(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine)

        result = asyncio.run(
            agent.async_invoke({"topic": "pytest", "tone": "strict"})
        )

        expected_prompt = "Write about pytest in a strict tone."
        expected_raw = f"ECHO: {expected_prompt}"

        assert result.result == {
            "final": expected_raw,
            "length": len(expected_raw),
            "was_postprocessed": True,
        }
        assert engine.calls == [
            [
                {"role": "system", "content": ROLE_PROMPT},
                {"role": "user", "content": expected_prompt},
            ]
        ]

    def test_async_record_enabled_stores_history(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)

        first = asyncio.run(
            agent.async_invoke({"topic": "pytest", "tone": "strict"})
        )
        second = asyncio.run(
            agent.async_invoke({"topic": "agents", "tone": "concise"})
        )

        assert first.result["final"] == "ECHO: Write about pytest in a strict tone."
        assert second.result["final"] == "ECHO: Write about agents in a concise tone."

        rendered = agent.render_turn(agent.get_conversation().records[0])
        assert [m["role"] for m in rendered] == ["user", "assistant"]
        assert rendered[0]["content"] == "Write about pytest in a strict tone."
        assert rendered[1]["content"] == "ECHO: Write about pytest in a strict tone."

    def test_async_record_enabled_resends_prior_history_on_second_call(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = make_agent(engine=engine, record_enabled=True)

        asyncio.run(agent.async_invoke({"topic": "pytest", "tone": "strict"}))
        asyncio.run(agent.async_invoke({"topic": "agents", "tone": "concise"}))

        second_call_messages = engine.calls[1]

        assert [message["role"] for message in second_call_messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert second_call_messages[0]["content"] == ROLE_PROMPT
        assert second_call_messages[1]["content"] == "Write about pytest in a strict tone."
        assert second_call_messages[2]["content"] == "ECHO: Write about pytest in a strict tone."
        assert second_call_messages[3]["content"] == "Write about agents in a concise tone."

    def test_async_pre_invoke_returning_non_string_raises_at_invoke_time(self) -> None:
        agent = make_agent(pre_invoke=bad_pre_invoke)

        with pytest.raises(TypeError, match=r"writer_agent_pre_invoke.*dict"):
            asyncio.run(agent.async_invoke({"topic": "pytest"}))

    def test_async_engine_non_string_response_raises_agent_invocation_error(self) -> None:
        agent = make_agent(engine=NonStringAsyncLLMEngine())

        with pytest.raises(AgentInvocationError, match="engine returned non-string"):
            asyncio.run(agent.async_invoke({"topic": "pytest", "tone": "strict"}))

    def test_async_invoke_routes_auto_grafted_param_to_post_invoke(self) -> None:
        agent = make_agent(post_invoke=post_with_suffix)

        result = asyncio.run(
            agent.async_invoke({"topic": "pytest", "tone": "strict", "suffix": "!"})
        )

        assert result.result == "ECHO: Write about pytest in a strict tone.!"


class TestAgentFrozenRenderingProperties:
    def test_response_preview_limit_is_not_an_agent_surface(self) -> None:
        agent = make_agent()

        assert not hasattr(agent, "response_preview_limit")
        assert "response_preview_limit" not in agent.to_dict()
        with pytest.raises(TypeError, match="response_preview_limit"):
            _EchoAgent(
                name="writer_agent",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                system_prompt=ROLE_PROMPT,
                response_preview_limit=5,  # type: ignore[call-arg]
            )

    def test_attach_api_removed(self) -> None:
        agent = make_agent()

        with pytest.raises(AttributeError):
            agent.attach("some/path.txt")  # type: ignore[attr-defined]

        with pytest.raises(AttributeError):
            agent.detach("some/path.txt")  # type: ignore[attr-defined]

        with pytest.raises(AttributeError):
            agent.clear_attachments()  # type: ignore[attr-defined]

        with pytest.raises(AttributeError):
            _ = agent.attachments  # type: ignore[attr-defined]


class TestAgentMutableRuntimeProperties:
    def test_pre_and_post_invoke_are_read_only_lifecycle_references(self) -> None:
        agent = make_agent()

        with pytest.raises(AttributeError):
            agent.pre_invoke = build_prompt  # type: ignore[misc]

        with pytest.raises(AttributeError):
            agent.post_invoke = package_response  # type: ignore[misc]

    def test_constructor_with_custom_pre_invoke_builds_parameters(self) -> None:
        agent = make_agent(pre_invoke=pre_with_two_fields)

        assert [param.name for param in agent.parameters] == ["subject", "style"]
        assert agent.invoke({"subject": "pytest", "style": "direct"}).result == {
            "final": "ECHO: pytest:direct",
            "length": len("ECHO: pytest:direct"),
            "was_postprocessed": True,
        }


class TestParameterSources:
    """Coverage for the parameter-source hook (``_extra_parameter_sources``)."""

    def test_no_sources_produces_no_extra_schema_entries(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )
        # "prompt" comes from the default "{prompt}" pre template; no sources
        # means nothing else is grafted.
        assert [p.name for p in agent.parameters] == ["prompt"]

    def test_source_name_list_preserves_declared_kind(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", ["persona", "style"])],
        )
        names = [p.name for p in agent.parameters]
        assert "persona" in names
        assert "style" in names
        # A bare name is a POSITIONAL_OR_KEYWORD placeholder, not force-coerced
        # to KEYWORD_ONLY (unlike the retired Graft-D behavior).
        persona_param = next(p for p in agent.parameters if p.name == "persona")
        assert persona_param.kind == "POSITIONAL_OR_KEYWORD"

    def test_source_paramspec_list_preserves_declared_kind(self) -> None:
        specs = [
            ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
        ]
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", specs)],
        )
        lang_param = next(p for p in agent.parameters if p.name == "lang")
        assert lang_param.kind == "KEYWORD_ONLY"
        assert lang_param.default == "English"

    def test_source_var_keyword_that_is_not_runtime_context_raises(self) -> None:
        specs = [
            ParamSpec(name="items", index=0, kind=ParamSpec.VAR_KEYWORD, type="Any", default=NO_VAL),
        ]
        with pytest.raises(AgentError, match="extras"):
            _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                sources=[param_source("extras", specs)],
            )

    def test_source_var_positional_is_accepted(self) -> None:
        specs = [
            ParamSpec(name="items", index=0, kind=ParamSpec.VAR_POSITIONAL, type="Any", default=NO_VAL),
        ]
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", specs)],
        )
        items = next(p for p in agent.parameters if p.name == "items")
        assert items.kind == ParamSpec.VAR_POSITIONAL

    def test_source_runtime_context_identical_to_runtime_param_is_accepted(self) -> None:
        agent = make_value_agent(
            "r", sources=[param_source("extras", [RUNTIME_PARAM])]
        )
        assert _names(agent) == ["prompt", "runtime_context"]
        task = agent.create_task(
            agent.filter_inputs({"prompt": "p", "runtime_context": {"a": 1}})
        )
        # The source declared **runtime_context, so the dict rides in its slice.
        assert task.agentic_inputs == {"runtime_context": {"a": 1}}
        assert task.pre_inputs == {"prompt": "p"}

    def test_sources_are_listed_in_priority_order_and_earlier_wins_an_overlap(self) -> None:
        first = param_source("first", [ParamSpec(
            name="x", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="a")])
        second = param_source("second", [ParamSpec(
            name="x", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="b")])
        with pytest.warns(UserWarning, match="second"):
            agent = _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                sources=[first, second],
            )
        assert next(p for p in agent.parameters if p.name == "x").default == "a"

    def test_pre_beats_post_beats_sources(self) -> None:
        def pre(topic: str = "pre") -> str:
            return topic

        def post(result: str, topic: str = "post") -> str:
            return result

        source = param_source("src", [ParamSpec(
            name="topic", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="src")])
        with pytest.warns(UserWarning, match="not identical"):
            agent = _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=pre,
                post_invoke=post,
                response_to_post="result",
                sources=[source],
            )
        assert next(p for p in agent.parameters if p.name == "topic").default == "pre"

    def test_hook_default_is_empty_and_render_hooks_are_no_ops(self) -> None:
        agent = make_agent()
        task = agent.create_task(agent.filter_inputs({"topic": "t", "tone": "x"}))

        assert Agent._extra_parameter_sources(agent) == []
        agent.pre_process(task)
        asyncio.run(agent.async_pre_process(task))
        assert task.instructions == ""

    def test_source_values_reach_invoke_via_inputs(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", [
                ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
            ])],
        )
        # _MinimalAgent ignores extra inputs entirely, but invoke() must
        # accept the extra top-level key without complaint (source values are
        # flat top-level keys).
        result = agent.invoke({"prompt": "hi", "lang": "French"})
        assert result is not None


class TestPeerOverlapReconciliation:
    """N-way peer reconciliation: grouped warnings and variadic conflicts."""

    def test_multiple_compatible_but_not_identical_overlaps_emit_exactly_one_grouped_warning(self) -> None:
        # Two independently compatible-but-not-identical peer overlaps
        # (topic, tone -- both shared between pre_invoke and post_invoke)
        # must batch into exactly ONE UserWarning event for the whole
        # construction call, not one per name.
        def post_with_two_overlaps(
            result: str, topic: str = "default-topic", tone: str = "default-tone"
        ) -> str:
            return result

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            make_agent(post_invoke=post_with_two_overlaps)

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert "topic" in str(user_warnings[0].message)
        assert "tone" in str(user_warnings[0].message)

    def test_same_named_variadic_with_conflicting_kind_across_sources_raises(self) -> None:
        # A same-named variadic declared under different kinds by two peer
        # sources (pre_invoke's *extra vs post_invoke's **extra) now fails
        # earlier, at the **kwargs ban on post_invoke.
        def pre_with_var_positional(*extra: Any) -> str:
            return str(extra)

        def post_with_var_keyword(result: str, **extra: Any) -> str:
            return result

        with pytest.raises(AgentError, match=r"\*\*kwargs"):
            _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=pre_with_var_positional,
                post_invoke=post_with_var_keyword,
                response_to_post="result",
            )


class TestBindResponseToSharedNames:
    """A destination that another source (pre_invoke / a parameter source) also
    declares."""

    def test_bound_name_declared_by_pre_must_be_type_compatible(self) -> None:
        def pre(prompt: str, x: int = 7) -> str:
            return prompt

        def post(x: str = "d") -> str:
            return x

        with pytest.raises(AgentError, match="no compatible reconciliation"):
            make_agent(pre_invoke=pre, post_invoke=post, response_to_post="x")

    def test_explicit_binding_to_non_first_parameter_accepted(self) -> None:
        agent = make_agent(post_invoke=post_with_custom_key, response_to_post="suffix")
        assert agent._response_to_post == "suffix"

    def test_binding_to_a_name_no_post_parameter_declares_raises(self) -> None:
        with pytest.raises(AgentError, match="not post_invoke parameters"):
            make_agent(post_invoke=post_with_custom_key, response_to_post="nope")

    def test_collision_with_pre_invoke_name_is_allowed(self) -> None:
        agent = make_agent(
            post_invoke=lambda topic: topic,
            response_to_post="topic",
        )
        assert agent._response_to_post == "topic"

    def test_collision_with_parameter_source_name_is_allowed(self) -> None:
        def post_with_flag(result: str, flag: str = "x") -> str:
            return result

        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            post_invoke=post_with_flag,
            response_to_post="flag",
            sources=[param_source("extras", ["flag"])],
        )
        assert agent._response_to_post == "flag"


class TestPreVsPostReconciliation:
    """Named for the overlap it exercises (pre_invoke vs. post_invoke); the
    underlying mechanism is now the single unified N-way peer report over
    all three sources, not a distinct pairwise fold stage -- these tests
    stay valid because a 2-source-only overlap is a degenerate case of the
    N-way report."""

    def test_incompatible_overlap_raises(self) -> None:
        def post_with_int_topic(result: str, topic: int) -> str:
            return result

        with pytest.raises(AgentError, match="no compatible reconciliation"):
            make_agent(post_invoke=post_with_int_topic)

    def test_compatible_but_not_identical_overlap_warns(self) -> None:
        def post_with_defaulted_topic(result: str, topic: str = "default-topic") -> str:
            return result

        with pytest.warns(UserWarning, match="not identical"):
            make_agent(post_invoke=post_with_defaulted_topic)

    def test_identical_overlap_is_silent(self) -> None:
        def pre_identical(topic: str) -> str:
            return topic

        def post_identical(result: str, topic: str) -> str:
            return result

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            make_agent(pre_invoke=pre_identical, post_invoke=post_identical)
        assert not any("topic" in str(w.message) for w in caught)

    def test_post_only_remainder_keeps_original_declared_kind(self) -> None:
        # A post-only VAR_POSITIONAL remainder now grafts preserving its own
        # kind (dropped: the old unconditional exclusion of variadic-kind
        # post-only params).
        def post_with_var_positional(result: str, *extras: Any) -> str:
            return result

        agent = make_agent(post_invoke=post_with_var_positional)
        extras_param = next(p for p in agent.parameters if p.name == "extras")
        assert extras_param.kind == "VAR_POSITIONAL"

    def test_post_only_remainder_lands_via_insert_by_category(self) -> None:
        agent = make_agent(post_invoke=post_with_suffix)
        names = [p.name for p in agent.parameters]
        # topic (pre, required) and suffix (post-only, required) both sort
        # ahead of tone (pre, defaulted) within the POSITIONAL_OR_KEYWORD
        # category -- insert_by_category enforces required-before-defaulted
        # regardless of which source declared the parameter.
        assert names == ["topic", "suffix", "tone"]


class TestCombinedVsExtraReconciliation:
    """Named for the overlap it exercises (pre_invoke/post_invoke's combined
    schema vs. a parameter source); the underlying mechanism is now the same
    single unified N-way peer report described in TestPreVsPostReconciliation,
    not a distinct second fold stage."""

    def test_incompatible_overlap_raises(self) -> None:
        with pytest.raises(AgentError, match="no compatible reconciliation"):
            _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=build_prompt,
                sources=[param_source("extras", [
                    ParamSpec(name="topic", index=0, kind=ParamSpec.KEYWORD_ONLY, type="int", default=NO_VAL),
                ])],
            )

    def test_compatible_but_not_identical_overlap_warns_and_combined_wins(self) -> None:
        with pytest.warns(UserWarning, match="not identical"):
            agent = _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=build_prompt,
                sources=[param_source("extras", [
                    ParamSpec(name="topic", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="fallback"),
                ])],
            )
        topic_param = next(p for p in agent.parameters if p.name == "topic")
        # combined (pre_invoke's) declaration wins: required, no default.
        assert topic_param.default is NO_VAL
        assert topic_param.kind == "POSITIONAL_OR_KEYWORD"

    def test_identical_overlap_is_silent(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=build_prompt,
                sources=[param_source("extras", [
                    ParamSpec(name="topic", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="str", default=NO_VAL),
                ])],
            )
        assert not any("topic" in str(w.message) for w in caught)

    def test_extra_remainder_grafted_via_insert_by_category(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            pre_invoke=pre_with_two_fields,
            sources=[param_source("extras", [
                ParamSpec(name="flag", index=0, kind=ParamSpec.KEYWORD_ONLY, type="bool", default=False),
            ])],
        )
        names = [p.name for p in agent.parameters]
        assert names == ["subject", "style", "flag"]


def pre_with_dict_shared(shared: dict[str, int]) -> str:
    return str(shared)


def post_with_bare_dict_shared(result: str, shared: dict) -> str:
    return result


class TestNWayWitnessOrderIndependence:
    """The N-way type-witness search (utils.parameters.n_way_type_witness)
    replaces Agent's old two-step accumulator fold (pre-vs-post, then
    combined-vs-extra), which always kept pre_invoke's own declaration
    unmodified as the fold "winner" and discarded post_invoke's full type
    declaration for any overlapping name -- meaning the old fold's final
    verdict for a name shared by all three sources reduced to a bare
    pre_invoke-vs-parameter-source pairwise check, silently blind to
    whatever bridging information only post_invoke held.

    NOTE ON THE BRAINSTORM DOC'S OWN WORKED EXAMPLE: the brainstorm doc's
    illustrative "concrete break" example (pre=(int,), post=(int,str),
    extra=(str,)) is NOT reproduced verbatim here. Verified directly against
    both the shipped n_way_type_witness algorithm and a hand-simulation of
    the old fold: that specific example is a genuine "triangle" conflict
    (see the spec's own Helly-counterexample discussion) -- pre requires
    strictly int, extra requires strictly str, and no token can satisfy both
    regardless of what post additionally accepts. It legitimately raises
    under BOTH the old fold and the new witness search (same final verdict,
    for different, more principled reasons under the new one). Reproduced
    below instead: a corrected, hand-verified example using generic/
    parameterized types, where the old fold provably raises (a real false
    collision, order-dependent-masking bug) and the new witness search
    provably finds a genuine bridging witness and succeeds.
    """

    def test_generic_bridging_witness_construction_succeeds_where_the_old_fold_would_raise(self) -> None:
        # pre declares "shared: dict[str, int]", post declares "shared: dict"
        # (bare origin -- a generic supertype of both siblings), extra
        # declares "shared: dict[str, str]" via an explicit ParamSpec.
        # pre and extra do NOT share a directly compatible token
        # (dict[str, int] vs dict[str, str] disagree on the value-type
        # argument) -- a pairwise pre-vs-extra check, which is what the old
        # fold reduces to once pre "wins" against post (discarding post's
        # bare "dict" declaration), would raise. The N-way witness search
        # instead finds "dict" -- contributed uniquely by post's own bare
        # declaration -- structurally compatible with all three tuples at
        # once, and construction succeeds.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            agent = _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=pre_with_dict_shared,
                post_invoke=post_with_bare_dict_shared,
                response_to_post="result",
                sources=[param_source("extras", [
                    ParamSpec(
                        name="shared", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD,
                        type="dict[str, str]", default=NO_VAL,
                    ),
                ])],
            )

        shared_param = next(p for p in agent.parameters if p.name == "shared")
        assert shared_param.type == ("dict",)
        # All three observations differ (dict[str, int] vs dict vs
        # dict[str, str]) -- compatible-not-identical, so exactly one
        # grouped warning is expected.
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert "shared" in str(user_warnings[0].message)

    def test_pairwise_compatible_triangle_with_no_universal_witness_still_raises(self) -> None:
        # The brainstorm doc's own literal numeric example (pre=(int,),
        # post=(int,str), extra=(str,)) -- verified (see class docstring) to
        # be a genuine "triangle" conflict, not a false collision: pre and
        # extra are flatly, directly incompatible (int vs str, neither
        # "Any"), and no token in the pool can satisfy both regardless of
        # what post additionally accepts. The witness-set standard correctly
        # raises here -- unlike a weaker pairwise-all-pairs check, which
        # would wrongly call this compatible (pre-post share int, post-extra
        # share str) despite there being no principled merged type.
        def pre_int_shared(shared: int) -> str:
            return str(shared)

        def post_int_or_str_shared(result: str, shared: int | str) -> str:
            return result

        with pytest.raises(AgentError, match="no compatible reconciliation"):
            _MinimalAgent(
                name="a",
                description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                pre_invoke=pre_int_shared,
                post_invoke=post_int_or_str_shared,
                response_to_post="result",
                sources=[param_source("extras", [
                    ParamSpec(name="shared", index=0, kind=ParamSpec.POSITIONAL_OR_KEYWORD, type="str", default=NO_VAL),
                ])],
            )


class TestNoSystemPromptRegistry:
    def test_agent_has_no_system_prompt_registry(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        assert not hasattr(agent, "system_prompts")
        assert not hasattr(agent, "_system_prompts")


class TestAgentRecordsNeverStoredWhenRecordDisabled:
    def test_record_disabled_records_never_stored(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=engine,
            record_enabled=False,
        )

        agent.invoke({"prompt": "hello"})
        agent.invoke({"prompt": "world"})

        assert agent.get_conversation().records == []

    def test_records_window_set_to_zero_at_runtime_suppresses_reads(self) -> None:
        # record_enabled no longer has any bearing on reads post-decoupling
        # -- records_window is the only runtime knob that can suppress them,
        # which this test now exercises instead (same intent: toggling a
        # knob mid-stream stops prior turns from being read back).
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=engine,
            record_enabled=True,
        )
        agent.invoke({"prompt": "first"})

        agent.records_window = 0
        agent.invoke({"prompt": "second"})

        # Second call's messages should have no prior-turn content
        second_call = engine.calls[1]
        assert len(second_call) == 2  # just system + user from _MinimalAgent


def _described_prompt_pre(
    prompt: Annotated[str, "The prompt to send to the agent."],
) -> str:
    return prompt


class TestAgentDescriptionOverrideRemoval:
    def test_agent_description_follows_base_getter(self) -> None:
        # A pre stage with a described ``prompt`` parameter demonstrates the
        # description augmentation (the default template's parameter has none).
        agent = _MinimalAgent(
            name="a",
            description="Deterministic writer test agent.",
            pre_invoke=_described_prompt_pre,
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        assert agent.description.startswith("Deterministic writer test agent.")
        assert "- prompt:" in agent.description

    def test_agent_description_contains_prompt_description_text(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="Deterministic writer test agent.",
            pre_invoke=_described_prompt_pre,
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        assert "The prompt to send to the agent." in agent.description

    def test_agent_to_dict_description_is_raw(self) -> None:
        agent = make_agent()

        assert agent.to_dict()["description"] == "Deterministic writer test agent."


class TestInvocationLifecycle:
    """Full inputs threading to create_task and AgentRecord.inputs widening."""

    def test_invoke_receives_full_unsliced_inputs_in_invoke_arg(self) -> None:
        captured: dict[str, Any] = {}

        class CapturingAgent(_MinimalAgent):
            def create_task(self, inputs):  # type: ignore[override]
                captured.update(inputs)
                return super().create_task(inputs)

        agent = CapturingAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", [
                ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
            ])],
        )
        agent.invoke({"prompt": "hi", "lang": "French"})

        assert captured == {"prompt": "hi", "lang": "French"}

    def test_committed_agent_record_inputs_equals_full_filtered_inputs(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", [
                ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
            ])],
        )
        agent.invoke({"prompt": "hi", "lang": "French"})

        assert agent.get_conversation().records[0].inputs == {"prompt": "hi", "lang": "French"}

    def test_async_committed_agent_record_inputs_equals_full_filtered_inputs(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", [
                ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
            ])],
        )
        asyncio.run(agent.async_invoke({"prompt": "hi", "lang": "French"}))

        assert agent.get_conversation().records[0].inputs == {"prompt": "hi", "lang": "French"}

    def test_inputs_isolated_across_invocations(self) -> None:
        agent = _MinimalAgent(
            name="a",
            description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            sources=[param_source("extras", [
                ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="English"),
            ])],
        )
        agent.invoke({"prompt": "hi"})
        agent.invoke({"prompt": "yo"})
        history = agent.get_conversation().records
        assert history[0].inputs is not history[1].inputs


# ─────────────────────────────────────────────────────────────────────────────
# Public lifecycle steps (create_task / summarize / pre_process / post_process
# / record)
# ─────────────────────────────────────────────────────────────────────────────
_INPUTS = {"topic": "pytest", "tone": "strict"}


def _run_until_post(agent: Agent, inputs: Mapping[str, Any]) -> tuple[AgentTask, Any]:
    """Hand-assembled lifecycle up to (not including) ``record``."""
    task = agent.create_task(agent.filter_inputs(inputs))
    task = agent.summarize(task)
    task = agent.pre_process(task)
    while not task.complete:
        task = agent.think(task)
        task = agent.prepare(task)
        task = agent.act(task)
    return task, agent.post_process(task)


class TestCreateTask:
    def test_binds_conversation_and_mints_identity(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.import_conversation(Conversation(), name="side")
        agent.switch_conversation("side")

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert task.conversation == "side"
        assert task.run_id
        assert not hasattr(task, "started_at")
        assert task.context == {}
        assert task.user_prompt == ""

    def test_run_id_is_none_when_not_recording(self) -> None:
        agent = make_agent(record_enabled=False)

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert task.run_id is None

    def test_run_ids_are_distinct_per_task(self) -> None:
        agent = make_agent(record_enabled=True)
        inputs = agent.filter_inputs(_INPUTS)
        assert agent.create_task(inputs).run_id != agent.create_task(inputs).run_id

    @pytest.mark.parametrize(
        ("window", "expected_topics"),
        [(None, ["a", "b", "c"]), (2, ["b", "c"]), (0, [])],
    )
    def test_turns_follow_records_window(self, window, expected_topics) -> None:
        agent = make_agent(record_enabled=True)
        for topic in ("a", "b", "c"):
            agent.invoke({"topic": topic, "tone": "plain"})
        agent.records_window = window

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert [t.inputs["topic"] for t in task.turns] == expected_topics

    def test_turns_are_a_pinned_copy(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "a", "tone": "plain"})
        task = agent.create_task(agent.filter_inputs(_INPUTS))

        agent.invoke({"topic": "b", "tone": "plain"})

        assert len(task.turns) == 1

    def test_task_inputs_is_the_full_filtered_mapping(self) -> None:
        agent = make_agent()
        inputs = agent.filter_inputs(_INPUTS)
        assert agent.create_task(inputs).inputs is inputs

    def test_views_are_slices_not_a_partition(self) -> None:
        def pre(subject: str, shared: str = "p") -> str:
            return f"{subject}:{shared}"

        def post(result: str, shared: str = "q", only_post: str = "z") -> str:
            return f"{result}{shared}{only_post}"

        agent = _MinimalAgent(
            name="a", description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            pre_invoke=pre, post_invoke=post, response_to_post="result",
            sources=[param_source("extras", [ParamSpec(name="lang", index=0, kind=ParamSpec.KEYWORD_ONLY, type="str", default="en")])],
        )
        inputs = agent.filter_inputs(
            {"subject": "s", "shared": "x", "only_post": "y", "lang": "fr"}
        )

        task = agent.create_task(inputs)

        assert task.pre_inputs == {"subject": "s", "shared": "x"}
        assert task.post_inputs == {"shared": "x", "only_post": "y"}
        # source names only; "lang" is in no other view.
        assert task.agentic_inputs == {"lang": "fr"}
        assert "lang" not in task.pre_inputs
        assert "lang" not in task.post_inputs


class TestPreviewLimitRendering:
    """History is limited by the bound conversation's limits, read at build time."""

    def _agent(self, **limits: int | None) -> _EchoAgent:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})
        conv = agent.get_conversation()
        for name, value in limits.items():
            setattr(conv, name, value)
        return agent

    def _history(self, agent: _EchoAgent) -> list[dict[str, str]]:
        task = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS)))
        return task.historic_messages

    def test_no_limits_truncates_nothing(self) -> None:
        history = self._history(self._agent())

        assert history[0]["content"] == "Write about pytest in a strict tone."
        assert history[1]["content"] == "ECHO: Write about pytest in a strict tone."

    def test_response_and_prompt_limits_use_the_marker(self) -> None:
        history = self._history(
            self._agent(response_preview_limit=4, prompt_preview_limit=5)
        )

        assert history[0]["content"] == "Write...[truncated: 5 of 36 chars shown]"
        assert history[1]["content"] == "ECHO...[truncated: 4 of 42 chars shown]"

    def test_zero_hides_each_side_independently(self) -> None:
        history = self._history(self._agent(response_preview_limit=0))

        assert history[0]["content"] == "Write about pytest in a strict tone."
        assert history[1]["content"] == "value hidden"

    def test_limit_edit_between_summaries_is_picked_up(self) -> None:
        agent = self._agent()
        assert self._history(agent)[1]["content"].startswith("ECHO: Write")

        agent.get_conversation().response_preview_limit = 2

        assert self._history(agent)[1]["content"].startswith("EC...[truncated")

    def test_limits_come_from_the_task_conversation_not_the_active_one(self) -> None:
        agent = self._agent(response_preview_limit=3)
        agent.import_conversation(Conversation(), name="other")
        task = agent.create_task(agent.filter_inputs(_INPUTS))
        agent.switch_conversation("other")
        agent.get_conversation("other").response_preview_limit = 0

        task = agent.summarize(task)

        assert task.historic_messages[1]["content"].startswith("ECH...[truncated")

    def test_direct_render_turn_with_no_kwargs_truncates_nothing(self) -> None:
        agent = self._agent(response_preview_limit=1, prompt_preview_limit=1)

        rendered = agent.render_turn(agent.get_conversation().records[0])

        assert rendered[0]["content"] == "Write about pytest in a strict tone."
        assert rendered[1]["content"] == "ECHO: Write about pytest in a strict tone."

    def test_render_turn_accepts_explicit_limits(self) -> None:
        agent = self._agent()

        rendered = agent.render_turn(
            agent.get_conversation().records[0],
            response_preview_limit=4,
            prompt_preview_limit=0,
        )

        assert rendered[0]["content"] == "value hidden"
        assert rendered[1]["content"] == "ECHO...[truncated: 4 of 42 chars shown]"


class TestHistoryRenderMode:
    def test_default_is_str_and_str_responses_stay_plain(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})

        assert agent.get_conversation().render_mode == "s"
        task = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS)))
        assert task.historic_messages[1]["content"] == "ECHO: Write about pytest in a strict tone."

    def test_conversation_mode_drives_history_not_the_prompt(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "pytest", "tone": "strict"})
        agent.get_conversation().render_mode = "j"

        task = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS)))

        assert task.historic_messages[0]["content"] == "Write about pytest in a strict tone."
        assert task.historic_messages[1]["content"] == '"ECHO: Write about pytest in a strict tone."'

    def test_create_import_and_slice_carry_the_mode(self) -> None:
        agent = make_agent(record_enabled=True)
        created = Conversation(render_mode="p")
        agent.import_conversation(created, name="scratch")
        assert agent.get_conversation("scratch").render_mode == "p"

        sliced = created.slice()
        assert sliced.render_mode == "p"
        target = make_agent()
        target.import_conversation(sliced, name="imp")
        assert target.get_conversation("imp").render_mode == "p"

    def test_factory_reset_restores_the_default(self) -> None:
        agent = make_agent()
        agent.get_conversation().render_mode = "j"

        agent.clear_memory()

        assert agent.get_conversation().render_mode == "s"

    def test_invalid_mode_rejected(self) -> None:
        agent = make_agent()

        with pytest.raises(ValueError, match="render_mode"):
            Conversation(render_mode="nope")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="render_mode"):
            agent.get_conversation().render_mode = None  # type: ignore[assignment]
        assert agent.get_conversation().render_mode == "s"


class TestFactoryReset:
    def _with_limits(self) -> _EchoAgent:
        agent = make_agent(record_enabled=True)
        conv = agent.get_conversation()
        conv.response_preview_limit = 5
        conv.prompt_preview_limit = 6
        conv.context_preview_limit = 7
        return agent

    def test_clear_memory_resets_default_limits_to_none(self) -> None:
        agent = self._with_limits()
        agent.import_conversation(Conversation(response_preview_limit=1), name="scratch")

        agent.clear_memory()

        conv = agent.get_conversation()
        assert conv.response_preview_limit is None
        assert conv.prompt_preview_limit is None
        assert conv.context_preview_limit is None
        assert agent.conversation_names == ["default"]

    def test_remove_default_resets_limits_and_returns_the_old_one(self) -> None:
        agent = self._with_limits()

        old = agent.remove_conversation("default")

        assert old.response_preview_limit == 5
        fresh = agent.get_conversation("default")
        assert fresh is not old
        assert fresh.response_preview_limit is None
        assert fresh.prompt_preview_limit is None
        assert fresh.context_preview_limit is None


class TestRememberRenderOptions:
    def test_remember_passes_render_mode_and_preview_limit_through(self) -> None:
        agent = make_agent()

        agent.get_conversation().remember("k", {"a": 1}, render_mode="j", preview_limit=4)

        stored = agent.get_conversation().context["k"]
        assert stored.render_mode == "j"
        assert stored.preview_limit == 4

    def test_remember_is_add_only_and_update_keeps_options(self) -> None:
        agent = make_agent()
        agent.get_conversation().remember("k", 1, render_mode="r", preview_limit=2)

        with pytest.raises(ValueError, match="already exists"):
            agent.get_conversation().remember("k", 2)
        agent.get_conversation().update("k", 2)

        stored = agent.get_conversation().context["k"]
        assert stored.value == 2
        assert stored.render_mode == "r"
        assert stored.preview_limit == 2

    def test_remember_targets_a_named_conversation(self) -> None:
        agent = make_agent()
        agent.import_conversation(Conversation(), name="scratch")

        agent.get_conversation("scratch").remember("k", 1, render_mode="a")

        assert agent.get_conversation("scratch").context["k"].render_mode == "a"
        assert "k" not in agent.get_conversation().context

    def test_remember_rejects_bad_options(self) -> None:
        agent = make_agent()

        with pytest.raises(ValueError, match="render_mode"):
            agent.get_conversation().remember("k", 1, render_mode="nope")
        with pytest.raises(ValueError, match="preview_limit"):
            agent.get_conversation().remember("k", 1, preview_limit=-1)
        assert "k" not in agent.get_conversation().context


class TestSummarizeAndPreProcess:
    def test_summarize_renders_window_relative_history(self) -> None:
        agent = make_agent(record_enabled=True, records_window=1)
        agent.invoke({"topic": "a", "tone": "plain"})
        agent.invoke({"topic": "b", "tone": "plain"})

        task = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS)))

        assert [m["role"] for m in task.historic_messages] == ["user", "assistant"]
        assert "b" in task.historic_messages[0]["content"]

    def test_summarize_with_no_turns_leaves_history_empty(self) -> None:
        agent = make_agent()
        task = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS)))
        assert task.historic_messages == []

    def test_async_summarize_matches_sync(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke({"topic": "a", "tone": "plain"})
        task = agent.create_task(agent.filter_inputs(_INPUTS))
        expected = agent.summarize(agent.create_task(agent.filter_inputs(_INPUTS))).historic_messages

        task = asyncio.run(agent.async_summarize(task))

        assert task.historic_messages == expected

    def test_pre_process_sets_and_overwrites_user_prompt(self) -> None:
        agent = make_agent()
        task = agent.create_task(agent.filter_inputs(_INPUTS))
        task.user_prompt = "stale"

        task = agent.pre_process(task)

        assert task.user_prompt == "Write about pytest in a strict tone."

    def test_pre_process_non_string_raises(self) -> None:
        def pre_any(prompt: str) -> Any:
            return 123

        agent = make_agent(pre_invoke=pre_any)
        task = agent.create_task(agent.filter_inputs({"prompt": "x"}))
        with pytest.raises(TypeError, match=r"writer_agent_pre_invoke.*int"):
            agent.pre_process(task)

    def test_async_pre_process_matches_sync(self) -> None:
        agent = make_agent()
        task = agent.create_task(agent.filter_inputs(_INPUTS))
        task = asyncio.run(agent.async_pre_process(task))
        assert task.user_prompt == "Write about pytest in a strict tone."


class TestPostProcessAndRecord:
    def test_post_process_builds_result_from_the_task(self) -> None:
        agent = make_agent()
        task, payload = _run_until_post(agent, _INPUTS)

        assert payload["run_id"] == task.run_id
        assert payload["result"]["final"] == "ECHO: Write about pytest in a strict tone."
        assert len(payload["llm_token_usage"]) == len(task.llm_records)
        assert payload["llm_model_data"] == agent.llm_engine.model_data
        assert "started_at" not in payload and "ended_at" not in payload

    def test_post_process_overlays_the_response_onto_post_inputs(self) -> None:
        agent = make_agent(post_invoke=post_with_suffix)
        task = agent.pre_process(agent.create_task(agent.filter_inputs({**_INPUTS, "suffix": "!"})))
        while not task.complete:
            task = agent.act(task)
        before = dict(task.post_inputs)

        agent.post_process(task)

        assert task.post_inputs == {**before, "result": task.generated_response}

    def test_async_post_process_matches_sync(self) -> None:
        agent = make_agent()
        task = agent.pre_process(agent.create_task(agent.filter_inputs(_INPUTS)))
        while not task.complete:
            task = agent.act(task)
        sync = agent.post_process(task)

        asynchronous = asyncio.run(agent.async_post_process(task))

        assert asynchronous == sync

    def test_record_disabled_stores_nothing(self) -> None:
        agent = make_agent(record_enabled=False)
        task, _ = _run_until_post(agent, _INPUTS)
        agent.record(task)
        assert agent.get_conversation().records == []

    def test_record_appends_with_task_identity_and_prev(self) -> None:
        agent = make_agent(record_enabled=True)
        first_task, _ = _run_until_post(agent, _INPUTS)
        agent.record(first_task)
        second_task, _ = _run_until_post(agent, _INPUTS)
        agent.record(second_task)

        first, second = agent.get_conversation().records
        assert first.run_id == first_task.run_id and first.prev is None
        assert second.run_id == second_task.run_id and second.prev is first
        assert first.children == [second]

    def test_racing_calls_both_append_in_commit_order_without_forking(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.invoke(_INPUTS)
        slow_task, _ = _run_until_post(agent, _INPUTS)  # read the 1-record tail
        agent.invoke(_INPUTS)  # a racing call commits first

        agent.record(slow_task)

        records = agent.get_conversation().records
        assert list(agent._conversations) == ["default"]
        assert [r.run_id for r in records][-1] == slow_task.run_id
        assert len(records) == 3
        assert records[0].children == [records[1], records[2]]

    def test_record_at_window_zero_appends_a_root(self) -> None:
        agent = make_agent(record_enabled=True, records_window=0)
        agent.invoke(_INPUTS)
        slow_task, _ = _run_until_post(agent, _INPUTS)
        agent.invoke(_INPUTS)

        agent.record(slow_task)

        records = agent.get_conversation().records
        assert len(records) == 3 and list(agent._conversations) == ["default"]
        assert all(r.prev is None for r in records)

    def test_hand_assembled_lifecycle_matches_invoke(self) -> None:
        manual = make_agent(record_enabled=True)
        task, result = _run_until_post(manual, _INPUTS)
        manual.record(task)

        automatic = make_agent(record_enabled=True)
        auto_result = automatic.invoke(_INPUTS)

        assert result["result"] == auto_result.result
        m, a = manual.get_conversation().records[0], automatic.get_conversation().records[0]
        assert (m.user_prompt, m.generated_response, m.inputs) == (a.user_prompt, a.generated_response, a.inputs)



class TestContextLifecycle:
    @staticmethod
    def _bump(task: AgentTask, key: str, value: Any) -> None:
        Agent._write_context(task, {key: value})

    def test_seed_is_a_distinct_equal_copy(self) -> None:
        agent = make_agent()
        agent.get_conversation().remember("k", 1)
        conv = agent.get_conversation()

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert {n: v.value for n, v in task.context.items()} == {n: v.value for n, v in conv.context.items()}
        task.context["x"] = ContextVariable(name="x", value=1)
        assert "x" not in agent.get_conversation().context

    def test_a_callable_input_bound_to_context_works_and_is_not_saved(self) -> None:
        agent = make_agent(record_enabled=True, inputs_to_context={"topic": "ask"})
        task = agent.create_task(agent.filter_inputs({**_INPUTS, "topic": len}))

        assert task.context["ask"].value is len
        agent.record(task)
        assert "ask" not in agent.get_conversation().context

    def test_a_caller_value_bound_to_context_is_a_copy(self) -> None:
        agent = make_agent(inputs_to_context={"topic": "ask"})
        original = [1, [2]]

        task = agent.create_task(agent.filter_inputs({**_INPUTS, "topic": original}))

        assert task.context["ask"].value == original
        assert task.context["ask"].value is not original
        assert task.context["ask"].value[1] is not original[1]

    def test_aliased_conversation_names_stay_aliased_in_the_task(self) -> None:
        agent = make_agent()
        shared = [1]
        agent.get_conversation().remember("a", shared)
        agent.get_conversation().remember("b", shared)

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert task.context["a"].value is task.context["b"].value
        assert task.context["a"].value is not shared

    def test_a_declared_destination_is_created_by_the_sweep(self) -> None:
        agent = make_agent(record_enabled=True, inputs_to_context={"topic": "ask"})
        task, _ = _run_until_post(agent, _INPUTS)

        agent.record(task)

        assert agent.get_conversation().context["ask"].value == "pytest"

    def test_record_disabled_writes_nothing(self) -> None:
        agent = make_agent(record_enabled=False, inputs_to_context={"topic": "ask"})
        task, _ = _run_until_post(agent, _INPUTS)

        agent.record(task)

        assert "ask" not in agent.get_conversation().context

    def test_a_name_forgotten_mid_call_is_not_resurrected(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        agent.get_conversation().forget("k")

        agent.record(task)

        assert "k" not in agent.get_conversation().context

    def test_seed_values_are_copies_of_the_conversations(self) -> None:
        agent = make_agent()
        agent.get_conversation().remember("items", [1, [2]])
        conv = agent.get_conversation()

        task = agent.create_task(agent.filter_inputs(_INPUTS))

        assert task.context["items"].value == conv.context["items"].value
        assert task.context["items"].value is not conv.context["items"].value
        assert task.context["items"].value[1] is not conv.context["items"].value[1]

    def test_seed_is_a_snapshot_at_create_task(self) -> None:
        agent = make_agent()
        task = agent.create_task(agent.filter_inputs(_INPUTS))
        agent.get_conversation().remember("k", 1)
        assert "k" not in task.context

    def test_unmodified_call_leaves_context_equal(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1, "d")
        before = dict(agent.get_conversation().context)

        agent.invoke(_INPUTS)

        assert dict(agent.get_conversation().context) == before

    def test_changed_value_is_written_back(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        self._bump(task, "k", 2)

        agent.record(task)

        assert agent.get_conversation().context["k"].value == 2

    def test_readonly_destination_is_skipped_without_failing(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1, readonly=True)
        agent.get_conversation().remember("m", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        self._bump(task, "k", 2)
        self._bump(task, "m", 2)

        agent.record(task)

        ctx = agent.get_conversation().context
        assert ctx["k"].value == 1 and ctx["m"].value == 2
        assert len(agent.get_conversation().records) == 1

    def test_undeclared_key_forgotten_mid_call_is_not_resurrected(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        self._bump(task, "k", 2)
        agent.get_conversation().forget("k")

        agent.record(task)

        assert "k" not in agent.get_conversation().context

    def test_scratch_key_is_dropped(self) -> None:
        agent = make_agent(record_enabled=True)
        task, _ = _run_until_post(agent, _INPUTS)
        Agent._write_context(task, {"new": 1}, create=True)

        agent.record(task)

        assert "new" in task.context
        assert "new" not in agent.get_conversation().context

    def test_an_untouched_variable_is_written_back_equal(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", [1])
        task, _ = _run_until_post(agent, _INPUTS)

        agent.record(task)

        assert agent.get_conversation().context["k"].value == [1]

    def test_an_in_place_change_persists(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", [1])
        task, _ = _run_until_post(agent, _INPUTS)
        task.context["k"].value.append(2)

        agent.record(task)

        assert agent.get_conversation().context["k"].value == [1, 2]

    def test_a_readonly_variable_is_never_offered(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("ro", 1, readonly=True)
        task, _ = _run_until_post(agent, _INPUTS)

        assert "ro" not in agent._context_to_commit(task, agent.get_conversation())

    def test_a_value_that_is_not_data_is_skipped(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", [1])
        task, _ = _run_until_post(agent, _INPUTS)
        task.context["k"].value.append(iter([1]))

        agent.record(task)

        assert agent.get_conversation().context["k"].value == [1]

    def test_latest_writer_wins(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1)
        first, _ = _run_until_post(agent, _INPUTS)
        second, _ = _run_until_post(agent, _INPUTS)
        self._bump(first, "k", 2)
        self._bump(second, "k", 3)

        agent.record(first)
        agent.record(second)

        assert agent.get_conversation().context["k"].value == 3

    def test_write_context_replaces_creates_and_skips_readonly(self) -> None:
        agent = make_agent()
        agent.get_conversation().remember("k", 1)
        agent.get_conversation().remember("ro", 1, readonly=True)
        task = agent.create_task(agent.filter_inputs(_INPUTS))

        Agent._write_context(task, {"k": 2, "ro": 9, "absent": 3})

        assert task.context["k"].value == 2 and task.context["ro"].value == 1
        assert "absent" not in task.context
        Agent._write_context(task, {"absent": 3}, create=True)
        assert task.context["absent"].value == 3

    def test_write_back_targets_the_bound_conversation(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        agent.import_conversation(Conversation(), name="side")
        agent.switch_conversation("side")  # active changes mid-call
        self._bump(task, "k", 9)

        agent.record(task)

        assert agent.get_conversation("default").context["k"].value == 9
        assert len(agent.get_conversation("default").records) == 1
        assert agent.get_conversation("side").records == []

    def test_record_disabled_writes_nothing(self) -> None:
        agent = make_agent(record_enabled=False)
        agent.get_conversation().remember("k", 1)
        task, _ = _run_until_post(agent, _INPUTS)
        self._bump(task, "k", 2)

        agent.record(task)

        assert agent.get_conversation().context["k"].value == 1

    def test_hand_assembled_equals_invoke(self) -> None:
        manual = make_agent(record_enabled=True)
        manual.get_conversation().remember("k", 1, "d")
        task, _ = _run_until_post(manual, _INPUTS)
        manual.record(task)
        automatic = make_agent(record_enabled=True)
        automatic.get_conversation().remember("k", 1, "d")
        automatic.invoke(_INPUTS)

        assert dict(manual.get_conversation().context) == dict(
            automatic.get_conversation().context
        )

    def test_write_back_is_value_only(self) -> None:
        agent = make_agent(record_enabled=True)
        agent.get_conversation().remember("k", 1, "keep")
        task, _ = _run_until_post(agent, _INPUTS)
        task.context["k"] = dataclasses.replace(
            task.context["k"], value=2, description="x"
        )

        agent.record(task)

        stored = agent.get_conversation().context["k"]
        assert stored.value == 2
        assert stored.description == "keep"
        assert stored.readonly is False


# ─────────────────────────────────────────────────────────────────────────────
# Binding routes (Pass 12.5a): construction + post-stage behavior
# ─────────────────────────────────────────────────────────────────────────────
class _ValueAgent(Agent):
    """Agent whose generated response is a fixed arbitrary Python value
    (mapping / list / int / bytes ...), so binding tests are not limited to
    the str responses ``_EchoAgent`` requires. It still makes one real
    engine call so ``result_payload_from_task`` has an LLM record to read."""

    def __init__(self, *, response_value: Any, sources: Any = (), **kwargs: Any) -> None:
        self._response_value = response_value
        self._test_sources = list(sources)
        super().__init__(**kwargs)

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        return [*super()._extra_parameter_sources(), *self._test_sources]

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        return []

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        if not task.task_messages:
            task.task_messages = [{"role": "user", "content": task.user_prompt}]
        return task.task_messages

    def _finish(self, task: AgentTask, engine_result: Any) -> AgentTask:
        task.llm_records.append(LLMRecord(
            messages=({"role": "user", "content": task.user_prompt},),
            llm_result=engine_result,
        ))
        task.generated_response = self._response_value
        task.complete = True
        return task

    def act(self, task: AgentTask) -> AgentTask:
        engine_result = self._llm_engine.invoke(
            {"messages": [{"role": "user", "content": task.user_prompt}]}
        )
        return self._finish(task, engine_result)

    async def async_act(self, task: AgentTask) -> AgentTask:
        engine_result = await self._llm_engine.async_invoke(
            {"messages": [{"role": "user", "content": task.user_prompt}]}
        )
        return self._finish(task, engine_result)


def make_value_agent(response_value: Any, **kwargs: Any) -> _ValueAgent:
    kwargs.setdefault("record_enabled", False)
    return _ValueAgent(
        name="value_agent",
        description="Fixed-response test agent.",
        llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        response_value=response_value,
        **kwargs,
    )


def _names(agent: Agent) -> list[str]:
    return [p.name for p in agent.parameters]


class TestBindingConstruction:
    """Grammar and checks, exercised through response_to_context (which has no
    post-parameter requirement)."""

    def test_context_destinations_union_both_routes(self) -> None:
        agent = make_agent(
            inputs_to_context={"topic": "ask"}, response_to_context={"a": "x", 0: "y"}
        )

        assert agent._context_destinations == frozenset({"ask", "x", "y"})

    @pytest.mark.parametrize("value, expected", [("n", {"n"}), ((), set())])
    def test_context_destinations_str_and_none(self, value: Any, expected: set) -> None:
        assert make_agent(response_to_context=value)._context_destinations == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("a", "a"),
            (["a", "b"], {"a": "a", "b": "b"}),
            (("a", "b"), {"a": "a", "b": "b"}),
            ({"b", "a"}, {"a": "a", "b": "b"}),
            (frozenset({"b", "a"}), {"a": "a", "b": "b"}),
            ({0: "first", "k": "second"}, {0: "first", "k": "second"}),
        ],
    )
    def test_forms_normalize(self, value: Any, expected: Any) -> None:
        agent = make_agent(response_to_context=value)

        assert agent._response_to_context == expected

    @pytest.mark.parametrize(
        "value",
        ["  a  ", [" a ", "b"], ["a", "b\t"], {0: " x "}],
    )
    def test_surrounding_whitespace_is_rejected(self, value: Any) -> None:
        with pytest.raises(AgentError, match="valid Python identifier"):
            make_agent(response_to_context=value)

    def test_two_spellings_of_one_destination_are_duplicates(self) -> None:
        with pytest.raises(AgentError, match="duplicate"):
            make_agent(response_to_context=[COMP, DEC])

    def test_decomposed_destination_is_stored_normalized(self) -> None:
        agent = make_agent(response_to_context={0: DEC})

        assert agent._response_to_context == {0: COMP}
        assert agent._context_destinations == frozenset({COMP})

    def test_unicode_destination_is_accepted(self) -> None:
        name = "క్లయింట్"

        assert make_agent(response_to_context=name)._response_to_context == name

    @pytest.mark.parametrize(
        "make",
        [
            lambda: iter(["b", "a"]),
            lambda: (n for n in ["a", "b"]),
            lambda: {"b": 1, "a": 2}.keys(),
        ],
        ids=["iterator", "generator", "dict_keys_view"],
    )
    def test_any_non_bytes_iterable_of_names_is_a_collection(self, make: Any) -> None:
        agent = make_agent(response_to_context=make())

        assert sorted(agent._response_to_context) == ["a", "b"]
        assert agent._response_to_context == {n: n for n in agent._response_to_context}

    def test_bytes_is_rejected(self) -> None:
        with pytest.raises(AgentError, match="response_to_context"):
            make_agent(response_to_context=b"abc")

    def test_set_form_is_stored_in_sorted_order(self) -> None:
        agent = make_agent(response_to_context={"c", "a", "b"})

        assert list(agent._response_to_context) == ["a", "b", "c"]

    def test_none_is_rejected(self) -> None:
        with pytest.raises(AgentError, match="response_to_context must not be None"):
            make_agent(response_to_context=None)

    @pytest.mark.parametrize("value", [[], (), set(), {}])
    def test_empty_collection_or_dict_is_empty_dict(self, value: Any) -> None:
        assert make_agent(response_to_context=value)._response_to_context == {}

    @pytest.mark.parametrize("value", [5, b"ab", [["a"]], 1.5, object()])
    def test_bad_type_raises(self, value: Any) -> None:
        with pytest.raises(AgentError, match="response_to_context"):
            make_agent(response_to_context=value)

    @pytest.mark.parametrize(
        "value",
        ["my key", "", "   ", "1x", "café-au-lait", [1], ["ok", 2], {"k": 1}, {"k": "not valid"}, {"k": ""}],
    )
    def test_non_identifier_or_non_str_destination_raises(self, value: Any) -> None:
        with pytest.raises(AgentError, match="response_to_context"):
            make_agent(response_to_context=value)

    @pytest.mark.parametrize(
        "value", ["task_result_x", ["ok", "task_result_y"], {"k": "task_result_z"}]
    )
    def test_task_result_prefix_raises(self, value: Any) -> None:
        with pytest.raises(AgentError, match="task_result_"):
            make_agent(response_to_context=value)

    @pytest.mark.parametrize("value", [["a", "a"], ("a", "a"), {0: "a", 1: "a"}])
    def test_duplicate_destinations_raise(self, value: Any) -> None:
        with pytest.raises(AgentError, match="duplicate"):
            make_agent(response_to_context=value)

    def test_python_keyword_destination_is_rejected(self) -> None:
        with pytest.raises(AgentError, match="Python keyword"):
            make_agent(response_to_context="class")

    def test_kwargs_in_pre_invoke_raises(self) -> None:
        def pre_kwargs(prompt: str, **rest: Any) -> str:
            return prompt

        with pytest.raises(AgentError, match=r"pre_invoke.*\*\*kwargs"):
            make_agent(pre_invoke=pre_kwargs)

    def test_kwargs_in_post_invoke_raises(self) -> None:
        with pytest.raises(AgentError, match=r"post_invoke.*\*\*kwargs"):
            make_agent(post_invoke=post_with_kwargs, response_to_post="items")

    def test_args_in_pre_and_post_invoke_accepted(self) -> None:
        def pre_args(*parts: Any) -> str:
            return "".join(str(p) for p in parts)

        agent = make_agent(
            pre_invoke=pre_args, post_invoke=post_with_args, response_to_post="items"
        )

        assert agent._response_to_post == "items"

    def test_post_result_key_is_removed(self) -> None:
        assert not hasattr(make_agent(), "post_result_key")
        with pytest.raises(TypeError):
            _EchoAgent(
                name="a", description="d",
                llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
                post_result_key="result",  # removed argument
            )


class TestPostStageBinding:
    def test_str_binds_whole_response_and_leaves_public_signature(self) -> None:
        def post(resp: Any, suffix: str = "!") -> str:
            return f"{resp}{suffix}"

        agent = make_value_agent("hi", post_invoke=post, response_to_post="resp")

        assert set(_names(agent)) == {"prompt", "suffix"}
        assert agent.invoke({"prompt": "x"}).result == "hi!"

    def test_list_binds_keys_of_a_mapping_response(self) -> None:
        def post(a: Any, b: Any) -> dict[str, Any]:
            return {"a": a, "b": b}

        agent = make_value_agent(
            {"a": 1, "b": 2, "c": 3}, post_invoke=post, response_to_post=["a", "b"]
        )

        assert set(_names(agent)) == {"prompt"}
        assert agent.invoke({"prompt": "x"}).result == {"a": 1, "b": 2}

    def test_dict_selectors_index_keys_and_list_positions(self) -> None:
        def post(first: Any, second: Any) -> list[Any]:
            return [first, second]

        mapping_agent = make_value_agent(
            {"k": "v", 7: "seven"},
            post_invoke=post,
            response_to_post={"k": "first", 7: "second"},
        )
        list_agent = make_value_agent(
            ["x", "y", "z"], post_invoke=post, response_to_post={0: "first", 2: "second"}
        )

        assert mapping_agent.invoke({"prompt": "p"}).result == ["v", "seven"]
        assert list_agent.invoke({"prompt": "p"}).result == ["x", "z"]

    def test_absent_key_is_skipped_and_required_parameter_fails_naturally(self) -> None:
        def post(a: Any, b: Any) -> Any:
            return (a, b)

        agent = make_value_agent({"a": 1}, post_invoke=post, response_to_post=["a", "b"])

        with pytest.raises(TypeError, match="(?i)missing"):
            agent.invoke({"prompt": "x"})

    def test_absent_key_leaves_defaulted_parameter_at_its_default(self) -> None:
        def post(a: Any, b: Any = "dflt") -> Any:
            return (a, b)

        agent = make_value_agent({"a": 1}, post_invoke=post, response_to_post=["a", "b"])

        assert agent.invoke({"prompt": "x"}).result == (1, "dflt")

    def test_absent_index_is_skipped(self) -> None:
        def post(a: Any, b: Any = "dflt") -> Any:
            return (a, b)

        agent = make_value_agent(["only"], post_invoke=post, response_to_post={0: "a", 5: "b"})

        assert agent.invoke({"prompt": "x"}).result == ("only", "dflt")

    def test_present_none_value_is_bound(self) -> None:
        def post(a: Any = "dflt") -> Any:
            return a

        agent = make_value_agent({"a": None}, post_invoke=post, response_to_post=["a"])

        assert agent.invoke({"prompt": "x"}).result is None

    def test_shared_name_stays_in_signature_caller_value_stands_when_key_absent(self) -> None:
        def post(topic: str) -> str:
            return topic

        agent = make_value_agent(
            {"other": 1}, pre_invoke=build_prompt, post_invoke=post, response_to_post=["topic"]
        )

        assert "topic" in _names(agent)
        assert agent.invoke({"topic": "caller"}).result == "caller"

    def test_shared_name_is_overwritten_by_response_when_key_present(self) -> None:
        def post(topic: str) -> str:
            return topic

        agent = make_value_agent(
            {"topic": "from-response"},
            pre_invoke=build_prompt,
            post_invoke=post,
            response_to_post=["topic"],
        )

        assert agent.invoke({"topic": "caller"}).result == "from-response"

    def test_shared_name_with_incompatible_type_raises_at_construction(self) -> None:
        def post(topic: int) -> int:
            return topic

        with pytest.raises(AgentError, match="(?i)compatible"):
            make_value_agent(
                {"topic": 1}, pre_invoke=build_prompt, post_invoke=post, response_to_post=["topic"]
            )

    def test_response_only_post_parameter_is_absent_from_parameters(self) -> None:
        def post(topic: str, extra: str = "e") -> str:
            return f"{topic}{extra}"

        agent = make_value_agent(
            {"t": "x"}, post_invoke=post, response_to_post={"t": "topic"}
        )

        assert "topic" not in _names(agent)
        assert "extra" in _names(agent)
        assert agent.invoke({"prompt": "q"}).result == "xe"

    def test_no_binding_required_post_parameter_is_caller_driven_and_fails_when_missing(self) -> None:
        def post(resp: Any) -> Any:
            return resp

        agent = make_value_agent("response", post_invoke=post)

        # Migration case: the response is no longer passed implicitly.
        assert "resp" in _names(agent)
        with pytest.raises(TypeError, match="(?i)missing"):
            agent.invoke({"prompt": "x"})
        assert agent.invoke({"prompt": "x", "resp": "from-caller"}).result == "from-caller"

    def test_no_binding_defaulted_parameter_runs_without_the_response(self) -> None:
        def post(resp: str = "dflt") -> str:
            return resp

        agent = make_value_agent("response", post_invoke=post)

        assert agent.invoke({"prompt": "x"}).result == "dflt"

    def test_bound_name_matching_no_post_parameter_raises(self) -> None:
        def post(resp: str = "dflt") -> str:
            return resp

        with pytest.raises(AgentError, match="not post_invoke parameters"):
            make_value_agent("response", post_invoke=post, response_to_post="ghost")

    def test_response_to_post_without_a_post_stage_raises(self) -> None:
        with pytest.raises(AgentError, match="not post_invoke parameters"):
            make_value_agent("response", post_invoke=None, response_to_post="resp")

    def test_post_process_overlays_bound_values_onto_post_inputs(self) -> None:
        def post(resp: str, tag: str = "t") -> str:
            return f"{resp}|{tag}"

        agent = make_value_agent(
            {"a": 1, "b": 2},
            post_invoke=post,
            response_to_post={"a": "resp"},
            response_to_context={"b": "ghost"},
        )

        task = agent.create_task(agent.filter_inputs({"prompt": "x", "tag": "T"}))
        assert task.post_inputs == {"tag": "T"}
        task = agent.pre_process(task)
        while not task.complete:
            task = agent.act(agent.prepare(agent.think(task)))
        agent.post_process(task)

        # The sliced piece lands on the task's post inputs; a context-only
        # name is not added; caller inputs are kept.
        assert task.post_inputs == {"tag": "T", "resp": 1}

    def test_no_post_stage_leaves_post_inputs_untouched(self) -> None:
        agent = make_value_agent("response", response_to_context="resp")

        task, _ = _run_until_post(agent, {"prompt": "x"})

        assert task.post_inputs == {}

    @pytest.mark.parametrize("binding", [(), "resp"])
    def test_zero_parameter_post_runs_and_leaves_signature_alone(self, binding: Any) -> None:
        agent = make_value_agent("response", post_invoke=post_zero_args, response_to_context=binding)

        assert _names(agent) == ["prompt"]
        assert agent.invoke({"prompt": "x"}).result == "bad"

    def test_post_invoke_none_returns_generated_response_as_is(self) -> None:
        payload = {"a": 1, "b": [2, 3]}
        agent = make_value_agent(payload, post_invoke=None)

        result = agent.invoke({"prompt": "x"})

        assert result.result == payload
        assert agent.return_type == ("Any",)
        assert agent.post_invoke is None
        assert agent.to_dict()["post_invoke"] is None

    def test_post_invoke_none_async(self) -> None:
        agent = make_value_agent({"a": 1}, post_invoke=None)

        result = asyncio.run(agent.async_invoke({"prompt": "x"}))

        assert result.result == {"a": 1}

    def test_post_invoke_none_with_binding_still_returns_response(self) -> None:
        agent = make_value_agent({"a": 1}, post_invoke=None, response_to_context=["a"])

        assert agent.invoke({"prompt": "x"}).result == {"a": 1}

    def test_default_agent_has_no_post_stage(self) -> None:
        agent = _EchoAgent(
            name="a", description="d",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        )

        assert agent.post_invoke is None
        assert agent._response_to_post == {}
        assert _names(agent) == ["prompt"]

    def test_args_parameter_bound_with_list_response_expands_positionally(self) -> None:
        agent = make_value_agent(
            ["a", "b"], post_invoke=post_with_args, response_to_post="items"
        )

        assert agent.invoke({"prompt": "x"}).result == ("a", "b")

    def test_args_parameter_with_non_list_response_raises_and_turn_is_not_recorded(self) -> None:
        agent = make_value_agent(
            5, post_invoke=post_with_args, response_to_post="items", record_enabled=True
        )

        with pytest.raises(TypeError, match="list or tuple"):
            agent.invoke({"prompt": "x"})

        assert agent.get_conversation().records == []

    @pytest.mark.parametrize("response", ["text", b"bytes", bytearray(b"bytes")])
    def test_str_or_bytes_response_with_selectors_raises(self, response: Any) -> None:
        agent = make_value_agent(
            response, post_invoke=post_zero_args, response_to_context={0: "first"}
        )

        with pytest.raises(AgentInvocationError, match="str/bytes"):
            agent.invoke({"prompt": "x"})

    def test_str_response_with_str_binding_is_fine(self) -> None:
        def post(resp: str) -> str:
            return resp.upper()

        agent = make_value_agent("text", post_invoke=post, response_to_post="resp")

        assert agent.invoke({"prompt": "x"}).result == "TEXT"

    @pytest.mark.parametrize("binding", [{"k": "v"}, ["k"]])
    def test_non_subscriptable_response_with_selectors_raises_type_error(
        self, binding: Any
    ) -> None:
        agent = make_value_agent(5, post_invoke=post_zero_args, response_to_context=binding)

        with pytest.raises(TypeError):
            agent.invoke({"prompt": "x"})

    def test_bindings_resolve_before_the_post_runs(self) -> None:
        calls: list[str] = []

        def post(v: Any = None) -> Any:
            calls.append("ran")
            return v

        agent = make_value_agent(5, post_invoke=post, response_to_post={"k": "v"})

        with pytest.raises(TypeError):
            agent.invoke({"prompt": "x"})

        assert calls == []

    def test_failing_post_does_not_record_the_turn(self) -> None:
        def post(resp: Any) -> Any:
            raise RuntimeError("boom")

        agent = make_value_agent(
            "r", post_invoke=post, response_to_post="resp", record_enabled=True
        )

        with pytest.raises(ToolInvocationError, match="boom"):
            agent.invoke({"prompt": "x"})

        assert agent.get_conversation().records == []

    def test_to_dict_reports_response_to_post_not_post_result_key(self) -> None:
        agent = make_value_agent(
            {"a": 1}, post_invoke=post_zero_args, response_to_context={"a": "x"}
        )

        data = agent.to_dict()

        assert data["response_to_context"] == {"a": "x"}
        assert "post_result_key" not in data

    def test_sync_and_async_bind_identically(self) -> None:
        def post(a: Any, b: Any = "dflt") -> Any:
            return (a, b)

        sync_agent = make_value_agent({"a": 1}, post_invoke=post, response_to_post=["a", "b"])
        async_agent = make_value_agent({"a": 1}, post_invoke=post, response_to_post=["a", "b"])

        sync_result = sync_agent.invoke({"prompt": "x"}).result
        async_result = asyncio.run(async_agent.async_invoke({"prompt": "x"})).result

        assert sync_result == async_result == (1, "dflt")

    def test_async_selector_error_matches_sync(self) -> None:
        agent = make_value_agent("text", post_invoke=post_zero_args, response_to_context={0: "f"})

        with pytest.raises(AgentInvocationError, match="str/bytes"):
            asyncio.run(agent.async_invoke({"prompt": "x"}))


class TestBuildMessagesRemoved:
    def test_agent_has_no_build_messages(self) -> None:
        assert not hasattr(Agent, "build_messages")


class TestSliceResponseRemoved:
    def test_agent_has_no_slice_response(self) -> None:
        assert not hasattr(Agent, "_slice_response")


class TestPreInvokeStage:
    def test_default_pre_is_the_identity_template(self) -> None:
        agent = make_value_agent("r")
        prompt = agent.parameters[0]

        assert isinstance(agent.pre_invoke, PromptTemplate)
        assert agent.pre_invoke.name == "value_agent_pre_invoke"
        assert isinstance(agent.to_dict()["pre_invoke"], dict)
        assert _names(agent) == ["prompt"]
        assert prompt.kind == ParamSpec.POSITIONAL_OR_KEYWORD
        assert prompt.type == ("Any",)
        assert prompt.default is NO_VAL
        assert prompt.description is None

    def test_prompt_passes_through_verbatim_sync_and_async(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _EchoAgent(
            name="a", description="d",
            llm_engine=engine, system_prompt=ROLE_PROMPT,
        )

        agent.invoke({"prompt": "hello"})
        asyncio.run(agent.async_invoke({"prompt": "hello"}))
        agent("hello")

        assert [c[-1] for c in engine.calls] == [{"role": "user", "content": "hello"}] * 3

    def test_non_str_prompt_is_stringified_by_the_template(self) -> None:
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _EchoAgent(name="a", description="d", llm_engine=engine)

        agent.invoke({"prompt": 5})

        assert engine.calls[-1][-1] == {"role": "user", "content": "5"}

    def test_missing_prompt_raises_key_error(self) -> None:
        agent = make_value_agent("r")

        with pytest.raises(KeyError):
            agent.invoke({})

    def test_post_parameter_named_prompt_shares_the_pre_parameter(self) -> None:
        def post(prompt: str, resp: Any) -> str:
            return f"{prompt}->{resp}"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            agent = make_value_agent("r", post_invoke=post, response_to_post="resp")

        assert _names(agent).count("prompt") == 1
        # The reconciled type narrows to the post parameter's ``str``.
        assert agent.parameters[0].type == ("str",)
        assert agent.invoke({"prompt": "q"}).result == "q->r"

    def test_incompatible_post_prompt_type_raises_at_construction(self) -> None:
        def pre(prompt: str) -> str:
            return prompt

        def post(prompt: int, resp: Any) -> Any:
            return resp

        with pytest.raises(AgentError, match="(?i)compatible"):
            make_value_agent("r", pre_invoke=pre, post_invoke=post, response_to_post="resp")

    def test_custom_pre_invoke_with_its_own_prompt_parameter_still_works(self) -> None:
        def pre(prompt: str, tone: str = "calm") -> str:
            return f"{prompt} ({tone})"

        agent = make_value_agent("r", pre_invoke=pre)

        assert isinstance(agent.pre_invoke, Tool)
        assert set(_names(agent)) == {"prompt", "tone"}
        assert agent.invoke({"prompt": "go"}).result == "r"

    @pytest.mark.parametrize("bad", [None, 5, {"a": 1}])
    def test_wrong_pre_types_raise_tool_definition_error(self, bad: Any) -> None:
        with pytest.raises(ToolDefinitionError):
            make_value_agent("r", pre_invoke=bad)

    @pytest.mark.parametrize("bad", ["", "   "])
    def test_blank_pre_string_raises_value_error(self, bad: str) -> None:
        with pytest.raises(ValueError):
            make_value_agent("r", pre_invoke=bad)

    def test_str_pre_with_placeholders_exposes_each_in_order(self) -> None:
        agent = make_value_agent("r", pre_invoke="{topic}: {prompt}")

        assert _names(agent) == ["topic", "prompt"]
        assert agent.invoke({"topic": "t", "prompt": "p"}).result == "r"

    def test_callable_pre_returning_non_str_raises_and_skips_engine(self) -> None:
        def pre(prompt: str) -> Any:
            return 7

        engine = FakeLLMEngine(response_fn=echo_latest_user())
        agent = _EchoAgent(name="a", description="d", llm_engine=engine, pre_invoke=pre)

        with pytest.raises(TypeError, match=r"a_pre_invoke.*int"):
            agent.invoke({"prompt": "x"})
        with pytest.raises(TypeError, match=r"a_pre_invoke.*int"):
            asyncio.run(agent.async_invoke({"prompt": "x"}))
        assert engine.calls == []

    def test_atomic_invokable_pre_is_used_as_is(self) -> None:
        tool = Tool(function=lambda prompt: prompt.upper(), name="shout", description="d")

        agent = make_value_agent("r", pre_invoke=tool)

        assert agent.pre_invoke is tool

    def test_agent_as_pre_stage_sync_and_async(self) -> None:
        inner = _EchoAgent(
            name="inner", description="d",
            llm_engine=FakeLLMEngine(response_fn=lambda m: "inner-reply"),
        )
        engine = FakeLLMEngine(response_fn=echo_latest_user())
        outer = _EchoAgent(name="outer", description="d", llm_engine=engine, pre_invoke=inner)

        outer.invoke({"prompt": "q"})
        asyncio.run(outer.async_invoke({"prompt": "q"}))

        assert [c[-1]["content"] for c in engine.calls] == ["inner-reply"] * 2


class TestPostInvokeStage:
    def test_str_post_becomes_a_template(self) -> None:
        agent = make_value_agent("r", post_invoke="<<{resp}>>", response_to_post="resp")

        assert isinstance(agent.post_invoke, PromptTemplate)
        assert agent.post_invoke.name == "value_agent_post_invoke"
        assert agent.return_type == ("str",)
        assert agent.invoke({"prompt": "q"}).result == "<<r>>"

    def test_bound_placeholder_leaves_signature_rest_stay_public(self) -> None:
        agent = make_value_agent("r", post_invoke="{resp} / {extra}", response_to_post="resp")

        assert _names(agent) == ["prompt", "extra"]
        assert agent.invoke({"prompt": "q", "extra": "e"}).result == "r / e"

    def test_none_post_means_no_stage(self) -> None:
        agent = make_value_agent("r")

        assert agent.post_invoke is None
        assert agent.return_type == ("Any",)

    def test_agent_as_post_stage_sync_and_async(self) -> None:
        inner = _EchoAgent(
            name="inner", description="d",
            llm_engine=FakeLLMEngine(response_fn=lambda m: "post-reply"),
        )
        agent = make_value_agent("r", post_invoke=inner, response_to_post="prompt")

        assert agent.invoke({"prompt": "q"}).result == "post-reply"
        assert asyncio.run(agent.async_invoke({"prompt": "q"})).result == "post-reply"

    @pytest.mark.parametrize("bad", [5, {"a": 1}])
    def test_wrong_post_types_raise_tool_definition_error(self, bad: Any) -> None:
        with pytest.raises(ToolDefinitionError):
            make_value_agent("r", post_invoke=bad)


class TestContextSink:
    @staticmethod
    def _post(resp: Any) -> Any:
        return resp

    def _run(self, agent: Agent) -> tuple[AgentTask, Any]:
        return _run_until_post(agent, {"prompt": "p"})

    def test_writable_variable_value_is_replaced_keeping_description(self) -> None:
        agent = make_value_agent("new", response_to_context="notes")
        agent.get_conversation().remember("notes", "old", "my notes")

        task, _ = self._run(agent)

        assert task.context["notes"].value == "new"
        assert task.context["notes"].description == "my notes"
        assert task.context["notes"].readonly is False

    def test_readonly_variable_is_skipped_but_post_still_receives_piece(self) -> None:
        agent = make_value_agent(
            "new",
            post_invoke=self._post,
            response_to_post="resp",
            response_to_context="resp",
        )
        agent.get_conversation().remember("resp", "old", readonly=True)

        task, result = self._run(agent)

        assert task.context["resp"].value == "old"
        assert result["result"] == "new"

    def test_absent_name_is_created_and_persisted(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)

        task, _ = self._run(agent)
        agent.record(task)

        assert task.context["notes"].value == "new"
        stored = agent.get_conversation().context["notes"]
        assert (stored.value, stored.description, stored.readonly) == ("new", None, False)

    def test_created_name_with_record_disabled_is_not_persisted(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=False)

        agent.invoke({"prompt": "p"})

        assert "notes" not in agent.get_conversation().context

    def test_declared_name_forgotten_mid_call_is_recreated(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)
        agent.get_conversation().remember("notes", "old", "d")
        task, _ = self._run(agent)
        agent.get_conversation().forget("notes")

        agent.record(task)

        stored = agent.get_conversation().context["notes"]
        assert (stored.value, stored.description) == ("new", "d")

    def test_skipped_selector_creates_nothing(self) -> None:
        agent = make_value_agent(
            {"a": 1}, response_to_context={"a": "x", "missing": "w"}, record_enabled=True
        )

        agent.invoke({"prompt": "p"})

        context = agent.get_conversation().context
        assert context["x"].value == 1
        assert "w" not in context

    def test_created_name_persists_across_calls(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)

        agent.invoke({"prompt": "p"})
        task = agent.create_task(agent.filter_inputs({"prompt": "p"}))

        assert task.context["notes"].value == "new"

    def test_async_creates_and_persists(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)

        asyncio.run(agent.async_invoke({"prompt": "p"}))

        assert agent.get_conversation().context["notes"].value == "new"

    def test_no_binding_writes_nothing(self) -> None:
        agent = make_value_agent("new", response_to_context=())
        agent.get_conversation().remember("notes", "old")

        task, _ = self._run(agent)

        assert task.context["notes"].value == "old"

    def test_collection_and_dict_bindings_and_skipped_selector(self) -> None:
        agent = make_value_agent(
            {"a": 1, "z": None}, response_to_context={"a": "x", "z": "y", "missing": "w"}
        )
        for name in ("x", "y", "w"):
            agent.get_conversation().remember(name, "old")

        task, _ = self._run(agent)

        assert task.context["x"].value == 1
        assert task.context["y"].value is None
        assert task.context["w"].value == "old"

    def test_no_post_stage_still_writes(self) -> None:
        agent = make_value_agent("new", post_invoke=None, response_to_context="notes")
        agent.get_conversation().remember("notes", "old")

        task, result = self._run(agent)

        assert result["result"] == "new"
        assert task.context["notes"].value == "new"

    def test_failing_post_writes_nothing_and_records_nothing(self) -> None:
        def post(resp: Any) -> Any:
            raise RuntimeError("boom")

        agent = make_value_agent(
            "new",
            post_invoke=post,
            response_to_post="resp",
            response_to_context="resp",
            record_enabled=True,
        )
        agent.get_conversation().remember("resp", "old")

        with pytest.raises(Exception):
            agent.invoke({"prompt": "p"})

        assert agent.get_conversation().context["resp"].value == "old"
        assert agent.get_conversation().records == []

    def test_remembered_variable_persists_through_record(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)
        agent.get_conversation().remember("notes", "old", "d")

        agent.invoke({"prompt": "p"})

        stored = agent.get_conversation().context["notes"]
        assert (stored.value, stored.description) == ("new", "d")

    def test_record_disabled_persists_nothing(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=False)
        agent.get_conversation().remember("notes", "old")

        agent.invoke({"prompt": "p"})

        assert agent.get_conversation().context["notes"].value == "old"

    def test_bind_response_returns_resolved_values_only(self) -> None:
        agent = make_value_agent({"a": 1}, response_to_context=["a", "b"])
        task = agent.create_task(agent.filter_inputs({"prompt": "p"}))
        task.generated_response = {"a": 1}

        assert agent._bind_response(task) == {"a": 1}
        assert make_value_agent("r")._bind_response(task) == {}

    def test_async_parity(self) -> None:
        agent = make_value_agent("new", response_to_context="notes", record_enabled=True)
        agent.get_conversation().remember("notes", "old")

        asyncio.run(agent.async_invoke({"prompt": "p"}))

        assert agent.get_conversation().context["notes"].value == "new"


class TestInputsToContext:
    @staticmethod
    def _post(resp: Any) -> Any:
        return resp

    def test_forms_normalize(self) -> None:
        assert make_agent(inputs_to_context=["topic"]).inputs_to_context == {"topic": "topic"}
        assert make_agent(inputs_to_context={"topic": "ask"}).inputs_to_context == {
            "topic": "ask"
        }
        assert make_agent(inputs_to_context=()).inputs_to_context == {}
        assert make_agent(inputs_to_context=[]).inputs_to_context == {}

    def test_none_is_rejected(self) -> None:
        with pytest.raises(AgentError, match="inputs_to_context must not be None"):
            make_agent(inputs_to_context=None)

    def test_bare_str_is_rejected(self) -> None:
        with pytest.raises(AgentError, match="bare str"):
            make_value_agent("r", inputs_to_context="prompt")

    def test_unknown_source_raises(self) -> None:
        with pytest.raises(AgentError, match="inputs_to_context sources"):
            make_value_agent("r", inputs_to_context=["ghost"])

    def test_variadic_source_raises(self) -> None:
        with pytest.raises(AgentError, match="inputs_to_context sources"):
            make_agent(post_invoke=post_with_args, inputs_to_context=["items"])

    def test_response_filled_only_post_parameter_is_not_a_source(self) -> None:
        with pytest.raises(AgentError, match="inputs_to_context sources"):
            make_value_agent(
                "r", post_invoke=self._post, response_to_post="resp", inputs_to_context=["resp"]
            )

    def test_post_parameter_also_declared_by_pre_is_a_valid_source(self) -> None:
        def post(topic: str) -> str:
            return topic

        agent = make_value_agent(
            "r",
            pre_invoke=build_prompt,
            post_invoke=post,
            response_to_post="topic",
            inputs_to_context=["topic"],
        )

        assert agent.inputs_to_context == {"topic": "topic"}

    def test_invalid_destination_raises(self) -> None:
        for bad in ({"prompt": "my key"}, {"prompt": "task_result_x"}):
            with pytest.raises(AgentError):
                make_value_agent("r", inputs_to_context=bad)
        with pytest.raises(AgentError, match="duplicate"):
            make_value_agent("r", inputs_to_context={"prompt": "x", "other": "x"})

    @pytest.mark.parametrize("bad", ["class", " x", "x "])
    def test_keyword_or_padded_destination_raises(self, bad: str) -> None:
        with pytest.raises(AgentError, match="inputs_to_context destination"):
            make_value_agent("r", inputs_to_context={"prompt": bad})

    def test_unicode_and_decomposed_destinations_are_stored_normalized(self) -> None:
        telugu = "క్లయింట్"

        agent = make_value_agent("r", inputs_to_context={"prompt": telugu})
        assert agent.inputs_to_context == {"prompt": telugu}

        agent = make_value_agent("r", inputs_to_context={"prompt": DEC})
        assert agent.inputs_to_context == {"prompt": COMP}
        task = agent.create_task(agent.filter_inputs({"prompt": "hi"}))
        assert task.context[COMP].value == "hi"

    def test_decomposed_selector_matches_its_normalized_parameter(self) -> None:
        namespace: dict[str, Any] = {}
        exec(f"def pre(prompt, {DEC}='v'):\n    return prompt\n", namespace)

        agent = make_value_agent(
            "r", pre_invoke=namespace["pre"], inputs_to_context=[DEC]
        )

        assert agent.inputs_to_context == {COMP: COMP}

    def test_two_spellings_of_one_source_or_destination_raise(self) -> None:
        with pytest.raises(AgentError, match="duplicate"):
            make_value_agent("r", inputs_to_context={"prompt": COMP, "other": DEC})

    def test_same_name_across_routes_is_legal(self) -> None:
        agent = make_value_agent(
            "r",
            post_invoke=self._post,
            inputs_to_context=["prompt"],
            response_to_post="resp",
            response_to_context="prompt",
        )

        assert agent.response_to_context == "prompt"

    def test_absent_destination_is_created_as_a_plain_variable(self) -> None:
        agent = make_value_agent("r", inputs_to_context={"prompt": "ask"})

        task = agent.create_task(agent.filter_inputs({"prompt": "hello"}))

        variable = task.context["ask"]
        assert (variable.value, variable.description, variable.render_mode) == ("hello", None, "s")
        assert variable.readonly is False

    def test_same_name_destination_is_created(self) -> None:
        agent = make_value_agent("r", inputs_to_context=["prompt"])

        task = agent.create_task(agent.filter_inputs({"prompt": "hello"}))

        assert task.context["prompt"].value == "hello"

    def test_existing_writable_variable_is_replaced_keeping_description(self) -> None:
        agent = make_value_agent("r", inputs_to_context={"prompt": "notes"})
        agent.get_conversation().remember("notes", "old", "my notes")

        task = agent.create_task(agent.filter_inputs({"prompt": "hello"}))

        assert task.context["notes"].value == "hello"
        assert task.context["notes"].description == "my notes"

    def test_existing_readonly_variable_is_accepted_but_not_overwritten(self) -> None:
        agent = make_value_agent("r", inputs_to_context={"prompt": "notes"})
        agent.get_conversation().remember("notes", "old", readonly=True)

        task = agent.create_task(agent.filter_inputs({"prompt": "hello"}))

        assert task.context["notes"].value == "old"

    def test_defaulted_omitted_input_counts_as_present(self) -> None:
        def pre(prompt: str, tone: str = "calm") -> str:
            return f"{prompt} ({tone})"

        agent = make_value_agent("r", pre_invoke=pre, inputs_to_context=["tone"])

        task = agent.create_task(agent.filter_inputs({"prompt": "hi"}))

        assert task.context["tone"].value == "calm"

    def test_written_before_pre_invoke_and_visible_to_the_call(self) -> None:
        seen: list[Any] = []
        agent = make_value_agent("r", inputs_to_context={"prompt": "ask"})
        original = agent.pre_process

        def spy(task: AgentTask) -> AgentTask:
            seen.append(task.context.get("ask"))
            return original(task)

        agent.pre_process = spy  # type: ignore[method-assign]
        agent.invoke({"prompt": "hello"})

        assert seen[0] is not None and seen[0].value == "hello"

    def test_declared_destinations_persist_created_or_existing(self) -> None:
        def pre(prompt: str, other: str = "x") -> str:
            return prompt

        agent = make_value_agent(
            "r",
            pre_invoke=pre,
            inputs_to_context={"prompt": "ask", "other": "notes"},
            record_enabled=True,
        )
        agent.get_conversation().remember("notes", "old")

        agent.invoke({"prompt": "hello", "other": "kept"})

        context = agent.get_conversation().context
        assert context["ask"].value == "hello"
        assert context["notes"].value == "kept"

    def test_record_disabled_persists_nothing(self) -> None:
        agent = make_value_agent("r", inputs_to_context={"prompt": "notes"}, record_enabled=False)
        agent.get_conversation().remember("notes", "old")

        agent.invoke({"prompt": "hello"})

        assert agent.get_conversation().context["notes"].value == "old"

    def test_to_dict_reports_all_three_routes(self) -> None:
        agent = make_value_agent(
            "r",
            post_invoke=self._post,
            inputs_to_context={"prompt": "ask"},
            response_to_post="resp",
            response_to_context="resp",
        )

        data = agent.to_dict()

        assert data["inputs_to_context"] == {"prompt": "ask"}
        assert data["response_to_post"] == data["response_to_context"] == "resp"
        assert "bind_response_to" not in data


class TestRuntimeContext:
    @staticmethod
    def _create(agent: Agent, inputs: dict[str, Any]) -> AgentTask:
        return agent.create_task(agent.filter_inputs(inputs))

    def test_off_by_default_adds_no_parameter_and_drops_unknown_inputs(self) -> None:
        agent = make_value_agent("r")

        task = self._create(agent, {"prompt": "p", "x": 1})

        assert "runtime_context" not in _names(agent)
        assert "x" not in task.inputs and "x" not in task.context

    def test_knob_on_adds_the_variadic_parameter_last(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)

        assert _names(agent) == ["prompt", "runtime_context"]
        assert agent.parameters[-1].kind == ParamSpec.VAR_KEYWORD

    def test_loose_extras_and_explicit_mapping_merge_and_overlap_raises(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)

        task = self._create(agent, {"prompt": "p", "a": 1, "runtime_context": {"b": 2}})

        assert (task.context["a"].value, task.context["b"].value) == (1, 2)
        assert "runtime_context" not in task.context
        with pytest.raises(TypeError, match="overlap"):
            agent.filter_inputs({"prompt": "p", "a": 1, "runtime_context": {"a": 2}})

    def test_flatten_replaces_writable_skips_readonly_and_creates_absent(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)
        agent.get_conversation().remember("w", "old", "my notes")
        agent.get_conversation().remember("ro", "old", readonly=True)

        task = self._create(agent, {"prompt": "p", "w": "new", "ro": "new", "fresh": "v"})

        assert (task.context["w"].value, task.context["w"].description) == ("new", "my notes")
        assert task.context["ro"].value == "old"
        fresh = task.context["fresh"]
        assert (fresh.value, fresh.description, fresh.render_mode) == ("v", None, "s")

    def test_inputs_to_context_wins_a_name_clash(self) -> None:
        agent = make_value_agent(
            "r", use_runtime_context=True, inputs_to_context={"prompt": "x"}
        )

        task = self._create(agent, {"prompt": "from-input", "x": "from-runtime"})

        assert task.context["x"].value == "from-input"

    def test_decomposed_key_is_stored_normalized(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)

        task = self._create(agent, {"prompt": "p", DEC: 1})

        assert COMP in task.context
        assert DEC not in task.context
        assert task.context[COMP].value == 1

    def test_two_spellings_of_one_key_raise(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)

        with pytest.raises(ValueError, match="normalize to the same name"):
            self._create(agent, {"prompt": "p", COMP: 1, DEC: 2})

    @pytest.mark.parametrize("bad", ["a b", "task_result_x", "1x", "class", " x"])
    def test_invalid_key_raises_before_anything_is_written(self, bad: str) -> None:
        agent = make_value_agent("r", use_runtime_context=True)
        agent.get_conversation().remember("w", "old")

        with pytest.raises(AgentInvocationError, match="runtime_context key"):
            self._create(agent, {"prompt": "p", "w": "new", bad: 1})

    def test_non_string_key_raises(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True)

        with pytest.raises(AgentInvocationError, match="runtime_context key"):
            self._create(agent, {"prompt": "p", "runtime_context": {1: "x"}})

    def test_existing_variable_persists_but_undeclared_created_one_does_not(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True, record_enabled=True)
        agent.get_conversation().remember("w", "old")

        agent.invoke({"prompt": "p", "w": "new", "fresh": "v"})

        context = agent.get_conversation().context
        assert context["w"].value == "new"
        assert "fresh" not in context

    def test_record_disabled_persists_nothing(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True, record_enabled=False)
        agent.get_conversation().remember("w", "old")

        agent.invoke({"prompt": "p", "w": "new"})

        assert agent.get_conversation().context["w"].value == "old"

    def test_async_parity(self) -> None:
        agent = make_value_agent("r", use_runtime_context=True, record_enabled=True)
        agent.get_conversation().remember("w", "old")

        asyncio.run(agent.async_invoke({"prompt": "p", "w": "new"}))

        assert agent.get_conversation().context["w"].value == "new"

    def test_pre_declaring_the_parameter_receives_the_dict_without_flattening(self) -> None:
        seen: list[dict[str, Any]] = []

        def pre(prompt: str, **runtime_context: Any) -> str:
            seen.append(dict(runtime_context))
            return prompt

        agent = make_value_agent("r", pre_invoke=pre)
        agent.get_conversation().remember("a", "old")

        task, _ = _run_until_post(agent, {"prompt": "p", "a": 1})

        assert "runtime_context" in _names(agent)
        assert seen == [{"a": 1}]
        assert task.context["a"].value == "old"

    def test_post_declaring_the_parameter_receives_the_dict(self) -> None:
        seen: list[dict[str, Any]] = []

        def post(resp: Any, **runtime_context: Any) -> Any:
            seen.append(dict(runtime_context))
            return resp

        agent = make_value_agent("r", post_invoke=post, response_to_post="resp")

        agent.invoke({"prompt": "p", "a": 1})

        assert seen == [{"a": 1}]

    def test_knob_on_with_a_declaring_pre_does_both(self) -> None:
        seen: list[dict[str, Any]] = []

        def pre(prompt: str, **runtime_context: Any) -> str:
            seen.append(dict(runtime_context))
            return prompt

        agent = make_value_agent("r", pre_invoke=pre, use_runtime_context=True)

        task, _ = _run_until_post(agent, {"prompt": "p", "a": 1})

        assert seen == [{"a": 1}]
        assert task.context["a"].value == 1

    def test_pre_post_do_not_see_runtime_when_they_do_not_declare_it(self) -> None:
        seen: list[Any] = []

        def pre(prompt: str) -> str:
            seen.append(prompt)
            return prompt

        agent = make_value_agent("r", pre_invoke=pre, use_runtime_context=True)

        task = self._create(agent, {"prompt": "p", "a": 1})

        assert task.pre_inputs == {"prompt": "p"}
        assert task.context["a"].value == 1

    def test_non_identical_kwargs_in_pre_or_post_raises(self) -> None:
        def other_name(prompt: str, **rest: Any) -> str:
            return prompt

        def typed(prompt: str, **runtime_context: str) -> str:
            return prompt

        def post_other(resp: Any, **rest: Any) -> Any:
            return resp

        for kwargs in (
            {"pre_invoke": other_name},
            {"pre_invoke": typed},
            {"post_invoke": post_other, "response_to_post": "resp"},
        ):
            with pytest.raises(AgentError, match="runtime context"):
                make_value_agent("r", **kwargs)

    @pytest.mark.parametrize("knob", [False, True])
    def test_any_non_identical_runtime_context_name_raises_knob_on_or_off(self, knob: bool) -> None:
        def pre_plain(prompt: str, runtime_context: dict) -> str:
            return prompt

        def post_plain(resp: Any, runtime_context: Any = None) -> Any:
            return resp

        with pytest.raises(AgentError, match="runtime context"):
            make_value_agent("r", pre_invoke=pre_plain, use_runtime_context=knob)
        with pytest.raises(AgentError, match="runtime context"):
            make_value_agent(
                "r", post_invoke=post_plain, response_to_post="resp", use_runtime_context=knob
            )
        with pytest.raises(AgentError, match="runtime context"):
            make_value_agent(
                "r", sources=[param_source("extras", ["runtime_context"])], use_runtime_context=knob
            )

    @pytest.mark.parametrize("binding", ["runtime_context", {"k": "runtime_context"}])
    def test_runtime_context_is_not_a_response_to_post_destination(self, binding: Any) -> None:
        def post(resp: Any, **runtime_context: Any) -> Any:
            return resp

        for knob in (False, True):
            with pytest.raises(AgentError, match="response_to_post cannot target"):
                make_value_agent(
                    "r", post_invoke=post, response_to_post=binding, use_runtime_context=knob
                )

    def test_runtime_context_is_not_an_inputs_to_context_source(self) -> None:
        with pytest.raises(AgentError, match="inputs_to_context sources"):
            make_value_agent(
                "r", use_runtime_context=True, inputs_to_context=["runtime_context"]
            )

    def test_non_bool_knob_raises(self) -> None:
        with pytest.raises(ValueError, match="use_runtime_context"):
            make_value_agent("r", use_runtime_context="yes")  # type: ignore[arg-type]

    def test_to_dict_reports_the_knob(self) -> None:
        assert make_value_agent("r", use_runtime_context=True).to_dict()["use_runtime_context"] is True
        assert make_value_agent("r").to_dict()["use_runtime_context"] is False


# ─────────────────────────────────────────────────────────────────────────────
# Result model data (Pass 12a): read from the engine, not the last LLM record
# ─────────────────────────────────────────────────────────────────────────────
class _NoCallAgent(Agent):
    """Agent that completes its task without ever calling the engine."""

    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        return []

    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        if not task.task_messages:
            task.task_messages = [{"role": "user", "content": task.user_prompt}]
        return task.task_messages

    def act(self, task: AgentTask) -> AgentTask:
        task.generated_response = "x"
        task.complete = True
        return task

    async def async_act(self, task: AgentTask) -> AgentTask:
        return self.act(task)


def make_no_call_agent() -> _NoCallAgent:
    return _NoCallAgent(
        name="no_call_agent",
        description="Agent that never calls its engine.",
        llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
        record_enabled=False,
    )


class TestResultModelData:
    def test_zero_llm_call_task_builds_result(self) -> None:
        agent = make_no_call_agent()

        result = agent.invoke({"prompt": "p"})

        assert result.result == "x"
        assert result.llm_token_usage == ()
        assert result.llm_model_data == agent.llm_engine.model_data

    def test_zero_llm_call_task_builds_result_async(self) -> None:
        agent = make_no_call_agent()

        result = asyncio.run(agent.async_invoke({"prompt": "p"}))

        assert result.llm_token_usage == ()
        assert result.llm_model_data == agent.llm_engine.model_data

    def test_result_model_data_comes_from_engine(self) -> None:
        agent = make_value_agent("v")

        result = agent.invoke({"prompt": "p"})

        assert len(result.llm_token_usage) == 1
        assert result.llm_model_data == agent.llm_engine.model_data


def _boom_post(result: str) -> str:
    raise RuntimeError("post failed")


@dataclasses.dataclass(frozen=True, slots=True)
class _ExtraAgentResult(AgentResult):
    extra: str = dataclasses.field(kw_only=True)


class _ExtraPayloadAgent(_EchoAgent):
    result_cls = _ExtraAgentResult

    def result_payload_from_task(self, task: AgentTask, result: Any) -> dict[str, Any]:
        return {**super().result_payload_from_task(task, result), "extra": "added"}


class TestInvokeHook:
    def test_invoke_is_the_inherited_template(self) -> None:
        assert "invoke" not in Agent.__dict__
        assert "async_invoke" not in Agent.__dict__
        assert Agent.invoke is AtomicInvokable.invoke
        assert Agent.result_cls is AgentResult

    def test_run_id_is_none_when_not_recording(self) -> None:
        agent = make_agent(record_enabled=False)

        result = agent.invoke(_INPUTS)

        assert isinstance(result, AgentResult)
        assert result.run_id is None
        assert agent.get_conversation().records == []

    def test_run_id_matches_the_stored_record_when_recording(self) -> None:
        agent = make_agent(record_enabled=True)

        result = agent.invoke(_INPUTS)

        assert result.run_id
        assert agent.get_conversation().records[0].run_id == result.run_id
        assert agent.get_conversation().get_record(run_id=result.run_id) is agent.get_conversation().records[0]

    def test_async_run_id_matches_the_stored_record(self) -> None:
        agent = make_agent(record_enabled=True)

        result = asyncio.run(agent.async_invoke(_INPUTS))

        assert agent.get_conversation().get_record(run_id=result.run_id).run_id == result.run_id
        assert make_agent(record_enabled=False).invoke(_INPUTS).run_id is None

    def test_result_timing_and_identity_come_from_the_template(self) -> None:
        agent = make_agent()

        result = agent.invoke(_INPUTS)

        assert result.invoker_id == agent.full_name
        assert result.started_at <= result.ended_at
        assert result.elapsed_time >= 0

    def test_failure_before_record_leaves_no_record(self) -> None:
        agent = make_agent(record_enabled=True, post_invoke=_boom_post)

        with pytest.raises(ToolInvocationError, match="post failed"):
            agent.invoke(_INPUTS)
        with pytest.raises(ToolInvocationError, match="post failed"):
            asyncio.run(agent.async_invoke(_INPUTS))

        assert agent.get_conversation().records == []

    def test_result_payload_from_task_is_the_family_override_point(self) -> None:
        agent = make_agent(agent_cls=_ExtraPayloadAgent)

        result = agent.invoke(_INPUTS)
        async_result = asyncio.run(agent.async_invoke(_INPUTS))

        assert isinstance(result, _ExtraAgentResult)
        assert result.extra == "added"
        assert async_result.extra == "added"


class _HookAgent(_EchoAgent):
    """Agent whose default conversations come from an overridden hook."""

    hook_calls = 0

    def _new_conversation(self) -> Conversation:
        type(self).hook_calls += 1
        return Conversation(render_mode="r")


class TestNewConversationHook:
    def test_initial_default_comes_from_the_hook(self) -> None:
        agent = make_agent(agent_cls=_HookAgent)

        assert agent.get_conversation().render_mode == "r"

    def test_clear_memory_rebuilds_through_the_hook(self) -> None:
        agent = make_agent(agent_cls=_HookAgent)
        agent.get_conversation().render_mode = "s"

        agent.clear_memory()

        assert agent.get_conversation().render_mode == "r"

    def test_remove_default_rebuilds_through_the_hook(self) -> None:
        agent = make_agent(agent_cls=_HookAgent)
        agent.get_conversation().render_mode = "s"

        agent.remove_conversation("default")

        assert agent.get_conversation().render_mode == "r"

    def test_imported_hand_built_conversation_ignores_the_hook(self) -> None:
        agent = make_agent(agent_cls=_HookAgent)
        built = Conversation()

        agent.import_conversation(built, name="a")

        assert agent.get_conversation("a") is built
        assert built.render_mode == "s"
        assert agent.get_conversation().render_mode == "r"

    def test_base_hook_returns_a_new_default_conversation_each_call(self) -> None:
        agent = make_agent()

        first = agent._new_conversation()
        second = agent._new_conversation()

        assert first is not second
        assert first == Conversation()
        assert first.render_mode == "s"

    def test_removing_a_non_default_conversation_does_not_use_the_hook(self) -> None:
        agent = make_agent(agent_cls=_HookAgent)
        imported = Conversation()
        agent.import_conversation(imported, name="x")
        before = _HookAgent.hook_calls

        popped = agent.remove_conversation("x")

        assert popped is imported
        assert _HookAgent.hook_calls == before
        assert "x" not in agent.conversation_names


class TestConstructorRule:
    """Stage 4 Pass 3: the agent constructor order, binding defaults and stage names."""

    def _bare(self, **kwargs: Any) -> _EchoAgent:
        return _EchoAgent(
            name="rule_agent",
            description="Rule test agent.",
            llm_engine=FakeLLMEngine(response_fn=echo_latest_user()),
            **kwargs,
        )

    def test_parameter_order_is_the_agreed_rule(self) -> None:
        sig = inspect.signature(Agent.__init__)

        assert list(sig.parameters)[1:] == [
            "name", "description", "llm_engine",
            "pre_invoke", "post_invoke",
            "inputs_to_context", "response_to_context", "response_to_post",
            "use_runtime_context",
            "record_enabled", "records_window",
        ]
        assert all(
            p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            for p in list(sig.parameters.values())[1:]
        )
        assert sig.parameters["record_enabled"].default is True

    @pytest.mark.parametrize(
        "knob", ["inputs_to_context", "response_to_context", "response_to_post"]
    )
    def test_binding_knobs_default_to_empty_tuple_and_expose_empty_dict(self, knob: str) -> None:
        assert inspect.signature(Agent.__init__).parameters[knob].default == ()
        assert getattr(self._bare(), knob) == {}
        assert self._bare().to_dict()[knob] == {}

    @pytest.mark.parametrize(
        "knob", ["inputs_to_context", "response_to_context", "response_to_post"]
    )
    def test_none_binding_is_rejected(self, knob: str) -> None:
        with pytest.raises(AgentError, match=f"{knob} must not be None"):
            self._bare(**{knob: None})

    def test_callable_stages_are_named_after_the_agent(self) -> None:
        agent = self._bare(pre_invoke=build_prompt, post_invoke=package_response)

        assert agent.pre_invoke.name == "rule_agent_pre_invoke"
        assert agent.post_invoke.name == "rule_agent_post_invoke"

    def test_invokable_stage_keeps_its_own_name(self) -> None:
        from atomic_agentic.adapters import to_tool

        pre = to_tool(build_prompt, name="my_pre")

        assert self._bare(pre_invoke=pre).pre_invoke.name == "my_pre"

    def test_no_post_stage_return_type_is_any(self) -> None:
        assert self._bare().return_type == ("Any",)

COMP = "\u0c15\u0c48"
DEC = "\u0c15\u0c46\u0c56"


class TestConversationNameUnicode:
    def test_decomposed_name_is_stored_composed(self) -> None:
        target = make_agent()
        target.import_conversation(Conversation(), name=DEC)
        assert target.conversation_names == ["default", COMP]

    def test_two_spellings_collide(self) -> None:
        target = make_agent()
        target.import_conversation(Conversation(), name=COMP)
        with pytest.raises(ValueError, match="already exists"):
            target.import_conversation(Conversation(), name=DEC)

    def test_keyword_name_raises(self) -> None:
        target = make_agent()
        with pytest.raises(ValueError, match="conversation name .*'class'"):
            target.import_conversation(Conversation(), name="class")
