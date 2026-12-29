"""``CodeActAgent``: surface, think, act, context and async, over a fake engine."""

from __future__ import annotations

import asyncio
import gc
import math
import weakref
from typing import Any

import pytest

from atomic_agentic.agents import CodeActAgent, PlanActAgent
from atomic_agentic.exceptions import (
    RegenerationBudgetError,
    RewriteBudgetError,
    ScriptTimeoutError,
)
from atomic_agentic.models.agents.context import ContextVariable
from atomic_agentic.models.agents.records import CodeActAgentRecord
from atomic_agentic.agents.sandbox import Sandbox
from atomic_agentic.models.results.agents import CodeActAgentResult

from ..fake_engines import FakeLLMEngine

MODES = ("sync", "async")


def price_of(item: str) -> int:
    """Price of an item."""
    return {"coffee": 4, "tea": 3}[item]


def fence(source: str) -> str:
    return f"```python\n{source}\n```"


class RecordingEngine(FakeLLMEngine):
    """Keeps every message list the agent sends."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses)
        self.sent: list[list[dict[str, str]]] = []

    def invoke(self, inputs: Any) -> Any:
        self.sent.append([dict(m) for m in inputs["messages"]])
        return super().invoke(inputs)

    async def async_invoke(self, inputs: Any) -> Any:
        self.sent.append([dict(m) for m in inputs["messages"]])
        return await super().async_invoke(inputs)


class _NoCopy:
    """A defined class whose copy always fails."""

    def __deepcopy__(self, memo):
        raise TypeError("no copies")


def make(*scripts: str, tools: list[Any] | None = None, **kwargs: Any) -> CodeActAgent:
    return CodeActAgent(
        name="coder",
        description="CodeAct agent under test.",
        llm_engine=RecordingEngine([fence(s) for s in scripts]),
        sandbox=[price_of] if tools is None else tools,
        **kwargs,
    )


def run(agent: Any, mode: str, **inputs: Any) -> Any:
    inputs.setdefault("prompt", "go")
    if mode == "sync":
        return agent.invoke(inputs)
    return asyncio.run(agent.async_invoke(inputs))


def held(agent: CodeActAgent) -> dict[str, Any]:
    return {name: v.value for name, v in agent.get_conversation().context.items()}


def remember(agent: CodeActAgent, *variables: ContextVariable) -> None:
    agent.get_conversation().remember_many(list(variables))


class TestSurface:
    def test_is_concrete_with_its_defaults(self) -> None:
        agent = make()

        assert not CodeActAgent.__abstractmethods__
        assert (agent.rewrite_limit, agent.timeout, agent.stdout_hint_limit, agent.trace_tool_calls) == (0, 30, 2000, True)
        assert agent.sandbox.is_codeact is True

    def test_a_statement_sandbox_is_refused_and_a_codeact_one_is_used_as_is(self) -> None:
        with pytest.raises(ValueError, match="is_codeact"):
            make(tools=Sandbox())
        box = Sandbox(is_codeact=True)

        assert make(tools=box).sandbox is box

    @pytest.mark.parametrize(
        ("setting", "value", "error"),
        [
            ("rewrite_limit", -1, ValueError), ("rewrite_limit", 1.0, TypeError),
            ("rewrite_limit", None, TypeError),
            ("timeout", 0, ValueError), ("timeout", -1, ValueError),
            ("timeout", True, TypeError), ("timeout", math.nan, ValueError),
            ("stdout_hint_limit", -1, ValueError), ("stdout_hint_limit", 1.5, TypeError),
            ("trace_tool_calls", 1, TypeError), ("trace_tool_calls", None, TypeError),
        ],
    )
    def test_a_bad_setting_raises_at_construction_and_on_assignment(
        self, setting: str, value: Any, error: type[Exception]
    ) -> None:
        with pytest.raises(error, match=setting):
            make(**{setting: value})
        with pytest.raises(error, match=setting):
            setattr(make(), setting, value)

    def test_to_dict_reports_the_settings(self) -> None:
        snapshot = make(rewrite_limit=2, timeout=None, stdout_hint_limit=None, trace_tool_calls=False).to_dict()

        assert snapshot["rewrite_limit"] == 2 and snapshot["timeout"] is None
        assert snapshot["stdout_hint_limit"] is None and snapshot["trace_tool_calls"] is False

    @pytest.mark.parametrize("name", ["price_of", "len", "__name__"])
    def test_an_unusable_context_name_raises_before_any_model_call(self, name: str) -> None:
        agent = make("__result__ = 1", context_map={"prompt": name})

        with pytest.raises(ValueError):
            agent.invoke({"prompt": "go"})
        assert agent.llm_engine.sent == []


class TestThink:
    def test_the_system_message_carries_the_codeact_sandbox(self) -> None:
        agent = make("__result__ = 1", instructions="Be brief.")

        agent.invoke({"prompt": "go"})

        system = agent.llm_engine.sent[0][0]["content"]
        assert "functions and classes you define" in system and "price_of" in system
        assert "Exception classes" in system and "Be brief." in system

    @pytest.mark.parametrize("mode", MODES)
    def test_a_script_nested_too_deeply_is_rejected_and_regenerated(self, mode: str) -> None:
        agent = make("__result__ = " + "+".join(["1"] * 1500), "__result__ = 2")

        result = run(agent, mode)

        assert result.result == 2 and result.regenerations_used == 1
        assert "nested too deeply" in agent.llm_engine.sent[1][-1]["content"]

    @pytest.mark.parametrize("mode", MODES)
    def test_a_rejected_draft_is_explained_and_regenerated(self, mode: str) -> None:
        agent = make("import os", "__result__ = 2")

        result = run(agent, mode)

        assert result.result == 2 and result.regenerations_used == 1
        assert "line 1: Import syntax is not available." in agent.llm_engine.sent[1][-1]["content"]

    def test_the_regeneration_budget_raises(self) -> None:
        agent = make("import os", "import os", regeneration_limit=1)

        with pytest.raises(RegenerationBudgetError, match="failed after 1 regeneration") as caught:
            agent.invoke({"prompt": "go"})

        assert caught.value.limit == 1

    def test_exhaustion_in_a_rewrite_round_raises_the_regeneration_budget_error(self) -> None:
        agent = make("price_of('muffin')", "import os", rewrite_limit=1, regeneration_limit=0)

        with pytest.raises(RegenerationBudgetError, match="Last feedback:") as caught:
            agent.invoke({"prompt": "go"})

        assert "# FAILED SCRIPT" not in str(caught.value)


class TestVet:
    def test_issues_from_the_sandbox_are_the_draft_feedback_and_other_errors_propagate(self, monkeypatch) -> None:
        agent = make("__result__ = 1", "__result__ = 1", regeneration_limit=0)
        task = agent.create_task({"prompt": "go"})
        monkeypatch.setattr(agent.sandbox, "vet", lambda *a, **k: ["line 1: rejected"])
        with pytest.raises(RegenerationBudgetError, match="Last feedback: line 1: rejected"):
            agent._draft(task)
        monkeypatch.setattr(agent.sandbox, "vet", lambda *a, **k: (_ for _ in ()).throw(TypeError("bug")))
        with pytest.raises(TypeError, match="bug"):
            agent._draft(task)


class TestAct:
    @pytest.mark.parametrize("mode", MODES)
    def test_the_answer_is_dunder_result(self, mode: str) -> None:
        result = run(make("__result__ = price_of('coffee') + price_of('tea')"), mode)

        assert isinstance(result, CodeActAgentResult)
        assert result.result == 7 and result.rewrites_used == 0
        assert result.usage_report.total_dispatched == 2

    def test_a_returned_function_calling_a_tool_later_records_nothing(self) -> None:
        agent = make("price_of('tea')\ndef f():\n    return price_of('coffee')\n__result__ = f")

        result = agent.invoke({"prompt": "go"})
        for _ in range(50):
            assert result.result() == 4

        attempt = agent.get_conversation().records[-1].attempts[-1]
        assert [c.tool for c in attempt.calls] == ["price_of"] and result.usage_report.total_dispatched == 1

    def test_an_unset_result_is_none(self) -> None:
        assert make("x = 1").invoke({"prompt": "go"}).result is None

    def test_a_script_that_mutates_a_variable_and_fails_leaves_the_context_unchanged(self) -> None:
        agent = make("items.append(2)\nraise ValueError('boom')", "__result__ = items", context_map=["items"], rewrite_limit=1)
        remember(agent, ContextVariable(name="items", value=[1]))

        result = agent.invoke({"prompt": "go"})

        assert result.result == [1] and result.rewrites_used == 1

    def test_a_failed_attempt_returns_its_variables_and_the_next_one_starts_clean(self) -> None:
        agent = make("x = 1\nraise ValueError('boom')", "__result__ = 2", rewrite_limit=1)
        returned: list[dict[str, Any]] = []
        original = agent.sandbox.run

        def spy(*args: Any, **kwargs: Any) -> Any:
            namespace, attempt = original(*args, **kwargs)
            returned.append(namespace)
            return namespace, attempt

        agent.sandbox.run = spy  # type: ignore[method-assign]
        agent.invoke({"prompt": "go"})

        assert returned[0] == {"x": 1} and returned[1] == {"__result__": 2}

    @pytest.mark.parametrize("mode", MODES)
    def test_a_rewrite_sees_the_failure_and_succeeds(self, mode: str) -> None:
        agent = make("print('hi')\nprice_of('muffin')", "__result__ = 1", rewrite_limit=1)

        result = run(agent, mode)

        assert result.result == 1 and result.rewrites_used == 1
        assert result.usage_report.total_failed == 1
        rewrite = agent.llm_engine.sent[1]
        assert [m["role"] for m in rewrite] == ["system", "user", "assistant", "user"]
        assert "# TRACEBACK" in rewrite[2]["content"] and "hi" in rewrite[2]["content"]
        assert "do not blindly repeat" in rewrite[3]["content"]

    @pytest.mark.parametrize("mode", MODES)
    def test_spent_rewrites_raise_chained_and_record_nothing(self, mode: str) -> None:
        agent = make("price_of('muffin')")

        with pytest.raises(RewriteBudgetError, match=r"failed after 0 rewrite\(s\)") as caught:
            run(agent, mode)

        assert caught.value.limit == 0
        assert caught.value.__cause__ is not None
        assert len(agent.get_conversation().records) == 0

    def test_a_timeout_fails_the_run(self) -> None:
        with pytest.raises(RewriteBudgetError) as caught:
            make("while True:\n    pass", timeout=0.2).invoke({"prompt": "go"})

        assert isinstance(caught.value.__cause__, ScriptTimeoutError)

    def test_the_record_keeps_every_attempt(self) -> None:
        agent = make("price_of('muffin')", "__result__ = price_of('tea')", rewrite_limit=1)

        agent.invoke({"prompt": "go"})

        record = agent.get_conversation().records[-1]
        assert isinstance(record, CodeActAgentRecord)
        assert [a.status for a in record.attempts] == ["failed", "done"]
        assert record.attempts[0].source == "price_of('muffin')"
        assert len(record.attempts[1].calls) == 1
        record.to_dict()

    def test_without_tracing_there_is_no_report(self) -> None:
        agent = make("__result__ = price_of('tea')", trace_tool_calls=False)

        result = agent.invoke({"prompt": "go"})

        assert result.usage_report is None
        assert agent.get_conversation().records[-1].attempts[0].calls == ()

    @pytest.mark.parametrize("traced", [False, True])
    def test_a_failed_run_releases_its_values_unless_traced(self, traced: bool) -> None:
        class Big:
            pass

        seen: list[weakref.ref] = []

        def make_big() -> object:
            """Build a big value."""
            big = Big()
            seen.append(weakref.ref(big))
            return big

        script = "g = make_big()\ndef f():\n    local = make_big()\n    raise Exception()\nf()"
        agent = make(script, "__result__ = 1", tools=[make_big], rewrite_limit=1, trace_tool_calls=traced)

        agent.invoke({"prompt": "go"})
        gc.collect()

        assert [r() is None for r in seen] == [not traced] * 2


class TestContext:
    @pytest.mark.parametrize("mode", MODES)
    def test_held_names_are_updated_and_readonly_ones_are_not(self, mode: str) -> None:
        agent = make(
            "basket.append('tea')\nfrozen.append(1)\nscratch = 1\n__result__ = len(basket)",
            context_map=["basket", "frozen"],
        )
        remember(
            agent,
            ContextVariable(name="basket", value=["coffee"]),
            ContextVariable(name="frozen", value=[], readonly=True),
        )

        assert run(agent, mode).result == 2

        assert held(agent) == {"basket": ["coffee", "tea"], "frozen": []}

    def test_a_saved_class_instance_is_a_copy_of_the_namespaces(self) -> None:
        script = "class Box:\n    pass\nbox = Box()\nbox.items = [1]\n__result__ = box"
        agent = make(script, tools=Sandbox([price_of], is_codeact=True, instance_level="remember"), context_map=["box"])
        remember(agent, ContextVariable(name="box", value=0))

        result = agent.invoke({"prompt": "go"}).result

        saved = held(agent)["box"]
        assert type(saved).__name__ == "Box" and saved is not result
        assert saved.items == [1] and saved.items is not result.items

    def test_two_saved_names_on_one_object_stay_one_object(self) -> None:
        agent = make("a = [1]\nb = a\n__result__ = None")
        remember(agent, ContextVariable(name="a", value=0), ContextVariable(name="b", value=0))

        agent.invoke({"prompt": "go"})

        assert held(agent)["a"] is held(agent)["b"]

    def test_a_failed_run_changes_nothing(self) -> None:
        agent = make("basket.append('tea')\nraise Exception()", "__result__ = basket", rewrite_limit=1)
        remember(agent, ContextVariable(name="basket", value=["coffee"]))

        assert agent.invoke({"prompt": "go"}).result == ["coffee"]

    def test_sandbox_names_and_non_data_are_not_written(self) -> None:
        names = ("gen", "helper", "kept")
        script = "gen = (i for i in [1])\ndef helper():\n    pass\nx: int = 1\nkept = 3"
        agent = make(script)
        task = agent.create_task({"prompt": "go"})
        task = agent.pre_process(agent.summarize(task))

        agent.act(agent.think(task))

        assert [n for n in names if n in task.context] == ["kept"]
        assert "x" in task.context

    def test_a_script_that_binds_a_sandbox_name_is_refused_at_vet_and_nothing_is_written(self) -> None:
        agent = make("len = 1\nprice_of = 2\nkept = 3", "kept = 3\n__result__ = kept", rewrite_limit=1)

        assert agent.invoke({"prompt": "go"}).result == 3

        first = agent.get_conversation().records[-1].attempts[0]
        assert "cannot assign to 'len': it is a builtin" in str(first.error)
        assert "cannot assign to 'price_of': it is a registered tool" in str(first.error)

    def test_script_functions_classes_and_imports_are_not_written(self) -> None:
        box = Sandbox([price_of], is_codeact=True)
        box.add_import("import math")
        agent = make(
            "def helper():\n    return 1\nclass K:\n    pass\nkept = math.sqrt(4)\n__result__ = helper()",
            tools=box, context_map=["kept", "helper", "K", "math"],
        )
        task = agent.create_task({"prompt": "go"})
        task = agent.pre_process(agent.summarize(task))

        agent.act(agent.think(task))

        assert [n for n in ("helper", "K", "math", "kept") if n in task.context] == ["kept"]
        assert task.generated_response == 1

    def test_instances_of_script_classes_are_written(self) -> None:
        agent = make(
            "class A:\n    pass\nitem = A()",
            tools=Sandbox([price_of], is_codeact=True, instance_level="remember"), context_map=["item"],
        )
        remember(agent, ContextVariable(name="item", value=None))

        agent.invoke({"prompt": "go"})

        assert type(held(agent)["item"]).__name__ == "A"

    def test_forget_fails_the_attempt_and_the_rewrite_saves_plain_data(self) -> None:
        agent = make(
            "class A:\n    pass\nitem = A()\n__result__ = item",
            "__result__ = 7",
            rewrite_limit=1,
        )

        result = agent.invoke({"prompt": "go"})

        assert result.result == 7
        first = agent.get_conversation().records[-1].attempts[0]
        assert type(first.error).__name__ == "ScriptContainmentError"
        assert "instance_level='forget'" in str(first.error)

    def test_a_retained_instance_is_usable_in_a_later_invoke(self) -> None:
        first = (
            "class Cart:\n    def __init__(self, items):\n        self.items = items\n"
            "    def total(self):\n        return sum([price_of(i) for i in self.items])\n"
            "cart = Cart(['tea', 'tea'])"
        )
        agent = make(
            first, "__result__ = cart.total()",
            tools=Sandbox([price_of], is_codeact=True, instance_level="retain"), context_map=["cart"],
        )
        remember(agent, ContextVariable(name="cart", value=None))
        agent.invoke({"prompt": "go"})

        assert agent.invoke({"prompt": "go"}).result == 6

    def test_a_class_a_script_defines_is_not_saved(self) -> None:
        agent = make(
            "class Kind:\n    pass\ndef helper():\n    return 1\nkept = [1]\nhelper_class = Kind",
            context_map=["kept", "helper_class", "helper"],
        )
        remember(agent, *(ContextVariable(name=n, value=None) for n in ("kept", "helper_class", "helper")))

        agent.invoke({"prompt": "go"})

        held_now = held(agent)
        assert held_now["kept"] == [1] and held_now["helper_class"] is None and held_now["helper"] is None

    def test_a_variable_that_cannot_be_copied_is_skipped_with_a_warning(self, caplog) -> None:
        sandbox = Sandbox([price_of], is_codeact=True)
        sandbox.define(_NoCopy)
        agent = make("kept = [1]\nbad = _NoCopy()", tools=sandbox, context_map=["kept", "bad"])
        remember(agent, ContextVariable(name="kept", value=None), ContextVariable(name="bad", value=None))

        with caplog.at_level("WARNING"):
            agent.invoke({"prompt": "go"})

        assert held(agent) == {"kept": [1], "bad": None}
        assert "variable 'bad' was not saved" in caplog.text

    @pytest.mark.parametrize("mode", MODES)
    def test_a_function_answer_is_returned_but_never_enters_context(self, mode: str) -> None:
        agent = make("def f():\n    return price_of('tea')\n__result__ = f", "__result__ = 'next'")

        assert run(agent, mode).result() == 3
        assert run(agent, mode).result == "next"

        second = agent.llm_engine.sent[1]
        assert not any("task_result_0" in m["content"] for m in second[1:])

    def test_a_statement_agent_continues_a_conversation_with_a_function_answer(self) -> None:
        coder = make("__result__ = len")
        coder.invoke({"prompt": "go"})
        planner = PlanActAgent(name="p", description="d", llm_engine=FakeLLMEngine(["```python\n__result__ = 1\n```"]))
        planner.import_conversation(coder.get_conversation(), name="shared")
        planner.switch_conversation("shared")

        assert planner.invoke({"prompt": "go"}).result == 1

    def test_a_declared_response_variable_that_is_a_function_is_not_saved(self) -> None:
        agent = make("kept = len\n__result__ = 1", context_map=["kept"])

        agent.invoke({"prompt": "go"})

        assert "kept" not in agent.get_conversation().context


class TestExceptionsAndClassDunders:
    @pytest.mark.parametrize("mode", MODES)
    def test_a_script_raises_catches_and_reads_a_standard_exception(self, mode: str) -> None:
        script = """
try:
    raise ValueError("bad", 3)
except ValueError as e:
    __result__ = e.args
"""
        assert run(make(script), mode).result == ("bad", 3)

    @pytest.mark.parametrize("mode", MODES)
    def test_a_script_class_defines_dunders(self, mode: str) -> None:
        script = """
class Code:
    def __init__(self, code):
        self.code = code
    def __str__(self):
        return "code " + str(self.code)
    def __eq__(self, other):
        return self.code == other.code

try:
    raise ValueError(Code(7).code)
except ValueError as e:
    __result__ = (e.args[0], str(Code(7)), Code(1) == Code(1))
"""
        assert run(make(script), mode).result == (7, "code 7", True)

    @pytest.mark.parametrize("mode", MODES)
    def test_an_exception_class_in_a_script_is_rejected_as_feedback(self, mode: str) -> None:
        agent = make("class AppError(ValueError):\n    pass", "__result__ = 2")

        result = run(agent, mode)

        assert result.result == 2 and result.regenerations_used == 1
        assert "a base of class 'AppError' that is an exception class" in agent.llm_engine.sent[1][-1]["content"]

    @pytest.mark.parametrize("mode", MODES)
    def test_except_star_catches_an_exception_group(self, mode: str) -> None:
        script = """
try:
    raise ExceptionGroup("g", [ValueError(1), KeyError(2)])
except* ValueError as g:
    __result__ = len(g.exceptions)
except* KeyError:
    pass
"""
        assert run(make(script), mode).result == 1

    def test_the_os_error_family_needs_the_file_level(self) -> None:
        script = """
try:
    raise FileNotFoundError(2, "gone")
except OSError as e:
    __result__ = e.errno
"""
        with pytest.raises(RegenerationBudgetError, match="FileNotFoundError"):
            run(make(script, regeneration_limit=0), "sync")
        agent = make(script, tools=Sandbox(is_codeact=True, builtin_level="file"))

        assert run(agent, "sync").result == 2

    @pytest.mark.parametrize("script", ["raise SystemExit()", "x = BaseException", "x = KeyboardInterrupt"])
    def test_a_base_exception_only_class_is_refused_at_vet(self, script: str) -> None:
        agent = make(script, "__result__ = 1")

        assert run(agent, "sync").regenerations_used == 1
        assert "not in the currently available sandbox" in agent.llm_engine.sent[1][-1]["content"]

    def test_a_class_with_an_implicit_hook_is_rejected_and_explained(self) -> None:
        script = """
class A:
    def __del__(self):
        pass
"""
        agent = make(script, "__result__ = 1")

        assert run(agent, "sync").regenerations_used == 1
        assert "defining '__del__' in a class" in agent.llm_engine.sent[1][-1]["content"]


class TestImports:
    @pytest.mark.parametrize("mode", MODES)
    def test_a_registered_import_gives_a_facade_and_trusted_classes_with_no_allow(self, mode: str) -> None:
        box = Sandbox([price_of], is_codeact=True)
        box.add_import("import math\nfrom datetime import datetime, timedelta")
        script = (
            "when = datetime(2026, 1, 31) + timedelta(days=1)\n"
            "__result__ = (math.sqrt(16), when.isoformat(), timedelta(hours=1).total_seconds())"
        )

        result = run(make(script, tools=box), mode)

        assert result.result == (4.0, "2026-02-01T00:00:00", 3600.0) and result.rewrites_used == 0

    def test_a_name_outside_a_modules_bucket_is_explained_as_feedback(self) -> None:
        box = Sandbox([price_of], is_codeact=True)
        box.add_import("import random")
        agent = make("x = random._os", "__result__ = random.choice([2])", tools=box)

        assert run(agent, "sync").regenerations_used == 1
        assert "attribute '_os'" in agent.llm_engine.sent[1][-1]["content"]

    def test_the_written_import_of_a_registered_name_is_dropped_and_another_is_explained(self) -> None:
        box = Sandbox([price_of], is_codeact=True)
        box.add_import("from math import floor")
        agent = make("from math import floor\nimport os\n__result__ = floor(2.5)", "from math import floor\n__result__ = floor(2.5)", tools=box)

        assert run(agent, "sync").result == 2
        assert "Already imported: floor" in agent.llm_engine.sent[1][-1]["content"]
