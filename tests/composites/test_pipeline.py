from __future__ import annotations

import asyncio
from typing import Any

import pytest

from atomic_agentic.adapters import to_tool
from atomic_agentic.composites import Pipeline
from atomic_agentic.invokables.atomic_invokable import AtomicInvokable
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.models.parameters import Param
from atomic_agentic.models.results import AtomicResult
from atomic_agentic import Tool


def add_one(value: int) -> dict[str, int]:
    """Add one and report it as first."""
    return {"first": value + 1}


def double(first: int) -> dict[str, int]:
    """Double first and report it as second."""
    return {"second": first * 2}


def label(second: int) -> str:
    """Render second as text."""
    return f"value={second}"


def add_bonus(value: int, bonus: int = 0) -> int:
    """Add bonus to value."""
    return value + bonus


def triple(value: int) -> int:
    """Return value times three (a non-mapping)."""
    return value * 3


def pair(value: int) -> tuple[int, int]:
    """Return value and value plus one."""
    return (value, value + 1)


def make_ab(value: int) -> dict[str, int]:
    """Return a two-key mapping."""
    return {"a": value, "b": value + 1}


def take_a(a: int) -> int:
    """Return a."""
    return a


def add_xy(x: int, y: int) -> int:
    """Return x plus y."""
    return x + y


def make_text(value: int) -> str:
    """Return text."""
    return f"v{value}"


def add_first_and_tripled(first: int, tripled: int) -> int:
    """Return first plus tripled."""
    return first + tripled


def add_value_and_second(value: int, second: int) -> int:
    """Return value plus second."""
    return value + second


def collect_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Return the keyword payload."""
    return dict(kwargs)


def add_to_n(n: int) -> dict[str, int]:
    """Increment n."""
    return {"n": n + 1}


COMP = "కై"
DEC = "కై"


def make_tool(function: Any, name: str) -> Tool:
    return Tool(function=function, name=name, description=f"Test tool {name}.")


def build(steps: list[Any], name: str = "pipe", **kwargs: Any) -> Pipeline:
    return Pipeline(name, "Test pipeline.", steps, **kwargs)


def _receiver() -> Any:
    """A step whose only parameter is the composed spelling ``COMP``."""
    namespace: dict[str, Any] = {}
    exec(
        f"def recv({COMP}):\n"
        '    """Report what the composed parameter received."""\n'
        f"    return {COMP}\n",
        namespace,
    )
    return namespace["recv"]


class TestConstruction:
    def test_rejects_non_list_steps(self) -> None:
        with pytest.raises(TypeError, match="non-empty list"):
            build((add_one,))  # type: ignore[arg-type]

    def test_rejects_empty_steps(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            build([])

    def test_rejects_tuple_entry(self) -> None:
        with pytest.raises(TypeError, match="expected a callable"):
            build([(add_one, "k")])

    @pytest.mark.parametrize("entry", [42, None, object()])
    def test_rejects_unsupported_entry(self, entry: Any) -> None:
        with pytest.raises(TypeError, match="expected a callable"):
            build([entry])

    def test_rejects_bad_state_map_type(self) -> None:
        with pytest.raises(TypeError):
            build([add_one, double], state_maps={0: 5})  # type: ignore[dict-item]

    def test_rejects_non_dict_state_maps(self) -> None:
        with pytest.raises(TypeError, match="dict"):
            build([add_one, double], state_maps=[(0, "k")])  # type: ignore[arg-type]

    def test_rejects_none_state_map_value(self) -> None:
        with pytest.raises(TypeError, match="None"):
            build([add_one, double], state_maps={0: None})  # type: ignore[dict-item]

    def test_rejects_duplicate_destinations(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            build([make_ab, add_xy], state_maps={0: {"a": "x", "b": "x"}})

    def test_duplicate_instance_and_single_step_are_legal(self) -> None:
        step = make_tool(triple, "triple_step")
        pipe = build([step, step], state_maps={0: "value"})
        assert pipe.steps[0] is pipe.steps[1]
        single = build([step])
        assert len(single.steps) == 1

    @pytest.mark.parametrize("key", [1, -1])
    def test_last_step_state_map_is_rejected(self, key: int) -> None:
        with pytest.raises(ValueError, match="last step"):
            build([add_one, (make_ab)], state_maps={key: ["a"]})

    def test_single_step_pipeline_takes_no_state_map(self) -> None:
        with pytest.raises(ValueError, match="last step"):
            build([add_one], state_maps={0: "k"})

    @pytest.mark.parametrize("key", [3, -4])
    def test_out_of_range_key_raises(self, key: int) -> None:
        with pytest.raises(ValueError, match="out of range"):
            build([add_one, double, label], state_maps={key: "k"})

    @pytest.mark.parametrize("key", [True, "0", 1.0, None])
    def test_non_int_key_raises(self, key: Any) -> None:
        with pytest.raises(TypeError, match="int"):
            build([add_one, double, label], state_maps={key: "k"})

    def test_two_keys_for_one_step_raise(self) -> None:
        with pytest.raises(ValueError, match="two keys"):
            build([add_one, double, label], state_maps={0: "k", -3: "j"})

    def test_empty_intermediate_state_map_is_allowed(self) -> None:
        pipe = build([add_one, triple], state_maps={0: {}})
        assert pipe.to_config()["state_maps"] == [[0, []]]

    def test_negative_index_resolves_from_the_end(self) -> None:
        pipe = build([make_ab, take_a, triple], state_maps={-3: ["a"]})
        assert pipe.to_config()["state_maps"] == [[0, [["a", "a"]]]]

    def test_rejects_invalid_name(self) -> None:
        with pytest.raises(ValueError):
            Pipeline("bad name", "Test pipeline.", [add_one])


class TestCoercion:
    def test_bare_str_step_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="expected a callable"):
            build(["Hello {who}"], name="p")

    def test_prompt_template_step_is_kept(self) -> None:
        template = PromptTemplate(template="Hello {who}", name="hello", description="d")
        pipe = build([template], name="p")
        assert pipe.steps[0] is template
        assert pipe.invoke({"who": "AA"}).result == "Hello AA"

    def test_callable_step_becomes_named_tool(self) -> None:
        pipe = build([add_one, double], name="p")
        step = pipe.steps[1]
        assert isinstance(step, Tool)
        assert step.name == "p_1"
        assert step.description.startswith("Step 1 of pipeline p")

    def test_invokable_step_kept_as_is(self) -> None:
        tool = make_tool(add_one, "mine")
        pipe = build([tool])
        assert pipe.steps[0] is tool


class TestSteps:
    def test_steps_is_tuple_of_invokables(self) -> None:
        pipe = build([add_one, double])
        assert isinstance(pipe.steps, tuple)
        assert all(isinstance(s, AtomicInvokable) for s in pipe.steps)


class TestSchema:
    def test_parameters_come_from_step_zero_regardless_of_state_map(self) -> None:
        first = make_tool(add_one, "first")
        bare = build([first, double])
        mapped = build([first, double], state_maps={0: "first"})
        assert bare.parameters == first.parameters
        assert mapped.parameters == first.parameters
        assert not bare.has_varkwargs

    def test_return_type_is_last_steps_whatever_the_state_maps(self) -> None:
        last = make_tool(label, "last")
        assert build([add_one, double, last]).return_type == last.return_type
        mapped = build([add_one, double, last], state_maps={0: ["first"], 1: "second"})
        assert mapped.return_type == last.return_type

    def test_explicit_parameters_forward_undeclared_inputs(self) -> None:
        extra = [
            Param(name="value", index=0, kind=Param.KEYWORD_ONLY, type=("Any",)),
            Param(name="bonus", index=1, kind=Param.KEYWORD_ONLY, type=("Any",)),
        ]
        pipe = build([triple, add_bonus], state_maps={0: "value"}, parameters=extra)
        assert pipe.parameters == extra
        assert pipe.invoke({"value": 2, "bonus": 10}).result == 16

    def test_undeclared_inputs_are_dropped_without_parameters(self) -> None:
        pipe = build([triple, add_bonus], state_maps={0: "value"})
        assert pipe.invoke({"value": 2, "bonus": 10}).result == 6


class TestState:
    def test_bare_mapping_merges_into_state(self) -> None:
        pipe = build([add_one, double, label])
        assert pipe.invoke({"value": 1}).result == "value=4"

    def test_bare_non_mapping_intermediate_raises(self) -> None:
        pipe = build([triple, triple])
        with pytest.raises(TypeError, match="unbound"):
            pipe.invoke({"value": 1})

    def test_mapped_intermediate_stores_its_keys(self) -> None:
        pipe = build([triple, add_one], state_maps={0: "value"})
        assert pipe.invoke({"value": 2}).result == {"first": 7}

    def test_list_state_map_filters(self) -> None:
        pipe = build([make_ab, take_a], state_maps={0: ["a"]})
        assert pipe.invoke({"value": 5}).result == 5

    def test_dict_state_map_renames(self) -> None:
        pipe = build([make_ab, triple], state_maps={0: {"a": "value"}})
        assert pipe.invoke({"value": 5}).result == 15

    def test_int_selectors_unpack_tuple(self) -> None:
        pipe = build([pair, add_xy], state_maps={0: {0: "x", 1: "y"}})
        assert pipe.invoke({"value": 4}).result == 9

    def test_missing_intermediate_selector_is_skipped(self) -> None:
        pipe = build([make_ab, take_a], state_maps={0: {"a": "a", "zzz": "z"}})
        assert pipe.invoke({"value": 2}).result == 2

    def test_later_step_reads_non_adjacent_key(self) -> None:
        # step 2 reads "first" (step 0) and "tripled" (step 1), skipping adjacency
        pipe = build([add_one, triple, add_first_and_tripled], state_maps={1: "tripled"})
        assert pipe.invoke({"value": 1}).result == 2 + 3

    def test_step_zero_inputs_stay_visible(self) -> None:
        pipe = build([add_one, double, add_value_and_second])
        assert pipe.invoke({"value": 1}).result == 1 + 4

    def test_str_state_map_does_not_cover_next_steps_parameters(self) -> None:
        pipe = build([make_ab, add_xy], state_maps={0: "blob"})
        with pytest.raises(TypeError):
            pipe.invoke({"value": 1})

    def test_extra_inputs_reach_kwargs_step_zero(self) -> None:
        pipe = build([collect_kwargs])
        assert pipe.invoke({"p": 1, "q": 2}).result == {"p": 1, "q": 2}

    def test_decomposed_destination_feeds_a_composed_parameter(self) -> None:
        pipe = build([make_ab, _receiver()], state_maps={0: {"a": DEC}})
        assert pipe.invoke({"value": 2}).result == 2


class TestReturn:
    def test_last_step_returns_raw_response_of_any_type(self) -> None:
        assert build([triple]).invoke({"value": 2}).result == 6
        assert build([make_text]).invoke({"value": 2}).result == "v2"
        assert build([pair]).invoke({"value": 2}).result == (2, 3)

    def test_last_mapping_is_returned_whole_and_unfiltered(self) -> None:
        assert build([make_ab]).invoke({"value": 2}).result == {"a": 2, "b": 3}

    def test_a_final_callable_reshapes_the_result(self) -> None:
        def pick(a: int) -> dict[str, int]:
            """Keep only a, renamed."""
            return {"x": a}

        pipe = build([make_ab, pick], state_maps={0: ["a"]})
        assert pipe.invoke({"value": 2}).result == {"x": 2}

    def test_result_is_plain_atomic_result(self) -> None:
        result = build([add_one]).invoke({"value": 1})
        assert type(result) is AtomicResult
        assert not hasattr(result, "trace")


class TestDepth:
    def test_more_than_fifty_steps_run(self) -> None:
        pipe = build([add_to_n for _ in range(60)])
        # the last step is bare, so the raw response is the last mapping
        assert pipe.invoke({"n": 0}).result == {"n": 60}

    def test_single_step_is_valid(self) -> None:
        assert build([add_one]).invoke({"value": 1}).result == {"first": 2}

    def test_duplicate_instances_run_twice(self) -> None:
        step = make_tool(add_to_n, "bump")
        assert build([step, step]).invoke({"n": 0}).result == {"n": 2}


class TestAsync:
    def test_async_mirrors_sync(self) -> None:
        pipe = build([pair, add_xy], state_maps={0: {0: "x", 1: "y"}})
        assert asyncio.run(pipe.async_invoke({"value": 4})).result == 9
        assert pipe.invoke({"value": 4}).result == 9

    def test_async_bare_chain(self) -> None:
        pipe = build([add_one, double, label])
        assert asyncio.run(pipe.async_invoke({"value": 1})).result == "value=4"

    def test_async_state_maps(self) -> None:
        pipe = build([triple, add_one], state_maps={0: "value"})
        assert asyncio.run(pipe.async_invoke({"value": 2})).result == {"first": 7}
        pipe = build([triple, triple], state_maps={0: "value"})
        assert asyncio.run(pipe.async_invoke({"value": 2})).result == 18


class TestSerialization:
    def test_to_config_carries_state_maps_as_index_pairs(self) -> None:
        pipe = build([add_one, make_ab, triple], state_maps={1: {"a": "x"}, 0: "k"})
        data = pipe.to_config()
        assert "step_count" not in data
        assert data["state_maps"] == [[0, "k"], [1, [["a", "x"]]]]
        assert data["components"][data["steps"][0]["ref"]]["name"] == "pipe_0"
        assert "return_index" not in data

    def test_to_config_without_state_maps(self) -> None:
        assert build([add_one, double]).to_config()["state_maps"] == []


class TestEntry:
    def test_exact_keys_and_default_parameters(self) -> None:
        data = build([add_one, double]).to_config()

        assert list(data) == [
            "type", "name", "description", "hide_defaults", "steps", "state_maps", "parameters", "components",
        ]
        assert data["parameters"] is None

    def test_overridden_parameters_are_written(self) -> None:
        params = [Param(name="x", index=0, kind=Param.KEYWORD_ONLY, type=("int",))]
        pipe = Pipeline("p", "Test pipeline.", [add_one, double], parameters=params)

        assert pipe.to_config()["parameters"] == [params[0].to_dict()]

    def test_a_shared_step_is_one_component(self) -> None:
        step = to_tool(add_one, name="inc", description="Add one.")
        data = Pipeline("p", "Test pipeline.", [step, step]).to_config()

        assert data["steps"] == [{"ref": "inc"}, {"ref": "inc"}] and list(data["components"]) == ["inc"]

    def test_a_lambda_step_cannot_be_serialized(self) -> None:
        with pytest.raises(ValueError, match="no import path"):
            Pipeline("p", "Test pipeline.", [lambda x: x]).to_config()

    def test_an_int_binding_source_stays_an_int(self) -> None:
        pipe = Pipeline("p", "Test pipeline.", [make_ab, double], state_maps={0: {0: "x"}})

        assert pipe.to_config()["state_maps"] == [[0, [[0, "x"]]]]

    def test_a_binding_source_that_is_not_json_raises(self) -> None:
        pipe = Pipeline("p", "Test pipeline.", [make_ab, double], state_maps={0: {(1, 2): "x"}})

        with pytest.raises(ValueError, match="cannot be written as JSON"):
            pipe.to_config()


class TestSurface:
    def test_export(self) -> None:
        import atomic_agentic.composites as composites

        assert composites.__all__ == ["Graph", "Pipeline", "Router"]
        assert composites.Pipeline is Pipeline
