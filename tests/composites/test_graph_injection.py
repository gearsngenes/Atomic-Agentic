from __future__ import annotations

from typing import Any

import pytest

from atomic_agentic.composites import Graph
from atomic_agentic.invokables.prompt_template import PromptTemplate
from atomic_agentic.adapters import to_tool
from atomic_agentic.exceptions import ToolDefinitionError


def inv(fn: Any, name: str = "n") -> Any:
    """Wrap a callable as an invokable."""
    return to_tool(fn, name=name, description=f"{name} test node")


def echo(**kwargs: Any) -> dict[str, Any]:
    """Echo the keyword arguments."""
    return dict(kwargs)


def put_one(**kwargs: Any) -> int:
    """Return one."""
    return 1


def put_two(**kwargs: Any) -> int:
    """Return two."""
    return 2


def work(**state: Any) -> dict[str, int]:
    """Count how many times the body ran."""
    return {"work": state.get("work", 0) + 1}


def make(**state: Any) -> dict[str, int]:
    """Produce the next draft."""
    return {"draft": state.get("draft", 0) + 1}


def review(draft: int) -> str:
    """Approve the third draft."""
    return "approved" if draft >= 3 else "revise"


def base(**kwargs: Any) -> Graph:
    """a -> b, start a."""
    return Graph("g", "d", {"a": echo, "b": echo}, [("a", "b")], "a", **kwargs)


def snap(graph: Graph) -> tuple[Any, ...]:
    return (dict(graph.nodes), list(graph.nodes), graph.start, graph.collision_handling_order)


class TestEmptyGraph:
    def test_running_an_empty_graph_raises(self) -> None:
        with pytest.raises(RuntimeError, match="set_start"):
            Graph("g", "d").invoke({})

    def test_running_nodes_without_a_start_raises(self) -> None:
        with pytest.raises(RuntimeError, match="set_start"):
            Graph("g", "d", {"a": echo}).invoke({})

    def test_build_then_set_start_then_run(self) -> None:
        graph = Graph("g", "d", returns="work")
        graph.add_nodes({"w0": work, "w1": work})
        graph.add_edges([("w0", "w1")])
        with pytest.raises(RuntimeError, match="set_start"):
            graph.invoke({})
        graph.set_start("w0")
        assert graph.invoke({}).result == 2


class TestAddingNodesAndEdgesTogether:
    def test_every_entry_form_is_accepted(self) -> None:
        graph = base()
        graph.add_nodes(
            {
                "p": PromptTemplate(template="Hello {who}", name="p", description="d"),
                "q": echo,
                "s": inv(echo, "s"),
            }
        )
        assert list(graph.nodes) == ["a", "b", "p", "q", "s"]

    def test_bad_entry_changes_nothing(self) -> None:
        graph = base()
        before = snap(graph)
        with pytest.raises(ToolDefinitionError):
            graph.add_nodes({"x": echo, "y": 42})
        assert snap(graph) == before

    def test_name_clash_changes_nothing(self) -> None:
        graph = base()
        before = snap(graph)
        with pytest.raises(ValueError, match="already"):
            graph.add_nodes({"x": echo, "a": echo})
        assert snap(graph) == before

    def test_adding_nodes_leaves_start_and_order_alone(self) -> None:
        graph = base(collision_handling_order=["b"])
        graph.add_nodes({"x": echo, "y": echo})
        assert graph.start == ("a",)
        assert graph.collision_handling_order == ("b",)
        assert graph.nodes["a"].outgoing == ("b",)
        assert graph.nodes["x"].outgoing == () and graph.nodes["y"].outgoing == ()


class TestChains:
    def test_chain_through_state_maps(self) -> None:
        def first(x: int) -> int:
            """Add one."""
            return x + 1

        def second(y: int) -> int:
            """Times ten."""
            return y * 10

        graph = Graph("g", "d", returns="z")
        graph.add_nodes({"first": first, "second": second})
        graph.add_edges([("first", "second")])
        graph.set_state_maps({"first": "y", "second": "z"})
        graph.set_start("first")
        assert graph.invoke({"x": 1}).result == 20

    def test_mid_graph_insertion(self) -> None:
        graph = base()
        graph.remove_edges([("a", "b")])
        graph.add_nodes({"m": echo})
        graph.add_edges([("a", "m"), ("m", "b")])
        assert graph.invoke({}).trace == (("a",), ("m",), ("b",))

    def test_fixed_count_is_an_unrolled_chain(self) -> None:
        step = inv(work, "work")
        graph = Graph("rep", "d")
        graph.add_nodes({f"w{i}": step for i in range(3)})
        graph.add_edges([(f"w{i}", f"w{i + 1}") for i in range(2)])
        graph.set_start("w0")
        result = graph.invoke({})
        assert result.result["work"] == 3
        assert len(result.trace) == 3


class TestLoops:
    @staticmethod
    def _loop(**kwargs: Any) -> Graph:
        def verdict_router(**state: Any) -> str | None:
            """Loop back to make until the verdict is approved."""
            return None if state.get("verdict") == "approved" else "make"

        graph = Graph("g", "d", **kwargs)
        graph.add_nodes({"make": make, "review": review})
        graph.set_state_maps({"review": "verdict"})
        graph.add_edges([("make", "review"), ("review", verdict_router)])
        graph.set_start("make")
        return graph

    def test_router_loop_runs_until_the_condition_matches(self) -> None:
        result = self._loop().invoke({}).result
        assert result["draft"] == 3
        assert result["verdict"] == "approved"

    def test_loop_body_runs_at_least_once(self) -> None:
        def go_router(**state: Any) -> str | None:
            """Stop as soon as go is set."""
            return None if state.get("go") else "work"

        graph = Graph("g", "d", {"work": work}, [("work", go_router)], "work")
        assert graph.invoke({"go": True}).trace == (("work",),)

    def test_never_matching_hits_the_cap(self) -> None:
        def never(**state: Any) -> str:
            """Always loop."""
            return "work"

        graph = Graph("g", "d", {"work": work}, [("work", never)], "work", max_traversal_depth=6)
        with pytest.raises(RuntimeError, match="max_traversal_depth"):
            graph.invoke({})

    def test_loop_exits_to_a_following_node(self) -> None:
        def exit_router(**state: Any) -> str:
            """Publish once approved, else make again."""
            return "publish" if state.get("verdict") == "approved" else "make"

        graph = Graph("g", "d")
        graph.add_nodes({"make": make, "review": review, "publish": echo})
        graph.set_state_maps({"review": "verdict", "publish": "published"})
        graph.add_edges([("make", "review"), ("review", exit_router)])
        graph.set_start("make")
        result = graph.invoke({})
        assert result.trace[-1] == ("publish",)
        assert "published" in result.result

    def test_router_names_do_not_repeat(self) -> None:
        graph = Graph("g", "d", {"one": echo, "two": echo})
        graph.add_edges([("one", lambda **s: None)])
        graph.add_edges([("two", lambda **s: None)])
        assert graph.nodes["one"].routers[0].name != graph.nodes["two"].routers[0].name


class TestParallel:
    def _graph(self, **kwargs: Any) -> Graph:
        graph = Graph("g", "d", {"plan": echo, "join": echo}, [], "plan", **kwargs)
        graph.add_nodes({"b0": put_one, "b1": put_two})
        graph.add_edges([("plan", "b0"), ("plan", "b1"), ("b0", "join"), ("b1", "join")])
        graph.set_state_maps({"b0": "k", "b1": "k"})
        return graph

    def test_edges(self) -> None:
        graph = self._graph()
        assert graph.nodes["plan"].outgoing == ("b0", "b1")
        assert graph.nodes["b0"].outgoing == ("join",)
        assert graph.nodes["b1"].outgoing == ("join",)

    def test_branches_run_together_and_the_join_runs_once(self) -> None:
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        graph = Graph("g", "d", {"plan": echo, "join": add}, [], "plan", returns="j")
        graph.add_nodes({"b0": put_one, "b1": put_two})
        graph.add_edges([("plan", "b0"), ("plan", "b1"), ("b0", "join"), ("b1", "join")])
        graph.set_state_maps({"b0": "a", "b1": "b", "join": "j"})
        result = graph.invoke({})
        assert result.result == 3
        assert result.trace == (("plan",), ("b0", "b1"), ("join",))

    def test_collision_defaults_to_first_declared_and_is_ranked_separately(self) -> None:
        graph = self._graph(returns="k")
        assert graph.invoke({}).result == 1
        graph.set_collision_handling_order(["b1", "b0"])
        assert graph.invoke({}).result == 2


class TestRecipes:
    def test_routing(self) -> None:
        def classify(**state: Any) -> dict[str, str]:
            """Classify the input."""
            return {"kind": "a"}

        def pick(kind: str) -> str:
            """Choose the handler for the kind."""
            return f"handle_{kind}"

        graph = Graph("route", "d", {"classify": classify}, [], "classify", returns="out")
        graph.add_nodes({"handle_a": put_one, "handle_b": put_two})
        graph.set_state_maps({"handle_a": "out", "handle_b": "out"})
        graph.add_edges([("classify", pick)])
        assert graph.invoke({}).result == 1
