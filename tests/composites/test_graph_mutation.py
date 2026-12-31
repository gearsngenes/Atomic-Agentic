from __future__ import annotations

import logging
from typing import Any, Callable

import pytest

from atomic_agentic.composites import Graph
from atomic_agentic import Tool

GRAPH_LOGGER = "atomic_agentic.composites.graph"
COMP = "కై"
DEC = "కై"


def echo(**kwargs: Any) -> dict[str, Any]:
    """Echo the keyword arguments."""
    return dict(kwargs)


def abc(**kwargs: Any) -> dict[str, int]:
    """Return a two-key mapping."""
    return {"a": 1, "b": 2}


def five(**kwargs: Any) -> int:
    """Return five (a non-mapping)."""
    return 5


def writer(payload: dict[str, Any]) -> Any:
    """Build a node that writes a fixed payload."""

    def node(**kwargs: Any) -> dict[str, Any]:
        """Write a payload."""
        return dict(payload)

    return node


def router_returning(value: Any) -> Any:
    def route(**kwargs: Any) -> Any:
        """Return a fixed routing value."""
        return value

    return route


def build(nodes: dict[str, Any], edges: list[Any], start: Any, **kwargs: Any) -> Graph:
    return Graph("g", "Test graph.", nodes, edges, start, **kwargs)


def abc_graph(**kwargs: Any) -> Graph:
    """a -> b, c unconnected, start a."""
    return build({"a": echo, "b": echo, "c": echo}, [("a", "b")], "a", **kwargs)


def snapshot(graph: Graph) -> tuple[Any, ...]:
    return (
        dict(graph.nodes),
        list(graph.nodes),
        graph.start,
        graph.returns,
        graph.collision_handling_order,
        graph.max_traversal_depth,
    )


class TestAddNodes:
    def test_appended_in_declaration_order_and_ranks_last(self) -> None:
        graph = build({"a": writer({"v": "a"})}, [], "a", returns="v")
        graph.add_nodes({"z": writer({"v": "z"})})
        graph.set_start(["z", "a"])
        assert list(graph.nodes) == ["a", "z"]
        assert graph.invoke({}).result == "a"

    def test_adds_several_in_dict_order(self) -> None:
        graph = abc_graph()
        graph.add_nodes({"x": echo, "y": echo})
        assert list(graph.nodes) == ["a", "b", "c", "x", "y"]

    def test_rejects_duplicate_name(self) -> None:
        with pytest.raises(ValueError, match="already"):
            abc_graph().add_nodes({"a": echo})

    def test_rejects_name_repeated_in_one_call(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            abc_graph().add_nodes({COMP: echo, DEC: echo})

    def test_rejects_non_dict_and_empty(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="dict"):
            graph.add_nodes([echo])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            graph.add_nodes({})

    def test_rejects_bad_name_and_entry(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError):
            graph.add_nodes({1: echo})  # type: ignore[dict-item]
        with pytest.raises(TypeError):
            graph.add_nodes({"x": 42})
        with pytest.raises(TypeError, match="state_maps"):
            graph.add_nodes({"x": (echo, "k")})  # type: ignore[dict-item]

    @pytest.mark.parametrize("bad", ["a-b", "1st", "a b"])
    def test_rejects_invalid_invokable_name(self, bad: str) -> None:
        with pytest.raises(ValueError, match="valid Python identifier"):
            abc_graph().add_nodes({bad: echo})

    def test_coerced_named_by_key_and_not_wired(self) -> None:
        graph = abc_graph(collision_handling_order=["a"])
        graph.add_nodes({"x": echo})
        assert isinstance(graph.nodes["x"].invokable, Tool)
        assert graph.nodes["x"].invokable.name == "x"
        assert graph.nodes["x"].outgoing == () and graph.nodes["x"].routers == ()
        assert graph.nodes["x"].state_map is None
        assert "x" not in graph.start
        assert graph.collision_handling_order == ("a",)


class TestReplaceNode:
    def test_replaces_invokable_keeping_edges_and_position(self) -> None:
        graph = abc_graph()
        graph.replace_node("a", abc, ["a"])
        assert graph.nodes["a"].outgoing == ("b",)
        assert list(graph.nodes) == ["a", "b", "c"]
        assert graph.invoke({}).result == {"a": 1}

    def test_old_state_map_is_discarded(self) -> None:
        graph = build({"a": five}, [], "a", state_maps={"a": "k"}, returns="k")
        graph.replace_node("a", abc)
        assert graph.nodes["a"].state_map is None
        graph.set_returns(None)
        assert graph.invoke({}).result == {"a": 1, "b": 2}

    def test_keeps_routers_start_and_collision_order(self) -> None:
        graph = build(
            {"a": echo, "b": echo},
            [("a", router_returning(None)), ("b", "a")],
            "a",
            collision_handling_order=["a"],
        )
        router = graph.nodes["a"].routers[0]
        graph.replace_node("a", abc)
        assert graph.nodes["a"].routers == (router,)
        assert graph.nodes["b"].outgoing == ("a",)
        assert graph.start == ("a",)
        assert graph.collision_handling_order == ("a",)

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError, match="not a node"):
            abc_graph().replace_node("zzz", echo)

    def test_bad_entry_and_state_map_raise(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError):
            graph.replace_node("a", 42)
        with pytest.raises(TypeError):
            graph.replace_node("a", echo, 5)  # type: ignore[arg-type]


class TestRemoveNodes:
    def test_removes_leaf_with_its_own_edges_and_routers(self) -> None:
        graph = build(
            {"a": echo, "b": echo, "c": echo},
            [("a", "b"), ("c", "b"), ("c", router_returning(None))],
            "a",
        )
        graph.remove_nodes(["c"])
        assert list(graph.nodes) == ["a", "b"]
        assert graph.nodes["b"].outgoing == ()
        assert graph.invoke({}).trace == (("a",), ("b",))

    def test_removes_incoming_fixed_edges(self) -> None:
        graph = abc_graph()
        graph.remove_nodes(["b"])
        assert list(graph.nodes) == ["a", "c"]
        assert graph.nodes["a"].outgoing == ()

    def test_removes_several_at_once(self) -> None:
        graph = abc_graph()
        graph.remove_nodes(["a", "b"])
        assert list(graph.nodes) == ["c"]
        assert graph.start == ()

    def test_drops_the_node_from_start_and_collision_order(self) -> None:
        graph = abc_graph(collision_handling_order=["c"])
        graph.remove_nodes(["c"])
        assert graph.collision_handling_order is None
        graph.remove_nodes(["a"])
        assert graph.start == ()

    def test_removing_the_last_node_leaves_an_empty_graph(self) -> None:
        graph = build({"a": echo}, [], "a")
        graph.remove_nodes(["a"])
        assert dict(graph.nodes) == {} and graph.start == ()

    def test_removed_node_state_map_goes_with_it(self) -> None:
        graph = build({"a": five, "b": echo}, [], "a", state_maps={"a": "k"})
        graph.remove_nodes(["a"])
        graph.add_nodes({"a": five})
        assert graph.nodes["a"].state_map is None

    def test_self_loop_does_not_block(self) -> None:
        graph = build({"a": echo, "b": echo}, [("b", "b")], "a")
        graph.remove_nodes(["b"])
        assert list(graph.nodes) == ["a"]

    def test_unknown_or_repeated_name_raises(self) -> None:
        with pytest.raises(ValueError, match="not a node"):
            abc_graph().remove_nodes(["zzz"])
        with pytest.raises(ValueError, match="repeat"):
            abc_graph().remove_nodes(["b", "b"])

    def test_rejects_non_list_and_empty(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="list"):
            graph.remove_nodes("a")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            graph.remove_nodes([])

    def test_router_returning_a_removed_name_fails_at_run_time(self) -> None:
        graph = build({"a": echo, "b": echo}, [("a", router_returning("b"))], "a")
        graph.remove_nodes(["b"])
        with pytest.raises(ValueError, match="not a node"):
            graph.invoke({})


class TestAddEdges:
    def test_fixed_edge_true_then_false(self) -> None:
        graph = abc_graph()
        assert graph.add_edges([("b", "c")]) is True
        assert graph.add_edges([("b", "c")]) is False
        assert graph.nodes["b"].outgoing == ("c",)
        assert graph.invoke({}).trace == (("a",), ("b",), ("c",))

    def test_duplicate_inside_one_call_collapses(self) -> None:
        graph = abc_graph()
        assert graph.add_edges([("b", "c"), ("b", "c")]) is True
        assert graph.nodes["b"].outgoing == ("c",)

    def test_unknown_source_or_target_raises(self) -> None:
        graph = abc_graph()
        with pytest.raises(ValueError):
            graph.add_edges([("zzz", "a")])
        with pytest.raises(ValueError):
            graph.add_edges([("a", "zzz")])

    def test_rejects_non_list_empty_and_bad_edge_shape(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="list"):
            graph.add_edges(("a", "b"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            graph.add_edges([])
        with pytest.raises(TypeError):
            graph.add_edges([["a", "b"]])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="length 3"):
            graph.add_edges([("a", "b", "c")])  # type: ignore[list-item]

    def test_callable_routers_are_coerced_with_counter_names(self) -> None:
        graph = abc_graph()
        assert graph.add_edges([("a", router_returning(None))]) is True
        assert graph.add_edges([("a", router_returning(None))]) is True
        assert [r.name for r in graph.nodes["a"].routers] == ["g_router_0", "g_router_1"]

    def test_stored_invokable_router_is_not_added_twice(self) -> None:
        graph = abc_graph()
        kept = Tool(function=router_returning(None), name="kept", description="Kept.")
        assert graph.add_edges([("a", kept)]) is True
        assert graph.add_edges([("a", kept)]) is False
        assert graph.nodes["a"].routers == (kept,)

    def test_unsupported_target_raises_without_burning_a_router_name(self) -> None:
        graph = abc_graph()
        for bad in (None, 5):
            with pytest.raises(TypeError):
                graph.add_edges([("a", bad)])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            graph.add_edges([("a", router_returning(None)), ("a", None)])  # type: ignore[list-item]
        graph.add_edges([("a", router_returning(None))])
        assert graph.nodes["a"].routers[0].name == "g_router_0"

    def test_edges_to_replaced_and_added_nodes(self) -> None:
        graph = abc_graph()
        graph.add_nodes({"x": echo})
        assert graph.add_edges([("c", "x"), ("x", "a")]) is True
        assert graph.nodes["c"].outgoing == ("x",)


class TestRemoveEdges:
    def test_fixed_edge_true_then_false(self) -> None:
        graph = abc_graph()
        assert graph.remove_edges([("a", "b")]) is True
        assert graph.remove_edges([("a", "b")]) is False
        assert graph.nodes["a"].outgoing == ()

    def test_router_removed_by_identity(self) -> None:
        graph = abc_graph()
        graph.add_edges([("a", router_returning(None))])
        stored = graph.nodes["a"].routers[0]
        assert graph.remove_edges([("a", stored)]) is True
        assert graph.remove_edges([("a", stored)]) is False
        assert graph.nodes["a"].routers == ()

    def test_removes_several_in_one_call(self) -> None:
        graph = abc_graph()
        graph.add_edges([("a", "c")])
        assert graph.remove_edges([("a", "b"), ("a", "c")]) is True
        assert graph.nodes["a"].outgoing == ()

    def test_raw_callable_target_raises(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="routers"):
            graph.remove_edges([("a", router_returning(None))])  # type: ignore[list-item]

    def test_unknown_node_raises(self) -> None:
        graph = abc_graph()
        with pytest.raises(ValueError):
            graph.remove_edges([("zzz", "a")])
        with pytest.raises(ValueError):
            graph.remove_edges([("a", "zzz")])

    def test_rejects_non_list_and_empty(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="list"):
            graph.remove_edges(("a", "b"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            graph.remove_edges([])

    def test_router_names_stay_unique_after_removal(self) -> None:
        graph = abc_graph()
        graph.add_edges([("a", router_returning(None))])
        graph.remove_edges([("a", graph.nodes["a"].routers[0])])
        graph.add_edges([("a", router_returning(None))])
        assert graph.nodes["a"].routers[0].name == "g_router_1"


class TestSetStateMaps:
    def test_sets_and_changes_a_state_map(self) -> None:
        graph = build({"n": abc}, [], "n")
        graph.set_state_maps({"n": ["a"]})
        assert graph.nodes["n"].state_map == {"a": "a"}
        assert graph.invoke({}).result == {"a": 1}
        graph.set_state_maps({"n": {"a": "z"}})
        assert graph.invoke({}).result == {"z": 1}

    def test_none_clears_and_unmentioned_nodes_are_untouched(self) -> None:
        graph = build(
            {"a": five, "b": abc}, [], ["a", "b"], state_maps={"a": "k", "b": ["a"]}
        )
        graph.set_state_maps({"a": None})
        assert graph.nodes["a"].state_map is None
        assert graph.nodes["b"].state_map == {"a": "a"}

    def test_leaves_the_invokable_alone(self) -> None:
        graph = build({"n": five}, [], "n")
        invokable = graph.nodes["n"].invokable
        graph.set_state_maps({"n": "k"})
        assert graph.nodes["n"].invokable is invokable

    def test_rejects_bad_values(self) -> None:
        graph = abc_graph()
        with pytest.raises(TypeError, match="dict"):
            graph.set_state_maps(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dict"):
            graph.set_state_maps([("a", "k")])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            graph.set_state_maps({})
        with pytest.raises(ValueError, match="not a node"):
            graph.set_state_maps({"zzz": "k"})
        with pytest.raises(TypeError):
            graph.set_state_maps({"a": 5})  # type: ignore[dict-item]


class TestKnobs:
    def test_set_start(self) -> None:
        graph = abc_graph()
        graph.set_start("b")
        assert graph.start == ("b",)
        graph.set_start(["c", "a"])
        assert graph.start == ("c", "a")

    @pytest.mark.parametrize("start", [["a", "a"], ["zzz"], 5])
    def test_set_start_rejects_bad_values(self, start: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            abc_graph().set_start(start)

    @pytest.mark.parametrize("empty", [[], None])
    def test_set_start_empty_clears_the_start(self, empty: Any) -> None:
        graph = abc_graph()
        graph.set_start(empty)
        assert graph.start == ()

    def test_set_returns(self) -> None:
        graph = abc_graph()
        graph.set_returns("x")
        assert graph.returns == "x"
        graph.set_returns(["x", "y"])
        assert graph.returns == ("x", "y")
        graph.set_returns(None)
        assert graph.returns is None
        with pytest.raises(TypeError):
            graph.set_returns(5)  # type: ignore[arg-type]

    def test_set_collision_handling_order(self) -> None:
        graph = abc_graph()
        graph.set_collision_handling_order(["b", "a"])
        assert graph.collision_handling_order == ("b", "a")
        graph.set_collision_handling_order(None)
        assert graph.collision_handling_order is None
        with pytest.raises(ValueError):
            graph.set_collision_handling_order(["zzz"])
        with pytest.raises(ValueError):
            graph.set_collision_handling_order(["a", "a"])

    def test_depth_setter(self) -> None:
        graph = abc_graph()
        graph.max_traversal_depth = 7
        assert graph.max_traversal_depth == 7
        for bad, error in ((0, ValueError), (True, TypeError), ("5", TypeError)):
            with pytest.raises(error):
                graph.max_traversal_depth = bad  # type: ignore[assignment]


FAILING_CALLS: list[Callable[[Graph], Any]] = [
    lambda g: g.add_nodes({"a": echo}),
    lambda g: g.add_nodes({"x": 42}),
    lambda g: g.add_nodes({"x": echo, "a": echo}),
    lambda g: g.replace_node("zzz", echo),
    lambda g: g.replace_node("a", 42),
    lambda g: g.remove_nodes(["c", "zzz"]),
    lambda g: g.remove_nodes(["c", "c"]),
    lambda g: g.add_edges([("b", "c"), ("zzz", "a")]),
    lambda g: g.add_edges([("b", "c"), ("a", 5)]),
    lambda g: g.remove_edges([("a", "b"), ("a", 5)]),
    lambda g: g.remove_edges([("a", "b"), ("zzz", "a")]),
    lambda g: g.set_state_maps({"a": "k", "zzz": "k"}),
    lambda g: g.set_state_maps({"a": "k", "b": 5}),
    lambda g: g.set_returns(5),
    lambda g: g.set_collision_handling_order(["zzz"]),
    lambda g: setattr(g, "max_traversal_depth", 0),
]


class TestAtomicity:
    @pytest.mark.parametrize("call", FAILING_CALLS)
    def test_failed_call_leaves_graph_unchanged(self, call: Callable[[Graph], Any]) -> None:
        graph = abc_graph(collision_handling_order=["c"])
        before = snapshot(graph)
        with pytest.raises((TypeError, ValueError)):
            call(graph)
        assert snapshot(graph) == before


class TestMidRunSafety:
    def test_add_edges_during_a_run_applies_to_the_next_run(self) -> None:
        holder: dict[str, Graph] = {}

        def mutate(**kwargs: Any) -> dict[str, Any]:
            """Add an edge to the graph while it runs."""
            holder["g"].add_edges([("b", "c")])
            return {}

        graph = build({"a": mutate, "b": echo, "c": echo}, [("a", "b")], "a")
        holder["g"] = graph
        assert graph.invoke({}).trace == (("a",), ("b",))
        assert graph.invoke({}).trace == (("a",), ("b",), ("c",))

    def test_remove_edges_during_a_run_applies_to_the_next_run(self) -> None:
        holder: dict[str, Graph] = {}

        def mutate(**kwargs: Any) -> dict[str, Any]:
            """Remove an edge from the graph while it runs."""
            holder["g"].remove_edges([("a", "b")])
            return {}

        graph = build({"a": mutate, "b": echo}, [("a", "b")], "a")
        holder["g"] = graph
        assert graph.invoke({}).trace == (("a",), ("b",))
        assert graph.invoke({}).trace == (("a",),)


class TestInvariants:
    def test_name_parameters_and_return_type_never_change(self) -> None:
        graph = abc_graph()
        before = (graph.name, list(graph.parameters), graph.return_type)
        graph.add_nodes({"x": echo})
        graph.add_edges([("c", "x")])
        graph.replace_node("b", abc, ["a"])
        graph.set_state_maps({"x": None})
        graph.remove_nodes(["b"])
        graph.set_start("c")
        graph.set_returns(None)
        assert (graph.name, list(graph.parameters), graph.return_type) == before

    def test_a_graph_that_holds_itself_dumps(self) -> None:
        graph = abc_graph()
        graph.add_nodes({"me": graph})

        data = graph.to_config()

        assert data["nodes"]["me"] == {"ref": graph.name} and data["parameters"] is None

    def test_to_config_reflects_current_state(self) -> None:
        graph = abc_graph()
        graph.add_nodes({"x": abc})
        graph.set_state_maps({"x": "k"})
        graph.add_edges([("c", "x")])
        graph.set_start(["c"])
        graph.set_returns("k")
        graph.max_traversal_depth = 9
        data = graph.to_config()
        assert list(data["nodes"]) == ["a", "b", "c", "x"]
        assert data["state_maps"] == {"x": "k"}
        assert ["c", "x"] in data["edges"]
        assert data["start"] == ["c"]
        assert data["returns"] == "k"
        assert data["max_traversal_depth"] == 9

    def test_a_mutated_graph_runs(self) -> None:
        graph = build({"a": writer({"v": 1})}, [], "a", returns="w")
        graph.add_nodes({"b": writer({"w": 2})})
        graph.add_edges([("a", "b")])
        assert graph.invoke({}).result == 2

    def test_a_loop_through_a_router_runs(self) -> None:
        def tick(**kwargs: Any) -> dict[str, int]:
            """Count up."""
            return {"n": kwargs.get("n", 0) + 1}

        def again(n: int) -> str | None:
            """Loop back until n reaches three."""
            return "tick" if n < 3 else None

        graph = build({"tick": tick}, [], "tick", returns="n")
        graph.add_edges([("tick", again)])
        assert graph.invoke({}).result == 3


class TestLogging:
    def test_mutators_log_debug_only(self, caplog: pytest.LogCaptureFixture) -> None:
        graph = abc_graph()
        with caplog.at_level(logging.DEBUG, logger=GRAPH_LOGGER):
            graph.add_nodes({"x": echo})
            graph.add_edges([("a", "x")])
            graph.add_edges([("a", "x")])
            graph.remove_edges([("a", "x")])
            graph.set_state_maps({"x": "k"})
            graph.replace_node("x", echo)
            graph.remove_nodes(["x"])
        records = [r for r in caplog.records if r.name == GRAPH_LOGGER]
        assert records
        assert all(r.levelno == logging.DEBUG for r in records)
