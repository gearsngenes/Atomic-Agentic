"""
02_Graph_Injection.py

Building and reshaping a Graph with its mutators, using plain functions (no LLM, no keys).

Demonstrates:
- add_nodes then add_edges on an empty graph, then growing it with a second chain
- a loop: a router added with add_edges sends the run back until state matches,
  with the depth cap as the safety net for a loop that never matches
- fan-out and fan-in: branches that run in one superstep and a merge node that
  runs once after them, with `returns` projecting named results
- replace_node, set_state_maps and remove_nodes (removing a node drops its edges)

Run from the repo root:
    python examples/Composite_Examples/02_Graph_Injection.py
"""

from __future__ import annotations

from atomic_agentic.composites import Graph
from atomic_agentic.exceptions import TraversalLimitError


# ---------------------------------------------------------------------
# 1. add_nodes + add_edges: a chain, then a second chain added to it
# ---------------------------------------------------------------------
def add_one(x: int) -> dict:
    return {"x": x + 1}


def double(x: int) -> dict:
    return {"x": x * 2}


def square(x: int) -> dict:
    return {"x": x * x}


def negate(x: int) -> dict:
    return {"x": -x}


def sequence_demo() -> None:
    print("\n=== 1. add_nodes and add_edges ===")
    graph = Graph("arithmetic", "Arithmetic chains over one state key.", returns="x")
    graph.add_nodes({"add_one": add_one, "double": double, "square": square})
    graph.add_edges([("add_one", "double"), ("double", "square")])
    graph.set_start("add_one")
    result = graph.invoke({"x": 2})
    print("(2 + 1) * 2 squared =", result.result, "| trace:", result.trace)

    # a later call hangs a new node off the end of the existing chain
    graph.add_nodes({"negate": negate})
    graph.add_edges([("square", "negate")])
    result = graph.invoke({"x": 2})
    print("then negated        =", result.result, "| trace:", result.trace)

    # remove_nodes drops the node and every edge that pointed at it
    graph.remove_nodes(["negate"])
    print("negate removed      =", graph.invoke({"x": 2}).result, "| square edges:", graph.nodes["square"].outgoing)


# ---------------------------------------------------------------------
# 2. a loop: a router sends the run back until the state matches
# ---------------------------------------------------------------------
def tick(count: int = 0) -> dict:
    return {"count": count + 1}


def check(count: int) -> dict:
    return {"done": count >= 3}


def until_done(done: bool) -> str | None:
    return None if done else "tick"


def never_done(done: bool) -> str:
    return "tick"


def loop_demo() -> None:
    print("\n=== 2. A loop through a router ===")
    loop = Graph("counter_loop", "Count until done.", returns="count", max_traversal_depth=10)
    loop.add_nodes({"tick": tick, "check": check})
    loop.add_edges([("tick", "check"), ("check", until_done)])
    loop.set_start("tick")
    result = loop.invoke({})
    iterations = sum(1 for names in result.trace if names == ("tick",))
    print("count =", result.result, "| iterations =", iterations)
    print("trace:", [names[0] for names in result.trace])

    # a router that never lets go is stopped by the depth cap
    stuck = Graph("stuck_loop", "Never done.", max_traversal_depth=6)
    stuck.add_nodes({"tick": tick, "check": check})
    stuck.add_edges([("tick", "check"), ("check", never_done)])
    stuck.set_start("tick")
    try:
        stuck.invoke({})
    except TraversalLimitError as exc:
        print("TraversalLimitError:", exc, "| limit:", exc.limit, "| pending:", exc.pending)


# ---------------------------------------------------------------------
# 3. fan-out and fan-in: branches in one superstep, then one merge
# ---------------------------------------------------------------------
def load(text: str) -> dict:
    return {"text": text.strip()}


def word_stats(text: str) -> dict:
    words = text.split()
    return {"word_count": len(words), "unique_words": len({w.lower() for w in words})}


def line_stats(text: str) -> dict:
    lines = text.splitlines()
    return {"line_count": len(lines), "non_empty_lines": len([ln for ln in lines if ln.strip()])}


def text_flags(text: str) -> dict:
    return {"has_question": "?" in text, "is_long": len(text) > 40}


def merge_report(word_count: int, line_count: int, has_question: bool) -> dict:
    return {"report": f"{word_count} words, {line_count} lines, question={has_question}"}


def parallel_demo() -> None:
    print("\n=== 3. Fan-out and fan-in ===")
    graph = Graph(
        "text_analysis",
        "Analyse text in parallel branches.",
        returns=["word_count", "line_count", "has_question", "report"],
    )
    graph.add_nodes({"load": load, "merge_report": merge_report})
    branches = {"word_stats": word_stats, "line_stats": line_stats, "text_flags": text_flags}
    graph.add_nodes(branches)
    graph.add_edges(
        [("load", name) for name in branches] + [(name, "merge_report") for name in branches]
    )
    graph.set_start("load")
    result = graph.invoke({"text": "Is this one superstep?\nYes, it is.\n"})
    for step, names in enumerate(result.trace, start=1):
        print(f"  superstep {step}: {names}")
    fired = {}
    for names in result.trace:
        for name in names:
            fired[name] = fired.get(name, 0) + 1
    print("runs per node:", fired)
    print("result:", result.result)


# ---------------------------------------------------------------------
# 4. replace_node and set_state_maps
# ---------------------------------------------------------------------
def label(x: int) -> str:
    return f"x is {x}"


def state_map_demo() -> None:
    print("\n=== 4. replace_node and set_state_maps ===")
    graph = Graph("labeler", "Square then label.", {"square": square, "label": label})
    graph.add_edges([("square", "label")])
    graph.set_start("square")
    graph.set_state_maps({"label": "text"})
    graph.set_returns("text")
    print("label        :", graph.invoke({"x": 3}).result)

    # replace_node swaps the definition; the old state map is discarded unless given again
    graph.replace_node("label", lambda x: f"squared: {x}", state_map="text")
    print("replace_node :", graph.invoke({"x": 3}).result)

    # set_state_maps changes only the state map, and None clears it
    graph.set_state_maps({"label": "shown"})
    graph.set_returns("shown")
    print("new key      :", graph.invoke({"x": 3}).result)


def main() -> None:
    sequence_demo()
    loop_demo()
    parallel_demo()
    state_map_demo()


if __name__ == "__main__":
    main()
