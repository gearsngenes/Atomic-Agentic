from __future__ import annotations

from typing import Any

from atomic_agentic.utils.serialization import Serializable


class Node(Serializable):
    def __init__(self, name: str | None, *children: Node) -> None:
        self.name = name
        self.children = list(children)

    def _to_entry(self, ref: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {"name": self.name}
        if self.children:
            entry["children"] = [ref(child) for child in self.children]
        return entry


def test_a_leaf_has_no_components() -> None:
    assert Node("a").to_dict() == {"name": "a"}


def test_a_child_held_twice_has_one_entry() -> None:
    child = Node("child")

    data = Node("top", child, child).to_dict()

    assert data["children"] == [{"ref": "child"}, {"ref": "child"}]
    assert data["components"] == {"child": {"name": "child"}}


def test_clashing_names_are_numbered_and_the_top_takes_its_key_first() -> None:
    data = Node("x", Node("x"), Node("x")).to_dict()

    assert data["children"] == [{"ref": "x#2"}, {"ref": "x#3"}]
    assert list(data["components"]) == ["x#2", "x#3"]


def test_a_nameless_child_is_keyed_by_its_class() -> None:
    data = Node("top", Node(None), Node(None)).to_dict()

    assert data["children"] == [{"ref": "Node"}, {"ref": "Node#2"}]


def test_grandchildren_share_the_one_map() -> None:
    shared = Node("shared")

    data = Node("top", Node("left", shared), Node("right", shared)).to_dict()

    assert set(data["components"]) == {"left", "right", "shared"}
    assert all("components" not in entry for entry in data["components"].values())


def test_a_reference_back_is_a_ref_and_ends() -> None:
    top = Node("top")
    inner = Node("inner", top)
    top.children = [inner]

    data = top.to_dict()

    assert data["components"] == {"inner": {"name": "inner", "children": [{"ref": "top"}]}}
