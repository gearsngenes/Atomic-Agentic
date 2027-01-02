from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, ClassVar

from ..exceptions import TraversalLimitError
from ..invokables.atomic_invokable import AtomicInvokable
from ..models.parameters import Param
from ..models.results import GraphResult
from ..adapters import to_tool
from ..utils.binding import Binding, normalize_binding, slice_response, write_binding
from ..utils.core import normalize_name_key, run_coro_sync, validate_name
from ..utils.serialization import write_parameters

logger = logging.getLogger(__name__)

__all__ = ["Graph"]


class Graph(AtomicInvokable):
    """Superstep-batched node graph over a shared state dict.

    Construction contract
    ---------------------
    - ``nodes`` is an optional dict of name to entry (an invokable or a
      callable); a graph may start empty. A callable is wrapped by ``to_tool``
      and named by its dict key. A node name must satisfy the package name rule
      (a valid Python identifier, Unicode allowed, not a keyword) or
      ``ValueError`` is raised. A tuple entry raises ``TypeError``: bindings
      live in ``state_maps``.
    - ``state_maps`` is an optional dict of node name to binding. A node's
      state map says how its response is written into state: a ``str`` stores
      the whole response under that key, a ``list[str]`` keeps those keys, a
      ``dict`` is ``{selector: destination}``, and ``{}`` writes nothing. A node
      with no entry merges a mapping response whole (a non-mapping response then
      raises ``TypeError``). A key that is not a node raises ``ValueError``; a
      ``None`` value raises ``TypeError`` (absence is how a node has no state
      map).
    - ``edges`` are ``(source, target)`` pairs: a ``str`` target is a node name
      (fixed edge); a callable or invokable target is a router attached to
      ``source``. A node with no outgoing edges is terminal.
    - ``start`` names the round-0 nodes (several start nodes run in parallel). It
      may be empty while the graph is being built; running with an empty
      ``start`` raises ``RuntimeError``.
    - ``parameters`` default to a single ``**kwargs``; ``return_type`` is always ``Any``
      because ``returns`` is mutable and may switch between a key, a list and the
      whole state. ``name``, ``parameters`` and ``return_type`` are fixed for the
      graph's life.

    Mutation contract
    -----------------
    - Nodes, edges, state maps and knobs change only through the mutators below,
      each of which validates fully before changing anything (a failed call
      leaves the graph untouched). Node records are replaced, never edited in
      place. An empty argument raises ``ValueError``.
    - ``add_nodes`` / ``remove_nodes`` change membership. A name that exists
      raises on add, and a name that does not exist raises on remove; there is
      no upsert. ``add_nodes`` appends in declaration order, which ranks the new
      node below existing ones in default collision handling. ``remove_nodes``
      also removes the node's own edges, routers and state map, every fixed edge
      that points to it, and its entries in ``start`` and the collision order.
    - ``add_edges`` / ``remove_edges`` return ``True`` when anything changed.
      Relations are sets: adding an existing edge or removing an absent one is a
      no-op. A router is removed by identity against the stored router invokable
      (see ``graph.nodes[source].routers``): a callable passed to ``add_edges`` was
      coerced, so the caller holds no handle on it.
    - ``replace_node`` swaps a node's definition and discards its state map
      unless one is passed; edges, routers, position and its entries in
      ``start`` and the collision order are kept. ``set_state_maps`` changes
      state maps only (``None`` clears one).
    - A run works from a snapshot taken at its start; mutation during a run
      affects only later runs.

    Runtime contract
    ----------------
    - Call inputs seed state (the ``**kwargs`` payload is flattened into it).
    - Each superstep runs the ready nodes concurrently against one frozen state
      snapshot, applies each node's state map to its response, merges the
      writes, then runs routers against the merged state. A node fires at most
      once per superstep; cycles re-fire it in later supersteps.
    - Same-key writes in one superstep go to the highest-ranked writer: the
      ``collision_handling_order`` names first, then every other node in
      declaration order.
    - The run ends when nothing is ready. At ``max_traversal_depth`` with nodes
      still ready it raises ``TraversalLimitError``. A router that returns a name that
      is no longer a node (removed after the router was added) raises
      ``ValueError``.
    - ``returns`` selects the result: ``None`` whole state, ``str`` one key's
      value, ``list[str]`` a subset dict. State keys are NFKC-normalized
      wherever they are written, so a decomposed and a composed spelling of a
      key are one key.
    """

    result_cls: ClassVar[type[GraphResult]] = GraphResult

    @dataclass(frozen=True)
    class Node:
        """One node: the invokable, its state map (None = merge a mapping
        response whole), its fixed outgoing node names and its routers."""

        invokable: AtomicInvokable
        state_map: Binding | None
        outgoing: tuple[str, ...]
        routers: tuple[AtomicInvokable, ...]

    def __init__(
        self,
        name: str,
        description: str,
        nodes: dict[str, AtomicInvokable | Callable[..., Any]] | None = None,
        edges: list[tuple[str, str | AtomicInvokable | Callable[..., Any]]] | None = None,
        start: str | list[str] | None = None,
        state_maps: dict[str, Binding] | None = None,
        *,
        parameters: list[Param] | None = None,
        returns: str | list[str] | None = None,
        max_traversal_depth: int = 50,
        collision_handling_order: list[str] | None = None,
        hide_defaults: bool = False,
    ) -> None:
        # 1. nodes
        nodes = {} if nodes is None else nodes
        if not isinstance(nodes, dict):
            raise TypeError(f"nodes must be a dict, got {type(nodes)!r}")
        built: dict[str, AtomicInvokable] = {}
        for raw_name, entry in nodes.items():
            node_name = self._node_name(name, raw_name)
            if node_name in built:
                raise ValueError(f"{name}: duplicate node name {node_name!r}")
            built[node_name] = self._coerce_node(name, node_name, entry)
        maps = self._check_state_maps(name, state_maps, built, allow_clear=False)

        # 2. edges
        edges = [] if edges is None else edges
        if not isinstance(edges, list):
            raise TypeError(f"edges must be a list, got {type(edges)!r}")
        outgoing: dict[str, list[str]] = {n: [] for n in built}
        routers: dict[str, list[AtomicInvokable]] = {n: [] for n in built}
        router_count = 0
        for edge in edges:
            if not isinstance(edge, tuple):
                raise TypeError(f"each edge must be a (source, target) tuple, got {edge!r}")
            if len(edge) != 2:
                raise ValueError(f"each edge must be (source, target); got length {len(edge)}")
            source, target = self._check_edge_ends(*edge, built)
            if isinstance(target, str):
                if target not in outgoing[source]:
                    outgoing[source].append(target)
            else:
                routers[source].append(self._coerce_router(name, target, router_count))
                router_count += 1

        # 3. knobs
        start_tuple = self._check_start(start, built)
        depth = self._check_depth(max_traversal_depth)
        returns_value = self._check_returns(returns)
        order_value = self._check_order(collision_handling_order, built)

        # 4. base init
        if parameters is None:
            parameters = self._default_parameters()
        super().__init__(
            hide_defaults=hide_defaults,
            name=name,
            description=description,
            parameters=parameters,
            return_type="Any",
        )

        # 5. store
        self._nodes: dict[str, Graph.Node] = {
            node_name: Graph.Node(
                invokable=invokable,
                state_map=maps.get(node_name),
                outgoing=tuple(outgoing[node_name]),
                routers=tuple(routers[node_name]),
            )
            for node_name, invokable in built.items()
        }
        self._router_count = router_count
        self._start = start_tuple
        self._returns = returns_value
        self._max_traversal_depth = depth
        self._collision_handling_order = order_value

    @staticmethod
    def _default_parameters() -> list[Param]:
        """The signature of a graph given none: a single ``**kwargs``."""
        return [Param(name="kwargs", index=0, kind=Param.VAR_KEYWORD, type=("Any",))]

    # ---------------------------------------------------------------- #
    # Shared validators (constructor and mutators)
    # ---------------------------------------------------------------- #
    @staticmethod
    def _node_name(graph_name: str, node_name: Any) -> str:
        """The normalized form of a new node's name; the stored dict key."""
        return validate_name(node_name, f"{graph_name}: node name")

    @staticmethod
    def _coerce_node(graph_name: str, node_name: str, entry: Any) -> AtomicInvokable:
        """Turn a node entry into an invokable named from ``node_name``."""
        if entry is None:
            raise TypeError(
                f"node {node_name!r} of graph {graph_name!r}: expected a non-empty `component`."
            )
        if isinstance(entry, tuple):
            raise TypeError(
                f"node {node_name!r} of graph {graph_name!r}: entries no longer take "
                "(entry, binding); pass the binding through state_maps"
            )
        if isinstance(entry, AtomicInvokable):
            return entry
        return to_tool(
            entry,
            name=node_name,
            description=f"Node {node_name} of graph {graph_name}",
        )

    @staticmethod
    def _check_state_maps(
        graph_name: str,
        state_maps: Any,
        nodes: Mapping[str, Any],
        *,
        allow_clear: bool,
    ) -> dict[str, Binding | None]:
        """Validate a node-name to binding dict against ``nodes``; keys come back normalized.

        ``allow_clear`` (``set_state_maps``) lets a ``None`` value through, meaning
        "clear this node's state map"; the constructor rejects it.
        """
        if state_maps is None:
            if allow_clear:
                raise TypeError("state_maps must be a dict, got None")
            return {}
        if not isinstance(state_maps, dict):
            raise TypeError(f"state_maps must be a dict, got {type(state_maps)!r}")
        checked: dict[str, Binding | None] = {}
        for raw_key, value in state_maps.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"state_maps keys must be str, got {type(raw_key)!r}")
            key = normalize_name_key(raw_key)
            if key not in nodes:
                raise ValueError(f"{graph_name}: state_maps key {raw_key!r} is not a node")
            if key in checked:
                raise ValueError(
                    f"{graph_name}: state_maps has keys that normalize to the same node: {key!r}"
                )
            if value is None:
                if not allow_clear:
                    raise TypeError(
                        f"{graph_name}: state map for node {key!r} must not be None; "
                        "leave the node out of state_maps instead"
                    )
                checked[key] = None
                continue
            checked[key] = normalize_binding(
                value, label=f"{graph_name} node {key!r} state map"
            )
        return checked

    @staticmethod
    def _coerce_router(graph_name: str, target: Any, index: int) -> AtomicInvokable:
        """Turn a router target into an invokable named from ``index``."""
        if isinstance(target, AtomicInvokable):
            return target
        if target is None:
            raise TypeError(
                f"router {index} of graph {graph_name!r}: expected a non-empty `component`."
            )
        return to_tool(
            target,
            name=f"{graph_name}_router_{index}",
            description=f"Router {index} of graph {graph_name}",
        )

    @staticmethod
    def _check_node_names(
        names: tuple[str, ...], nodes: Mapping[str, Any], label: str
    ) -> tuple[str, ...]:
        """Every name must be a str that names a node, with no repeats; returns them normalized."""
        normalized: list[str] = []
        for node_name in names:
            if not isinstance(node_name, str):
                raise TypeError(f"{label} entries must be str, got {type(node_name)!r}")
            key = normalize_name_key(node_name)
            if key not in nodes:
                raise ValueError(f"{label} entry {node_name!r} is not a node")
            normalized.append(key)
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{label} must not repeat a node: {list(names)!r}")
        return tuple(normalized)

    @staticmethod
    def _check_edge_ends(source: Any, target: Any, nodes: Mapping[str, Any]) -> tuple[Any, Any]:
        """The source must be a node; a ``str`` target must be a node. Returns both normalized."""
        if not isinstance(source, str):
            raise TypeError(f"edge source must be a str, got {type(source)!r}")
        source_key = normalize_name_key(source)
        if source_key not in nodes:
            raise ValueError(f"edge source {source!r} is not a node")
        if isinstance(target, str):
            target_key = normalize_name_key(target)
            if target_key not in nodes:
                raise ValueError(f"edge target {target!r} is not a node")
            return source_key, target_key
        return source_key, target

    @staticmethod
    def _check_start(start: Any, nodes: Mapping[str, Any]) -> tuple[str, ...]:
        """Normalize ``start`` to a tuple of node names (empty is valid)."""
        if start is None:
            return ()
        if isinstance(start, str):
            start_tuple: tuple[str, ...] = (start,)
        elif isinstance(start, list):
            start_tuple = tuple(start)
        else:
            raise TypeError(f"start must be None, a str or a list[str], got {type(start)!r}")
        return Graph._check_node_names(start_tuple, nodes, "start")

    @staticmethod
    def _normalize_state_keys(writes: Mapping[Any, Any], label: str) -> dict[Any, Any]:
        """``writes`` with every ``str`` key NFKC-normalized (a non-``str`` key is
        kept as is). Two keys that normalize to one state key raise ``ValueError``."""
        out: dict[Any, Any] = {}
        for key, value in writes.items():
            norm = normalize_name_key(key) if isinstance(key, str) else key
            if norm in out:
                raise ValueError(f"{label} has keys that normalize to the same state key: {norm!r}")
            out[norm] = value
        return out

    @staticmethod
    def _check_returns(returns: Any) -> str | tuple[str, ...] | None:
        """Normalize ``returns`` (NFKC): ``None``, a non-empty str, or a tuple of str."""
        if returns is None:
            return None
        if isinstance(returns, str):
            if not returns:
                raise TypeError("returns must be a non-empty str when given as a str")
            return normalize_name_key(returns)
        if isinstance(returns, list) and all(isinstance(k, str) for k in returns):
            return tuple(normalize_name_key(k) for k in returns)
        raise TypeError(f"returns must be None, a str or a list[str], got {returns!r}")

    @staticmethod
    def _check_depth(depth: Any) -> int:
        """The depth cap must be a positive int (not a bool)."""
        if isinstance(depth, bool) or not isinstance(depth, int):
            raise TypeError(f"max_traversal_depth must be an int, got {type(depth)!r}")
        if depth <= 0:
            raise ValueError("max_traversal_depth must be > 0")
        return depth

    @staticmethod
    def _check_order(order: Any, nodes: Mapping[str, Any]) -> tuple[str, ...] | None:
        """Normalize the collision order: ``None`` or a tuple of node names."""
        if order is None:
            return None
        if not isinstance(order, list) or not all(isinstance(n, str) for n in order):
            raise TypeError(
                f"collision_handling_order must be None or a list[str], got {order!r}"
            )
        return Graph._check_node_names(tuple(order), nodes, "collision_handling_order")

    def _require_node(self, name: Any) -> Graph.Node:
        """Return the record of node ``name``; it must be a str naming a node."""
        if not isinstance(name, str):
            raise TypeError(f"node name must be a str, got {type(name)!r}")
        key = normalize_name_key(name)
        if key not in self._nodes:
            raise ValueError(f"{self.full_name}: {name!r} is not a node")
        return self._nodes[key]

    # ---------------------------------------------------------------- #
    # Read-only surface
    # ---------------------------------------------------------------- #
    @property
    def nodes(self) -> MappingProxyType[str, Graph.Node]:
        """Read-only live view of the node records."""
        return MappingProxyType(self._nodes)

    @property
    def start(self) -> tuple[str, ...]:
        """The round-0 node names."""
        return self._start

    @property
    def returns(self) -> str | tuple[str, ...] | None:
        """The result selection: ``None`` (whole state), a key, or a tuple of keys."""
        return self._returns

    @property
    def max_traversal_depth(self) -> int:
        """The superstep cap."""
        return self._max_traversal_depth

    @max_traversal_depth.setter
    def max_traversal_depth(self, value: int) -> None:
        self._max_traversal_depth = self._check_depth(value)

    @property
    def collision_handling_order(self) -> tuple[str, ...] | None:
        """Node names that win same-key collisions first, in order (``None``: declaration order)."""
        return self._collision_handling_order

    # ---------------------------------------------------------------- #
    # Node mutators
    # ---------------------------------------------------------------- #
    def add_nodes(self, nodes: dict[str, AtomicInvokable | Callable[..., Any]]) -> None:
        """Add nodes with no edges and no state map, appended in declaration order.

        1. ``nodes`` must be a non-empty dict; a name that repeats after
           normalization or already exists raises ``ValueError`` (no upsert).
        2. Coerce each entry (same forms as the constructor).
        3. Append the records; ``start`` and the collision order are untouched.
        """
        if not isinstance(nodes, dict):
            raise TypeError(f"nodes must be a dict, got {type(nodes)!r}")
        if not nodes:
            raise ValueError("nodes must not be empty")
        staged: dict[str, Graph.Node] = {}
        for raw_name, entry in nodes.items():
            name = self._node_name(self.name, raw_name)
            if name in staged:
                raise ValueError(f"{self.full_name}: duplicate node name {name!r}")
            if name in self._nodes:
                raise ValueError(f"{self.full_name}: {name!r} is already a node")
            staged[name] = Graph.Node(self._coerce_node(self.name, name, entry), None, (), ())
        self._nodes.update(staged)
        logger.debug("%s: added nodes %s", self.full_name, list(staged))

    def remove_nodes(self, names: list[str]) -> None:
        """Remove nodes together with everything that names them.

        1. ``names`` must be a non-empty list of existing node names, without
           repeats.
        2. Each node goes with its own outgoing edges, routers and state map;
           fixed edges from other nodes that point to it are dropped.
        3. The names leave ``start`` and the collision order (an emptied start
           stays legal and raises only at run time).

        A router on another node that later returns a removed name fails at run
        time with the "not a node" ``ValueError``.
        """
        if not isinstance(names, list):
            raise TypeError(f"names must be a list, got {type(names)!r}")
        if not names:
            raise ValueError("names must not be empty")
        for name in names:
            self._require_node(name)
        keys = [normalize_name_key(name) for name in names]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{self.full_name}: names must not repeat a node: {names!r}")
        gone = set(keys)
        replacements = {
            node_name: replace(
                node, outgoing=tuple(t for t in node.outgoing if t not in gone)
            )
            for node_name, node in self._nodes.items()
            if node_name not in gone and gone.intersection(node.outgoing)
        }
        start = tuple(n for n in self._start if n not in gone)
        order = self._collision_handling_order
        if order is not None:
            order = tuple(n for n in order if n not in gone) or None
        for key in gone:
            del self._nodes[key]
        self._nodes.update(replacements)
        self._start = start
        self._collision_handling_order = order
        logger.debug("%s: removed nodes %s", self.full_name, sorted(gone))

    def replace_node(
        self,
        name: str,
        invokable: AtomicInvokable | Callable[..., Any],
        state_map: Binding | None = None,
    ) -> None:
        """Replace a node's definition; the old state map is discarded.

        Edges, routers, incoming edges, declaration position and the entries in
        ``start`` and the collision order are kept. ``state_map=None`` leaves the
        node with no state map (a mapping response is merged whole).
        """
        node = self._require_node(name)
        name = normalize_name_key(name)
        invokable = self._coerce_node(self.name, name, invokable)
        state_map = normalize_binding(state_map, label=f"{self.name} node {name!r} state map")
        self._nodes[name] = replace(node, invokable=invokable, state_map=state_map)
        logger.debug("%s: replaced node %r", self.full_name, name)

    def set_state_maps(self, state_maps: dict[str, Binding | None]) -> None:
        """Set state maps by node name (``None`` clears one); other nodes are untouched."""
        if isinstance(state_maps, dict) and not state_maps:
            raise ValueError("state_maps must not be empty")
        checked = self._check_state_maps(self.name, state_maps, self._nodes, allow_clear=True)
        for name, binding in checked.items():
            self._nodes[name] = replace(self._nodes[name], state_map=binding)
        logger.debug("%s: set state maps for %s", self.full_name, list(checked))

    # ---------------------------------------------------------------- #
    # Edge mutators (relations are sets: return True if changed)
    # ---------------------------------------------------------------- #
    def add_edges(
        self, edges: list[tuple[str, str | AtomicInvokable | Callable[..., Any]]]
    ) -> bool:
        """Add fixed edges (``str`` target) and routers (anything else).

        A fixed edge already present, or a router invokable already stored on
        the source (by identity), is a no-op. A callable is coerced into a new
        router each time. Returns ``True`` when anything was added.
        """
        pairs = self._check_edge_list(edges)
        working = dict(self._nodes)
        counter = self._router_count
        changed = False
        for source, target in pairs:
            source, target = self._check_edge_ends(source, target, self._nodes)
            node = working[source]
            if isinstance(target, str):
                if target in node.outgoing:
                    continue
                working[source] = replace(node, outgoing=node.outgoing + (target,))
            else:
                if isinstance(target, AtomicInvokable) and any(r is target for r in node.routers):
                    continue
                router = self._coerce_router(self.name, target, counter)
                counter += 1
                working[source] = replace(node, routers=node.routers + (router,))
            changed = True
        self._nodes.update(working)
        self._router_count = counter
        logger.debug("%s: add_edges changed=%s", self.full_name, changed)
        return changed

    def remove_edges(self, edges: list[tuple[str, str | AtomicInvokable]]) -> bool:
        """Remove fixed edges (``str`` target) and stored routers (matched by identity).

        An absent relation is a no-op. A raw callable cannot match a router (it
        was coerced); pass the invokable from ``graph.nodes[source].routers``.
        Returns ``True`` when anything was removed.
        """
        pairs = self._check_edge_list(edges)
        working = dict(self._nodes)
        changed = False
        for source, target in pairs:
            self._require_node(source)
            source = normalize_name_key(source)
            node = working[source]
            if isinstance(target, str):
                self._require_node(target)
                target = normalize_name_key(target)
                if target in node.outgoing:
                    working[source] = replace(
                        node, outgoing=tuple(t for t in node.outgoing if t != target)
                    )
                    changed = True
            elif isinstance(target, AtomicInvokable):
                if any(r is target for r in node.routers):
                    working[source] = replace(
                        node, routers=tuple(r for r in node.routers if r is not target)
                    )
                    changed = True
            else:
                raise TypeError(
                    f"remove_edges target must be a node name or a stored router invokable "
                    f"(see graph.nodes[{source!r}].routers), got {type(target)!r}"
                )
        self._nodes.update(working)
        logger.debug("%s: remove_edges changed=%s", self.full_name, changed)
        return changed

    @staticmethod
    def _check_edge_list(edges: Any) -> list[tuple[Any, Any]]:
        """``edges`` must be a non-empty list of ``(source, target)`` tuples."""
        if not isinstance(edges, list):
            raise TypeError(f"edges must be a list, got {type(edges)!r}")
        if not edges:
            raise ValueError("edges must not be empty")
        for edge in edges:
            if not isinstance(edge, tuple):
                raise TypeError(f"each edge must be a (source, target) tuple, got {edge!r}")
            if len(edge) != 2:
                raise ValueError(f"each edge must be (source, target); got length {len(edge)}")
        return edges

    # ---------------------------------------------------------------- #
    # Knob mutators
    # ---------------------------------------------------------------- #
    def set_start(self, start: str | list[str] | None) -> None:
        """Set the round-0 nodes (validated as at construction); empty clears them."""
        self._start = self._check_start(start, self._nodes)

    def set_returns(self, returns: str | list[str] | None) -> None:
        """Set the result selection (validated as at construction)."""
        self._returns = self._check_returns(returns)

    def set_collision_handling_order(self, order: list[str] | None) -> None:
        """Set the collision order (validated as at construction)."""
        self._collision_handling_order = self._check_order(order, self._nodes)

    # ---------------------------------------------------------------- #
    # Run helpers
    # ---------------------------------------------------------------- #
    def _seed_state(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Seed state from filtered inputs, flattening the ``**kwargs`` payload."""
        state = dict(inputs)
        varkw = next(
            (p.name for p in self.parameters if p.kind == Param.VAR_KEYWORD), None
        )
        if varkw is not None and varkw in state:
            payload = state.pop(varkw)
            clash = sorted(set(payload) & set(state))
            if clash:
                raise TypeError(
                    f"{self.full_name}: extra input keys collide with named parameters: {clash!r}"
                )
            state.update(payload)
        return self._normalize_state_keys(state, f"{self.full_name} inputs")

    def _bind(self, node_name: str, node: Graph.Node, response: Any) -> dict[str, Any]:
        """Apply the node's binding to its response and return the state writes."""
        binding = node.state_map
        if binding is None:
            if not isinstance(response, Mapping):
                raise TypeError(
                    f"{self.full_name}: node {node_name!r} is unbound and returned "
                    f"{type(response)!r}; give it a state map (state_maps={{{node_name!r}: 'key'}}) "
                    "to store a non-mapping response"
                )
            writes = dict(response)
            return self._normalize_state_keys(
                writes, f"{self.full_name} node {node_name!r} writes"
            )
        writes = slice_response(
            response,
            binding,
            label=f"{self.full_name} node {node_name!r} state map",
            on_missing="skip",
        )
        if isinstance(binding, dict):
            skipped = set(binding.values()) - set(writes)
            if skipped:
                logger.debug(
                    "%s: node %r skipped missing selector(s) for %s",
                    self.full_name,
                    node_name,
                    sorted(skipped),
                )
        return self._normalize_state_keys(
            writes, f"{self.full_name} node {node_name!r} writes"
        )

    def _select_returns(
        self, state: dict[str, Any], returns: str | tuple[str, ...] | None
    ) -> Any:
        """Pick the result out of state; a requested key never written raises."""
        if returns is None:
            return dict(state)
        keys = (returns,) if isinstance(returns, str) else returns
        missing = [k for k in keys if k not in state]
        if missing:
            raise KeyError(f"{self.full_name}: returns key(s) {missing!r} were never populated")
        if isinstance(returns, str):
            return state[returns]
        return {k: state[k] for k in keys}

    def _router_choice(
        self, node_name: str, value: Any, nodes: dict[str, Graph.Node]
    ) -> str | None:
        """Validate one router result: a node name or ``None``."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError(
                f"{self.full_name}: router on node {node_name!r} must return a node name "
                f"or None, got {type(value)!r}"
            )
        key = normalize_name_key(value)
        if key not in nodes:
            raise ValueError(
                f"{self.full_name}: router on node {node_name!r} returned {value!r}, "
                "which is not a node"
            )
        return key

    # ---------------------------------------------------------------- #
    # Run
    # ---------------------------------------------------------------- #
    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Sync is the async path bridged; there is no second engine."""
        return run_coro_sync(self._async_invoke_impl(inputs))

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run supersteps until nothing is ready; raise at the depth cap."""
        # 1. snapshot of topology and knobs
        nodes = dict(self._nodes)
        start = self._start
        returns = self._returns
        depth = self._max_traversal_depth
        order = self._collision_handling_order or ()
        if not start:
            raise RuntimeError(f"{self.full_name}: no start nodes; call set_start(...) first")
        rank = {n: i for i, n in enumerate([*order, *(n for n in nodes if n not in order)])}

        # 2. state and loop bookkeeping
        state = self._seed_state(inputs)
        ready: set[str] = set(start)
        trace: list[tuple[str, ...]] = []

        while True:
            # 3. this superstep's nodes, in declaration order
            names = [n for n in nodes if n in ready]
            trace.append(tuple(names))
            logger.debug("%s: superstep %d fires %s", self.full_name, len(trace), names)

            # 4. run concurrently against one frozen snapshot
            snapshot = dict(state)
            results = await asyncio.gather(
                *(nodes[n].invokable.async_invoke(snapshot) for n in names)
            )

            # 5. bind, then merge so the highest-ranked writer is applied last
            writes = {
                n: self._bind(n, nodes[n], r.result) for n, r in zip(names, results)
            }
            for n in sorted(names, key=rank.__getitem__, reverse=True):
                state.update(writes[n])

            # 6. routers read the merged state
            calls = [(n, router) for n in names for router in nodes[n].routers]
            router_results = await asyncio.gather(
                *(router.async_invoke(dict(state)) for _, router in calls)
            )

            # 7. next ready set
            next_ready: set[str] = set()
            for n in names:
                next_ready.update(nodes[n].outgoing)
            for (n, _), router_result in zip(calls, router_results):
                choice = self._router_choice(n, router_result.result, nodes)
                if choice is not None:
                    next_ready.add(choice)

            # 8. finish, or raise at the cap, or continue
            if not next_ready:
                break
            if len(trace) >= depth:
                raise TraversalLimitError(
                    f"{self.full_name}: reached max_traversal_depth={depth} with "
                    f"nodes still ready: {sorted(next_ready)!r}",
                    limit=depth,
                    pending=tuple(sorted(next_ready)),
                )
            ready = next_ready

        # 9. result
        return {
            "result": self._select_returns(state, returns),
            "trace": tuple(trace),
        }

    # ---------------------------------------------------------------- #
    # Serialization
    # ---------------------------------------------------------------- #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """The base entry plus the current topology (``nodes`` and routers as refs), the
        knobs and ``parameters`` (``None`` when they are the single ``**kwargs``)."""
        d = super()._to_entry(ref)
        edges: list[list[Any]] = []
        for node_name, node in self._nodes.items():
            edges.extend([node_name, target] for target in node.outgoing)
            edges.extend([node_name, ref(router)] for router in node.routers)
        d["nodes"] = {node_name: ref(node.invokable) for node_name, node in self._nodes.items()}
        d["state_maps"] = {
            node_name: write_binding(node.state_map, label=f"{self.full_name} node {node_name!r}")
            for node_name, node in self._nodes.items()
            if node.state_map is not None
        }
        d["edges"] = edges
        d["start"] = list(self._start)
        d["returns"] = list(self._returns) if isinstance(self._returns, tuple) else self._returns
        d["max_traversal_depth"] = self._max_traversal_depth
        d["collision_handling_order"] = (
            None if self._collision_handling_order is None else list(self._collision_handling_order)
        )
        d["parameters"] = (
            None if self._parameters == self._default_parameters()
            else write_parameters(self._parameters, label=self.full_name)
        )
        return d
