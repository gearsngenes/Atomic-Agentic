from __future__ import annotations

from typing import Any, Callable

from ..invokables.atomic_invokable import AtomicInvokable
from ..models.parameters import Param
from ..adapters import to_tool
from ..utils.binding import Binding, normalize_binding, write_binding
from ..utils.serialization import write_parameters
from .graph import Graph

__all__ = ["Pipeline"]


class Pipeline(AtomicInvokable):
    """Fixed ordered chain of invokables, run as a linear private ``Graph``.

    Construction contract
    ---------------------
    - ``steps`` is a non-empty list of invokables and callables. A callable
      becomes a ``Tool`` named ``<pipeline name>_{i}``, and the private graph's
      node names match. A tuple entry raises ``TypeError``: bindings live in
      ``state_maps``. The same instance may appear more than once.
    - ``state_maps`` is an optional dict of step index to binding (a ``str``
      stores the whole response under that key, a ``list[str]`` keeps those
      keys, a ``dict`` is ``{selector: destination}``, ``{}`` writes nothing).
      Negative indices count from the end. The last step takes no state map
      (``ValueError``): its response is returned whole, so reshape it with a
      final callable step. A key that is not an int (a ``bool`` included) raises
      ``TypeError``; an out-of-range key, two keys naming one step, or a
      ``None`` value raises (``ValueError``, ``ValueError``, ``TypeError``).
    - The pipeline holds its graph by composition and has no mutators: topology,
      step instances and state maps are fixed at construction (shallow
      immutability: nested invokables keep their own mutability).
    - ``parameters`` default to step 0's. Pass ``parameters=[...]`` to accept
      inputs step 0 does not declare (they are forwarded through the shared
      state to every later step); undeclared inputs are dropped.
    - ``return_type`` is the last step's own.

    Runtime contract
    ----------------
    - State flows through the graph's shared state: a later step may read any
      earlier state-mapped key by name, and the call inputs stay visible to every
      step. A step with no state map must return a mapping (merged into state)
      or the graph raises ``TypeError`` naming it; give it a state map to store
      a non-mapping response.
    - The last step's raw response is the result, whatever its type. The result
      is a plain ``AtomicResult`` (no trace).
    """

    def __init__(
        self,
        name: str,
        description: str,
        steps: list[AtomicInvokable | Callable[..., Any]],
        state_maps: dict[int, Binding] | None = None,
        *,
        parameters: list[Param] | None = None,
        hide_defaults: bool | None = None,
    ) -> None:
        # 1. steps shape
        if not isinstance(steps, list):
            raise TypeError(f"steps must be a non-empty list, got {type(steps)!r}")
        if not steps:
            raise ValueError("steps must not be empty")

        # 2. coerce each step
        built: list[AtomicInvokable] = []
        for index, entry in enumerate(steps):
            if not isinstance(entry, Callable):
                raise TypeError(f"step {index} of pipeline {name!r}: expected a callable "
                                f"or AtomicInvokable, got {type(entry)!r}")
            built.append(
                entry
                if isinstance(entry, AtomicInvokable)
                else to_tool(
                    entry,
                    name=f"{name}_{index}",
                    description=f"Step {index} of pipeline {name}",
                )
            )
        steps_tuple = tuple(built)

        # 3. state maps: resolve indices, refuse the last step
        maps = self._check_state_maps(name, state_maps, len(steps_tuple))

        # 4. private graph: the last response is stored under the reserved result key
        node_names = [f"{name}_{i}" for i in range(len(steps_tuple))]
        graph_maps = {node_names[i]: binding for i, binding in maps.items()}
        graph_maps[node_names[-1]] = "__result__"
        if parameters is None:
            parameters = steps_tuple[0].parameters
        # unset: follow the first step, only while the parameters are still its own
        if hide_defaults is None:
            hide_defaults = steps_tuple[0].hide_defaults and parameters == steps_tuple[0].parameters
        graph = Graph(
            name,
            description,
            dict(zip(node_names, steps_tuple)),
            edges=list(zip(node_names, node_names[1:])),
            start=node_names[0],
            state_maps=graph_maps,
            parameters=parameters,
            returns="__result__",
            max_traversal_depth=len(steps_tuple),
        )

        # 5. base init
        super().__init__(
            hide_defaults=hide_defaults,
            name=name,
            description=description,
            parameters=parameters,
            return_type=steps_tuple[-1].return_type,
        )
        self._graph = graph
        self._steps: tuple[AtomicInvokable, ...] = steps_tuple
        self._state_maps: dict[int, Binding] = maps

    @staticmethod
    def _check_state_maps(name: str, state_maps: Any, count: int) -> dict[int, Binding]:
        """Resolve ``state_maps`` to a dict of non-negative step index to binding."""
        if state_maps is None:
            return {}
        if not isinstance(state_maps, dict):
            raise TypeError(f"state_maps must be a dict, got {type(state_maps)!r}")
        resolved: dict[int, Binding] = {}
        for key, value in state_maps.items():
            if isinstance(key, bool) or not isinstance(key, int):
                raise TypeError(f"{name}: state_maps keys must be int step indices, got {key!r}")
            index = key + count if key < 0 else key
            if not 0 <= index < count:
                raise ValueError(f"{name}: state_maps key {key} is out of range for {count} steps")
            if index in resolved:
                raise ValueError(f"{name}: state_maps has two keys for step {index}")
            if index == count - 1:
                raise ValueError(
                    f"{name}: the last step's response is returned whole and takes no state "
                    "map; add a final callable step to reshape it"
                )
            if value is None:
                raise TypeError(
                    f"{name}: state map for step {index} must not be None; "
                    "leave the step out of state_maps instead"
                )
            resolved[index] = normalize_binding(
                value, label=f"{name} step {index} state map"
            )
        return dict(sorted(resolved.items()))

    @property
    def steps(self) -> tuple[AtomicInvokable, ...]:
        """The fixed tuple of step invokables."""
        return self._steps

    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the private graph and return its selected result."""
        return {"result": self._graph.invoke(inputs).result}

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Async twin of ``_invoke_impl``."""
        return {"result": (await self._graph.async_invoke(inputs)).result}

    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """The base entry plus ``steps`` (refs), ``state_maps`` as ``[index, binding]``
        and ``parameters`` (``None`` when they are step 0's)."""
        d = super()._to_entry(ref)
        d["steps"] = [ref(step) for step in self._steps]
        d["state_maps"] = [
            [index, write_binding(binding, label=f"{self.full_name} step {index}")]
            for index, binding in self._state_maps.items()
        ]
        d["parameters"] = (
            None if self._parameters == self._steps[0].parameters
            else write_parameters(self._parameters, label=self.full_name)
        )
        return d
