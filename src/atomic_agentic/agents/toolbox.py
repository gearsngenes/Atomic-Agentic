"""
ToolBox: the registry of tools a ``ToolAgent`` can call.

Maps each tool's own ``name`` (never the dotted ``full_name``) to its
``AtomicInvokable``, and is a read-only ``Mapping`` over that, so the statement
core can take it wherever it takes a name-to-tool dict. A box starts empty or
seeded from one batch (a duplicate name in that batch raises); later additions
go through ``register_tool``/``register_tools``, which pick the duplicate
handling per call (``name_collision_policy``: ``"raise"`` (default), ``"skip"``
or ``"replace"``).

Every name is checked with ``check_script_tool_name``: a name a statement could
never reach (a parser sentinel or an allowed Python builtin)
is rejected before anything is added.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import ClassVar, Literal, Optional

from ..adapters import to_tool, to_tools
from ..a2a import A2AClientHub
from ..exceptions import ToolRegistrationError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..utils.core import normalize_name_key
from ..utils.script import check_script_tool_name

_ToolSource = AtomicInvokable | Callable | MCPClientHub | A2AClientHub


class ToolBox(Mapping[str, AtomicInvokable]):
    """Registered tools keyed by tool name; lookups match any NFKC-equivalent spelling. See the module docstring."""

    _COLLISION_POLICIES: ClassVar[tuple[str, ...]] = ("raise", "skip", "replace")

    def __init__(self, tools: Optional[Iterable[_ToolSource]] = None) -> None:
        """An empty box, or one seeded with ``tools`` under the ``"raise"`` policy."""
        self._tools: dict[str, AtomicInvokable] = {}
        if tools is not None:
            self.register_tools(list(tools))

    # ------------------------------------------------------------------ #
    # Mapping protocol
    # ------------------------------------------------------------------ #
    def __getitem__(self, name: str) -> AtomicInvokable:
        if not isinstance(name, str):
            raise KeyError(name)
        return self._tools[normalize_name_key(name)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #
    def register_tool(
        self,
        tool: _ToolSource,
        name: str | None = None,
        description: str | None = None,
        *,
        name_collision_policy: Literal["raise", "skip", "replace"] = "raise",
    ) -> bool:
        """
        Register exactly one tool, stored under its own ``name``. An
        ``AtomicInvokable`` given no ``name`` or ``description`` is stored as-is
        (an agent is not wrapped); otherwise ``to_tool(tool, name, description)``
        builds the tool. This is how a single MCP/A2A tool is registered: pass
        the hub and ``name`` selects the remote tool or skill. The result goes
        through ``register_tools``, which owns validation and the collision
        policy.

        Returns whether the tool was newly registered (``False`` only when
        ``name_collision_policy="skip"`` hits an existing name).
        """
        if name is None and description is None and isinstance(tool, AtomicInvokable):
            converted = tool
        else:
            converted = to_tool(tool, name, description)
        return self.register_tools([converted], name_collision_policy=name_collision_policy)

    def register_tools(
        self,
        tools: list[_ToolSource],
        *,
        name_collision_policy: Literal["raise", "skip", "replace"] = "raise",
    ) -> bool:
        """
        Register a mixed batch of invokables, callables and hub objects in one
        pass. Items convert in caller order: an invokable is stored as-is, a
        callable becomes a ``Tool``, and a hub expands into every tool it
        exposes, each under its own bare ``name`` (``<hub.name>_<remote name>``,
        or the raw remote name for an unnamed hub). Conversion errors propagate
        unwrapped.

        1. Convert the whole batch (hubs expanded).
        2. Check every candidate name with ``check_script_tool_name``.
        3. A duplicate name inside the batch raises, whatever the policy.
        4. Against the existing tools: ``"raise"`` raises, ``"skip"`` leaves the
           existing tool and reports it, ``"replace"`` overwrites.
        5. Only then is the box mutated, so a failing batch changes nothing.

        Returns ``True`` iff every item was newly registered (only ``"skip"``
        can make this ``False``).
        """
        policy = self._normalize_collision_policy(name_collision_policy)

        converted: list[AtomicInvokable] = []
        for item in tools:
            if isinstance(item, AtomicInvokable):
                converted.append(item)
            else:
                converted.extend(to_tools([item]))

        candidates: list[tuple[str, AtomicInvokable]] = []
        for invokable in converted:
            check_script_tool_name(invokable.name)
            candidates.append((invokable.name, invokable))

        seen: set[str] = set()
        for tool_name, _ in candidates:
            if tool_name in seen:
                raise ToolRegistrationError(
                    f"ToolBox: duplicate tool name in incoming batch: {tool_name!r}."
                )
            seen.add(tool_name)

        any_skipped = False
        vetted: list[tuple[str, AtomicInvokable]] = []
        for tool_name, invokable in candidates:
            if tool_name in self._tools:
                if policy == "raise":
                    raise ToolRegistrationError(
                        f"ToolBox: tool already registered: {tool_name!r}."
                    )
                if policy == "skip":
                    any_skipped = True
                    continue
            vetted.append((tool_name, invokable))

        for tool_name, invokable in vetted:
            self._tools[tool_name] = invokable

        return not any_skipped

    def remove_tool(self, tool_id: str) -> bool:
        """Remove the tool stored under ``tool_id``; ``False`` if it was absent."""
        return self._tools.pop(normalize_name_key(tool_id), None) is not None

    def clear_tools(self) -> None:
        """Remove every tool."""
        self._tools.clear()

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render(self) -> str:
        """
        Every tool for prompt injection, one block per tool (its ``signature``
        line plus an indented triple-quoted description), joined by a ``---``
        line; an empty box renders ``""``. Every name is bare, never dotted.
        """
        blocks = [
            f"{tool.signature}\n{self._render_docstring_block(tool.description)}"
            for tool in self._tools.values()
        ]
        return "\n---\n".join(blocks)

    @classmethod
    def _normalize_collision_policy(cls, name_collision_policy: str) -> str:
        policy = name_collision_policy.lower().strip()
        if policy not in cls._COLLISION_POLICIES:
            raise ToolRegistrationError(
                f"name_collision_policy must be one of: "
                f"{', '.join(repr(p) for p in cls._COLLISION_POLICIES)}."
            )
        return policy

    @staticmethod
    def _render_docstring_block(description: str) -> str:
        """
        ``description`` as a 4-space-indented triple-quoted block. A single-line
        description closes on the same line (``    \"\"\"text\"\"\"``); a multi-line
        one continues indented (blank lines left bare) with the closing
        triple-quote on its own indented line.
        """
        lines = description.splitlines() or [""]
        if len(lines) == 1:
            return f'    """{lines[0]}"""'

        continuation = "\n".join(
            f"    {line}" if line.strip() else line for line in lines[1:]
        )
        return f'    """{lines[0]}\n{continuation}\n    """'
