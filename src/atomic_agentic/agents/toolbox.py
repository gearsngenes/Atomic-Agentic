"""
ToolBox: the registry of tools a ``ToolAgent`` can call.

Maps each tool's own ``name`` (never the dotted ``full_name``) to its
``AtomicInvokable``, and is a read-only ``Mapping`` over that, so the statement
core can take it wherever it takes a name-to-tool dict. A box starts empty or
seeded from one batch (a duplicate name in that batch raises); later additions
go through ``register_tool``/``register_tools``, which pick the duplicate
handling per call (``name_collision_policy``: ``"raise"`` (default), ``"skip"``
or ``"replace"``).

A box also holds a ``SandboxProfile`` (the builtins and attribute names a
statement may use), passed at construction by the owning agent class. The
profile is immutable and shared: the four mutators (``allow_builtins``,
``revoke_builtins``, ``allow_attrs``, ``revoke_attrs``) never change it, they
swap a changed copy into this box only, so one agent's change cannot reach
another's. Every mutator validates through the profile's own rules and raises
before swapping, so a failure changes nothing. Attribute additions never
include the class floor, which can never be revoked.

The box also owns the two gates that enforce the profile at run time (the
builtin and method dispatchers, ``agents/tools.py``): every swap goes through
``_set_profile``, which rebuilds both from the new profile, and ``dispatch_tools``
returns the registered tools plus those gates under their reserved names.

Every name is checked with ``check_script_tool_name`` against the profile's
current builtins: a name a statement could never reach (a parser sentinel or a
current builtin) is rejected before anything is added.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from typing import Any, ClassVar, Literal, Optional

from ..adapters import to_tool, to_tools
from ..a2a import A2AClientHub
from ..constants.agents import ATTR_CALL_ALIAS, PY_BUILTIN_ALIAS
from ..exceptions import ToolRegistrationError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..models.agents.sandbox import SandboxProfile
from ..utils.core import normalize_name_key
from ..utils.script import check_script_tool_name
from .tools import make_attr_gate, make_builtin_gate

_ToolSource = AtomicInvokable | Callable | MCPClientHub | A2AClientHub


class ToolBox(Mapping[str, AtomicInvokable]):
    """Registered tools keyed by tool name; lookups match any NFKC-equivalent spelling. See the module docstring."""

    _COLLISION_POLICIES: ClassVar[tuple[str, ...]] = ("raise", "skip", "replace")

    def __init__(
        self,
        sandbox_profile: SandboxProfile,
        tools: Optional[Iterable[_ToolSource]] = None,
    ) -> None:
        """An empty box, or one seeded with ``tools`` under the ``"raise"`` policy."""
        self._set_profile(sandbox_profile)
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
        2. Check every candidate name with ``check_script_tool_name`` against
           the current profile's builtins.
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
            check_script_tool_name(invokable.name, self._profile.builtins)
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
    # Sandbox
    # ------------------------------------------------------------------ #
    @property
    def sandbox_profile(self) -> SandboxProfile:
        """The profile in force: the one passed at construction until a mutator
        swaps in a changed copy. Read-only; the mutators are the whole API."""
        return self._profile

    def allow_builtins(self, names: Iterable[str]) -> None:
        """
        Add builtins beyond the profile's (a no-op for names already allowed).

        1. Validate through the profile's rules (real builtins, identifiers,
           no leading ``_``; a bare ``str`` is a ``TypeError``).
        2. A name that is a registered tool raises ``ValueError`` (the tool
           would become unreachable).
        3. Swap in the changed profile.
        """
        added = replace(self._profile, builtins=names).builtins
        clash = sorted(n for n in added if n in self)
        if clash:
            raise ValueError(f"ToolBox: builtin name(s) already registered as tools: {', '.join(clash)}.")
        self._set_profile(replace(self._profile, builtins=self._profile.builtins | added))

    def revoke_builtins(self, names: Iterable[str]) -> None:
        """
        Remove builtins, the profile's defaults included.

        1. Validate through the profile's rules.
        2. A name that is not currently allowed raises ``ValueError``.
        3. Swap in the changed profile.
        """
        removing = replace(self._profile, builtins=names).builtins
        absent = sorted(removing - self._profile.builtins)
        if absent:
            raise ValueError(f"ToolBox: not currently allowed builtins: {', '.join(absent)}.")
        self._set_profile(replace(self._profile, builtins=self._profile.builtins - removing))

    def allow_attrs(self, type_: type | None, names: Iterable[str]) -> None:
        """
        Add attribute names (methods or data attributes) for ``type_``;
        ``None`` addresses the unknown-type box.

        1. Validate through the profile's rules; names already in the class
           floor are not recorded.
        2. Nothing left: return. Otherwise swap in the changed profile.

        A subclass given its own entry does not inherit its parent's names; to
        extend them, include the parent's, e.g.
        ``allow_attrs(MyDict, [*profile.attr_table[dict], "extra"])``.
        """
        floor = type(self._profile).BASE_ATTRS.get(type_, frozenset())
        added = self._checked_attrs(type_, names) - floor
        if not added:
            return
        current = self._profile.extra_attrs.get(type_, frozenset())
        self._set_profile(
            replace(self._profile, extra_attrs={**self._profile.extra_attrs, type_: current | added})
        )

    def revoke_attrs(self, type_: type | None, names: Optional[Iterable[str]] = None) -> None:
        """
        Remove added attribute names only; ``names=None`` removes every
        addition for ``type_`` (a no-op when there is none).

        1. Validate through the profile's rules.
        2. A floor name raises ``ValueError`` (the floor cannot be dropped,
           even if the profile's own extras repeat it); so does a name that
           was never added.
        3. Swap in the changed profile, dropping the key once it is empty.
        """
        floor = type(self._profile).BASE_ATTRS.get(type_, frozenset())
        current = self._profile.extra_attrs.get(type_, frozenset())
        removing = current - floor if names is None else self._checked_attrs(type_, names)
        in_floor = sorted(removing & floor)
        if in_floor:
            raise ValueError(f"ToolBox: class-floor attribute(s) cannot be revoked: {', '.join(in_floor)}.")
        never_added = sorted(removing - current)
        if never_added:
            raise ValueError(f"ToolBox: attribute(s) were never added: {', '.join(never_added)}.")
        if not removing:
            return
        extras = {**self._profile.extra_attrs, type_: current - removing}
        if not extras[type_]:
            del extras[type_]
        self._set_profile(replace(self._profile, extra_attrs=extras))

    @property
    def dispatch_tools(self) -> dict[str, AtomicInvokable]:
        """The tools a statement step can dispatch to: the registered tools plus
        this box's builtin and method gates under their reserved names. The gates
        are rebuilt whenever a mutator swaps the profile, so they always enforce
        the profile in force."""
        return {**self._tools, PY_BUILTIN_ALIAS: self._builtin_gate, ATTR_CALL_ALIAS: self._attr_gate}

    def _set_profile(self, profile: SandboxProfile) -> None:
        """The one place the profile changes: store it and rebuild both gates from it."""
        self._profile = profile
        self._builtin_gate = make_builtin_gate(profile)
        self._attr_gate = make_attr_gate(profile)

    def _checked_attrs(self, type_: type | None, names: Iterable[str]) -> frozenset[str]:
        """Names for ``type_`` normalized by the profile's own validation (raises before any swap)."""
        return replace(self._profile, builtins=(), extra_attrs={type_: names}).extra_attrs[type_]

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Debugging snapshot: each registered tool's snapshot by name, and the profile in force."""
        return {
            "tools": {name: tool.to_dict() for name, tool in self._tools.items()},
            "sandbox_profile": self._profile.to_dict(),
        }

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
