"""
Sandbox: the tools a ``ToolAgent`` can call and what a script run by it may do.

One mutable object per agent (or shared by several; sharing shares the tool
registry). It holds:

- the tools, keyed by each tool's own ``name`` (never the dotted ``full_name``),
  as a read-only ``Mapping`` of name to ``AtomicInvokable``; ``register_tool`` /
  ``register_tools`` pick the duplicate handling per call
  (``name_collision_policy``: ``"raise"`` (default), ``"skip"`` or
  ``"replace"``) and every name is checked with ``check_script_tool_name``;
- the immutable ``is_codeact`` flag, which picks the constant tables
  (``constants/sandbox.py``) read for the builtins and attributes;
- ``builtin_level`` (``"none"``, ``"standard"``, ``"file"``) and ``attr_level``
  (``"none"``, ``"read_only"``, ``"read_mutate"``), each a validated property;
- your own types: ``allow`` / ``revoke`` attribute names for a type you define
  (``None`` is the unknown-type box). They apply at every level; built-in types
  are owned by the attribute level and refused.

The three derived read surfaces (``builtins``, ``attr_table``, ``unknown_attrs``)
are what the gates and the parsers read. Every change (a level or ``allow`` /
``revoke``) replaces the underlying sets, never edits them, then rebuilds the
two gates, so ``dispatch_tools`` always reflects the settings in force (a gate
fetched earlier keeps its old tables). No name starting with ``_`` can ever be
allowed, so dunder and private names are absent from every table by
construction.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Optional

from ..a2a import A2AClientHub
from ..adapters import to_tool, to_tools
from ..constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from ..constants.sandbox import (
    ATTR_LEVELS,
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    FILE_ATTRS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
)
from ..exceptions import ToolRegistrationError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..utils.core import normalize_name_key
from ..utils.script import check_script_tool_name
from .tools import make_attr_gate, make_builtin_gate

__all__ = ["Sandbox"]

_ToolSource = AtomicInvokable | Callable | MCPClientHub | A2AClientHub


def _name_set(value: Iterable[str], label: str) -> frozenset[str]:
    """Normalize a collection of names to a frozenset; each must be a ``str`` identifier not starting with ``_``."""
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an iterable of names, not a bare {type(value).__name__}.")
    try:
        members = list(value)
    except TypeError:
        raise TypeError(f"{label} must be an iterable of names, got {type(value).__name__}.") from None
    for name in members:
        if not isinstance(name, str):
            raise TypeError(f"{label} names must be str, got {type(name).__name__}: {name!r}.")
        if not name.isidentifier():
            raise ValueError(f"{label}: {name!r} is not an identifier.")
        if name.startswith("_"):
            raise ValueError(f"{label}: {name!r} starts with '_' and can never be allowed.")
    return frozenset(members)


def _has_attribute(owner: type, name: str) -> bool:
    """A class attribute of ``owner`` or a field annotated anywhere along its MRO."""
    return hasattr(owner, name) or any(name in inspect.get_annotations(base) for base in owner.__mro__)


def _type_label(owner: type | None) -> str:
    """A snapshot key: ``"None"`` for the box, the bare qualname for a builtin type, else ``module.qualname``."""
    if owner is None:
        return "None"
    if owner.__module__ == "builtins":
        return owner.__qualname__
    return f"{owner.__module__}.{owner.__qualname__}"


def _check_level(value: str, levels: tuple[str, ...], label: str) -> str:
    """``value`` if it is one of ``levels``; ``TypeError`` for a non-``str``, ``ValueError`` for an unknown name."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}.")
    if value not in levels:
        raise ValueError(f"{label} must be one of {', '.join(repr(v) for v in levels)}; got {value!r}.")
    return value


class Sandbox(Mapping[str, AtomicInvokable]):
    """Tools plus the level settings that bound a script. Lookups match any NFKC-equivalent spelling. See the module docstring."""

    _COLLISION_POLICIES: ClassVar[tuple[str, ...]] = ("raise", "skip", "replace")

    def __init__(
        self,
        tools: Optional[Iterable[_ToolSource]] = None,
        *,
        is_codeact: bool = False,
        builtin_level: str = "standard",
        attr_level: str = "read_mutate",
    ) -> None:
        """
        1. ``is_codeact`` must be a ``bool``.
        2. Validate both levels.
        3. Start with no tools and no user types, compute the derived tables.
        4. Seed ``tools`` under the ``"raise"`` policy.
        """
        if type(is_codeact) is not bool:
            raise TypeError(f"is_codeact must be a bool, got {type(is_codeact).__name__}.")
        self._is_codeact = is_codeact
        self._builtin_level = _check_level(builtin_level, BUILTIN_LEVELS, "builtin_level")
        self._attr_level = _check_level(attr_level, ATTR_LEVELS, "attr_level")
        self._tools: dict[str, AtomicInvokable] = {}
        self._user_attrs: Mapping[type | None, frozenset[str]] = MappingProxyType({})
        self._refresh()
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
                    f"Sandbox: duplicate tool name in incoming batch: {tool_name!r}."
                )
            seen.add(tool_name)

        any_skipped = False
        vetted: list[tuple[str, AtomicInvokable]] = []
        for tool_name, invokable in candidates:
            if tool_name in self._tools:
                if policy == "raise":
                    raise ToolRegistrationError(
                        f"Sandbox: tool already registered: {tool_name!r}."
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
    # Settings
    # ------------------------------------------------------------------ #
    @property
    def is_codeact(self) -> bool:
        """Which constant tables this sandbox reads. Fixed at construction."""
        return self._is_codeact

    @property
    def builtin_level(self) -> str:
        """``"none"`` (tools only), ``"standard"`` or ``"file"`` (adds ``open``)."""
        return self._builtin_level

    @builtin_level.setter
    def builtin_level(self, value: str) -> None:
        self._builtin_level = _check_level(value, BUILTIN_LEVELS, "builtin_level")
        self._refresh()

    @property
    def attr_level(self) -> str:
        """``"none"``, ``"read_only"`` (no in-place methods) or ``"read_mutate"``."""
        return self._attr_level

    @attr_level.setter
    def attr_level(self, value: str) -> None:
        self._attr_level = _check_level(value, ATTR_LEVELS, "attr_level")
        self._refresh()

    @property
    def builtins(self) -> frozenset[str]:
        """The builtins a script may call at the current level."""
        return self._builtins

    @property
    def attr_table(self) -> Mapping[type, frozenset[str]]:
        """Type to allowed attribute names: the level's table plus your own types. No ``None`` key."""
        return self._attr_table

    @property
    def unknown_attrs(self) -> frozenset[str]:
        """Names allowed on a value whose type has no entry (the unknown-type box)."""
        return self._unknown_attrs

    def allow(self, type_: type | None, names: Iterable[str]) -> None:
        """
        Add attribute names (methods or data attributes) for one of your own
        types; ``None`` addresses the unknown-type box. Applies at every level.

        1. ``type_`` is ``None`` or a type that is not a built-in type (the
           attribute level owns those); each name must exist on it.
        2. Nothing new: return. Otherwise replace the table and refresh.
        """
        added = self._checked_attrs(type_, names)
        current = self._user_attrs.get(type_, frozenset())
        if added <= current:
            return
        self._user_attrs = MappingProxyType({**self._user_attrs, type_: current | added})
        self._refresh()

    def revoke(self, type_: type | None, names: Optional[Iterable[str]] = None) -> None:
        """
        Remove names added through ``allow``; ``names=None`` removes every
        addition for ``type_`` (a no-op when there is none).

        1. Validate ``type_`` and ``names`` as ``allow`` does.
        2. A name that was never added raises ``ValueError``.
        3. Replace the table (dropping the key once empty) and refresh.
        """
        if names is None:
            self._checked_attrs(type_, ())
        current = self._user_attrs.get(type_, frozenset())
        removing = current if names is None else self._checked_attrs(type_, names)
        never_added = sorted(removing - current)
        if never_added:
            raise ValueError(f"Sandbox: attribute(s) were never added: {', '.join(never_added)}.")
        if not removing:
            return
        table = {**self._user_attrs, type_: current - removing}
        if not table[type_]:
            del table[type_]
        self._user_attrs = MappingProxyType(table)
        self._refresh()

    @property
    def dispatch_tools(self) -> dict[str, AtomicInvokable]:
        """The tools a statement step can dispatch to: the registered tools plus
        this sandbox's builtin and attribute gates under their reserved names."""
        return {
            **self._tools,
            PY_BUILTIN_ALIAS: self._builtin_gate,
            ATTR_ALIAS: self._attr_gate,
        }

    def _checked_attrs(self, type_: type | None, names: Iterable[str]) -> frozenset[str]:
        """``names`` validated for ``type_`` (raises before anything changes)."""
        if type_ is not None:
            if not isinstance(type_, type):
                raise TypeError(f"Sandbox: type_ must be a type or None, got {type(type_).__name__}.")
            if type_.__module__ == "builtins":
                raise ValueError(
                    f"Sandbox: {type_.__name__} is a built-in type; set attr_level instead."
                )
        label = "None" if type_ is None else type_.__name__
        checked = _name_set(names, f"attrs[{label}]")
        if type_ is not None:
            for name in sorted(checked):
                if not _has_attribute(type_, name):
                    raise ValueError(f"Sandbox: {label} has no attribute {name!r}.")
        return checked

    def _refresh(self) -> None:
        """
        The one place derived state is recomputed.

        1. Builtins and the base attribute table come from the flag's tables at the current levels.
        2. At the ``"file"`` builtin level the file-object names join the table.
        3. Your own types join it; the ``None`` key is the unknown box.
        4. Both gates are rebuilt from the result.
        """
        builtins_by_level = CODE_BUILTINS if self._is_codeact else STATEMENT_BUILTINS
        attrs_by_level = CODE_ATTRS if self._is_codeact else STATEMENT_ATTRS
        table: dict[type, frozenset[str]] = dict(attrs_by_level[self._attr_level])
        extras = [self._user_attrs]
        if self._builtin_level == "file":
            extras.insert(0, FILE_ATTRS[self._attr_level])
        for extra in extras:
            for owner, names in extra.items():
                if owner is not None:
                    table[owner] = table.get(owner, frozenset()) | names
        self._builtins = builtins_by_level[self._builtin_level]
        self._attr_table = MappingProxyType(table)
        self._unknown_attrs = self._user_attrs.get(None, frozenset())
        self._builtin_gate = make_builtin_gate(self)
        self._attr_gate = make_attr_gate(self)

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Debugging snapshot: each tool's snapshot by name, the flag, both levels and your own types."""
        user_types = {_type_label(owner): sorted(names) for owner, names in self._user_attrs.items()}
        return {
            "tools": {name: tool.to_dict() for name, tool in self._tools.items()},
            "is_codeact": self._is_codeact,
            "builtin_level": self._builtin_level,
            "attr_level": self._attr_level,
            "user_types": dict(sorted(user_types.items())),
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
