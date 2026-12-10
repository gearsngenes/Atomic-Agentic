"""
Sandbox: the tools a ``ToolAgent`` can call and what a script run by it may do.

One mutable object per agent, or one given to several agents (the registry
and the settings are then shared). It holds:

- the tools, keyed by each tool's own ``name`` (never the dotted ``full_name``),
  as a read-only ``Mapping`` of name to ``AtomicInvokable``; ``register_tool`` /
  ``register_tools`` pick the duplicate handling per call
  (``name_collision_policy``: ``"raise"`` (default), ``"skip"`` or
  ``"replace"``) and every name is checked with ``check_script_tool_name``;
- the immutable ``is_codeact`` flag, which picks the constant tables
  (``constants/sandbox.py``) read for the builtins and attributes;
- ``builtin_level`` (``"none"``, ``"standard"``, ``"file"``) and ``attr_level``
  (``"none"``, ``"read_only"``, ``"read_mutate"``), each a validated property;
- your own types: ``allow`` / ``revoke`` names for a type you define
  (``None`` is the unknown-type box), each declared as an accessor, a mutator
  or an attribute (``TypeMembers``). They apply at every level; built-in types
  are owned by the attribute level and refused;
- ``render()``: the text the model is shown for this sandbox.

The derived read surfaces are what the gates and the parsers read: ``builtins``,
the flat ``attr_table`` / ``unknown_attrs``, and the by-kind ``members`` /
``unknown_members`` / ``user_members`` plus ``mutators`` (every mutator name,
which the readonly check uses). Every change (a level or ``allow`` /
``revoke``) replaces the underlying sets, never edits them, then rebuilds the
two gates, so ``dispatch_tools`` always reflects the settings in force (a gate
fetched earlier keeps its old tables). No name starting with ``_`` can ever be
allowed, so dunder and private names are absent from every table by
construction.
"""

from __future__ import annotations

import inspect
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Literal, Optional

from ..a2a import A2AClientHub
from ..adapters import to_tool, to_tools
from ..constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from ..constants.sandbox import (
    ATTR_LEVELS,
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    CODE_FILE_ATTRS,
    FILE_ATTRS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
)
from ..exceptions import ToolRegistrationError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..models.agents.sandbox import TypeMembers
from ..utils.core import normalize_name_key, validate_name
from ..utils.rendering import render_sandbox
from ..utils.script import check_script_tool_name
from .tools import make_attr_gate, make_builtin_gate

__all__ = ["Sandbox"]

_ToolSource = AtomicInvokable | Callable | MCPClientHub | A2AClientHub


def _check_level(value: str, levels: tuple[str, ...], label: str) -> str:
    """``value`` if it is one of ``levels``; ``TypeError`` for a non-``str``, ``ValueError`` for an unknown name."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}.")
    if value not in levels:
        raise ValueError(f"{label} must be one of {', '.join(repr(v) for v in levels)}; got {value!r}.")
    return value


class Sandbox(Mapping[str, AtomicInvokable]):
    """Tools plus the level settings that bound a script. Lookups match any NFKC-equivalent spelling. See the module docstring."""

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
        self._user_attrs: Mapping[type | None, TypeMembers] = MappingProxyType({})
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

        1. Check the policy and convert the whole batch (hubs expanded).
        2. Check every name with ``check_script_tool_name``; a duplicate name
           inside the batch raises, whatever the policy.
        3. Against the existing tools: ``"raise"`` raises, ``"skip"`` leaves the
           existing tool and reports it, ``"replace"`` overwrites.
        4. Only then is the registry mutated, so a failing batch changes nothing.

        Returns ``True`` iff every item was newly registered (only ``"skip"``
        can make this ``False``).
        """
        policy = name_collision_policy.lower().strip()
        if policy not in ("raise", "skip", "replace"):
            raise ToolRegistrationError(
                "name_collision_policy must be one of: 'raise', 'skip', 'replace'."
            )

        incoming: dict[str, AtomicInvokable] = {}
        for item in tools:
            for invokable in [item] if isinstance(item, AtomicInvokable) else to_tools([item]):
                check_script_tool_name(invokable.name)
                if invokable.name in incoming:
                    raise ToolRegistrationError(
                        f"Sandbox: duplicate tool name in incoming batch: {invokable.name!r}."
                    )
                incoming[invokable.name] = invokable

        clashes = [name for name in incoming if name in self._tools]
        if clashes and policy == "raise":
            raise ToolRegistrationError(f"Sandbox: tool already registered: {clashes[0]!r}.")
        if policy == "skip":
            for name in clashes:
                del incoming[name]

        self._tools.update(incoming)
        return not (policy == "skip" and clashes)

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
    def members(self) -> Mapping[type, TypeMembers]:
        """Every type's members at the current levels (builtin, file-object and your own types), by kind."""
        return self._members

    @property
    def unknown_members(self) -> TypeMembers:
        """The names allowed on a value whose type has no entry, by kind."""
        return self._unknown_members

    @property
    def user_members(self) -> Mapping[type | None, TypeMembers]:
        """What ``allow`` added, by type (``None`` is the unknown-type box)."""
        return self._user_attrs

    @property
    def mutators(self) -> frozenset[str]:
        """Every mutator name of every type: the methods that change a value in place."""
        return self._mutators

    @property
    def attr_table(self) -> Mapping[type, frozenset[str]]:
        """Type to allowed attribute names: the level's table plus your own types. No ``None`` key."""
        return self._attr_table

    @property
    def unknown_attrs(self) -> frozenset[str]:
        """Names allowed on a value whose type has no entry (the unknown-type box)."""
        return self._unknown_attrs

    def allow(
        self,
        type_: type | None,
        *,
        mutators: Iterable[str] = (),
        accessors: Iterable[str] = (),
        attributes: Iterable[str] = (),
    ) -> None:
        """
        Add names for one of your own types, each under the kind it is:
        ``accessors`` (methods that return a value and leave the object
        unchanged), ``mutators`` (methods that change it in place) and
        ``attributes`` (read without calling). ``None`` addresses the
        unknown-type box. Applies at every level. A subclass of a listed type
        also gets that type's names, so it cannot be narrower than its parent.

        1. ``type_`` is ``None`` or a type that is not a built-in type (the
           attribute level owns those); at least one name overall.
        2. Each name passes ``validate_name`` (stored in its NFKC form), does
           not start with ``_``, and, for a type, exists on it (a class
           attribute or a field annotated along its MRO). Accessors and
           mutators must be methods of the class; an attribute must not be.
        3. A name already held under another kind for the type raises
           (``revoke`` it first). Nothing new: return. Otherwise replace the
           table and refresh.
        """
        if type_ is not None:
            if not isinstance(type_, type):
                raise TypeError(f"Sandbox: type_ must be a type or None, got {type(type_).__name__}.")
            if type_.__module__ == "builtins":
                raise ValueError(f"Sandbox: {type_.__name__} is a built-in type; set attr_level instead.")
        kinds: dict[str, frozenset[str]] = {}
        for kind, names in (("accessors", accessors), ("mutators", mutators), ("attributes", attributes)):
            if isinstance(names, (str, bytes)):
                raise TypeError(f"Sandbox: {kind} must be an iterable of names, not a bare {type(names).__name__}.")
            kinds[kind] = frozenset(validate_name(name, "attribute name") for name in names)
        if not any(kinds.values()):
            raise ValueError("Sandbox.allow needs at least one of mutators, accessors, attributes.")
        for kind, names in kinds.items():
            for name in sorted(names):
                if name.startswith("_"):
                    raise ValueError(f"Sandbox: {name!r} starts with '_' and can never be allowed.")
                if type_ is None:
                    continue
                if not (
                    hasattr(type_, name)
                    or any(name in inspect.get_annotations(base) for base in type_.__mro__)
                ):
                    raise ValueError(f"Sandbox: {type_.__name__} has no attribute {name!r}.")
                is_method = callable(getattr(type_, name, None))
                if kind == "attributes" and is_method:
                    raise ValueError(
                        f"Sandbox: {name!r} is a method of {type_.__name__}; declare it under accessors or mutators."
                    )
                if kind != "attributes" and not is_method:
                    raise ValueError(
                        f"Sandbox: {name!r} is not a method of {type_.__name__}; declare it under attributes."
                    )
        added = TypeMembers(**kinds)
        current = self._user_attrs.get(type_, TypeMembers())
        try:
            merged = current | added
        except ValueError:
            held = sorted(
                f"{name} ({kind})"
                for kind in ("accessors", "mutators", "attributes")
                for name in getattr(current, kind) & added.names - getattr(added, kind)
            )
            label = "the unknown-type box" if type_ is None else type_.__name__
            raise ValueError(
                f"Sandbox: already allowed under another kind for {label}: {', '.join(held)}; revoke it first."
            ) from None
        if merged == current:
            return
        self._user_attrs = MappingProxyType({**self._user_attrs, type_: merged})
        self._refresh()

    def revoke(self, type_: type | None, names: Optional[Iterable[str]] = None) -> None:
        """
        Remove names added through ``allow``, from whichever kind holds them;
        ``names=None`` removes every addition for ``type_`` (a no-op when there
        is none).

        1. A name that was never added raises ``ValueError`` (so does any name
           for a type that was never allowed).
        2. Replace the table (dropping the key once empty) and refresh.
        """
        current = self._user_attrs.get(type_, TypeMembers())
        if names is None:
            removing = current.names
        else:
            if isinstance(names, (str, bytes)):
                raise TypeError(f"Sandbox: names must be an iterable of names, not a bare {type(names).__name__}.")
            removing = frozenset(unicodedata.normalize("NFKC", name) for name in names)
        never_added = sorted(removing - current.names)
        if never_added:
            raise ValueError(f"Sandbox: attribute(s) were never added: {', '.join(never_added)}.")
        if not removing:
            return
        remaining = current.without(removing)
        table = {**self._user_attrs, type_: remaining}
        if not remaining:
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

    def _refresh(self) -> None:
        """
        The one place derived state is recomputed.

        1. Builtins and the base member table come from the flag's tables at the current levels.
        2. At the ``"file"`` builtin level the file-object members join the table.
        3. Your own types join it; the ``None`` key is the unknown box.
        4. The flat views and the mutator set are derived, and both gates are rebuilt.
        """
        builtins_by_level = CODE_BUILTINS if self._is_codeact else STATEMENT_BUILTINS
        attrs_by_level = CODE_ATTRS if self._is_codeact else STATEMENT_ATTRS
        table: dict[type, TypeMembers] = dict(attrs_by_level[self._attr_level])
        extras = [self._user_attrs]
        if self._builtin_level == "file":
            file_attrs = CODE_FILE_ATTRS if self._is_codeact else FILE_ATTRS
            extras.insert(0, file_attrs[self._attr_level])
        for extra in extras:
            for owner, members in extra.items():
                if owner is not None:
                    table[owner] = table.get(owner, TypeMembers()) | members
        unknown = self._user_attrs.get(None, TypeMembers())
        self._builtins = builtins_by_level[self._builtin_level]
        self._members = MappingProxyType(table)
        self._unknown_members = unknown
        self._attr_table = MappingProxyType({owner: members.names for owner, members in table.items()})
        self._unknown_attrs = unknown.names
        self._mutators = frozenset().union(unknown.mutators, *(m.mutators for m in table.values()))
        self._builtin_gate = make_builtin_gate(self)
        self._attr_gate = make_attr_gate(self)

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render(self) -> str:
        """The body of the ``PYTHON SANDBOX`` frame: what the model is shown of this sandbox,
        generated from its current settings, tools and types."""
        return render_sandbox(self)

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Debugging snapshot: each tool's snapshot by name, the flag, both levels and your own types."""
        user_types = {
            "None" if owner is None
            else owner.__qualname__ if owner.__module__ == "builtins"
            else f"{owner.__module__}.{owner.__qualname__}": members.to_dict()
            for owner, members in self._user_attrs.items()
        }
        return {
            "tools": {name: tool.to_dict() for name, tool in self._tools.items()},
            "is_codeact": self._is_codeact,
            "builtin_level": self._builtin_level,
            "attr_level": self._attr_level,
            "user_types": dict(sorted(user_types.items())),
        }
