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
- ``builtin_level`` (``"none"``, ``"standard"``, ``"file"``) and ``member_level``
  (``"none"``, ``"read_only"``, ``"read_mutate"``: the methods a script may call on
  builtin types), each a validated property;
- ``keep_instances``: whether the exit check rejects instances of a script's classes.
  ``False`` (the default, the only value a statement sandbox takes) fails a run whose check
  finds one; the check reads only some holders (``find_script_instances``), so it is not a
  containment guarantee;
- ``set_member_access(name, accept=... | reject=...)``: what a script may use on values of
  an imported class or a builtin type (``TypeAccess``). A builtin type takes an accept list
  only, which adds names to what the level permits. An imported class with no declaration is
  open to its public names; one declaration applies to a class, the nearest along its MRO;
- imports registered with ``add_import``: names a script uses without writing an import,
  kept as a tuple of ``ImportClause``s (one per import statement), resolved on the host and
  bound in its namespace: a module import binds a facade over the module's public functions,
  classes and constants, a from-import binds exactly the names it lists, and the classes
  either grants are trusted by the attribute gate (``remove_import(alias)`` removes one name);
- ``render()``: the text the model is shown for this sandbox;
- ``vet(script, context)`` and ``run(script, context, ...)``:
  check and run a script under these settings (``is_codeact`` picks the builtin and
  attribute tables and the grammar they use: CodeAct's, or the statement grammar, one
  assignment or one call per statement; a standalone CodeAct caller wants ``is_codeact=True``).

The derived read surfaces are what the run and the gate read: ``builtins``, the
``attr_rules`` (per type a frozenset of names, or a ``TypeAccess`` that also admits names
the type gains at run time) and ``attr_names`` (every name some type lists: the
draft-time preflight). A change to a level, a declaration or the imports rebuilds them;
imports feed ``attr_names`` only (the names they grant). No
name starting with ``_`` can ever be allowed, so dunder and private names are absent
from every table by construction.
"""

from __future__ import annotations

import ast
import builtins
import io
import logging
import traceback
import unicodedata
import weakref
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Literal, Optional

from ..a2a import A2AClientHub
from ..adapters import to_tool, to_tools
from ..constants.agents import DUNDER_ATTRIBUTE_PATTERN, SCRIPT_RESULT_NAME
from ..constants.sandbox import (
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    CODE_FILE_ATTRS,
    FILE_ATTRS,
    IMPORT_LEVELS,
    MEMBER_LEVELS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
    UNSAFE_BUILTIN_MEMBERS,
)
from ..exceptions import ScriptContainmentError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..models.agents.sandbox import ImportClause, TypeAccess
from ..models.agents.script_models import ScriptAttempt
from ..utils.codeact import (
    check_script, check_script_tool_name, gate_script, resolve_import,
    builtin_defined,
    type_attribute_names,
)
from ..utils.codeact_runtime import build_namespace, execute_script, find_script_instances, scrub_error
from ..utils.core import normalize_name_key, normalize_timeout_seconds, validate_name
from ..utils.rendering import render_sandbox
from ..utils.serialization import Serializable
from ..utils.statement_vet import check_statement_script

__all__ = ["Sandbox"]

logger = logging.getLogger(__name__)

_ToolSource = AtomicInvokable | Callable | MCPClientHub | A2AClientHub


def _check_level(value: str, levels: tuple[str, ...], label: str) -> str:
    """``value`` if it is one of ``levels``; ``TypeError`` for a non-``str``, ``ValueError`` for an unknown name."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}.")
    if value not in levels:
        raise ValueError(f"{label} must be one of {', '.join(repr(v) for v in levels)}; got {value!r}.")
    return value


def _check_script_name(name: str, method: str) -> None:
    """Raise ``ValueError`` for a name a script cannot bind (the tool-name rules, worded for an import)."""
    try:
        check_script_tool_name(name)
    except ValueError:
        raise ValueError(
            f"Sandbox.{method}: {name!r} cannot be used as a script name "
            "(a reserved framework name or a Python builtin)."
        ) from None


class Sandbox(Mapping[str, AtomicInvokable], Serializable):
    """Tools plus the level settings that bound a script. Lookups match any NFKC-equivalent spelling. See the module docstring."""

    name: None = None  # no name: its component key is the class name

    def __init__(
        self,
        tools: Optional[Iterable[_ToolSource]] = None,
        *,
        is_codeact: bool = False,
        builtin_level: str = "standard",
        member_level: str = "read_mutate",
        keep_instances: bool = False,
        import_level: str = "strict",
    ) -> None:
        """
        1. ``is_codeact`` must be a ``bool``.
        2. Validate the three levels and ``keep_instances``; a statement sandbox (``is_codeact=False``)
           takes ``keep_instances=False`` only (``ValueError``).
        3. Start with no tools and no declarations, compute the derived tables.
        4. Seed ``tools`` under the ``"raise"`` policy.
        """
        if type(is_codeact) is not bool:
            raise TypeError(f"is_codeact must be a bool, got {type(is_codeact).__name__}.")
        self._is_codeact = is_codeact
        self._builtin_level = _check_level(builtin_level, BUILTIN_LEVELS, "builtin_level")
        self._member_level = _check_level(member_level, MEMBER_LEVELS, "member_level")
        self._import_level = _check_level(import_level, IMPORT_LEVELS, "import_level")
        self._keep_instances = False
        self.keep_instances = keep_instances
        self._tools: dict[str, AtomicInvokable] = {}
        self._access: Mapping[type, TypeAccess] = MappingProxyType({})
        self._access_names: Mapping[type, str] = MappingProxyType({})
        self._imports: tuple[ImportClause, ...] = ()
        self._warned_foreign: weakref.WeakSet[type] = weakref.WeakSet()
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
        ``AtomicInvokable`` is stored as is, and ``name`` or ``description``
        with one raises ``TypeError``. Those two apply to a callable or a hub,
        built through ``to_tool(tool, name, description)``. This is how a
        single MCP/A2A tool is registered: pass the hub and ``name`` selects
        the remote tool or skill. The result goes
        through ``register_tools``, which owns validation and the collision
        policy.

        Returns whether the tool was newly registered (``False`` only when
        ``name_collision_policy="skip"`` hits an existing name).
        """
        if name is None and description is None and isinstance(tool, AtomicInvokable):
            converted = tool
        else:
            if tool is None:
                raise TypeError("to_tool: expected a non-empty `component`.")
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
            raise ValueError(
                "name_collision_policy must be one of: 'raise', 'skip', 'replace'."
            )

        incoming: dict[str, AtomicInvokable] = {}
        for item in tools:
            for invokable in [item] if isinstance(item, AtomicInvokable) else to_tools([item]):
                check_script_tool_name(invokable.name)
                if any(invokable.name in clause.bound_names for clause in self._imports):
                    raise ValueError(f"Sandbox: {invokable.name!r} is an imported name.")
                if invokable.name in incoming:
                    raise ValueError(
                        f"Sandbox: duplicate tool name in incoming batch: {invokable.name!r}."
                    )
                incoming[invokable.name] = invokable

        clashes = [name for name in incoming if name in self._tools]
        if clashes and policy == "raise":
            raise ValueError(f"Sandbox: tool already registered: {clashes[0]!r}.")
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
    def member_level(self) -> str:
        """The methods a script may call on builtin types: ``"none"``, ``"read_only"`` (no in-place methods) or ``"read_mutate"``."""
        return self._member_level

    @member_level.setter
    def member_level(self, value: str) -> None:
        self._member_level = _check_level(value, MEMBER_LEVELS, "member_level")
        self._refresh()

    @property
    def import_level(self) -> str:
        """
        What ``import x`` takes: ``"strict"``, a module with ``__all__`` or a vetted one;
        ``"open"``, any module (see ``resolve_import``). Fixed at construction.
        """
        return self._import_level

    @property
    def keep_instances(self) -> bool:
        """Whether the exit check lets instances of a script's classes through (the check is partial)."""
        return self._keep_instances

    @keep_instances.setter
    def keep_instances(self, value: bool) -> None:
        """Not a bool: ``TypeError``. ``True`` on a statement sandbox: ``ValueError``."""
        if type(value) is not bool:
            raise TypeError(f"keep_instances must be a bool, got {type(value).__name__}.")
        if value and not self._is_codeact:
            raise ValueError("keep_instances=True needs a CodeAct sandbox (is_codeact=True).")
        self._keep_instances = value

    @property
    def builtins(self) -> frozenset[str]:
        """The builtins a script may call at the current level."""
        return self._builtins

    @property
    def attr_rules(self) -> Mapping[type, Container[str]]:
        """What the gates read: per type a frozenset of names or a ``TypeAccess``; ``name in rule`` decides."""
        return self._attr_rules

    @property
    def attr_names(self) -> frozenset[str]:
        """Every name some type's rule lists (its table, an accept list, or a custom type's known names), plus the names the imports grant (a module clause's bucket keys, the public names of the classes a clause trusts): what the by-name preflight accepts."""
        if self._attr_names is None:
            granted = {name for clause in self._imports if not clause.names for name in clause.values}
            for clause in self._imports:
                for cls in clause.classes:
                    granted.update(type_attribute_names(cls))
            self._attr_names = frozenset(granted).union(
                *(rule.known if isinstance(rule, TypeAccess) else rule for rule in self._attr_rules.values())
            )
        return self._attr_names

    def set_member_access(
        self,
        name: str,
        *,
        accept: Iterable[str] | None = None,
        reject: Iterable[str] | None = None,
    ) -> None:
        """
        Declare what a script may use on values of one type, named as a script
        names it: an import-bound name (``"Order"``, ``"pathlib.Path"``) or a
        builtin type (``"str"``). ``accept`` lists the allowed names; ``reject``
        allows every public name except those; neither removes the type's
        declaration. It applies to subclasses too: from a value's class upward, the first
        declaration that speaks about a name decides (``member_verdict``).

        1. ``name`` must be a ``str`` (``TypeError``) naming a class or builtin type (``ValueError``).
        2. A bare ``str`` list is a ``TypeError``; both lists, or an empty list, a ``ValueError``.
        3. Neither list: drop the declaration, if any, and refresh.
        4. A builtin type takes an accept list only (it adds names to what the member
           level permits; lower the level to narrow).
        5. Every name passes ``validate_name`` (NFKC), does not start with ``_`` and exists
           on the type; an accept list never takes a builtin's ``UNSAFE_BUILTIN_MEMBERS``.
        6. Store the ``TypeAccess`` under ``name`` (a builtin type under its own name,
           whatever alias named it); refresh.
        """
        if not isinstance(name, str):
            raise TypeError(f"Sandbox.set_member_access: name must be a str, got {type(name).__name__}.")
        name = unicodedata.normalize("NFKC", name)
        type_ = self._resolve_type(name)
        lists: dict[str, frozenset[str]] = {}
        for label, names in (("accept", accept), ("reject", reject)):
            if names is None:
                continue
            if isinstance(names, (str, bytes)):
                raise TypeError(f"Sandbox: {label} must be an iterable of names, not a bare {type(names).__name__}.")
            lists[label] = frozenset(validate_name(item, "attribute name") for item in names)
            if not lists[label]:
                raise ValueError(f"Sandbox: {label} is empty; give no list to remove the declaration.")
        if len(lists) == 2:
            raise ValueError("Sandbox.set_member_access takes an accept list or a reject list, not both.")
        if not lists:
            if type_ in self._access:
                self._store_access(
                    {t: a for t, a in self._access.items() if t is not type_},
                    {t: n for t, n in self._access_names.items() if t is not type_},
                )
                self._refresh()
            return
        is_builtin = type_.__module__ == "builtins"
        if is_builtin and "accept" not in lists:
            raise ValueError(f"Sandbox: {name} takes an accept list only.")
        for names in lists.values():
            for item in sorted(names):
                if item.startswith("_"):
                    raise ValueError(f"Sandbox: {item!r} starts with '_' and can never be allowed.")
                if "accept" in lists and item in UNSAFE_BUILTIN_MEMBERS and (is_builtin or builtin_defined(type_.__mro__, item)):
                    raise ValueError(f"Sandbox: {item!r} can never be allowed: a format string reads attributes the gate never sees.")
                if not (hasattr(type_, item) or item in type_attribute_names(type_)):
                    raise ValueError(f"Sandbox: {name} has no attribute {item!r}.")
        access = self._access_for(type_, lists.get("accept"), lists.get("reject"))
        if is_builtin:  # an import alias may go; the builtin's own name always resolves
            name = type_.__name__
        self._store_access({**self._access, type_: access}, {**self._access_names, type_: name})
        self._refresh()

    @staticmethod
    def _access_for(type_: type, accept: frozenset[str] | None, reject: frozenset[str] | None) -> TypeAccess:
        """The declaration of ``type_`` from one list, with the names it is known to have."""
        if accept is not None:
            return TypeAccess(accept=accept, known=accept)
        return TypeAccess(reject=reject, known=type_attribute_names(type_) - reject)

    def _store_access(self, access: Mapping[type, TypeAccess], names: Mapping[type, str]) -> None:
        """Rebind the declarations and the names they are known by, read-only."""
        self._access = MappingProxyType(dict(access))
        self._access_names = MappingProxyType(dict(names))

    def _resolve_type(self, name: str) -> type:
        """The class an import binds as ``name``, else the builtin type of that name; ``ValueError`` otherwise."""
        head, _, member = name.partition(".")
        for clause in self._imports:
            if clause.names and not member and head in clause.values:
                found = clause.values[head]
            elif not clause.names and member and head == clause.module_alias and member in clause.values:
                found = clause.values[member]
            else:
                continue
            if not isinstance(found, type):
                raise ValueError(f"Sandbox: {name!r} is not a class.")
            if found.__module__ != "builtins":
                return found
            name = found.__name__
        found = getattr(builtins, name, None)
        if isinstance(found, type):
            if found is object:
                raise ValueError("Sandbox: object would open every type; declare the types you mean.")
            return found
        bound = ", ".join(sorted(n for c in self._imports for n in c.bound_names)) or "nothing"
        raise ValueError(f"Sandbox: {name!r} is not an imported class or a builtin type (imported: {bound}).")

    @staticmethod
    def _binding_name(cls: type, clauses: Iterable[ImportClause]) -> str | None:
        """The first name under which ``clauses`` bind ``cls``, else ``None``."""
        for clause in clauses:
            for key, value in clause.values.items():
                if value is cls:
                    return key if clause.names else f"{clause.module_alias}.{key}"
        return None

    @property
    def imports(self) -> tuple[ImportClause, ...]:
        """The registered imports, in the order added. Read-only."""
        return self._imports

    def add_import(self, imports: str | ImportClause | Iterable[str | ImportClause]) -> None:
        """
        Register imports (either sandbox kind). Each is resolved on the host now, so a
        failure surfaces here and module code never runs inside a script's deadline.

        1. ``imports`` is an import-statement string, an ``ImportClause`` or an iterable of
           either (``TypeError``).
        2. A string holds only ``import`` / ``from ... import`` statements. ``ast.Import`` gives
           one module clause per alias (it grants what ``__all__`` lists, or without one
           what the module did not import from outside its package); ``ast.ImportFrom`` gives one from-clause for the whole
           statement. A relative import or ``*`` is a ``ValueError``.
        3. ``resolved = resolve_import(clause)`` per clause (``ImportError`` propagates; its
           ``ValueError`` is prefixed ``Sandbox.add_import:``).
        4. Each bound name must pass ``_check_script_name`` and not be a tool. A
           name already bound by an identical source (module form: same module; from-form: same
           module and target) is dropped from the clause (the clause is skipped when none remain); a
           name already bound by a different source, in this call or before, raises.
        5. Nothing is registered unless the whole call passes; then store the accepted clauses and
           ``_refresh()``.
        """
        if isinstance(imports, (str, ImportClause)):
            items = [imports]
        elif isinstance(imports, Iterable):
            items = list(imports)
        else:
            raise TypeError(f"Sandbox.add_import: expected a str, an ImportClause or an iterable of them, got {type(imports).__name__}.")
        clauses: list[ImportClause] = []
        for item in items:
            if isinstance(item, ImportClause):
                clauses.append(item)
            elif isinstance(item, str):
                clauses.extend(self._parse_imports(item))
            else:
                raise TypeError(f"Sandbox.add_import: expected a str or ImportClause, got {type(item).__name__}.")

        # Names first (no module is imported for a clause that is refused or already registered)
        taken: dict[str, tuple[tuple[str, ...], ImportClause]] = {
            name: (key, clause) for clause in self._imports for name, key in self._import_sources(clause).items()
        }
        accepted: list[ImportClause] = []
        for clause in clauses:
            kept: list[str] = []
            for name, key in self._import_sources(clause).items():
                _check_script_name(name, "add_import")
                if name in self._tools:
                    raise ValueError(f"Sandbox.add_import: {name!r} is a tool name.")
                if name in taken:
                    if taken[name][0] == key:
                        continue
                    raise ValueError(f"Sandbox.add_import: {name!r} is already bound by {taken[name][1].statement!r}.")
                taken[name] = (key, clause)
                kept.append(name)
            if not kept:
                continue
            if clause.names:
                clause = ImportClause(clause.module, tuple(pair for pair in clause.names if (pair[1] or pair[0]) in kept))
            try:
                accepted.append(resolve_import(clause, self._import_level, self._builtin_level))
            except ValueError as problem:
                raise ValueError(f"Sandbox.add_import: {problem}") from None
        if accepted:
            self._imports = (*self._imports, *accepted)
            self._refresh()

    @staticmethod
    def _import_sources(clause: ImportClause) -> dict[str, tuple[str, ...]]:
        """Each name ``clause`` binds, with the source it comes from (module form: the module; from-form: module and target)."""
        if not clause.names:
            return {clause.module_alias: ("import", clause.module)}
        return {alias or target: ("from", clause.module, target) for target, alias in clause.names}

    def remove_import(self, alias: str) -> None:
        """
        Drop one bound name (NFKC-normalized; ``KeyError`` when unknown). Module form: the clause
        is removed. From-form: the name leaves the clause (``names`` and ``values``); a clause with
        no names left is removed. A declared class still bound keeps its declaration (renamed if
        need be); one no longer bound is dropped, so its subclasses lose its limits. Then
        ``_refresh()``.
        """
        key = unicodedata.normalize("NFKC", alias) if isinstance(alias, str) else alias
        remaining: list[ImportClause] = []
        found = False
        for clause in self._imports:
            if key not in clause.bound_names:
                remaining.append(clause)
                continue
            found = True
            if clause.names:
                names = tuple(pair for pair in clause.names if (pair[1] or pair[0]) != key)
                if names:
                    remaining.append(
                        ImportClause(clause.module, names).with_values(
                            {name: value for name, value in clause.values.items() if name != key}
                        )
                    )
        if not found:
            raise KeyError(alias)

        access, names = dict(self._access), dict(self._access_names)
        for owner in self._access:
            if owner.__module__ == "builtins":
                continue
            bound = self._binding_name(owner, remaining)
            if bound is None:
                del access[owner], names[owner]
            elif not self._binding_name_exists(names[owner], owner, remaining):
                names[owner] = bound
        self._imports = tuple(remaining)
        self._store_access(access, names)
        self._refresh()

    @staticmethod
    def _binding_name_exists(name: str, cls: type, clauses: Iterable[ImportClause]) -> bool:
        """Whether ``clauses`` still bind ``cls`` as ``name``."""
        head, _, member = name.partition(".")
        return any(
            clause.values.get(head) is cls if clause.names and not member
            else not clause.names and head == clause.module_alias and clause.values.get(member) is cls
            for clause in clauses
        )

    @staticmethod
    def _parse_imports(text: str) -> list[ImportClause]:
        """The clauses of a string of import statements; anything else is a ``ValueError``."""
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            raise ValueError(f"Sandbox.add_import: not valid Python: {e.msg}.") from None
        clauses: list[ImportClause] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                clauses.extend(ImportClause(alias.name, module_alias=alias.asname) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module:
                    raise ValueError(f"Sandbox.add_import: line {node.lineno}: a relative import has no package to be relative to.")
                clauses.append(ImportClause(node.module, tuple((alias.name, alias.asname) for alias in node.names)))
            else:
                raise ValueError(f"Sandbox.add_import: line {node.lineno}: only import statements are allowed.")
        if not clauses:
            raise ValueError("Sandbox.add_import: no import statement found.")
        return clauses

    def _warn_foreign(self, type_: type) -> None:
        """Called by the attribute gate when it refuses an attribute on a foreign type: logs once per type."""
        if type_ in self._warned_foreign:
            return
        self._warned_foreign.add(type_)
        qualname = f"{type_.__module__}.{type_.__qualname__}"
        logger.warning(
            f"a script was refused an attribute on {qualname}, a type this sandbox does not know; to permit it, "
            f"import it with Sandbox.add_import (and limit it with Sandbox.set_member_access)."
        )

    def _refresh(self) -> None:
        """
        Recompute the tables the levels, the declarations and the imports decide; the run and the gate read
        ``builtins``, ``attr_rules`` and ``attr_names``.

        1. ``_builtins``: the flag's table at ``builtin_level``.
        2. ``_level_table``: the flag's member table at ``member_level``, with the file-object
           names added at the ``"file"`` builtin level.
        3. ``_attr_rules``: a copy of the level table; each declaration then joins it
           (a builtin type's accept list is added to its names, any other type's ``TypeAccess``
           is its rule).
        4. Drop ``_attr_names``; the property rebuilds it on the next read.
        """
        builtins_by_level = CODE_BUILTINS if self._is_codeact else STATEMENT_BUILTINS
        attrs_by_level = CODE_ATTRS if self._is_codeact else STATEMENT_ATTRS
        table: dict[type, frozenset[str]] = dict(attrs_by_level[self._member_level])
        if self._builtin_level == "file":
            file_attrs = CODE_FILE_ATTRS if self._is_codeact else FILE_ATTRS
            for owner, names in file_attrs[self._member_level].items():
                table[owner] = table.get(owner, frozenset()) | names
        rules: dict[type, Container[str]] = dict(table)
        for owner, access in self._access.items():
            if owner.__module__ == "builtins":  # an accept list only: it adds to the level's names
                rules[owner] = table.get(owner, frozenset()) | access.known
            else:
                rules[owner] = access
        self._builtins = builtins_by_level[self._builtin_level]
        self._level_table = MappingProxyType(table)
        self._attr_rules = MappingProxyType(rules)
        self._attr_names: frozenset[str] | None = None  # built when next read

    # ------------------------------------------------------------------ #
    # Vetting and running a script
    # ------------------------------------------------------------------ #
    def _check(self, script: str, context: Iterable[str] | Mapping[str, Any]) -> tuple[ast.Module | None, list[str]]:
        """``check_script`` for a CodeAct sandbox, ``check_statement_script`` otherwise; both over this sandbox's tools."""
        if self._is_codeact:
            return check_script(script, self, tool_names=self, context_names=context)
        return check_statement_script(script, self, tool_names=self, context=context)

    def vet(self, script: str, context: Iterable[str] | Mapping[str, Any] = ()) -> list[str]:
        """
        The problems with ``script`` under this sandbox, one ``line N: ...``
        string each in line order; an empty list means it is clean. It runs
        nothing and keeps nothing. ``script`` has no code fence; ``context`` is
        a mapping of variables (a statement sandbox reads each value's
        ``readonly`` flag) or an iterable of names (a mapping's keys count).

        1. ``script`` must be a ``str`` and ``context`` neither a bare ``str``
           nor ``bytes`` (it would read as characters): ``TypeError``.
        2. ``self._check``: the CodeAct check or the statement check, against this
           sandbox's tools and the context.
        3. A clean script is gated once and the result discarded: a script too
           deep to gate is reported here, as a draft to regenerate, and never
           reaches ``run``.
        """
        if not isinstance(script, str):
            raise TypeError(f"Sandbox.vet: script must be a str, got {type(script).__name__}.")
        if isinstance(context, (str, bytes)):
            raise TypeError(f"Sandbox.vet: context must be an iterable of names, not a bare {type(context).__name__}.")
        tree, issues = self._check(script, context)
        if not issues:
            try:
                gate_script(tree)
            except ValueError as e:
                issues = [str(e)]
        return issues

    def run(
        self,
        script: str,
        context: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        stdout_limit: int | None = None,
        trace: bool = False,
    ) -> tuple[dict[str, Any], ScriptAttempt]:
        """
        Check and run ``script`` once; returns ``(namespace, attempt)``.

        1. Validate the arguments (``TypeError`` / ``ValueError``): ``script`` a
           ``str``; ``context`` a mapping or ``None``; ``timeout`` ``None`` or a
           number above zero; ``stdout_limit`` ``None`` or an ``int >= 0``;
           ``trace`` a ``bool``.
        2. Check the script as ``vet`` does; any problem raises ``ValueError``
           (the problems joined by newlines), so an unvetted script never runs.
        3. Gate and compile it, build the namespace (each context value shared
           as given, this sandbox's tools, a captured ``print`` capped at
           ``stdout_limit``) and execute it under ``timeout``.
        4. A failed run's error is first made safe to print: a script-class
           instance in its arguments, chain or group becomes a placeholder
           (``scrub_error``). A run that ended well is then checked unless
           ``keep_instances``: an instance of a class the script wrote in any variable
           (``__result__`` included; in a collection or an imported-class instance's raw
           ``__dict__`` too) becomes a ``ScriptContainmentError``.
        5. The ``ScriptAttempt`` holds the source, the traced tool calls (empty
           when ``trace`` is off), the captured output, the error and its line.
           Once the run ends the tools' wrappers record nothing more.
        6. The returned namespace is a new dict of what the code left that the
           sandbox did not bind itself: the context variables (rebound ones
           included), every other name the code assigned (callables and the
           script's own functions and classes included) and ``__result__``.
           Left out: the names of this sandbox's tools and
           imports, and every dunder name but ``__result__``. A failed run's
           namespace holds the variables bound before the error (a refused
           instance included), with the error in ``attempt.error``, a deadline
           included.
        7. The live namespace (the globals a saved class or a returned function
           points at) is left as it ran after a clean run; after a failure it
           is cleared, so a failed script's closures are released. A caller
           copies the context first if the original must survive.

        A ``BaseException`` that is neither a script error nor the deadline
        propagates. The check at 2 repeats what ``vet`` does, so a sandbox or
        context changed since an earlier ``vet`` can make ``run`` raise.
        """
        if not isinstance(script, str):
            raise TypeError(f"Sandbox.run: script must be a str, got {type(script).__name__}.")
        if context is None:
            context = {}
        elif not isinstance(context, Mapping):
            raise TypeError(f"Sandbox.run: context must be a mapping or None, got {type(context).__name__}.")
        if timeout is not None:
            normalize_timeout_seconds(timeout, "Sandbox.run: timeout")
        if stdout_limit is not None and type(stdout_limit) is not int:
            raise TypeError(f"Sandbox.run: stdout_limit must be None or an int, got {stdout_limit!r}.")
        if stdout_limit is not None and stdout_limit < 0:
            raise ValueError(f"Sandbox.run: stdout_limit must be >= 0, got {stdout_limit!r}.")
        if type(trace) is not bool:
            raise TypeError(f"Sandbox.run: trace must be a bool, got {type(trace).__name__}.")

        tree, issues = self._check(script, context)
        if issues:
            raise ValueError("\n".join(issues))
        code = gate_script(tree)

        stdout = io.StringIO()
        calls = [] if trace else None
        script_classes: dict[int, type] = {}
        namespace = build_namespace(
            self, tools=self, context=context, stdout=stdout, stdout_limit=stdout_limit, calls=calls,
            script_classes=script_classes,
        )
        error, line = execute_script(code, namespace, timeout)
        trusted_ids = {id(cls) for clause in self._imports for cls in clause.classes}
        if error is not None:
            scrub_error(error, script_classes, trusted_ids)
        elif not self._keep_instances:
            error = self._contain(namespace, script_classes, trusted_ids)
            if error is not None:
                line = None
        attempt = ScriptAttempt(
            source=script, calls=tuple(calls or ()), stdout=stdout.getvalue(), error=error, error_line=line,
        )
        if calls is not None:
            calls[:] = [None]  # the tools' wrappers see this and stop recording
        if error is not None:
            traceback.clear_frames(error.__traceback__)
        owned = {
            *self, *(name for clause in self._imports for name in clause.bound_names),
        }
        returned = {
            name: value for name, value in namespace.items()
            if name not in owned and (name == SCRIPT_RESULT_NAME or not DUNDER_ATTRIBUTE_PATTERN.fullmatch(name))
        }
        if error is not None:
            namespace.clear()
        try:
            return returned, attempt
        finally:
            # an error's traceback keeps this frame alive through ``f_back``, and the frame
            # keeps its locals: drop the one that holds the script's values
            del returned

    def _contain(
        self, namespace: dict[str, Any], script_classes: dict[int, type], trusted_ids: set[int],
    ) -> ScriptContainmentError | None:
        """The error for the first variable holding an instance of a class the script wrote, else ``None``."""
        for name, value in namespace.items():
            if name == "__builtins__":
                continue
            for instance in find_script_instances(value, script_classes, trusted_ids):
                return ScriptContainmentError(
                    f"variable {name!r} holds an instance of {type(instance).__name__}, a class this script wrote; "
                    "instances cannot leave the run (keep_instances=False). Keep plain data "
                    "(dicts, lists, tuples) in variables and in __result__."
                )
        return None

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render(self) -> str:
        """The body of the ``PYTHON SANDBOX`` frame: what the model is shown of this sandbox,
        generated from its current settings, tools and types."""
        return render_sandbox(
            self, level_table=self._level_table, user_access=self._access, access_names=self._access_names
        )

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Serializable], dict[str, str]]) -> dict[str, Any]:
        """What rebuilds this sandbox: the flag and settings, a ref per tool in
        registration order, the import statements in the order added and the
        member-access declarations sorted by name. A loader replays the settings,
        the imports, the member access, then the tools."""
        declared = sorted((self._access_names[owner], access) for owner, access in self._access.items())
        return {
            "type": type(self).__name__,
            "is_codeact": self._is_codeact,
            "builtin_level": self._builtin_level,
            "member_level": self._member_level,
            "import_level": self._import_level,
            "keep_instances": self._keep_instances,
            "tools": [ref(tool) for tool in self._tools.values()],
            "member_access": [
                {"type": name, access.mode: sorted(access.accept if access.accept is not None else access.reject)}
                for name, access in declared
            ],
            "imports": [clause.statement for clause in self._imports],
        }
