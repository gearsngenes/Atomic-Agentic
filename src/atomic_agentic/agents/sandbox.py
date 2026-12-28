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
- ``instance_level`` (``"forget"``, ``"remember"``, ``"retain"``): whether an instance of
  a class a script wrote may leave its run. ``forget`` (the default, the only value a
  statement sandbox takes) fails a run that ends holding one; ``remember`` lets it be
  saved; ``retain`` saves it and turns its class (and the script classes it builds on),
  taken from the script's top-level ``class`` statements, into defined classes, so
  later runs use them like any ``define``d class (``undefine`` removes one);
- ``allow(type_, accept=... | reject=...)`` / ``revoke(type_)``: what a script may use
  on values of a type (``TypeAccess``): an accept list, a reject list, or neither
  (every public name). A builtin type takes an accept list only, which adds names
  to what the level permits;
- imports registered with ``add_import``: names a script uses without writing an import,
  kept as a tuple of ``ImportClause``s (one per import statement), resolved on the host and
  bound in its namespace: a module import binds a facade over the module's public functions,
  classes and constants, a from-import binds exactly the names it lists, and the classes
  either grants are trusted by the attribute gate (``remove_import(alias)`` removes one name);
- ``render()``: the text the model is shown for this sandbox;
- classes registered with ``define(cls)``: real classes a script
  uses by name, shown to the model with their source; an instance of one, like
  an instance of a class the script writes, is used freely through the
  attribute gate (``undefine(name)`` removes one);
- ``vet(script, context)``, ``run(script, context, ...)`` and ``async_run``:
  check and run a script under these settings (``is_codeact`` picks the builtin and
  attribute tables and the grammar they use: CodeAct's, or the statement grammar, one
  assignment or one call per statement; a standalone CodeAct caller wants ``is_codeact=True``).

The derived read surfaces are what the gates and the parsers read: ``builtins``, the gates'
``attr_rules`` (per type a frozenset of names, or a ``TypeAccess`` that also admits names
the type gains at run time) and ``attr_names`` (every name some type lists: the
draft-time preflight). A change to a level or to ``allow`` / ``revoke`` rebuilds them and
the two statement gates, so ``dispatch_tools`` always reflects the settings in force (a
gate fetched earlier keeps its old tables); defined classes feed neither, and imports feed
``attr_names`` only (the names they grant). No
name starting with ``_`` can ever be allowed, so dunder and private names are absent
from every table by construction.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import io
import keyword
import logging
import textwrap
import traceback
import unicodedata
import weakref
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Literal, Optional

from ..a2a import A2AClientHub
from ..adapters import to_tool, to_tools
from ..constants.agents import ATTR_ALIAS, DUNDER_ATTRIBUTE_PATTERN, PY_BUILTIN_ALIAS
from ..constants.sandbox import (
    BUILTIN_LEVELS,
    CODE_ATTRS,
    CODE_BUILTINS,
    CODE_FILE_ATTRS,
    FILE_ATTRS,
    INSTANCE_LEVELS,
    MEMBER_LEVELS,
    STATEMENT_ATTRS,
    STATEMENT_BUILTINS,
    UNSAFE_BUILTIN_MEMBERS,
)
from ..exceptions import ScriptContainmentError
from ..invokables.atomic_invokable import AtomicInvokable
from ..mcp import MCPClientHub
from ..models.agents.sandbox import DefinedClass, ImportClause, TypeAccess
from ..models.agents.script_models import ScriptAttempt
from ..utils.codeact import (
    check_script, class_attribute_names, class_source_text, gate_script, resolve_import, type_attribute_names,
)
from ..utils.codeact_runtime import build_namespace, execute_script, find_script_instances, scrub_error
from ..utils.core import normalize_name_key, normalize_timeout_seconds, validate_name
from ..utils.rendering import render_sandbox
from ..utils.script import check_script_tool_name
from ..utils.statement_vet import check_statement_script
from .statement_gates import make_attr_gate, make_builtin_gate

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
    """Raise ``ValueError`` for a name a script cannot bind (the tool-name rules, worded for a class or an import)."""
    try:
        check_script_tool_name(name)
    except ValueError:
        raise ValueError(
            f"Sandbox.{method}: {name!r} cannot be used as a script name "
            "(a reserved framework name, a '_SUB_' prefix or a Python builtin)."
        ) from None


class Sandbox(Mapping[str, AtomicInvokable]):
    """Tools plus the level settings that bound a script. Lookups match any NFKC-equivalent spelling. See the module docstring."""

    def __init__(
        self,
        tools: Optional[Iterable[_ToolSource]] = None,
        *,
        is_codeact: bool = False,
        builtin_level: str = "standard",
        member_level: str = "read_mutate",
        instance_level: str = "forget",
    ) -> None:
        """
        1. ``is_codeact`` must be a ``bool``.
        2. Validate the three levels; a statement sandbox (``is_codeact=False``)
           takes ``instance_level="forget"`` only (``ValueError``).
        3. Start with no tools and no user types, compute the derived tables.
        4. Seed ``tools`` under the ``"raise"`` policy.
        """
        if type(is_codeact) is not bool:
            raise TypeError(f"is_codeact must be a bool, got {type(is_codeact).__name__}.")
        self._is_codeact = is_codeact
        self._builtin_level = _check_level(builtin_level, BUILTIN_LEVELS, "builtin_level")
        self._member_level = _check_level(member_level, MEMBER_LEVELS, "member_level")
        self._instance_level = "forget"
        self.instance_level = instance_level
        self._tools: dict[str, AtomicInvokable] = {}
        self._user_access: Mapping[type, TypeAccess] = MappingProxyType({})
        self._imports: tuple[ImportClause, ...] = ()
        self._defined: Mapping[str, DefinedClass] = MappingProxyType({})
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
                if invokable.name in self._defined:
                    raise ValueError(f"Sandbox: {invokable.name!r} is a defined class name.")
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
    def instance_level(self) -> str:
        """``"forget"``, ``"remember"`` or ``"retain"``: what happens to an instance of a class a script wrote when its run ends."""
        return self._instance_level

    @instance_level.setter
    def instance_level(self, value: str) -> None:
        """Validate; a statement sandbox takes ``"forget"`` only. Classes ``"retain"`` already turned into defined ones stay."""
        value = _check_level(value, INSTANCE_LEVELS, "instance_level")
        if not self._is_codeact and value != "forget":
            raise ValueError(f"instance_level {value!r} needs a CodeAct sandbox (is_codeact=True); a statement sandbox takes 'forget' only.")
        self._instance_level = value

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
        return self._attr_names

    def allow(
        self,
        type_: type,
        *,
        accept: Iterable[str] | None = None,
        reject: Iterable[str] | None = None,
    ) -> None:
        """
        Declare what a script may use on values of ``type_`` beyond the sandbox's
        own tables. ``accept`` lists the allowed names; ``reject`` allows every
        public name except those; neither allows every public name, including
        ones the type inherits. One list at most. Calling again for the same type
        replaces its declaration. A subclass of a declared type also gets its names.

        1. ``type_`` is a class (``TypeError``); a bare ``str`` list is
           a ``TypeError``; both lists, or an empty list, is a ``ValueError``.
        2. ``object`` and a class registered with ``define`` are refused.
        3. A builtin type takes an accept list only (it adds names
           to what the member level permits; lower the level to narrow).
        4. Every name passes ``validate_name`` (NFKC) and does not start with ``_``;
           a builtin type's names are not in ``UNSAFE_BUILTIN_MEMBERS``; for a type
           each name must exist on it (a class attribute, or a field annotated
           along its MRO).
        5. Build the ``TypeAccess`` (``known`` is the accept list, or the type's
           public names minus the reject list); the same declaration again
           changes nothing; otherwise replace the table and refresh.
        """
        if not isinstance(type_, type):
            raise TypeError(f"Sandbox: type_ must be a type, got {type(type_).__name__}.")
        lists: dict[str, frozenset[str]] = {}
        for label, names in (("accept", accept), ("reject", reject)):
            if names is None:
                continue
            if isinstance(names, (str, bytes)):
                raise TypeError(f"Sandbox: {label} must be an iterable of names, not a bare {type(names).__name__}.")
            lists[label] = frozenset(validate_name(name, "attribute name") for name in names)
            if not lists[label]:
                raise ValueError(f"Sandbox: {label} is empty; leave it out to allow every public name.")
        if len(lists) == 2:
            raise ValueError("Sandbox.allow takes an accept list or a reject list, not both.")
        label = type_.__name__
        if type_ is object:
            raise ValueError("Sandbox: object would open every type; allow the types you mean.")
        if any(record.cls is type_ for record in self._defined.values()):
            raise ValueError(f"Sandbox: {label} is registered with define; undefine it first.")
        is_builtin = type_.__module__ == "builtins"
        if is_builtin and "accept" not in lists:
            raise ValueError(f"Sandbox: {label} takes an accept list only.")
        for names in lists.values():
            for name in sorted(names):
                if name.startswith("_"):
                    raise ValueError(f"Sandbox: {name!r} starts with '_' and can never be allowed.")
                if is_builtin and name in UNSAFE_BUILTIN_MEMBERS:
                    raise ValueError(f"Sandbox: {name!r} can never be allowed: a format string reads attributes the gate never sees.")
                if not (
                    hasattr(type_, name)
                    or any(name in inspect.get_annotations(base) for base in type_.__mro__)
                ):
                    raise ValueError(f"Sandbox: {label} has no attribute {name!r}.")
        if "accept" in lists:
            access = TypeAccess(accept=lists["accept"], known=lists["accept"])
        else:
            known = type_attribute_names(type_)
            if "reject" in lists:
                access = TypeAccess(reject=lists["reject"], known=known - lists["reject"])
            else:
                access = TypeAccess(known=known)
        if self._user_access.get(type_) == access:
            return
        self._user_access = MappingProxyType({**self._user_access, type_: access})
        self._refresh()

    def revoke(self, type_: type) -> None:
        """Remove ``type_``'s ``allow`` declaration; a type with none raises ``KeyError``. Refreshes."""
        if type_ not in self._user_access:
            raise KeyError(type_)
        self._user_access = MappingProxyType({k: v for k, v in self._user_access.items() if k is not type_})
        self._refresh()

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
           one module clause per alias; ``ast.ImportFrom`` gives one from-clause for the whole
           statement. A relative import or ``*`` is a ``ValueError``.
        3. ``resolved = resolve_import(clause)`` per clause (``ImportError`` propagates; its
           ``ValueError`` is prefixed ``Sandbox.add_import:``).
        4. Each bound name must pass ``_check_script_name`` and not be a tool or a defined class. A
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
                if name in self._defined:
                    raise ValueError(f"Sandbox.add_import: {name!r} is a defined class name.")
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
                accepted.append(resolve_import(clause))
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
        no names left is removed. Then ``_refresh()``. ``allow`` is never touched.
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
        self._imports = tuple(remaining)
        self._refresh()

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

    @property
    def defined(self) -> Mapping[str, DefinedClass]:
        """The classes registered with ``define``, by the name a script uses. Read-only."""
        return self._defined

    def define(self, cls: type) -> None:
        """
        Register a pre-existing class so scripts can use it by name (either
        sandbox kind). The sandbox runs none of its code; what a script may do
        with an instance is decided by the attribute gate.

        1. ``cls`` must be a class (``TypeError``) and not a builtin type (``ValueError``).
        2. Its NFKC-normalized name must be an identifier that is not a
           keyword, not dunder-shaped and not a name a tool may not have.
        3. A tool of that name, or a different class already defined under it,
           raises ``ValueError``; the same class again changes nothing.
        4. Take its text and attribute names, store the record and refresh.
        """
        if not isinstance(cls, type):
            raise TypeError(f"Sandbox.define: cls must be a class, got {type(cls).__name__}.")
        name = self._definable_name(cls, "define")
        if name is None:
            return
        source = class_source_text(cls)
        record = DefinedClass(name=name, cls=cls, source=source, attrs=class_attribute_names(cls, source))
        self._defined = MappingProxyType(dict(sorted({**self._defined, name: record}.items())))

    def _definable_name(self, cls: type, method: str) -> str | None:
        """The name ``cls`` would be defined under, after the checks of ``define`` steps 1 to 3
        (``ValueError`` worded for ``method``); ``None`` when this very class is already defined."""
        if cls.__module__ == "builtins":
            raise ValueError(f"Sandbox.{method}: {cls.__name__} is a built-in type; use allow(type, accept=...) instead.")
        name = unicodedata.normalize("NFKC", cls.__name__)
        if not name.isidentifier() or keyword.iskeyword(name) or DUNDER_ATTRIBUTE_PATTERN.fullmatch(name):
            raise ValueError(f"Sandbox.{method}: {name!r} is not a name a script can use for a class.")
        _check_script_name(name, method)
        if name in self._tools:
            raise ValueError(f"Sandbox.{method}: {name!r} is a tool name.")
        if any(name in clause.bound_names for clause in self._imports):
            raise ValueError(f"Sandbox.{method}: {name!r} is an imported name.")
        if cls in self._user_access:
            raise ValueError(f"Sandbox.{method}: {cls.__name__} is declared with allow; revoke it first.")
        existing = self._defined.get(name)
        if existing is not None:
            if existing.cls is cls:
                return None
            raise ValueError(f"Sandbox.{method}: {name!r} is already defined as a different class.")
        return name

    def undefine(self, name: str) -> None:
        """Remove one defined class (``name`` is NFKC-normalized); an unknown name raises ``KeyError``."""
        key = unicodedata.normalize("NFKC", name) if isinstance(name, str) else name
        if key not in self._defined:
            raise KeyError(name)
        self._defined = MappingProxyType({n: r for n, r in self._defined.items() if n != key})

    def _warn_foreign(self, type_: type) -> None:
        """Called by the attribute gate when it refuses an attribute on a foreign type: logs once per type."""
        if type_ in self._warned_foreign:
            return
        self._warned_foreign.add(type_)
        qualname = f"{type_.__module__}.{type_.__qualname__}"
        logger.warning(
            f"a script was refused an attribute on {qualname}, a type this sandbox does not know; to permit it, "
            f"call Sandbox.add_import(...) for it or Sandbox.allow({qualname}, accept=...) or, for a class "
            f"you wrote, Sandbox.define({qualname})."
        )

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
        Recompute what the levels and ``allow`` decide, then rebuild the two statement gates.

        1. ``_builtins``: the flag's table at ``builtin_level``.
        2. ``_level_table``: the flag's member table at ``member_level``, with the file-object
           names added at the ``"file"`` builtin level.
        3. ``_attr_rules``: a copy of the level table; each ``allow`` declaration then joins it
           (a builtin type's accept list is added to its names, any other type's ``TypeAccess``
           is its rule).
        4. ``_attr_names``: every rule's finite names together, and the names the imports grant:
           every bucket key of a module clause and the public names of every class a clause trusts.
        """
        builtins_by_level = CODE_BUILTINS if self._is_codeact else STATEMENT_BUILTINS
        attrs_by_level = CODE_ATTRS if self._is_codeact else STATEMENT_ATTRS
        table: dict[type, frozenset[str]] = dict(attrs_by_level[self._member_level])
        if self._builtin_level == "file":
            file_attrs = CODE_FILE_ATTRS if self._is_codeact else FILE_ATTRS
            for owner, names in file_attrs[self._member_level].items():
                table[owner] = table.get(owner, frozenset()) | names
        rules: dict[type, Container[str]] = dict(table)
        for owner, access in self._user_access.items():
            if owner.__module__ == "builtins":  # an accept list only: it adds to the level's names
                rules[owner] = table.get(owner, frozenset()) | access.known
            else:
                rules[owner] = access
        self._builtins = builtins_by_level[self._builtin_level]
        self._level_table = MappingProxyType(table)
        self._attr_rules = MappingProxyType(rules)
        granted = {
            name
            for clause in self._imports
            for name in (() if clause.names else clause.values)
        }
        for clause in self._imports:
            for cls in clause.classes:
                granted.update(name for name in dir(cls) if not name.startswith("_"))
        self._attr_names = frozenset(granted).union(
            *(rule.known if isinstance(rule, TypeAccess) else rule for rule in rules.values())
        )
        self._builtin_gate = make_builtin_gate(self)
        self._attr_gate = make_attr_gate(self)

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
           (``scrub_error``). A run that ended well is then checked by
           ``instance_level``: ``forget`` turns an instance of a class the
           script wrote in any variable (``__result__`` included; in a
           collection or a defined-class instance's raw ``__dict__`` too) into
           a ``ScriptContainmentError``; ``retain`` turns those classes into
           defined classes (see ``define``); ``remember`` does nothing.
        5. The ``ScriptAttempt`` holds the source, the traced tool calls (empty
           when ``trace`` is off), the captured output, the error and its line.
           Once the run ends the tools' wrappers record nothing more.
        6. The namespace is returned as it stands, a failed run's too (its
           variables are whatever bound before the error, a refused instance
           included), with the error in ``attempt.error``, a deadline included.
           The caller copies the context first if the original must survive
           and clears the namespace after a failure. A returned namespace is
           alive: a saved class's globals point at it.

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
        defined_ids = {id(record.cls) for record in self._defined.values()}
        if error is not None:
            scrub_error(error, script_classes, defined_ids)
        elif self._instance_level != "remember":
            error = self._contain(namespace, script_classes, defined_ids, script, tree)
            if error is not None:
                line = None
        attempt = ScriptAttempt(
            source=script, calls=tuple(calls or ()), stdout=stdout.getvalue(), error=error, error_line=line,
        )
        if calls is not None:
            calls[:] = [None]  # the tools' wrappers see this and stop recording
        if error is not None:
            traceback.clear_frames(error.__traceback__)
        return namespace, attempt

    def _contain(
        self, namespace: dict[str, Any], script_classes: dict[int, type], defined_ids: set[int],
        script: str, tree: ast.Module,
    ) -> ScriptContainmentError | None:
        """
        After a run that ended well: under ``forget`` the error for the first variable
        holding an instance of a class the script wrote (``None`` if there is none).
        Under ``retain`` the classes of those instances, and the script classes along
        their MRO, become defined classes (``None``), each shown with the text of its
        top-level ``class`` statement; an error, and nothing defined, when one has no
        such statement (built inside a function or by ``type``) or its name is taken.
        """
        found: dict[int, type] = {}
        for name, value in namespace.items():
            if name == "__builtins__":
                continue
            for instance in find_script_instances(value, script_classes, defined_ids):
                cls = type(instance)
                if self._instance_level == "forget":
                    return ScriptContainmentError(
                        f"variable {name!r} holds an instance of {cls.__name__}, a class this script wrote; "
                        "instances cannot leave the run (instance_level='forget'). Keep plain data "
                        "(dicts, lists, tuples) in variables and in __result__."
                    )
                found.update({id(c): c for c in cls.__mro__ if script_classes.get(id(c)) is c})
        if not found:
            return None

        statements = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        lines = script.splitlines()
        records: dict[str, DefinedClass] = {}
        for cls in found.values():
            node = statements.get(cls.__name__)
            if node is None:
                return ScriptContainmentError(
                    f"class {cls.__name__} cannot be kept (instance_level='retain'): write it with a "
                    "top-level class statement, not inside a function or with type()."
                )
            try:
                name = self._definable_name(cls, "retain")
            except ValueError as problem:
                return ScriptContainmentError(f"{problem} Use another class name.")
            if name is None:
                continue
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            text = textwrap.dedent("\n".join(lines[start - 1:node.end_lineno]))
            records[name] = DefinedClass(name=name, cls=cls, source=text, attrs=class_attribute_names(cls, text))
        self._defined = MappingProxyType(dict(sorted({**self._defined, **records}.items())))
        return None

    async def async_run(
        self,
        script: str,
        context: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        stdout_limit: int | None = None,
        trace: bool = False,
    ) -> tuple[dict[str, Any], ScriptAttempt]:
        """``run`` in a worker thread: a script calls every tool as a plain function, and cancelling the call does not stop a running script."""
        return await asyncio.to_thread(
            self.run, script, context, timeout=timeout, stdout_limit=stdout_limit, trace=trace,
        )

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def render(self) -> str:
        """The body of the ``PYTHON SANDBOX`` frame: what the model is shown of this sandbox,
        generated from its current settings, tools and types."""
        return render_sandbox(self, level_table=self._level_table, user_access=self._user_access)

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Debugging snapshot: each tool's snapshot by name, the flag, the levels, what ``allow`` declared, the defined classes and the imports."""
        allowed = {
            owner.__qualname__ if owner.__module__ == "builtins"
            else f"{owner.__module__}.{owner.__qualname__}": (
                {"accept": sorted(access.accept)} if access.mode == "accept"
                else {"reject": sorted(access.reject)} if access.mode == "reject"
                else {"all": True}
            )
            for owner, access in self._user_access.items()
        }
        return {
            "tools": {name: tool.to_dict() for name, tool in self._tools.items()},
            "is_codeact": self._is_codeact,
            "builtin_level": self._builtin_level,
            "member_level": self._member_level,
            "instance_level": self._instance_level,
            "allowed": dict(sorted(allowed.items())),
            "imports": [clause.statement for clause in self._imports],
            "defined": {
                name: f"{record.cls.__module__}.{record.cls.__qualname__}" for name, record in self._defined.items()
            },
        }
