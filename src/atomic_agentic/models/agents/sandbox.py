from __future__ import annotations

import keyword
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["BoundImport", "DefinedClass", "ImportClause", "TypeAccess", "TypeMembers"]

_KINDS = ("accessors", "mutators", "attributes")


@dataclass(frozen=True, slots=True)
class TypeMembers:
    """
    What a script may use on a value of one type, in three kinds.

    - ``accessors``: methods that return a value and leave the object as it is
      (``s.strip()``).
    - ``mutators``: methods that change the object in place
      (``items.append(x)``).
    - ``attributes``: names read without calling (data attributes and
      properties, ``loan.due_day``).

    A name belongs to one kind. The sandbox keeps one ``TypeMembers`` per type
    (``constants/sandbox.py`` for the builtin types, ``Sandbox.allow`` for your
    own), so the gates read the flat ``names`` while the rendering and the
    readonly check read the kinds.
    """

    accessors: frozenset[str] = frozenset()
    mutators: frozenset[str] = frozenset()
    attributes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for kind in _KINDS:
            value = getattr(self, kind)
            if not isinstance(value, frozenset) or not all(type(n) is str for n in value):
                raise TypeError(f"TypeMembers.{kind} must be a frozenset of str, got {value!r}.")
        clash = sorted(
            (self.accessors & self.mutators) | (self.accessors & self.attributes) | (self.mutators & self.attributes)
        )
        if clash:
            raise ValueError(f"TypeMembers: name(s) in more than one kind: {', '.join(clash)}.")

    @property
    def names(self) -> frozenset[str]:
        """Every name, whatever its kind."""
        return self.accessors | self.mutators | self.attributes

    def __or__(self, other: TypeMembers) -> TypeMembers:
        """The kind-wise union; a name held under different kinds raises ``ValueError``."""
        if not isinstance(other, TypeMembers):
            return NotImplemented
        return TypeMembers(
            self.accessors | other.accessors,
            self.mutators | other.mutators,
            self.attributes | other.attributes,
        )

    def without(self, names: Iterable[str]) -> TypeMembers:
        """A copy with ``names`` removed from every kind."""
        drop = frozenset(names)
        return TypeMembers(self.accessors - drop, self.mutators - drop, self.attributes - drop)

    def __bool__(self) -> bool:
        return bool(self.names)

    def to_dict(self) -> dict[str, Any]:
        """Each kind as a sorted list."""
        return {kind: sorted(getattr(self, kind)) for kind in _KINDS}


@dataclass(frozen=True, slots=True)
class DefinedClass:
    """
    One class registered with ``Sandbox.define``: the class itself, the text the
    model is shown for it (its source, or a stub built from its signatures) and
    the public attribute names the draft-time check accepts for it.
    """

    name: str  # the NFKC-normalized name a script uses
    cls: type
    source: str
    attrs: frozenset[str]


def _is_name(text: str) -> bool:
    return text.isidentifier() and not keyword.iskeyword(text)


@dataclass(frozen=True, slots=True)
class ImportClause:
    """
    One name an import statement binds, for ``Sandbox.add_import``.

    - ``import math``: ``ImportClause("math")``.
    - ``import numpy as np``: ``ImportClause("numpy", alias="np")``.
    - ``from datetime import date as d``: ``ImportClause("datetime", "date", "d")``.

    ``import a.b`` binds ``a`` in Python, so a dotted module needs ``alias``
    (``import a.b as ab``). Star imports do not exist as clauses.
    """

    module: str
    target: str | None = None  # None: the module itself; else the name taken from it
    alias: str | None = None  # the name a script uses

    def __post_init__(self) -> None:
        for label, value in (("module", self.module), ("target", self.target), ("alias", self.alias)):
            if value is None and label != "module":
                continue
            if not isinstance(value, str):
                raise TypeError(f"ImportClause.{label} must be a str, got {type(value).__name__}.")
            object.__setattr__(self, label, unicodedata.normalize("NFKC", value))
        if not all(_is_name(part) for part in self.module.split(".")):
            raise ValueError(f"ImportClause: {self.module!r} is not a module path.")
        if self.target == "*":
            raise ValueError("ImportClause: star imports are not available.")
        for label, value in (("target", self.target), ("alias", self.alias)):
            if value is not None and not _is_name(value):
                raise ValueError(f"ImportClause: {label} {value!r} is not a name.")
        if "." in self.module and self.target is None and self.alias is None:
            raise ValueError(
                f"ImportClause: 'import {self.module}' binds {self.module.split('.')[0]!r}; "
                f"write 'import {self.module} as <name>' or a from-import."
            )

    @property
    def bound(self) -> str:
        """The name a script uses: ``alias``, else ``target``, else ``module``."""
        return self.alias or self.target or self.module

    @property
    def statement(self) -> str:
        """The clause as source (``import m``, ``import m as a``, ``from m import t [as a]``)."""
        if self.target is None:
            return f"import {self.module}" + (f" as {self.alias}" if self.alias else "")
        return f"from {self.module} import {self.target}" + (f" as {self.alias}" if self.alias else "")


@dataclass(frozen=True, slots=True)
class BoundImport:
    """A registered import: its clause, the object it resolved to and, for a module, the public names a script may read on it."""

    clause: ImportClause
    value: Any
    names: frozenset[str]  # empty unless ``value`` is a module


@dataclass(frozen=True, slots=True)
class TypeAccess:
    """
    What a script may use on values of one type, as declared with
    ``Sandbox.allow``: an accept list, a reject list, or (both ``None``) every
    public name. A name starting with ``_`` is never allowed.

    ``known`` holds the names the draft-time check and the render know about
    (the accept list, or the type's public names minus the reject list). The
    run-time gate asks ``name in access``, so a name the type gains at run
    time, such as an attribute set in a method, still passes under a reject
    list or no list.
    """

    accept: frozenset[str] | None = None
    reject: frozenset[str] | None = None
    known: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for label in ("accept", "reject"):
            value = getattr(self, label)
            if value is not None and not (isinstance(value, frozenset) and all(type(n) is str for n in value)):
                raise TypeError(f"TypeAccess.{label} must be a frozenset of str or None, got {value!r}.")
        if not (isinstance(self.known, frozenset) and all(type(n) is str for n in self.known)):
            raise TypeError(f"TypeAccess.known must be a frozenset of str, got {self.known!r}.")
        if self.accept is not None and self.reject is not None:
            raise ValueError("TypeAccess: give an accept list or a reject list, not both.")

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str) or name.startswith("_"):
            return False
        if self.accept is not None:
            return name in self.accept
        return self.reject is None or name not in self.reject

    @property
    def mode(self) -> str:
        """``"accept"``, ``"reject"`` or ``"all"``."""
        return "accept" if self.accept is not None else "reject" if self.reject is not None else "all"
