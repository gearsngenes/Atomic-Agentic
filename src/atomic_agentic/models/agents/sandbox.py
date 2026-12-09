"""
Sandbox profile: what a script run by a ``ToolAgent`` family may call and read.

A ``SandboxProfile`` is plain, frozen data: the allowed Python ``builtins`` and
an attribute table (type -> allowed attribute names). ``BASE_ATTRS`` is the
class-level floor of that table; an instance's ``extra_attrs`` add names on
top of it and can never remove one. The ``None`` key of ``extra_attrs`` is the
unknown-type box: names allowed on a value whose type has no entry. No name
starting with ``_`` can ever be allowed, so dunder and private names are absent
from every table by construction. Data attributes (``result.name``,
``dt.year``) may be listed as well as methods; in this release only the call
gate reads the table, so a data name is validated and stored but does not yet
change what a read allows.

A toolbox holds one profile and swaps in changed copies (it never mutates a
profile). The effective table (floor + extras) is derived on read: ``attr_table``
for the typed entries and ``unknown_attrs`` for the box. A profile is
immutable and shareable across agents. It is not hashable (its read-only
mappings are not); nothing needs to hash one.
"""

from __future__ import annotations

import builtins as py_builtins
import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from ...constants.agents import ALLOWED_ATTR_METHODS, ALLOWED_PY_BUILTINS

__all__ = ["SandboxProfile", "STATEMENT_STRICT", "CODE_STRICT"]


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


def _has_attribute(owner: type, name: str, *, strict: bool) -> bool:
    """A class attribute of ``owner``; unless ``strict``, also a field annotated anywhere along its MRO."""
    if hasattr(owner, name):
        return True
    if strict:
        return False
    return any(name in inspect.get_annotations(base) for base in owner.__mro__)


def _check_attr_table(
    table: Mapping[type | None, Iterable[str]], label: str, *, strict: bool
) -> dict[type | None, frozenset[str]]:
    """Validate an attribute table and return a fresh normalized dict (the caller's mapping is never stored)."""
    if not isinstance(table, Mapping):
        raise TypeError(f"{label} must be a mapping of type to attribute names, got {type(table).__name__}.")
    checked: dict[type | None, frozenset[str]] = {}
    for key, value in table.items():
        if key is not None and not isinstance(key, type):
            raise TypeError(f"{label} keys must be a type or None, got {type(key).__name__}: {key!r}.")
        key_label = "None" if key is None else key.__name__
        names = _name_set(value, f"{label}[{key_label}]")
        if key is not None:
            for name in sorted(names):
                if not _has_attribute(key, name, strict=strict):
                    raise ValueError(f"{label}[{key_label}]: {key_label} has no attribute {name!r}.")
        checked[key] = names
    return checked


def _type_label(owner: type | None) -> str:
    """A snapshot key: ``"None"`` for the box, the bare qualname for a builtin type, else ``module.qualname``."""
    if owner is None:
        return "None"
    if owner.__module__ == "builtins":
        return owner.__qualname__
    return f"{owner.__module__}.{owner.__qualname__}"


@dataclass(frozen=True, slots=True)
class SandboxProfile:
    """
    Allowed builtins and extra attribute names for one sandbox level.

    ``extra_attrs`` maps a type (or ``None``, the unknown-type box) to extra
    allowed attribute names on top of ``BASE_ATTRS``; empty by default. Extras
    may name any class attribute or annotated field of the type; the floor
    must name real class attributes only. Construction validates everything
    (see the module docstring) and stores read-only copies.
    """

    BASE_ATTRS: ClassVar[Mapping[type, frozenset[str]]] = MappingProxyType(dict(ALLOWED_ATTR_METHODS))

    builtins: frozenset[str]
    extra_attrs: Mapping[type | None, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate builtins, extras and the floor, then store read-only copies of the first two."""
        names = _name_set(self.builtins, "builtins")
        missing = sorted(n for n in names if not hasattr(py_builtins, n))
        if missing:
            raise ValueError(f"builtins: not Python builtins: {', '.join(missing)}.")

        extras = _check_attr_table(self.extra_attrs, "extra_attrs", strict=False)

        floor = _check_attr_table(type(self).BASE_ATTRS, "BASE_ATTRS", strict=True)
        if None in floor:
            raise ValueError("BASE_ATTRS: a strict floor has no unknown-type (None) entry.")

        object.__setattr__(self, "builtins", names)
        object.__setattr__(self, "extra_attrs", MappingProxyType(extras))

    @property
    def attr_table(self) -> Mapping[type, frozenset[str]]:
        """
        The effective attribute table: the class floor plus this profile's
        extras, read-only. The ``None`` key is never in it (see ``unknown_attrs``).

        1. Start from ``type(self).BASE_ATTRS``.
        2. Union each typed key of ``extra_attrs`` into that type's set.
        3. Return a read-only view of the result.
        """
        merged = dict(type(self).BASE_ATTRS)
        for owner, names in self.extra_attrs.items():
            if owner is not None:
                merged[owner] = merged.get(owner, frozenset()) | names
        return MappingProxyType(merged)

    @property
    def unknown_attrs(self) -> frozenset[str]:
        """Names allowed on a value whose type has no entry: the ``None`` extras, else empty."""
        return self.extra_attrs.get(None, frozenset())

    def to_dict(self) -> dict[str, Any]:
        """Debugging snapshot of this profile's own data (not the class floor); never used to rebuild one."""
        extras = {_type_label(owner): sorted(names) for owner, names in self.extra_attrs.items()}
        return {"builtins": sorted(self.builtins), "extra_attrs": dict(sorted(extras.items()))}


STATEMENT_STRICT = SandboxProfile(builtins=ALLOWED_PY_BUILTINS)
"""The statement family's level (PlanActAgent, ReActAgent): today's builtins and methods, no extras."""

CODE_STRICT = SandboxProfile(
    builtins=ALLOWED_PY_BUILTINS | {"Exception", "classmethod", "property", "staticmethod"},
    extra_attrs={property: frozenset({"deleter", "setter"})},
)
"""CodeAct's level: the statement builtins plus ``Exception`` and the three
method decorators, and ``property``'s ``setter``/``deleter`` so a script's own
class can define a writable property."""
