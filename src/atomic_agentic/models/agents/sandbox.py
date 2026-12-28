from __future__ import annotations

import keyword
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = ["DefinedClass", "ImportClause", "TypeAccess"]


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


def _normalized(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"ImportClause.{label} must be a str, got {type(value).__name__}.")
    return unicodedata.normalize("NFKC", value)


def _pair(item: object) -> tuple[object, object]:
    if not (isinstance(item, tuple) and len(item) == 2):
        raise TypeError(f"ImportClause.names items must be a str or a (target, alias) pair, got {item!r}.")
    return item


@dataclass(frozen=True, slots=True)
class ImportClause:
    """
    One import statement, for ``Sandbox.add_import``.

    - Module form, ``import m`` / ``import m as a``: ``names`` is empty and ``module_alias`` is the
      name a script uses (``ImportClause("math")``, ``ImportClause("numpy", module_alias="np")``).
    - From-form, ``from m import (a as z, b)``: ``names`` holds ``(target, alias)`` pairs and
      ``module_alias`` is ``None`` (``ImportClause("datetime", names=(("date", "d"), "timedelta"))``).

    ``import a.b`` binds ``a`` in Python, so a dotted module needs ``module_alias``
    (``import a.b as ab``). Star imports do not exist as clauses.

    ``values`` is filled by ``utils.codeact.resolve_import`` and is not part of equality or hash:
    for the module form, the module's bucket (member name -> object); for the from-form, bound
    name -> object. Unresolved it is ``None``; reading ``classes`` then is a bug in the caller.
    """

    module: str
    names: tuple[tuple[str, str | None], ...] = ()
    module_alias: str | None = None
    values: Mapping[str, object] | None = field(default=None, init=False, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        """
        1. ``module``, every target, alias and ``module_alias`` must be ``str`` (``TypeError``),
           NFKC-normalized. ``names`` items may be a bare ``str`` target or a ``(target, alias)``
           pair; stored as a tuple of pairs.
        2. Every part of ``module`` must be a name (``ValueError``).
        3. ``names`` and ``module_alias`` together is a ``ValueError``.
        4. Module form: a dotted ``module`` without ``module_alias`` is a ``ValueError`` (``import
           a.b`` binds ``a``; write ``import a.b as ab``); an undotted one gets
           ``module_alias = module``. ``module_alias`` must be a name.
        5. From-form: ``"*"`` is a ``ValueError``; each target and alias must be a name; two items
           with the same bound name are a ``ValueError``.
        """
        # 1. Types and normalization
        object.__setattr__(self, "module", _normalized(self.module, "module"))
        if isinstance(self.names, (str, bytes)) or not isinstance(self.names, Iterable):
            raise TypeError(f"ImportClause.names must be an iterable of names or pairs, got {type(self.names).__name__}.")
        pairs: list[tuple[str, str | None]] = []
        for item in self.names:
            target, alias = (item, None) if isinstance(item, str) else _pair(item)
            pairs.append((_normalized(target, "target"), None if alias is None else _normalized(alias, "alias")))
        object.__setattr__(self, "names", tuple(pairs))
        if self.module_alias is not None:
            object.__setattr__(self, "module_alias", _normalized(self.module_alias, "module_alias"))

        # 2-3. The module path, and one form only
        if not all(_is_name(part) for part in self.module.split(".")):
            raise ValueError(f"ImportClause: {self.module!r} is not a module path.")
        if self.names and self.module_alias is not None:
            raise ValueError("ImportClause: names and module_alias together; a from-import binds no module name.")

        if not self.names:
            # 4. Module form
            if self.module_alias is None:
                if "." in self.module:
                    raise ValueError(
                        f"ImportClause: 'import {self.module}' binds {self.module.split('.')[0]!r}; "
                        f"write 'import {self.module} as <name>' or a from-import."
                    )
                object.__setattr__(self, "module_alias", self.module)
            elif not _is_name(self.module_alias):
                raise ValueError(f"ImportClause: module_alias {self.module_alias!r} is not a name.")
            return

        # 5. From-form
        seen: set[str] = set()
        for target, alias in self.names:
            if target == "*":
                raise ValueError("ImportClause: star imports are not available.")
            for label, value in (("target", target), ("alias", alias)):
                if value is not None and not _is_name(value):
                    raise ValueError(f"ImportClause: {label} {value!r} is not a name.")
            if (alias or target) in seen:
                raise ValueError(f"ImportClause: {alias or target!r} is bound twice.")
            seen.add(alias or target)

    @property
    def bound_names(self) -> tuple[str, ...]:
        """Module form: ``(module_alias,)``. From-form: each alias, else target, in order."""
        if not self.names:
            return (self.module_alias,)
        return tuple(alias or target for target, alias in self.names)

    @property
    def statement(self) -> str:
        """``import m [as a]`` or ``from m import a as z, b`` (one line)."""
        if not self.names:
            return f"import {self.module}" + (f" as {self.module_alias}" if self.module_alias != self.module else "")
        listed = ", ".join(target + (f" as {alias}" if alias else "") for target, alias in self.names)
        return f"from {self.module} import {listed}"

    @property
    def classes(self) -> tuple[type, ...]:
        """
        The classes among ``values`` (de-duplicated by identity): the classes this clause makes
        trusted. A class of the ``builtins`` module is never one: its names stay under the level tables.
        """
        found: dict[int, type] = {}
        for value in self.values.values():
            if isinstance(value, type) and value.__module__ != "builtins":
                found.setdefault(id(value), value)
        return tuple(found.values())

    def with_values(self, values: Mapping[str, object]) -> ImportClause:
        """A copy of the declaration holding ``values`` (read-only copy); the original is untouched."""
        copy = ImportClause(self.module, self.names, self.module_alias)
        object.__setattr__(copy, "values", MappingProxyType(dict(values)))
        return copy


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
