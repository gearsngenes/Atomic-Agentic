from __future__ import annotations

import keyword
import unicodedata
from dataclasses import dataclass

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
