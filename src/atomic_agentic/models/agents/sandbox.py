from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["DefinedClass", "TypeMembers"]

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
