"""Parameter shape specification for callables.

This module provides ``Param``, the canonical schema atom used by
``AtomicInvokable``, ``Tool``, ``Agent``, and composite objects to describe
one declared input parameter.

Utility functions that *use* ``Param`` (``extract_io``, ``to_parameter_list``,
``is_valid_parameter_order``) live in ``utils/parameters.py``.

``Param`` is intentionally object-first in v2: live instances expose attribute
access and explicit ``to_dict()``/``from_dict()`` serialization, but no longer
behave as dict or Mapping instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

from ..constants.parameters import (
    POSITIONAL_ONLY,
    POSITIONAL_OR_KEYWORD,
    VAR_POSITIONAL,
    KEYWORD_ONLY,
    VAR_KEYWORD,
    VALID_KINDS,
)

__all__ = ["Param", "OptionalParam", "ParameterReport", "normalize_type_tuple"]


def normalize_type_tuple(
    value: str | tuple[str, ...] | list[str] | set[str] | frozenset[str],
    *,
    label: str,
) -> tuple[str, ...]:
    """Canonical type-tuple normalizer for ``Param.type``, invokable return
    types and remote type metadata; ``label`` names the field in error messages.

    A ``str`` is one member (never split on ``|``); a tuple, list, set or
    frozenset is its members. Members are stripped, deduplicated and sorted.
    """
    if isinstance(value, str):
        items: tuple[Any, ...] = (value,)
    elif isinstance(value, (tuple, list, set, frozenset)):
        items = tuple(value)
    else:
        raise TypeError(
            f"{label} must be a str, tuple, list or set of str, "
            f"got {value.__class__.__name__}"
        )

    if not items:
        raise ValueError(f"{label} must be non-empty")

    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(
                f"{label} members must be str, got {item.__class__.__name__}"
            )
        stripped = item.strip()
        if not stripped:
            raise ValueError(f"{label} members must be non-empty strings")
        cleaned.append(stripped)

    return tuple(sorted(set(cleaned)))


@dataclass(frozen=True, slots=True)
class Param:
    """Typed parameter specification for callable parameters.

    ``Param`` is the canonical schema atom used by AtomicInvokable, Tool,
    Agent, and composite objects to describe one declared input parameter.

    Each instance is self-sufficient and contains:

    - ``name``: parameter name
    - ``index``: parameter position in signature order
    - ``kind``: parameter kind, e.g. ``POSITIONAL_ONLY`` or ``KEYWORD_ONLY``
    - ``type``: human-readable type annotation string
    - ``description``: optional description text

    A required ``Param`` has no ``default`` attribute and ``has_default`` is
    ``False``. ``OptionalParam`` adds a keyword-only ``default`` (which may be
    ``None``) and ``has_default`` is ``True``.

    Contract
    --------
    ``Param`` is a frozen dataclass in v2. It supports attribute access:

        spec.name
        spec.index
        spec.kind
        spec.type

    It does not support mapping-style access. Use :meth:`to_dict` when a concrete
    dictionary representation is needed, and :meth:`from_dict` when rebuilding a
    ``Param`` from serialized metadata.

    Defaults
    --------
    An ``OptionalParam`` shares its ``default`` by reference, exactly like a
    Python function default: no copy is made anywhere, so a mutable default is
    the same object on every call. The spec stays frozen and has no setter; an
    invokable changes defaults by swapping in a ``with_default`` /
    ``without_default`` copy (see ``AtomicInvokable.set_defaults``), so other
    invokables holding the original spec are unaffected.
    """

    # Shims onto constants/parameters.py -- that module is the real source of
    # truth (constants/ sits below models/ in the dependency topology, so
    # utils/parameters.py's kind-priority table can share it directly); these
    # class attributes exist only to keep Param.POSITIONAL_ONLY (etc.)
    # working unchanged for every existing caller.
    POSITIONAL_ONLY: ClassVar[str] = POSITIONAL_ONLY
    POSITIONAL_OR_KEYWORD: ClassVar[str] = POSITIONAL_OR_KEYWORD
    VAR_POSITIONAL: ClassVar[str] = VAR_POSITIONAL
    KEYWORD_ONLY: ClassVar[str] = KEYWORD_ONLY
    VAR_KEYWORD: ClassVar[str] = VAR_KEYWORD

    _VALID_KINDS: ClassVar[tuple[str, ...]] = VALID_KINDS

    name: str
    index: int
    kind: str
    type: tuple[str, ...]
    description: str | None = None
    has_default: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate and normalize dataclass fields after initialization."""
        cleaned_name, validated_index, validated_kind, cleaned_type, validated_description = (
            self._validate_init_args(
                name=self.name,
                index=self.index,
                kind=self.kind,
                type=self.type,
                description=self.description,
            )
        )

        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "index", validated_index)
        object.__setattr__(self, "kind", validated_kind)
        object.__setattr__(self, "type", cleaned_type)
        object.__setattr__(self, "description", validated_description)

    @classmethod
    def _validate_init_args(
        cls,
        *,
        name: str,
        index: int,
        kind: str,
        type: str | tuple[str, ...] | list[str] | set[str] | frozenset[str],
        description: str | None = None,
    ) -> tuple[str, int, str, tuple[str, ...], str | None]:
        """Validate and normalize constructor fields before state is finalized."""
        # Deferred: ``utils`` imports this module at package-import time.
        from ..utils.core import validate_name

        cleaned_name = validate_name(name, "Param.name")

        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(
                f"Param.index must be an int, got {index.__class__.__name__}"
            )

        if index < 0:
            raise ValueError("Param.index must be >= 0")

        if not isinstance(kind, str):
            raise TypeError(
                f"Param.kind must be a str, got {kind.__class__.__name__}"
            )

        if kind not in cls._VALID_KINDS:
            raise ValueError(
                "Param.kind must be one of: "
                f"{', '.join(cls._VALID_KINDS)}; got {kind!r}"
            )

        cleaned_type = normalize_type_tuple(type, label="Param.type")

        if description is not None and not isinstance(description, str):
            raise TypeError(
                f"Param.description must be a str or None, got {description.__class__.__name__}"
            )
        if isinstance(description, str):
            description = description.strip() or None

        return cleaned_name, index, kind, cleaned_type, description

    def with_default(self, value: Any) -> "OptionalParam":
        """Return an ``OptionalParam`` with this spec's fields and ``default=value``."""
        return OptionalParam(
            name=self.name,
            index=self.index,
            kind=self.kind,
            type=self.type,
            description=self.description,
            default=value,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit serialized dictionary representation."""
        d: dict[str, Any] = {
            "name": self.name,
            "index": self.index,
            "kind": self.kind,
            "type": list(self.type),
        }
        if self.has_default:
            d["default"] = self.default
        if self.description is not None:
            d["description"] = self.description
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Param | OptionalParam":
        """Create a Param or OptionalParam from a serialized mapping.

        The mapping must contain ``name`` (str), ``index`` (int), ``kind`` (str),
        and ``type`` (str, list[str], or tuple[str, ...]). ``default`` is
        optional; its presence (even ``None``) makes an ``OptionalParam``.
        """
        if not isinstance(d, Mapping):
            raise TypeError("Param.from_dict expects a mapping")

        name = d.get("name")
        idx = d.get("index")
        kind = d.get("kind")
        type_val = d.get("type")
        description = d.get("description", None)

        if not all(
            isinstance(v, t)
            for v, t in [
                (name, str),
                (idx, int),
                (kind, str),
            ]
        ) or not isinstance(type_val, (str, list, tuple)):
            raise TypeError(
                "Param.from_dict expects 'name' (str), 'index' (int), "
                "'kind' (str), and 'type' (str, list[str], or tuple[str, ...])"
            )

        if "default" in d:
            return OptionalParam(
                name=name, index=idx, kind=kind, type=type_val,
                description=description, default=d["default"],
            )
        return Param(
            name=name, index=idx, kind=kind, type=type_val, description=description
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class OptionalParam(Param):
    """A ``Param`` with a keyword-only ``default`` (which may be ``None``)."""

    default: Any
    has_default: ClassVar[bool] = True

    def without_default(self) -> Param:
        """Return a required ``Param`` with this spec's fields."""
        return Param(
            name=self.name,
            index=self.index,
            kind=self.kind,
            type=self.type,
            description=self.description,
        )


@dataclass(frozen=True, slots=True)
class ParameterReport:
    """One parameter name's cross-source reconciliation outcome.

    Produced by ``utils.parameters.build_parameter_report``/
    ``build_parameter_reports`` -- carries the actual computed
    reconciliation result (witness types, kind compatibility, winning
    source, identity), not just raw aggregated observations. The caller
    still owns the raise/warn policy decision, but doesn't need to
    recompute witness-set/kind compatibility itself.

    Fields
    ------
    parameter_name:
        The parameter name this report covers.
    witness_types:
        The full set of type tokens compatible with every opinionated
        source's declared type (see ``utils.parameters.n_way_type_witness``).
        Empty means no compatible witness exists -- a genuine type conflict.
    winner_source:
        Index into ``observations`` of the highest-priority source that
        actually declares this name (first non-``None`` entry). Supplies
        kind/default/description for the reconciled parameter.
    kind_compatible:
        Whether every declaring source's ``kind`` is jointly compatible
        (see ``utils.parameters.n_way_kind_compatible``).
    observations:
        Dense, one slot per source in the same priority order the caller
        assembled -- ``None`` where that source doesn't declare this name.
        Positionally aligned with whatever priority-ordered source list
        produced this report; the caller (not this dataclass) knows what
        each index means.
    is_identical:
        Whether every present observation is ``semantically_identical`` to
        the winner (vacuously ``True`` when only one source declares the
        name).
    """

    parameter_name: str
    witness_types: frozenset[str]
    winner_source: int
    kind_compatible: bool
    observations: tuple[Param | None, ...]
    is_identical: bool
