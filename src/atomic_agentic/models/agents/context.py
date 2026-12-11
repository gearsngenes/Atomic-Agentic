from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...constants.agents import RENDER_MODES
from ...utils.core import find_non_data, validate_name

__all__ = ["ContextVariable", "WorkingVariable"]


@dataclass(frozen=True, slots=True)
class ContextVariable:
    """
    Named, mutable-by-replacement runtime value.

    The base-``Agent``-scoped unit of context/memory work builds on this.
    ``name`` is fixed for life; ``value``/``description`` are updated
    by constructing a new instance via ``dataclasses.replace`` (never
    in-place mutation, never a dedicated method on this class -- see
    ``type``'s own docstring for why no update methods live here).

    Fields
    ------
    name : str
        A valid Python identifier that is not a keyword; stored
        NFKC-normalized, never stripped. Validated in ``__post_init__``
        (a non-``str`` is a ``TypeError``). Immutable after construction --
        direct assignment raises ``FrozenInstanceError``.

    value : Any
        Runtime value bound to this name. Data only (``TypeError`` otherwise):
        no callable except a class, no coroutine, no iterator or async iterator
        that is not a collection, also inside a list, tuple, set, frozenset or
        dict (``utils.core.find_non_data``). Checked at construction, so a value
        mutated later is not re-checked.

    description : str | None
        Optional human-readable context. Normalized: blank/whitespace-only
        collapses to ``None`` in ``__post_init__``. Non-string, non-``None``
        raises ``TypeError``.

    readonly : bool
        Never overwritten: ``Conversation.update``/``describe`` and a task's
        write-back skip a readonly variable (``remember`` can only add new
        names). It can still be forgotten. Must be a ``bool``
        (``TypeError`` otherwise).

    render_mode : str
        How ``value`` is formatted when rendered into a prompt: one of
        ``RENDER_MODES`` (``s`` str, ``r`` repr, ``a`` ascii, ``j`` json,
        ``p`` pformat). Defaults to ``"s"``; anything outside ``RENDER_MODES``
        (including ``None``) raises ``ValueError``. Kept by
        ``dataclasses.replace``.

    preview_limit : int | None
        Optional character ceiling for this variable's rendered value. ``None``
        defers to the conversation's context limit; otherwise the smaller of
        the two applies (a variable can only tighten the conversation's budget,
        never loosen it). ``0`` hides the value. Must be ``None`` or an
        ``int >= 0`` (``bool`` rejected), else ``ValueError``.
    """

    name: str
    value: Any
    description: str | None = None
    readonly: bool = False
    render_mode: str = "s"
    preview_limit: int | None = None

    def __post_init__(self) -> None:
        normalized_name = validate_name(self.name, "ContextVariable.name")

        normalized_description: str | None
        if self.description is None:
            normalized_description = None
        else:
            if not isinstance(self.description, str):
                raise TypeError(
                    "ContextVariable.description must be a string or None."
                )
            normalized_description = self.description.strip() or None

        if not isinstance(self.readonly, bool):
            raise TypeError("ContextVariable.readonly must be a bool.")

        if self.render_mode not in RENDER_MODES:
            raise ValueError(
                f"ContextVariable.render_mode must be one of {RENDER_MODES}, "
                f"got {self.render_mode!r}."
            )

        if self.preview_limit is not None and (
            type(self.preview_limit) is not int or self.preview_limit < 0
        ):
            raise ValueError(
                "ContextVariable.preview_limit must be None or an int >= 0, "
                f"got {self.preview_limit!r}."
            )

        self._check_value(normalized_name)

        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "description", normalized_description)

    def _check_value(self, name: str) -> None:
        """Raise ``TypeError`` when ``value`` is or holds something that is not data."""
        problem = find_non_data(self.value)
        if problem is not None:
            raise TypeError(
                f"ContextVariable {name!r}: the value is not data; it is or "
                f"holds {problem}."
            )

    @property
    def type(self) -> str:
        """
        Runtime type name of ``value``, computed fresh on every access --
        never stored. A ``dataclasses.replace(cv, value=...)`` update is
        reflected here with no separate bookkeeping step, which is also why
        this class defines no ``update_value``/``update_description``
        methods of its own: ``replace()`` already re-runs ``__post_init__``
        validation on the new instance, and ``type`` just re-derives itself
        from whatever ``value`` that instance ends up with. A validated/
        orchestrated update API belongs to whatever owns a
        ``ContextVariable`` instance, not to this passive data model.
        """
        return type(self.value).__name__

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of this context variable.

        Built explicitly rather than via ``dataclasses.asdict`` -- that
        helper only sees real dataclass fields, and ``type`` is a property.
        """
        return {
            "name": self.name,
            "value": self.value,
            "description": self.description,
            "readonly": self.readonly,
            "render_mode": self.render_mode,
            "preview_limit": self.preview_limit,
            "type": self.type,
        }


_FIELDS = ("name", "value", "description", "readonly", "render_mode", "preview_limit")


@dataclass(frozen=True, slots=True)
class WorkingVariable(ContextVariable):
    """
    A ``ContextVariable`` for a task's working context: every check except the
    data check. Every agent holds one per name in ``task.context``, so a caller
    may pass a callable input and a statement may bind a value that is not data
    (an open file, an iterator) and use it later in the same run. It never
    reaches a ``Conversation``: ``to_context_variable`` is the only way out, and
    it re-runs the data check (callers skip non-data first).
    ``dataclasses.replace`` keeps the class.
    """

    def _check_value(self, name: str) -> None:
        """Nothing: a working value may be anything."""

    @classmethod
    def from_variable(cls, variable: ContextVariable, **changes: Any) -> WorkingVariable:
        """A working variable with ``variable``'s fields, ``changes`` applied."""
        fields = {field: getattr(variable, field) for field in _FIELDS}
        fields.update(changes)
        return cls(**fields)

    def to_context_variable(self) -> ContextVariable:
        """The plain ``ContextVariable``; ``TypeError`` when the value is not data."""
        return ContextVariable(**{field: getattr(self, field) for field in _FIELDS})
