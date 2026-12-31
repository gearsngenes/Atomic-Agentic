"""The walk that turns an object, and what it holds, into one config dict."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from .core import is_json_value

if TYPE_CHECKING:
    from ..models.parameters import Param

__all__ = ["Serializable", "write_parameters"]


def write_parameters(parameters: Iterable[Param], *, label: str) -> list[dict[str, Any]]:
    """Each ``Param.to_dict()``; a default that is not JSON raises ``ValueError``."""
    for spec in parameters:
        if spec.has_default and not is_json_value(spec.default):
            raise ValueError(f"{label}: the default of parameter {spec.name!r} cannot be written as JSON.")
    return [spec.to_dict() for spec in parameters]


class Serializable(ABC):
    """Writes the config of itself and what it holds. Needs a ``name`` (``str`` or ``None``)."""

    def to_config(self) -> dict[str, Any]:
        """This object's config: its entry, with everything under it in ``components``.

        Each held object gets one entry however often it is held, and is
        referred to as ``{"ref": key}``. A key is the object's ``name`` (its
        class name without one), then ``name#2`` and so on; this object takes
        its key first. A reference back to an object being written is a ``ref``
        like any other.
        """
        keys = {id(self): self.name or type(self).__name__}
        used = set(keys.values())
        components: dict[str, Any] = {}

        def ref(child: Serializable) -> dict[str, str]:
            if id(child) not in keys:
                base = child.name or type(child).__name__
                key, number = base, 1
                while key in used:
                    number += 1
                    key = f"{base}#{number}"
                used.add(key)
                # Recorded before recursing, so a reference back ends here.
                keys[id(child)] = key
                components[key] = child._to_entry(ref)
            return {"ref": keys[id(child)]}

        entry = self._to_entry(ref)
        if components:
            entry["components"] = components
        return entry

    @abstractmethod
    def _to_entry(self, ref: Callable[[Serializable], dict[str, str]]) -> dict[str, Any]:
        """This object's own fields; call ``ref`` on every component it holds."""
