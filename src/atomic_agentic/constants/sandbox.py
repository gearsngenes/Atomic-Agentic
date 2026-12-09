"""
Level tables for the ``Sandbox`` (``agents/sandbox.py``): literals only.

A sandbox picks one table per flag (``is_codeact``) and per level. The builtin
levels are cumulative: ``"file"`` holds everything ``"standard"`` does. The
attribute levels decide which methods a script may call on built-in types;
``"read_only"`` is the full table minus the methods that change their receiver
in place (it limits methods, not ``d[k] = 1`` or ``+=``).
"""

import io

from .agents import ALLOWED_ATTR_METHODS, ALLOWED_PY_BUILTINS, MUTATING_ATTR_METHODS

BUILTIN_LEVELS: tuple[str, ...] = ("none", "standard", "file")
ATTR_LEVELS: tuple[str, ...] = ("none", "read_only", "read_mutate")

NEVER_ALLOWED_BUILTINS: frozenset[str] = frozenset({
    "eval", "exec", "getattr", "setattr", "delattr", "vars", "globals", "locals", "__import__",
})
"""Builtins no level may hold: each one gets around the gates."""

_CODE_ONLY_BUILTINS: frozenset[str] = frozenset({"Exception", "classmethod", "property", "staticmethod"})

STATEMENT_BUILTINS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "standard": ALLOWED_PY_BUILTINS,
    "file": ALLOWED_PY_BUILTINS | {"open"},
}
"""Builtin level -> names, for PlanAct and ReAct sandboxes."""

CODE_BUILTINS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "standard": ALLOWED_PY_BUILTINS | _CODE_ONLY_BUILTINS,
    "file": ALLOWED_PY_BUILTINS | _CODE_ONLY_BUILTINS | {"open"},
}
"""Builtin level -> names, for CodeAct sandboxes: the statement names plus
``Exception`` and the three method decorators."""

STATEMENT_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {t: names - MUTATING_ATTR_METHODS for t, names in ALLOWED_ATTR_METHODS.items()},
    "read_mutate": dict(ALLOWED_ATTR_METHODS),
}
"""Attribute level -> {built-in type: method names}, for PlanAct and ReAct sandboxes."""

_CODE_ONLY_ATTRS: dict[type, frozenset[str]] = {property: frozenset({"deleter", "setter"})}

CODE_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {**STATEMENT_ATTRS["read_only"], **_CODE_ONLY_ATTRS},
    "read_mutate": {**STATEMENT_ATTRS["read_mutate"], **_CODE_ONLY_ATTRS},
}
"""Attribute level -> {type: names}, for CodeAct sandboxes: the statement table plus
``property``'s ``setter``/``deleter`` so a script's own class can define a writable property."""

FILE_TYPES: tuple[type, ...] = (
    io.TextIOWrapper, io.BufferedReader, io.BufferedWriter, io.BufferedRandom, io.FileIO,
)
"""The classes ``open()`` returns."""

FILE_READ_ATTRS: frozenset[str] = frozenset({
    "close", "read", "readable", "readline", "readlines", "seek", "seekable", "tell",
})
FILE_WRITE_ATTRS: frozenset[str] = frozenset({"flush", "truncate", "writable", "write", "writelines"})

FILE_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {t: FILE_READ_ATTRS for t in FILE_TYPES},
    "read_mutate": {t: FILE_READ_ATTRS | FILE_WRITE_ATTRS for t in FILE_TYPES},
}
"""Attribute level -> file-object names, added only when the builtin level is ``"file"``."""

__all__ = [
    "BUILTIN_LEVELS",
    "ATTR_LEVELS",
    "NEVER_ALLOWED_BUILTINS",
    "STATEMENT_BUILTINS",
    "CODE_BUILTINS",
    "STATEMENT_ATTRS",
    "CODE_ATTRS",
    "FILE_TYPES",
    "FILE_READ_ATTRS",
    "FILE_WRITE_ATTRS",
    "FILE_ATTRS",
]
