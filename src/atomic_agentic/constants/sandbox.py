"""
Level tables for the ``Sandbox`` (``agents/sandbox.py``): literals only.

A sandbox picks one table per flag (``is_codeact``) and per level. The builtin
levels are cumulative: ``"file"`` holds everything ``"standard"`` does. The
attribute levels decide which methods a script may call on built-in types;
``"read_only"`` is the full table minus the methods that change their receiver
in place (it limits methods, not ``d[k] = 1`` or ``+=``).
"""

import io


ALLOWED_PY_BUILTINS: frozenset[str] = frozenset(
    {
        "abs", "all", "any", "ascii", "bin", "bool", "bytes", "callable",
        "chr", "complex", "dict", "divmod", "enumerate", "filter", "float",
        "format", "frozenset", "hash", "hex", "int", "isinstance",
        "issubclass", "iter", "len", "list", "map", "max", "min", "next",
        "oct", "ord", "pow", "print", "range", "repr", "reversed", "round",
        "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
    }
)
"""The builtins the ``"standard"`` level holds -- an explicit allowlist of
value-in/value-out functions, never a blocklist over ``dir(builtins)`` (which
also holds ``__loader__``, ``__spec__`` and the like). Read by the sandbox
(``agents/sandbox.py``) and, through it, the parse-time check in
utils/script.py's _build_call_step and the builtin gate made by
agents/tools.py's make_builtin_gate (runtime enforcement, the authoritative
gate; the parse-time check exists so a real-but-disallowed builtin name gets a
specific regen-repair message instead of the generic "unregistered tool" one).
``type`` is single-argument only (enforced at dispatch)."""

_INT_METHODS: frozenset[str] = frozenset({"bit_length", "to_bytes"})

# Method calls (`obj.method(...)`) a PlanAct script may make, keyed by the
# builtin class they belong to. The attribute gate made by agents.tools.make_attr_gate resolves the
# receiver's most specific class in the sandbox's table (walking its MRO, so a
# subclass resolves to its nearest table class) and calls the method off
# that class itself, never off the instance. ``format``/``format_map`` are
# deliberately absent from ``str`` (format-field syntax can traverse
# attributes inside the template string); padding methods
# (``center``/``ljust``/``rjust``/``zfill``) are absent until unbounded-size
# evaluation is capped.
ALLOWED_ATTR_METHODS: dict[type, frozenset[str]] = {
    str: frozenset({
        "capitalize", "casefold", "count", "endswith", "find", "index",
        "isalnum", "isalpha", "isascii", "isdecimal", "isdigit", "islower",
        "isnumeric", "isspace", "istitle", "isupper", "join", "lower",
        "lstrip", "partition", "removeprefix", "removesuffix", "replace",
        "rfind", "rindex", "rpartition", "rsplit", "rstrip", "split",
        "splitlines", "startswith", "strip", "swapcase", "title", "upper",
    }),
    bytes: frozenset({"decode", "hex"}),
    int: _INT_METHODS,
    bool: _INT_METHODS,
    float: frozenset({"is_integer"}),
    list: frozenset({
        "append", "copy", "count", "extend", "index", "insert", "pop",
        "remove", "reverse", "sort",
    }),
    tuple: frozenset({"count", "index"}),
    dict: frozenset({"copy", "get", "items", "keys", "pop", "setdefault", "update", "values"}),
    set: frozenset({
        "add", "copy", "difference", "discard", "intersection", "issubset",
        "issuperset", "remove", "symmetric_difference", "union", "update",
    }),
    frozenset: frozenset({
        "copy", "difference", "intersection", "issubset", "issuperset",
        "symmetric_difference", "union",
    }),
}

# Method names in the table above that change their receiver in place.
# utils/script.py's validate_references rejects one called on a read-only
# context variable (or a name aliasing one).
MUTATING_ATTR_METHODS: frozenset[str] = frozenset({
    "add", "append", "discard", "extend", "insert", "pop", "remove",
    "reverse", "setdefault", "sort", "update",
})

# Method names whose result may be the very object they were read from, or a
# part of it (so a mutation of the result mutates the receiver). Both
# validate_references (readonly protection) and _reads_writes (concurrency
# batches) follow an alias through these.
ALIAS_RETURNING_ATTR_METHODS: frozenset[str] = frozenset({"get", "pop", "setdefault"})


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
    "ALLOWED_PY_BUILTINS",
    "ALLOWED_ATTR_METHODS",
    "MUTATING_ATTR_METHODS",
    "ALIAS_RETURNING_ATTR_METHODS",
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
