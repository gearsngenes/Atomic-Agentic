"""
Level tables for the ``Sandbox`` (``agents/sandbox.py``): literals only.

A sandbox picks one table per flag (``is_codeact``) and per level. The builtin
levels are cumulative: ``"file"`` holds everything ``"standard"`` does. The
attribute levels decide which methods a script may call on built-in types;
``"read_only"`` is the full table minus the methods that change their receiver
in place (it limits methods, not ``d[k] = 1`` or ``+=``).
"""

import builtins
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

# Every Exception subclass in `builtins` (warnings included), derived so it follows the Python
# version. The classes that derive from BaseException only (BaseException, BaseExceptionGroup,
# GeneratorExit, KeyboardInterrupt, SystemExit) are never exposed: execute_script lets such an
# error propagate out of the sandbox, and ScriptTimeoutError is one, so `except BaseException`
# would swallow the deadline.
_EXCEPTIONS: dict[str, type] = {
    name: cls for name, cls in vars(builtins).items()
    if not name.startswith("_") and isinstance(cls, type) and issubclass(cls, Exception)
}
_OS_EXCEPTIONS: frozenset[str] = frozenset(n for n, c in _EXCEPTIONS.items() if issubclass(c, OSError))
_OTHER_EXCEPTIONS: frozenset[str] = frozenset(_EXCEPTIONS) - _OS_EXCEPTIONS

_CODE_ONLY_BUILTINS: frozenset[str] = frozenset({"classmethod", "property", "staticmethod"}) | _OTHER_EXCEPTIONS

STATEMENT_BUILTINS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "standard": ALLOWED_PY_BUILTINS,
    "file": ALLOWED_PY_BUILTINS | {"open"},
}
"""Builtin level -> names, for PlanAct and ReAct sandboxes."""

CODE_BUILTINS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "standard": ALLOWED_PY_BUILTINS | _CODE_ONLY_BUILTINS,
    "file": ALLOWED_PY_BUILTINS | _CODE_ONLY_BUILTINS | {"open"} | _OS_EXCEPTIONS,
}
"""Builtin level -> names, for CodeAct sandboxes: the statement names plus the three
method decorators and every ``Exception`` subclass; the ``OSError`` family joins at
``"file"``, where file errors can happen."""

STATEMENT_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {t: names - MUTATING_ATTR_METHODS for t, names in ALLOWED_ATTR_METHODS.items()},
    "read_mutate": dict(ALLOWED_ATTR_METHODS),
}
"""Attribute level -> {built-in type: method names}, for PlanAct and ReAct sandboxes."""

_CODE_ONLY_ATTRS: dict[type, frozenset[str]] = {property: frozenset({"deleter", "setter"})}

# `with_traceback` and `__traceback__` stay out: a traceback leads to frames.
_EXCEPTION_READ: dict[type, frozenset[str]] = {
    BaseException: frozenset({"args"}),
    StopIteration: frozenset({"value"}),
    ExceptionGroup: frozenset({"exceptions", "message", "split", "subgroup"}),
}
_EXCEPTION_MUTATE: dict[type, frozenset[str]] = {
    **_EXCEPTION_READ,
    BaseException: frozenset({"args", "add_note"}),
}
_OS_ATTRS: dict[type, frozenset[str]] = {OSError: frozenset({"errno", "strerror", "filename", "filename2"})}

CODE_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {**STATEMENT_ATTRS["read_only"], **_CODE_ONLY_ATTRS, **_EXCEPTION_READ},
    "read_mutate": {**STATEMENT_ATTRS["read_mutate"], **_CODE_ONLY_ATTRS, **_EXCEPTION_MUTATE},
}
"""Attribute level -> {type: names}, for CodeAct sandboxes: the statement table plus
``property``'s ``setter``/``deleter`` so a script's own class can define a writable property,
and the data attributes of the exception classes."""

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

CODE_FILE_ATTRS: dict[str, dict[type, frozenset[str]]] = {
    "none": {},
    "read_only": {**FILE_ATTRS["read_only"], **_OS_ATTRS},
    "read_mutate": {**FILE_ATTRS["read_mutate"], **_OS_ATTRS},
}
"""``FILE_ATTRS`` for CodeAct sandboxes: plus the ``OSError`` family's attributes."""

CODE_NODES: frozenset[str] = frozenset({
    # module and statements
    "Module", "Expr", "Assign", "AugAssign", "AnnAssign", "Delete", "Pass", "Break", "Continue",
    "Return", "Raise", "Assert", "Global", "Nonlocal", "If", "For", "AsyncFor", "While", "With",
    "AsyncWith", "withitem", "Try", "TryStar", "ExceptHandler", "FunctionDef", "AsyncFunctionDef",
    "ClassDef",
    # expressions
    "BoolOp", "NamedExpr", "BinOp", "UnaryOp", "Lambda", "IfExp", "Dict", "Set", "ListComp",
    "SetComp", "DictComp", "GeneratorExp", "comprehension", "Await", "Yield", "YieldFrom",
    "Compare", "Call", "keyword", "FormattedValue", "JoinedStr", "Constant", "Attribute",
    "Subscript", "Starred", "Name", "List", "Tuple", "Slice", "arguments", "arg",
    # match patterns
    "Match", "match_case", "MatchValue", "MatchSingleton", "MatchSequence", "MatchMapping",
    "MatchStar", "MatchAs", "MatchOr",
    # contexts and operators
    "Load", "Store", "Del", "And", "Or", "Add", "Sub", "Mult", "MatMult", "Div", "Mod", "Pow",
    "LShift", "RShift", "BitOr", "BitXor", "BitAnd", "FloorDiv", "Invert", "Not", "UAdd", "USub",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "Is", "IsNot", "In", "NotIn",
})
"""The ``ast`` node types a CodeAct script may contain, by name (a name a Python version lacks
never matches; a node type nobody listed is refused). Absent on purpose: ``Import``,
``ImportFrom``, ``alias`` (no imports); ``MatchClass`` (reads attributes with nothing to
rewrite); the PEP 695 nodes (``TypeAlias``, ``TypeVar``, ``ParamSpec``, ``TypeVarTuple``; not
yet attacked, a39-10); and whatever a later Python adds."""

_OPERATOR_STEMS = ("add", "sub", "mul", "matmul", "truediv", "floordiv", "mod", "divmod", "pow",
                   "lshift", "rshift", "and", "xor", "or")

# Refused, with the reason: __del__ (runs when Python collects the object, past the deadline);
# __init_subclass__ and __set_name__ (run implicitly inside class creation); __getattribute__
# (intercepts every read, the gate's own included); __copy__, __deepcopy__, __reduce__,
# __reduce_ex__, __getstate__, __setstate__ (the framework's copy of context runs them outside
# the deadline); __class_getitem__, __instancecheck__, __subclasscheck__, __subclasshook__,
# __prepare__ (only useful with metaclasses or generics, which are not available); __dir__,
# __sizeof__, __slots__ (no use in a script); __doc__, __module__, __qualname__ (Python sets them).
CLASS_DUNDERS: frozenset[str] = frozenset({
    "__init__", "__new__", "__repr__", "__str__", "__format__", "__bytes__", "__hash__", "__bool__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__len__", "__length_hint__", "__getitem__", "__setitem__", "__delitem__", "__contains__",
    "__iter__", "__next__", "__reversed__", "__missing__", "__call__",
    "__enter__", "__exit__", "__aenter__", "__aexit__", "__aiter__", "__anext__", "__await__",
    "__neg__", "__pos__", "__abs__", "__invert__", "__int__", "__float__", "__complex__",
    "__index__", "__round__",
    "__getattr__", "__setattr__", "__delattr__", "__get__", "__set__", "__delete__",
}) | {
    f"__{prefix}{stem}__"
    for stem in _OPERATOR_STEMS
    for prefix in ("", "r", "i")
    if not (prefix == "i" and stem == "divmod")
}
"""The dunder names a script class may define (see the comment above for what is refused)."""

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
    "CODE_FILE_ATTRS",
    "CODE_NODES",
    "CLASS_DUNDERS",
]
