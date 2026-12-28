"""
Level tables for the ``Sandbox`` (``agents/sandbox.py``): literals only.

A sandbox picks one table per flag (``is_codeact``) and per level. The builtin
levels are cumulative: ``"file"`` holds everything ``"standard"`` does. The
the member level decides which methods a script may call on built-in types;
every table maps a type to the set of names a script may use on its values, and
``"read_only"`` is the full table without the mutating methods (it limits methods,
not ``d[k] = 1`` or ``+=``). A type is written as a (read, mutate) pair.
"""

import builtins
import io
from collections.abc import Iterable

MemberTable = dict[type, frozenset[str]]
"""One member level: a type to the names a script may use on its values."""

MemberPair = tuple[frozenset[str], frozenset[str]]


def _members(read: Iterable[str] = (), mutate: Iterable[str] = ()) -> MemberPair:
    """One type's names as (read, mutate): what a script may call or read at ``read_only``, and
    what ``read_mutate`` adds (the methods that change the object in place)."""
    return frozenset(read), frozenset(mutate)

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
agents/statement_gates.py's make_builtin_gate (runtime enforcement, the authoritative
gate; the parse-time check exists so a real-but-disallowed builtin name gets a
specific regen-repair message instead of the generic "unregistered tool" one).
``type`` is single-argument only (enforced at dispatch)."""

# What a script may use on a value of each builtin type, in three kinds: accessors
# (return a value, leave the object unchanged), mutators (change it in place) and
# attributes. The attribute gate made by agents.statement_gates.make_attr_gate resolves the
# receiver's most specific class in the sandbox's table (walking its MRO, so a
# subclass resolves to its nearest table class) and calls the method off
# that class itself, never off the instance. ``format``/``format_map`` are
# deliberately absent from ``str`` (format-field syntax can traverse
# attributes inside the template string); padding methods
# (``center``/``ljust``/``rjust``/``zfill``) are absent until unbounded-size
# evaluation is capped.
_INT_MEMBERS = _members(read={"bit_length", "to_bytes"})
_SET_ACCESSORS: frozenset[str] = frozenset({
    "copy", "difference", "intersection", "issubset", "issuperset",
    "symmetric_difference", "union",
})

BUILTIN_TYPE_MEMBERS: dict[type, MemberPair] = {
    str: _members(read={
        "capitalize", "casefold", "count", "endswith", "find", "index",
        "isalnum", "isalpha", "isascii", "isdecimal", "isdigit", "islower",
        "isnumeric", "isspace", "istitle", "isupper", "join", "lower",
        "lstrip", "partition", "removeprefix", "removesuffix", "replace",
        "rfind", "rindex", "rpartition", "rsplit", "rstrip", "split",
        "splitlines", "startswith", "strip", "swapcase", "title", "upper",
    }),
    bytes: _members(read={"decode", "hex"}),
    int: _INT_MEMBERS,
    bool: _INT_MEMBERS,
    float: _members(read={"is_integer"}),
    list: _members(
        read={"copy", "count", "index"},
        mutate={"append", "extend", "insert", "pop", "remove", "reverse", "sort"},
    ),
    tuple: _members(read={"count", "index"}),
    dict: _members(
        read={"copy", "get", "items", "keys", "values"},
        mutate={"pop", "setdefault", "update"},
    ),
    set: _members(read=_SET_ACCESSORS, mutate={"add", "discard", "remove", "update"}),
    frozenset: _members(read=_SET_ACCESSORS),
}


def _levels(table: dict[type, MemberPair]) -> dict[str, MemberTable]:
    """The three member levels of one table: none, read-only (the read names), read-and-mutate (both)."""
    return {
        "none": {},
        "read_only": {t: read for t, (read, _) in table.items()},
        "read_mutate": {t: read | mutate for t, (read, mutate) in table.items()},
    }


# Method names whose result may be the very object they were read from, or a
# part of it (so a mutation of the result mutates the receiver). Both
# _reads_writes (concurrency batches) follows an alias through these.
ALIAS_RETURNING_ATTR_METHODS: frozenset[str] = frozenset({"get", "pop", "setdefault"})

BUILTIN_LEVELS: tuple[str, ...] = ("none", "standard", "file")
MEMBER_LEVELS: tuple[str, ...] = ("none", "read_only", "read_mutate")

# What happens to an instance of a class a script wrote when its run ends:
# "forget" (it may not leave: the attempt fails), "remember" (it is saved as
# data), "retain" (also its class becomes a defined class, so later runs use it).
INSTANCE_LEVELS: tuple[str, ...] = ("forget", "remember", "retain")

NEVER_ALLOWED_BUILTINS: frozenset[str] = frozenset({
    "eval", "exec", "getattr", "setattr", "delattr", "vars", "globals", "locals", "__import__",
})
"""Builtins no level may hold: each one gets around the gates."""

# Every Exception subclass in `builtins` (warnings included), derived so it follows the Python
# version. The classes that derive from BaseException only (BaseException, BaseExceptionGroup,
# GeneratorExit, KeyboardInterrupt, SystemExit) are never exposed: Sandbox.run (through execute_script) lets such an
# error propagate out of the sandbox, and ScriptTimeoutError is one, so `except BaseException`
# would swallow the deadline.
_EXCEPTIONS: dict[str, type] = {
    name: cls for name, cls in vars(builtins).items()
    if not name.startswith("_") and isinstance(cls, type) and issubclass(cls, Exception)
}
_OS_EXCEPTIONS: frozenset[str] = frozenset(n for n, c in _EXCEPTIONS.items() if issubclass(c, OSError))
_OTHER_EXCEPTIONS: frozenset[str] = frozenset(_EXCEPTIONS) - _OS_EXCEPTIONS

_CODE_ONLY_BUILTINS: frozenset[str] = frozenset({"classmethod", "property", "staticmethod", "super"}) | _OTHER_EXCEPTIONS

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

UNSAFE_BUILTIN_MEMBERS: frozenset[str] = frozenset({"format", "format_map"})
"""Builtin-type methods ``Sandbox.allow`` can never add: a format string reads attributes the
attribute gate never sees (``"{0.__globals__}".format(f)``), so the tables leave them out."""

STATEMENT_ATTRS: dict[str, MemberTable] = _levels(BUILTIN_TYPE_MEMBERS)
"""Member level -> {built-in type: names}, for PlanAct and ReAct sandboxes."""

_CODE_ONLY_MEMBERS: dict[type, MemberPair] = {property: _members(read={"deleter", "setter"})}

# `with_traceback` and `__traceback__` stay out: a traceback leads to frames.
_EXCEPTION_MEMBERS: dict[type, MemberPair] = {
    BaseException: _members(read={"args"}, mutate={"add_note"}),
    StopIteration: _members(read={"value"}),
    ExceptionGroup: _members(read={"exceptions", "message", "split", "subgroup"}),
}
_OS_MEMBERS: dict[type, MemberPair] = {
    OSError: _members(read={"errno", "strerror", "filename", "filename2"}),
}

CODE_ATTRS: dict[str, MemberTable] = _levels(
    {**BUILTIN_TYPE_MEMBERS, **_CODE_ONLY_MEMBERS, **_EXCEPTION_MEMBERS}
)
"""Member level -> {type: members}, for CodeAct sandboxes: the statement table plus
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

# For a file object the mutate set is the write side (what ``read_only`` leaves out).
_FILE_MEMBERS = _members(read=FILE_READ_ATTRS, mutate=FILE_WRITE_ATTRS)

FILE_ATTRS: dict[str, MemberTable] = _levels({t: _FILE_MEMBERS for t in FILE_TYPES})
"""Member level -> file-object members, added only when the builtin level is ``"file"``."""

CODE_FILE_ATTRS: dict[str, MemberTable] = _levels({**{t: _FILE_MEMBERS for t in FILE_TYPES}, **_OS_MEMBERS})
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
rewrite); the PEP 695 nodes (``TypeAlias``, ``TypeVar``, ``ParamSpec``, ``TypeVarTuple``; their
lazily evaluated bounds would run outside the script's own lines); and whatever a later Python adds."""

STATEMENT_NODES: frozenset[str] = CODE_NODES - frozenset({
    # statements other than the module, a bare expression and an assignment
    "AugAssign", "AnnAssign", "Delete", "Pass", "Break", "Continue", "Return", "Raise", "Assert",
    "Global", "Nonlocal", "If", "For", "AsyncFor", "While", "With", "AsyncWith", "withitem", "Try",
    "TryStar", "ExceptHandler", "FunctionDef", "AsyncFunctionDef", "ClassDef",
    # expressions a statement script does not take
    "Lambda", "IfExp", "NamedExpr", "ListComp", "SetComp", "DictComp", "GeneratorExp", "comprehension",
    "Await", "Yield", "YieldFrom",
    # function parameters and match patterns
    "arguments", "arg",
    "Match", "match_case", "MatchValue", "MatchSingleton", "MatchSequence", "MatchMapping",
    "MatchStar", "MatchAs", "MatchOr",
})
"""The ``ast`` node types a statement script (``is_codeact=False``) may contain, by name: ``Module``,
``Expr``, ``Assign`` and the expression nodes of ``CODE_NODES`` (with their contexts and operators)
except lambda, conditional and walrus expressions, comprehensions, generator expressions, ``await``
and ``yield``. Every other statement is refused by the statement check's own shape table."""

_OPERATOR_STEMS = ("add", "sub", "mul", "matmul", "truediv", "floordiv", "mod", "divmod", "pow",
                   "lshift", "rshift", "and", "xor", "or")

# What a script class may define, by who runs the method:
#
# Script syntax only (operators, comparisons, conversions, indexing, iteration, `with`, calls,
# `__init__`): allowed; the script runs them under its own deadline.
#
# Framework-reachable (`__new__`, `__hash__`, `__eq__`, `__repr__`, `__str__`, `__getitem__`):
# allowed. The framework can call these on an instance that survives the run (the copy of a saved
# value, a preview or log line, a dict or set lookup), outside the deadline. Under
# instance_level="forget" no instance survives, so this cannot happen; under "remember" and
# "retain" the cost is accepted and documented.
#
# Refused, with the reason: __del__ (runs when Python collects the object, past the deadline);
# __init_subclass__ and __set_name__ (run implicitly inside class creation); __getattribute__
# (intercepts every read, the gate's own included); __copy__, __deepcopy__, __reduce__,
# __reduce_ex__, __getstate__, __setstate__ (the framework's copy of context runs them outside
# the deadline); __class_getitem__, __instancecheck__, __subclasscheck__, __subclasshook__,
# __prepare__ (only useful with metaclasses or generics, which are not available); __dir__,
# __sizeof__, __slots__ (no use in a script); __doc__, __module__, __qualname__ (Python sets them);
# __getattr__, __setattr__, __delattr__ (names must be known before the script runs, `__dict__`
# is unavailable, so none can store or remove anything without calling itself; and the
# framework's copy of a value looks up `__deepcopy__` on it, which would run a `__getattr__`
# outside the deadline).
CLASS_DUNDERS: frozenset[str] = frozenset({
    "__new__", "__hash__", "__eq__", "__repr__", "__str__", "__getitem__",
    "__init__", "__format__", "__bytes__", "__bool__",
    "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__len__", "__length_hint__", "__setitem__", "__delitem__", "__contains__",
    "__iter__", "__next__", "__reversed__", "__missing__", "__call__",
    "__enter__", "__exit__", "__aenter__", "__aexit__", "__aiter__", "__anext__", "__await__",
    "__neg__", "__pos__", "__abs__", "__invert__", "__int__", "__float__", "__complex__",
    "__index__", "__round__",
    "__get__", "__set__", "__delete__",
}) | {
    f"__{prefix}{stem}__"
    for stem in _OPERATOR_STEMS
    for prefix in ("", "r", "i")
    if not (prefix == "i" and stem == "divmod")
}
"""The dunder names a script class may define (see the comment above for what is refused)."""

__all__ = [
    "ALLOWED_PY_BUILTINS",
    "BUILTIN_TYPE_MEMBERS",
    "ALIAS_RETURNING_ATTR_METHODS",
    "BUILTIN_LEVELS",
    "MEMBER_LEVELS",
    "INSTANCE_LEVELS",
    "UNSAFE_BUILTIN_MEMBERS",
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
    "STATEMENT_NODES",
    "CLASS_DUNDERS",
]
