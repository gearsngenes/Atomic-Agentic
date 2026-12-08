from __future__ import annotations
import ast
import re
from typing import Any
from ..models.parameters import ParamSpec

# =============================================================================
# Agent conversation storage
# =============================================================================
# Used by:
# - agents/base.py: Agent's per-conversation storage (_conversations dict,
#   import_conversation).
#
# "default" is the always-present conversation key -- Agent seeds a fresh
# empty Conversation under it at construction and remove_conversation
# refuses to ever truly remove it, rebuilding a fresh one instead.

DEFAULT_CONVERSATION_NAME = "default"
"""The always-present conversation key. Never truly removable -- removing
it rebuilds a fresh default instead."""

# =============================================================================
# Context rendering
# =============================================================================
# Used by:
# - models/agents/context.py: ContextVariable.render_mode validation.
# - utils/rendering.py: value formatting/limiting, the context/task blocks,
#   frame_content and elide_markers (FRAME_SUBJECTS).
# - agents/thinking.py: the thoughts message framing (via frame_content).
# - agents/scratchpad.py: the stop_early system-message frame (via frame_content)
#   and output schema (STOP_EARLY_SCHEMA_TEMPLATE).
# - agents/selfask.py: the three output schemas (SELF_ASK_*_SCHEMA_TEMPLATE).

RENDER_MODES: tuple[str, ...] = ("s", "r", "a", "j", "p")
"""Valid ``ContextVariable.render_mode`` values: s = str, r = repr, a = ascii,
j = json (indent 2, non-ASCII kept), p = pformat (indent 2, insertion order)."""

FRAME_SUBJECTS: tuple[str, ...] = (
    "RUNTIME CONTEXT",
    "USER TASK PROMPT",
    "THOUGHTS",
    "STEPS",
    "TOOL-CALLING INSTRUCTIONS",
    "PYTHON SANDBOX",
    "PLAN-ASK INSTRUCTIONS",
    "SELF-ASK INSTRUCTIONS",
    "USER-DEFINED INSTRUCTIONS",
    "USER-DEFINED THINKING INSTRUCTIONS",
)
"""Subjects of the ``==== SUBJECT [START] ====`` / ``[END]`` frames built by
``utils.rendering.frame_content``; the only markers ``elide_markers`` neutralizes."""

STOP_EARLY_SCHEMA_TEMPLATE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {
            "type": "string",
            "description": (
                "Your thinking for this step, in the form the thinking "
                "instructions describe."
            ),
        },
        "more_thinking_required": {
            "type": "boolean",
            "description": (
                "The decision flag: whether you need more time to think "
                "preparatorily about the task before completing it. true = keep "
                "thinking, false = ready to complete the task."
            ),
        },
    },
    "required": ["thought", "more_thinking_required"],
    "additionalProperties": False,
}

SELF_ASK_ROUND_SCHEMA_TEMPLATE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "Your answer to the question you were just asked.",
        },
        "followup": {
            "type": "string",
            "description": (
                "The next question to ask yourself, as preparation for the "
                "task. It must not be blank."
            ),
        },
    },
    "required": ["response", "followup"],
    "additionalProperties": False,
}
"""``SelfAskAgent`` reply for every thinking round but the last. ``response``
precedes ``followup`` so the answer is written before the next question."""

SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "Your answer to the question you were just asked.",
        },
        "followup": {
            "type": ["string", "null"],
            "description": (
                "The next question to ask yourself, as preparation for the "
                "task, or null if no further question is needed."
            ),
        },
    },
    "required": ["response", "followup"],
    "additionalProperties": False,
}
"""The round schema under ``stop_early``: a null ``followup`` ends thinking."""

SELF_ASK_FINAL_SCHEMA_TEMPLATE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "Your answer to the question you were just asked.",
        },
    },
    "required": ["response"],
    "additionalProperties": False,
}
"""``SelfAskAgent`` reply for the last thinking round: no ``followup``."""

# =============================================================================
# Built-in agent parameters
# =============================================================================
# The per-invocation runtime-variables channel. ``description`` is None on
# purpose: any declaration of this name must be ``semantically_identical`` to
# this spec, and that comparison includes descriptions.
RUNTIME_PARAM: ParamSpec = ParamSpec(
    name="runtime_context", index=0, kind=ParamSpec.VAR_KEYWORD,
    type=("Any",),
)

# =============================================================================
# PlanActAgent code-statement reserved literals
# =============================================================================
# Used by:
# - models/agents/statement_models.py: Step.text rendering
# - utils/script.py: parse_statement hoisting/assignment/return/
#   task-result-reference logic
# - agents/toolagent.py: ToolAgent.render_turn cross-invocation result
#   addressing (TASK_RESULT_PREFIX); agents/toolagent.py: _seed_task
#   seeds the same addressing as task_result_i context entries
#
# Reserved namespaces: a script-reserved name is a framework name
# (RESERVED_SCRIPT_NAMES: the builtin and attribute sentinels, __result__ and
# __builtins__), a real
# Python builtin (PY_BUILTIN_NAMES) or a SUB_NAME_PREFIX name (the parser's
# scratch names); TASK_RESULT_PREFIX can never be a model-chosen assignment
# target. Other dunder names stay legal. Enforced in utils/script.py:
# check_script_tool_name (tool names: all three), parse_statement (any
# SUB_NAME_PREFIX name anywhere in a statement; assignment targets: framework
# names and builtins), _build_call_step (callee: framework names);
# ToolStatementAgent._seed_task (context names: all three).

SUB_NAME_PREFIX = "_SUB_"
TASK_RESULT_PREFIX = "task_result_"

PY_BUILTIN_ALIAS = "py_builtin"
"""Reserved Step.tool sentinel for a Python builtin call -- a name no real
registered tool name may ever equal (enforced by utils/script.py's
check_script_tool_name, which agents/toolbox.py's ToolBox applies). A step
with this tool dispatches through the toolbox's builtin gate (agents.tools.make_builtin_gate)."""

ATTR_ALIAS = "__attr__"
"""Reserved Step.tool sentinel of an attribute step on a value the plan already
holds: a call (`obj.method(...)`, ``Step.kwargs`` a dict, empty for a
zero-argument call) or a plain read (`obj.y`, ``Step.kwargs`` is ``None``).
Same treatment as PY_BUILTIN_ALIAS: reserved from real tool names, dispatches
through the toolbox's attribute gate (agents.tools.make_attr_gate). A call
counts toward tool-call budget accounting and the usage report; a read does
not (a code node that is not a call is not a tool call)."""

SCRIPT_RESULT_NAME = "__result__"
"""The name a CodeAct script binds its answer to."""

RESERVED_SCRIPT_NAMES: frozenset[str] = frozenset(
    {PY_BUILTIN_ALIAS, ATTR_ALIAS, SCRIPT_RESULT_NAME, "__builtins__"}
)
"""Names the framework owns in a script's namespace; no tool, statement
assignment target or context variable may carry one."""

PY_BUILTIN_NAMES: frozenset[str] = frozenset({
        "ArithmeticError", "AssertionError", "AttributeError", "BaseException",
        "BaseExceptionGroup", "BlockingIOError", "BrokenPipeError", "BufferError",
        "BytesWarning", "ChildProcessError", "ConnectionAbortedError", "ConnectionError",
        "ConnectionRefusedError", "ConnectionResetError", "DeprecationWarning", "EOFError",
        "Ellipsis", "EncodingWarning", "EnvironmentError", "Exception", "ExceptionGroup",
        "False", "FileExistsError", "FileNotFoundError", "FloatingPointError", "FutureWarning",
        "GeneratorExit", "IOError", "ImportError", "ImportWarning", "IndentationError",
        "IndexError", "InterruptedError", "IsADirectoryError", "KeyError", "KeyboardInterrupt",
        "LookupError", "MemoryError", "ModuleNotFoundError", "NameError", "None",
        "NotADirectoryError", "NotImplemented", "NotImplementedError", "OSError",
        "OverflowError", "PendingDeprecationWarning", "PermissionError", "ProcessLookupError",
        "PythonFinalizationError", "RecursionError", "ReferenceError", "ResourceWarning",
        "RuntimeError", "RuntimeWarning", "StopAsyncIteration", "StopIteration", "SyntaxError",
        "SyntaxWarning", "SystemError", "SystemExit", "TabError", "TimeoutError", "True",
        "TypeError", "UnboundLocalError", "UnicodeDecodeError", "UnicodeEncodeError",
        "UnicodeError", "UnicodeTranslateError", "UnicodeWarning", "UserWarning", "ValueError",
        "Warning", "WindowsError", "ZeroDivisionError", "__build_class__", "__debug__",
        "__doc__", "__import__", "__loader__", "__name__", "__package__", "__spec__", "abs",
        "aiter", "all", "anext", "any", "ascii", "bin", "bool", "breakpoint", "bytearray",
        "bytes", "callable", "chr", "classmethod", "compile", "complex", "copyright", "credits",
        "delattr", "dict", "dir", "divmod", "enumerate", "eval", "exec", "exit", "filter",
        "float", "format", "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex",
        "id", "input", "int", "isinstance", "issubclass", "iter", "len", "license", "list",
        "locals", "map", "max", "memoryview", "min", "next", "object", "oct", "open", "ord",
        "pow", "print", "property", "quit", "range", "repr", "reversed", "round", "set",
        "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super", "tuple", "type",
        "vars", "zip",
})
"""Every real Python builtin, approved for the sandbox or not; no tool,
assignment target or context variable may carry one. A frozen literal, not
``dir(builtins)``: that set varies by Python version, by the ``site`` module
(``exit``, ``help``, ``license``, ...) and by IPython (``display``,
``get_ipython``), and a name must be accepted or rejected the same everywhere.
Covers CPython 3.11 to 3.13."""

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
"""The only builtins PlanActAgent's py_builtin dispatch will call -- an
explicit allowlist of value-in/value-out functions, never a blocklist over
``dir(builtins)`` (which also holds ``__loader__``, ``__spec__`` and the like).
Checked by utils/script.py's _build_call_step (parse-time eligibility) and
the builtin gate made by agents/tools.py's make_builtin_gate (runtime enforcement -- the authoritative
gate; the parse-time check exists so a real-but-disallowed builtin name gets a
specific regen-repair message instead of the generic "unregistered tool" one).
``type`` is single-argument only (enforced at dispatch)."""

# Reserved Step.kwargs key marking a `**expr` unpack in a real call.
# "**" is never a valid Python identifier, so it can never collide with a
# real keyword argument name -- no validation needed to guarantee this.
KWARGS_UNPACK_KEY = "**"

# Matches a single markdown code fence wrapping the *entire* generation --
# any (or no) language tag on the opening fence line (```python, ```py,
# ```text, a bare ```, ...), not just ```python. Tried first by
# utils/agents.py's strip_code_fence (PlanActAgent's own code-statement
# parsing), since a matched pair unambiguously marks everything between
# them as the intended code.
CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(r"^\s*```[^\n]*\n(.*?)\n?```\s*$", re.DOTALL)

# Fallback for when CODE_FENCE_PATTERN doesn't match (a model emitting only
# one side, unmatched) -- each stripped independently, never a fence
# appearing mid-text (that's a real structural problem, left for ast.parse
# to reject on its own terms). Same fence-line shape as CODE_FENCE_PATTERN.
# Used by utils/agents.py's strip_code_fence.
LEADING_CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(r"^[ \t]*```[^\n]*\n")
TRAILING_CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(r"\n[ \t]*```[ \t]*$")

# Matches ONE fenced block anywhere in the text, with the closing fence on its
# own line -- used by strip_code_fence when prose surrounds the block (the
# prompt asks for a single ```python block, but a model may still add a
# sentence before or after it). findall() so the caller can tell one block
# from several.
EMBEDDED_CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(
    r"^[ \t]*```[^\n]*\n(.*?)\n[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE
)

# Matches a dunder-shaped attribute name (`__class__`, `__globals__`, ...).
# Rejected unconditionally by utils/agents.py's reject_unsupported_forms
# (for a bare `ast.Attribute` anywhere in an expression -- PlanActAgent's
# own code-statement grammar) and utils/script.py's _build_call_step (for
# a method-call's own method name, the one position
# reject_unsupported_forms's own walk never scans) -- closes the classic
# attribute-chaining sandbox-escape class
# (`().__class__.__bases__[0].__subclasses__()`-style), which the
# `{"__builtins__": {}}` eval lockout alone does not defend against.
DUNDER_ATTRIBUTE_PATTERN: re.Pattern[str] = re.compile(r"^__.*__$")

_INT_METHODS: frozenset[str] = frozenset({"bit_length", "to_bytes"})

# Method calls (`obj.method(...)`) a PlanAct script may make, keyed by the
# builtin class they belong to. The attribute gate made by agents.tools.make_attr_gate resolves the
# receiver's most specific class in the profile's table (walking its MRO, so a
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

# Expression node types utils/agents.py's reject_unsupported_forms rejects
# unconditionally (see its own docstring) -- each introduces a binding (or
# a generator scope) that neither that function nor extract_identifiers
# tracks.
UNSUPPORTED_EXPR_LABELS: dict[type, str] = {
    ast.ListComp: "list comprehension",
    ast.SetComp: "set comprehension",
    ast.DictComp: "dict comprehension",
    ast.GeneratorExp: "generator expression",
    ast.Lambda: "lambda",
    ast.IfExp: "conditional",
    ast.NamedExpr: "walrus assignment",
    ast.Yield: "yield",
    ast.YieldFrom: "yield from",
}



__all__ = [
    # Conversation storage
    "DEFAULT_CONVERSATION_NAME",
    # Context rendering
    "RENDER_MODES",
    "FRAME_SUBJECTS",
    "ALLOWED_PY_BUILTINS",
    "STOP_EARLY_SCHEMA_TEMPLATE",
    "SELF_ASK_ROUND_SCHEMA_TEMPLATE",
    "SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE",
    "SELF_ASK_FINAL_SCHEMA_TEMPLATE",
    # Built-in agent parameters
    "RUNTIME_PARAM",
    # PlanActAgent code-statement reserved literals
    "SUB_NAME_PREFIX",
    "TASK_RESULT_PREFIX",
    "PY_BUILTIN_ALIAS",
    "ATTR_ALIAS",
    "SCRIPT_RESULT_NAME",
    "RESERVED_SCRIPT_NAMES",
    "PY_BUILTIN_NAMES",
    "KWARGS_UNPACK_KEY",
    "CODE_FENCE_PATTERN",
    "EMBEDDED_CODE_FENCE_PATTERN",
    "LEADING_CODE_FENCE_PATTERN",
    "TRAILING_CODE_FENCE_PATTERN",
    "DUNDER_ATTRIBUTE_PATTERN",
    "ALLOWED_ATTR_METHODS",
    "MUTATING_ATTR_METHODS",
    "ALIAS_RETURNING_ATTR_METHODS",
    "UNSUPPORTED_EXPR_LABELS",
]