from __future__ import annotations
import re
from typing import Any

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
    "SUMMARY OF EARLIER WORK",
    "EARLIER WORK",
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
# Script reserved literals
# =============================================================================
# Used by:
# - agents/toolagent.py: ToolAgent.render_turn cross-invocation result
#   addressing (TASK_RESULT_PREFIX); agents/toolagent.py: _seed_task
#   seeds the same addressing as task_result_i context entries
# - utils/codeact.py: check_script_tool_name, script_reserved_context_names and
#   the vet check on names a script may not bind
#
# Reserved namespaces: a script-reserved name is a framework name
# (RESERVED_SCRIPT_NAMES: the attribute gate's ``__attr__``, __result__ and
# __builtins__) or a real Python builtin (PY_BUILTIN_NAMES); TASK_RESULT_PREFIX
# can never be a model-chosen assignment target. Other dunder names stay legal.

TASK_RESULT_PREFIX = "task_result_"

ATTR_ALIAS = "__attr__"
"""The name of the attribute gate in a script's namespace: ``gate_script`` rewrites every
attribute access to route through it. Reserved from tool names, context variables and
script bindings, so a script cannot rebind the gate."""

SCRIPT_RESULT_NAME = "__result__"
"""The name a CodeAct script binds its answer to."""

RESERVED_SCRIPT_NAMES: frozenset[str] = frozenset(
    {ATTR_ALIAS, SCRIPT_RESULT_NAME, "__builtins__"}
)
"""Names the framework owns in a script's namespace; no tool, script
binding or context variable may carry one."""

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

# Matches a single markdown code fence wrapping the *entire* generation --
# any (or no) language tag on the opening fence line (```python, ```py,
# ```text, a bare ```, ...), not just ```python. Tried first by
# utils/agents.py's strip_code_fence, since a matched pair unambiguously marks everything between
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
# Read by utils/codeact.py's vet check on dunder names and by Sandbox.define's
# name check; closes the classic attribute-chaining sandbox-escape class
# (`().__class__.__bases__[0].__subclasses__()`-style).
DUNDER_ATTRIBUTE_PATTERN: re.Pattern[str] = re.compile(r"^__.*__$")




__all__ = [
    # Conversation storage
    "DEFAULT_CONVERSATION_NAME",
    # Context rendering
    "RENDER_MODES",
    "FRAME_SUBJECTS",
    "STOP_EARLY_SCHEMA_TEMPLATE",
    "SELF_ASK_ROUND_SCHEMA_TEMPLATE",
    "SELF_ASK_STOP_EARLY_ROUND_SCHEMA_TEMPLATE",
    "SELF_ASK_FINAL_SCHEMA_TEMPLATE",
    # Built-in agent parameters
    # Script reserved literals
    "TASK_RESULT_PREFIX",
    "ATTR_ALIAS",
    "SCRIPT_RESULT_NAME",
    "RESERVED_SCRIPT_NAMES",
    "PY_BUILTIN_NAMES",
    "CODE_FENCE_PATTERN",
    "EMBEDDED_CODE_FENCE_PATTERN",
    "LEADING_CODE_FENCE_PATTERN",
    "TRAILING_CODE_FENCE_PATTERN",
    "DUNDER_ATTRIBUTE_PATTERN",
]