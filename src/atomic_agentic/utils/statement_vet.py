"""
The statement-grammar check of one script: what ``Sandbox.vet`` and ``Sandbox.run`` apply on a
non-CodeAct sandbox. Pure; nothing here executes the script.

A statement script is a sequence of statements, each one ``name = expression``, one bare call, or
a bare string (an inert note). Expressions hold calls, names, attributes, subscripts, constants,
f-strings, displays, operators and comparisons; there is no function, class, loop, conditional,
comprehension or lambda. Every call's callee must be a builtin, a registered tool, a defined
class, an imported name or an attribute member, and every name read must exist before the line
that reads it. Like ``check_script`` this is early feedback, deliberately loose: the run-time
gates stay the authority on types.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from ..constants.agents import DUNDER_ATTRIBUTE_PATTERN, SCRIPT_RESULT_NAME, TASK_RESULT_PREFIX
from ..constants.prompts import SANDBOX_REFUSAL
from ..constants.sandbox import STATEMENT_NODES
from .codeact import (
    _FILENAME, _FLAGS, _FRAMEWORK_NAMES, _TOO_DEEP, _importable_kind, _registered_import, bound_name_reason,
)

if TYPE_CHECKING:
    from ..agents.sandbox import Sandbox

__all__ = ["check_statement_script"]

_TASK_RESULT = re.compile(re.escape(TASK_RESULT_PREFIX) + r"\d+")
_ONE_PER_STATEMENT = "one assignment or one call per statement"
_CONDITIONAL_MESSAGE = (
    "conditional expressions are not available: use `and`/`or`, or choose the branch yourself "
    "once you can see the value."
)

# The statement kinds a model reaches for, by node type name: how each is named in the message.
_STATEMENT_KINDS = {
    "If": "if", "For": "for", "AsyncFor": "for", "While": "while",
    "FunctionDef": "def", "AsyncFunctionDef": "def", "ClassDef": "class", "Return": "return",
    "Try": "try", "TryStar": "try", "With": "with", "AsyncWith": "with", "Raise": "raise",
    "Assert": "assert", "Global": "global", "Nonlocal": "nonlocal", "Delete": "del", "Match": "match",
    "Import": "import", "ImportFrom": "import", "AugAssign": "augmented assignment (a += 1)",
    "AnnAssign": "annotated assignment", "Pass": "pass", "Break": "break", "Continue": "continue",
}

# The expression kinds a statement script refuses, by node type name.
_EXPRESSION_KINDS = {
    "Lambda": "lambda", "IfExp": "conditional", "NamedExpr": "walrus (:=)", "ListComp": "comprehension",
    "SetComp": "comprehension", "DictComp": "comprehension", "GeneratorExp": "generator",
    "Await": "await", "Yield": "yield", "YieldFrom": "yield",
}


def check_statement_script(
    source: str,
    sandbox: Sandbox,
    *,
    tool_names: Iterable[str],
    context: Iterable[str] | Mapping[str, Any],
) -> tuple[ast.Module | None, list[str]]:
    """
    The parsed tree of ``source`` and every problem with it under the statement grammar;
    same return contract as ``check_script`` (a syntax error or an empty script is reported
    alone, with no tree; the rest together, ``line N: ...`` in line order). Pure.

    1. ``context``: a mapping contributes its keys as names and, for each value whose
       ``readonly`` attribute is ``True``, a readonly name; any other iterable has no
       readonly names.
    2. Parse and compile as ``check_script`` does (syntax errors alone); drop registered import
       statements; an empty body is the existing "no code found" issue.
    3. ``known`` = builtins, ``tool_names``, defined classes, import-bound names, context names.
       ``callable_names`` = builtins, tools, defined classes, and the import-bound names whose
       value is a class or callable (a module facade or a constant is not callable).
    4. Walk ``tree.body`` in order with ``bound`` (names the script has bound so far): a bare
       string is skipped; a bare call is checked as an expression; an assignment (one ``Name``
       target) has its value checked, then its target; any other statement is one issue.
    5. An expression is checked node by node: node types outside ``STATEMENT_NODES``, name
       reads, attribute names, call callees and a dry bind of the arguments of a call to a tool,
       a defined class or an imported callable.
    6. Return ``(tree, [f"line {n}: {text}" for n, text in sorted(set(problems))])``.
    """
    try:
        return _check(source, sandbox, tool_names, context)
    except RecursionError:
        return None, [_TOO_DEEP]


def _check(
    source: str,
    sandbox: Sandbox,
    tool_names: Iterable[str],
    context: Iterable[str] | Mapping[str, Any],
) -> tuple[ast.Module | None, list[str]]:
    """``check_statement_script`` without the recursion guard."""
    # 1. Context names, and which are readonly
    context_names = set(context)
    readonly = (
        {name for name, value in context.items() if getattr(value, "readonly", None) is True}
        if isinstance(context, Mapping) else set()
    )

    # 2. Parse and compile; registered imports are already done
    try:
        tree = ast.parse(source)
        compile(source, _FILENAME, "exec", flags=_FLAGS, dont_inherit=True)
    except SyntaxError as e:
        return None, [f"line {e.lineno or 1}: {e.msg}"]
    tree.body = [node for node in tree.body if not _registered_import(node, sandbox)]
    if not tree.body:
        return None, ["no code found in the reply; reply with one ```python block."]

    # 3. What a script may name, and what it may call
    tools = set(tool_names)
    imported: dict[str, object] = {}
    for clause in sandbox.imports:
        imported.update(clause.values if clause.names else {clause.module_alias: None})
    callable_imports = {
        name: value for name, value in imported.items() if _importable_kind(value) in ("class", "callable")
    }
    known = set(sandbox.builtins) | tools | set(sandbox.defined) | set(imported) | context_names
    callable_names = set(sandbox.builtins) | tools | set(sandbox.defined) | set(callable_imports)
    known_attrs = sandbox.attr_names.union(*(record.attrs for record in sandbox.defined.values()))
    problems: set[tuple[int, str]] = set()
    bound: set[str] = set()

    def signature_problem(call: ast.Call, name: str) -> str | None:
        """What is wrong with ``call``'s arguments against the signature of the tool, class or import it names."""
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
            return None
        args = [object()] * len(call.args)
        kwargs = {kw.arg: object() for kw in call.keywords}
        try:
            if name in tools:
                sandbox[name]._args_kwargs_to_dict(*args, **kwargs)
            else:
                target = sandbox.defined[name].cls if name in sandbox.defined else callable_imports[name]
                inspect.signature(target).bind_partial(*args, **kwargs)  # a missing argument is not a problem here
        except TypeError as e:
            return f"calls {name!r} with arguments that do not fit its signature: {e}."
        except ValueError:  # no readable signature
            return None
        return None

    def check_expression(root: ast.expr, line: int) -> None:
        """Every problem in one expression tree; a refused node is reported and not looked into."""
        stack: list[ast.AST] = [root]
        while stack:
            node = stack.pop()
            kind = type(node).__name__
            where = getattr(node, "lineno", line)
            if kind not in STATEMENT_NODES:
                text = _CONDITIONAL_MESSAGE if kind == "IfExp" else f"{_EXPRESSION_KINDS.get(kind, kind)} expressions are not available."
                problems.add((where, text))
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                name = node.id
                if name in _FRAMEWORK_NAMES:
                    problems.add((where, f"name {name!r} is reserved by the framework."))
                elif name not in known and name not in bound:
                    if hasattr(builtins, name):
                        problems.add((where, f"{name!r} is {SANDBOX_REFUSAL}."))
                    else:
                        problems.add((where, f"name {name!r} is not defined."))
            elif isinstance(node, ast.Attribute):
                if DUNDER_ATTRIBUTE_PATTERN.fullmatch(node.attr) or node.attr not in known_attrs:
                    problems.add((where, f"attribute {node.attr!r} is {SANDBOX_REFUSAL}."))
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    name = func.id
                    if name in callable_names and name not in bound:
                        text = signature_problem(node, name) if name not in sandbox.builtins else None
                        if text is not None:
                            problems.add((where, text))
                    elif name in known or name in bound:
                        problems.add((where, (
                            f"calls {name!r}, which is not a builtin, registered tool, defined class or imported "
                            "name (a name bound to one cannot be called)."
                        )))
                elif not isinstance(func, ast.Attribute):
                    problems.add((where, (
                        "calls a value that is not a builtin, registered tool, defined class, imported name "
                        "or attribute member (a call through another call or a subscript cannot be vetted)."
                    )))
            stack.extend(ast.iter_child_nodes(node))

    def check_target(name: str, line: int) -> None:
        """The rules for the name an assignment binds."""
        if name == SCRIPT_RESULT_NAME:
            return
        reason = bound_name_reason(name, sandbox, tools)
        if reason is None and (_TASK_RESULT.fullmatch(name) or name in readonly):
            reason = "a readonly variable"
        if reason is None:
            return
        problems.add((line, f"cannot assign to {name!r}: it is {reason}."))

    # 4. The statements in order
    for stmt in tree.body:
        line = stmt.lineno
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt.value, ast.Call):
                check_expression(stmt.value, line)
            else:
                problems.add((line, f"a bare expression is not available: {_ONE_PER_STATEMENT}."))
        elif isinstance(stmt, ast.Assign):
            simple = len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            if not simple:
                first = stmt.targets[0]
                what = (
                    "chained assignment" if len(stmt.targets) > 1
                    else "tuple unpacking" if isinstance(first, (ast.Tuple, ast.List))
                    else "assigning to an attribute" if isinstance(first, ast.Attribute)
                    else "assigning to a subscript"
                )
                problems.add((line, f"{what} is not available: {_ONE_PER_STATEMENT}."))
            check_expression(stmt.value, line)
            for target in stmt.targets:
                for node in ast.walk(target):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        if simple:
                            check_target(node.id, line)
                        bound.add(node.id)
        else:
            kind = type(stmt).__name__
            if isinstance(stmt, (ast.Import, ast.ImportFrom)) and sandbox.imports:
                text = (
                    f"this import is {SANDBOX_REFUSAL}. Already imported: "
                    f"{', '.join(sorted(n for c in sandbox.imports for n in c.bound_names))}. Do not write imports."
                )
            else:
                text = f"{_STATEMENT_KINDS.get(kind, kind)} statements are not available: {_ONE_PER_STATEMENT}."
                if _STATEMENT_KINDS.get(kind) == "try":
                    text += " A failed statement is returned to you with its error, so write no handler."
            problems.add((line, text))

    # 6. Report in line order
    return tree, [f"line {n}: {text}" for n, text in sorted(problems)]
