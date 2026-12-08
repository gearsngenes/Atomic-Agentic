"""
Pure functions over one CodeAct script; nothing here executes it.

``vet_script`` accepts a script or reports every problem; ``rewrite_script``
routes its attribute access through the ``ATTR_ALIAS`` gate and compiles it.
Two vet checks protect that gate: framework names (a script rebinding the gate
would bypass it) and ``match`` patterns that read attributes (they have nothing
to rewrite). Every other check is early feedback, deliberately loose, and the
run-time gates are the authority.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Iterable
from types import CodeType
from typing import TYPE_CHECKING

from ..constants.agents import ATTR_ALIAS, RESERVED_SCRIPT_NAMES, SCRIPT_RESULT_NAME
from ..constants.prompts import SANDBOX_REFUSAL
from ..exceptions import BlackboardParseError
from .script import attr_name_possible

if TYPE_CHECKING:
    from ..models.agents.sandbox import SandboxProfile

__all__ = ["vet_script", "rewrite_script"]

_FILENAME = "<script>"
_FLAGS = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
# `__import__` and `__build_class__` sit in the script's builtins for the compiled code's own use
_FRAMEWORK_NAMES = (RESERVED_SCRIPT_NAMES - {SCRIPT_RESULT_NAME}) | {"__import__", "__build_class__"}


def _identifier(node: ast.AST) -> str | None:
    """The variable, definition, parameter or capture name ``node`` carries, if any."""
    if isinstance(node, ast.keyword):  # `f(x=1)` defines no name
        return None
    for field in ("id", "name", "arg", "rest"):
        value = getattr(node, field, None)
        if isinstance(value, str):
            return value
    return None


def _is_read(node: ast.AST) -> bool:
    """Whether ``node`` reads a variable."""
    return isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)


def _reads_in_pattern(node: ast.AST) -> bool:
    """Whether ``node`` is a ``match`` pattern that reads an attribute."""
    if isinstance(node, ast.MatchClass):
        return True
    if isinstance(node, ast.MatchValue):
        return isinstance(node.value, ast.Attribute)
    if isinstance(node, ast.MatchMapping):
        return any(isinstance(key, ast.Attribute) for key in node.keys)
    return False


def vet_script(
    source: str,
    profile: SandboxProfile,
    *,
    tool_names: Iterable[str],
    context_names: Iterable[str],
) -> ast.Module:
    """
    Return the parsed tree of ``source``, or raise ``BlackboardParseError``.

    A syntax or compile error is reported alone; every other problem is
    reported together, one ``line N: ...`` each. ``source`` has no code fence.
    """
    # 1. Parse and compile (compile rejects e.g. a top-level return)
    try:
        tree = ast.parse(source)
        compile(source, _FILENAME, "exec", flags=_FLAGS, dont_inherit=True)
    except SyntaxError as e:
        raise BlackboardParseError(f"line {e.lineno or 1}: {e.msg}") from e
    if not tree.body:
        raise BlackboardParseError("no code found in the reply; reply with one ```python block.")

    # 2. What the script defines, anywhere: a definition may sit below its use
    nodes = list(ast.walk(tree))
    defined = {name for node in nodes if not _is_read(node) and (name := _identifier(node))}
    assigned_attrs = {
        node.attr for node in nodes
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
    }
    known_names = defined.union(profile.builtins, tool_names, context_names, {"__name__"})
    known_attrs = defined | assigned_attrs | {"__name__"}  # a class's name is readable

    # 3. Check each node
    problems: set[tuple[int, str]] = set()
    for node in nodes:
        name = _identifier(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            text = "imports are not available."
        elif _reads_in_pattern(node):
            text = "class and dotted-name patterns are not available in match."
        elif name in _FRAMEWORK_NAMES:
            text = f"name {name!r} is reserved by the framework."
        elif _is_read(node) and name not in known_names:
            if hasattr(builtins, name):
                text = f"{name!r} is {SANDBOX_REFUSAL}."
            else:
                text = f"name {name!r} is not defined."
        elif (
            isinstance(node, ast.Attribute)
            and node.attr not in known_attrs
            and not attr_name_possible(node.attr, profile)
        ):
            text = f"attribute {node.attr!r} is {SANDBOX_REFUSAL}."
        else:
            continue
        problems.add((node.lineno, text))

    if problems:
        raise BlackboardParseError("\n".join(f"line {line}: {text}" for line, text in sorted(problems)))
    return tree


class _GateRewriter(ast.NodeTransformer):
    """Routes attribute access through ``ATTR_ALIAS`` and narrows a bare ``except``."""

    def __init__(self) -> None:
        self._class_name: str | None = None  # innermost enclosing class

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        # Only the body is inside the class; the header (decorators, bases,
        # keywords, type parameters) is visited generically so nothing is missed.
        body, node.body = node.body, []
        self.generic_visit(node)
        outer, self._class_name = self._class_name, node.name
        node.body = [self.visit(item) for item in body]
        self._class_name = outer
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        value = self.visit(node.value)
        name = node.attr
        # Python mangles a private name in code but not in a string
        owner = (self._class_name or "").lstrip("_")
        if owner and name.startswith("__") and not name.endswith("__"):
            name = f"_{owner}{name}"
        is_read = isinstance(node.ctx, ast.Load)
        gated = ast.Call(
            func=ast.Name(id=ATTR_ALIAS, ctx=ast.Load()),
            args=[value, ast.Constant(value=name)],
            keywords=[] if is_read else [ast.keyword(arg="write", value=ast.Constant(value=True))],
        )
        ast.copy_location(gated, node)
        if is_read:
            return gated
        node.value = gated  # a store or delete keeps its statement
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.type is None:
            node.type = ast.copy_location(ast.Name(id="Exception", ctx=ast.Load()), node)
        return self.generic_visit(node)


def rewrite_script(tree: ast.Module) -> CodeType:
    """Gate and compile a tree ``vet_script`` returned; the tree is changed in place."""
    _GateRewriter().visit(tree)
    ast.fix_missing_locations(tree)
    return compile(tree, _FILENAME, "exec", flags=_FLAGS, dont_inherit=True)
