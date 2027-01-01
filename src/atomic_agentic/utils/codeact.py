"""
Pure functions over one CodeAct script; nothing here executes it.

``check_script`` returns a script's parsed tree and every problem with it;
``gate_script`` routes its attribute access through the ``ATTR_ALIAS`` gate and
compiles it. ``Sandbox.vet`` and ``Sandbox.run`` call them.
``render_script_failure`` writes a failed run out for the model.
Four vet checks protect that gate: the node allowlist, framework names (a script
rebinding the gate would bypass it), the dunders a class may define, and ``match``
patterns that read attributes (they have nothing to rewrite). Every other check is
early feedback, deliberately loose, and the run-time gates are the authority. A registered import (``Sandbox.add_import``) is already done: a matching
top-level import statement is dropped from the tree, any other import is a problem that lists
what is available.
"""

from __future__ import annotations

import ast
import inspect
import symtable
import builtins
import functools
import importlib
import textwrap
import traceback
from collections.abc import Collection, Container, Iterable, Iterator, Mapping
from itertools import groupby
from types import CodeType, ModuleType
from typing import TYPE_CHECKING

from ..constants.agents import (
    ATTR_ALIAS,
    DUNDER_ATTRIBUTE_PATTERN,
    PY_BUILTIN_NAMES,
    RESERVED_SCRIPT_NAMES,
    SCRIPT_RESULT_NAME,
)
from ..constants.prompts import (
    CODEACT_FAILED_SCRIPT,
    CODEACT_OUTPUT,
    CODEACT_OUTPUT_CUT,
    CODEACT_TRACEBACK,
    SANDBOX_REFUSAL,
)
from ..constants.sandbox import (
    CLASS_DUNDERS, CODE_NODES, NEVER_ALLOWED_BUILTINS, UNSAFE_BUILTIN_MEMBERS, VETTED_MODULES,
)
from ..models.agents.sandbox import ImportClause, TypeAccess
from .core import _SCALAR_TYPES

if TYPE_CHECKING:
    from ..agents.sandbox import Sandbox
    from ..models.agents.script_models import ScriptAttempt

__all__ = [
    "bound_name_reason",
    "check_script",
    "check_script_tool_name",
    "class_attribute_names",
    "class_source_text",
    "gate_script",
    "render_script_failure",
    "resolve_import",
    "script_context_clashes",
    "script_reserved_context_names",
    "type_attribute_names",
]

_FILENAME = "<script>"
_FLAGS = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
# `__import__` and `__build_class__` sit in the script's builtins for the compiled code's own use
_FRAMEWORK_NAMES = (RESERVED_SCRIPT_NAMES - {SCRIPT_RESULT_NAME}) | {"__import__", "__build_class__"}
_TOO_DEEP = (
    "the script is nested too deeply (a very long expression or a very deep "
    "structure); write it flatter."
)


def check_script_tool_name(name: str) -> None:
    """
    Raise ``ValueError`` for a tool name script source cannot reach: a framework name
    (``RESERVED_SCRIPT_NAMES``) or a real Python builtin, approved for the sandbox or not.
    Keywords never arrive here; the invokable name door rejects them.
    """
    if name in RESERVED_SCRIPT_NAMES:
        raise ValueError(
            f"tool name {name!r} is reserved for the framework's own names "
            "and cannot be used as a registered tool name."
        )
    if name in PY_BUILTIN_NAMES:
        raise ValueError(
            f"tool name {name!r} collides with a real Python builtin "
            "of the same name, approved or not -- a script could never "
            "reach a tool with this name. Give the tool another name where it "
            "is built (its constructor or its hub's name)."
        )


def script_reserved_context_names(names: Iterable[str]) -> list[str]:
    """Sorted context-variable names a script cannot use: framework names (``RESERVED_SCRIPT_NAMES``)
    and real Python builtins (``PY_BUILTIN_NAMES``)."""
    return sorted(n for n in names if n in RESERVED_SCRIPT_NAMES or n in PY_BUILTIN_NAMES)


def script_context_clashes(names: Iterable[str], sandbox: Sandbox) -> list[str]:
    """Sorted context-variable names that the sandbox binds itself: a tool id or
    an import-bound name. A name in call or read position would resolve to the sandbox's object, so the
    variable could not be used unambiguously. Keywords cannot arrive (``ContextVariable`` rejects them)."""
    bound = {*sandbox, *(name for clause in sandbox.imports for name in clause.bound_names)}
    return sorted(n for n in names if n in bound)


def bound_name_reason(name: str, sandbox: Sandbox, tool_names: Collection[str]) -> str | None:
    """Why a script may not bind ``name`` itself: "reserved by the framework", "a registered tool",
    "an imported name" or "a builtin"; ``None`` when the bind is free.
    ``__result__`` is free. A bind of any of these would leave the script's value in the
    returned namespace under a name the sandbox owns."""
    if name == SCRIPT_RESULT_NAME:
        return None
    if name in _FRAMEWORK_NAMES:
        return "reserved by the framework"
    if name in tool_names:
        return "a registered tool"
    if any(name in clause.bound_names for clause in sandbox.imports):
        return "an imported name"
    if name in sandbox.builtins or hasattr(builtins, name):
        return "a builtin"
    return None


def _module_binds(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Every ``(name, line)`` the script binds at module scope, in any module-level compound statement.
    Function, lambda and class bodies are not entered (their names never persist); a comprehension
    is entered only for its walrus targets, which bind in the enclosing scope."""
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name, node.lineno
            stack.extend(node.decorator_list)
        elif isinstance(node, ast.Lambda):
            continue
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            stack.extend(n for n in ast.walk(node) if isinstance(n, ast.NamedExpr))
        else:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                yield node.id, node.lineno
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                yield node.name, node.lineno
            elif isinstance(node, ast.MatchMapping) and node.rest:
                yield node.rest, node.lineno
            stack.extend(ast.iter_child_nodes(node))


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
    """Whether ``node`` is a ``match`` pattern that reads an attribute (``MatchClass`` is not on the node list)."""
    if isinstance(node, ast.MatchValue):
        return isinstance(node.value, ast.Attribute)
    if isinstance(node, ast.MatchMapping):
        return any(isinstance(key, ast.Attribute) for key in node.keys)
    return False


_NEW_SCOPES = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)


def _class_body_bindings(node: ast.AST, in_class: bool = False) -> Iterator[tuple[ast.AST, str]]:
    """Each ``(node, name)`` a class body binds directly: not inside a function, lambda or comprehension within it."""
    for child in ast.iter_child_nodes(node):
        if in_class:
            name = None
            if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                name = child.id
            elif isinstance(child, ast.MatchMapping):
                name = child.rest
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler,
                                    ast.MatchAs, ast.MatchStar)):
                name = child.name
            if name is not None:
                yield child, name
        yield from _class_body_bindings(
            child, isinstance(child, ast.ClassDef) or (in_class and not isinstance(child, _NEW_SCOPES)),
        )


def _is_comprehension(parent: symtable.SymbolTable, child: symtable.SymbolTable) -> bool:
    """Whether ``child`` is a comprehension's own scope: it has a comprehension's reserved name
    and the script defines no function or class of that name in ``parent``."""
    name = child.get_name()
    if name not in {"listcomp", "setcomp", "dictcomp", "genexpr"}:
        return False
    try:
        return not parent.lookup(name).is_namespace()
    except KeyError:
        return True


def _local_result_lines(source: str) -> list[int]:
    """Line numbers of the functions, methods and class bodies that assign
    ``__result__`` as a local (no ``global __result__`` there), when the module
    itself never assigns it: only a module-level binding is the script's
    result, so the answer would be lost. Comprehension scopes are skipped: they
    bind the enclosing scope."""
    top = symtable.symtable(source, _FILENAME, "exec")
    try:
        if top.lookup(SCRIPT_RESULT_NAME).is_assigned():
            return []
    except KeyError:
        pass
    found: list[int] = []

    def walk(table: symtable.SymbolTable) -> None:
        for child in table.get_children():
            if not _is_comprehension(table, child):
                try:
                    symbol = child.lookup(SCRIPT_RESULT_NAME)
                except KeyError:
                    symbol = None
                if symbol is not None and symbol.is_assigned() and not symbol.is_global():
                    found.append(child.get_lineno())
            walk(child)

    walk(top)
    return found


def class_source_text(cls: type) -> str:
    """
    The text of ``cls``'s source, parsed for its attribute names.

    1. The class's own source, dedented, when ``inspect`` can find it.
    2. Otherwise (a REPL or ``exec`` class, a C extension) a stub: ``class
       Name:``, its docstring, ``def __init__`` from ``inspect.signature(cls)``
       (generated dataclass and pydantic constructors included), then one
       ``def`` line with its docstring for each public function, classmethod
       or staticmethod in ``vars(cls)``. A signature that cannot be read
       prints ``(...)``.
    """
    try:
        return textwrap.dedent(inspect.getsource(cls)).rstrip("\n")
    except (OSError, TypeError):
        pass

    class _Text(str):
        """An annotation kept as written (a string annotation prints without quotes)."""

        def __repr__(self) -> str:
            return str(self)

    def signature(target: object, receiver: bool = False) -> str:
        try:
            sig = inspect.signature(target)  # type: ignore[arg-type]
            if receiver:  # the constructor's signature has no self
                first = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
                sig = sig.replace(parameters=[first, *sig.parameters.values()])
        except (TypeError, ValueError):  # unreadable, or one ``self`` cannot precede
            return "(...)"
        params = [
            p.replace(annotation=_Text(p.annotation)) if isinstance(p.annotation, str) else p
            for p in sig.parameters.values()
        ]
        ret = sig.return_annotation
        return str(sig.replace(parameters=params, return_annotation=_Text(ret) if isinstance(ret, str) else ret))

    def line(name: str, target: object, doc: str | None, receiver: bool = False, indent: str = "    ") -> list[str]:
        out = [f"{indent}def {name}{signature(target, receiver)}:"]
        out.append(f'{indent}    """{doc.strip().splitlines()[0]}"""' if doc and doc.strip() else f"{indent}    ...")
        return out

    lines = [f"class {cls.__name__}:"]
    if cls.__doc__ and cls.__doc__.strip():
        lines.append(f'    """{inspect.cleandoc(cls.__doc__)}"""')
    lines += line("__init__", cls, None, receiver=True)
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        target = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
        if inspect.isfunction(target):
            lines += line(name, target, target.__doc__)
    return "\n".join(lines)


def class_attribute_names(cls: type, source: str) -> frozenset[str]:
    """
    The public attribute names the draft-time check accepts for ``cls``: the
    names in ``vars(cls)``, its own annotations and every ``x.name = ...``
    store target found by parsing ``source`` (a stub that does not parse adds
    none). Names starting with ``_`` are dropped. Only ``cls`` is read, never
    its bases.
    """
    names = set(vars(cls)) | set(inspect.get_annotations(cls))
    try:
        names |= {
            node.attr for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
        }
    except SyntaxError:
        pass
    return frozenset(name for name in names if not name.startswith("_"))


@functools.lru_cache(maxsize=None)
def type_attribute_names(cls: type) -> frozenset[str]:
    """
    The public names a draft-time check should know on an instance of ``cls``:
    ``dir(cls)`` names plus, for each class along its MRO outside ``builtins``,
    that class's own names (``class_attribute_names``: attributes, annotations and
    ``self.x`` stores in its source). Names starting with ``_`` are dropped. Cached
    per class: reading a large module's sources takes seconds.
    """
    names = {name for name in dir(cls) if not name.startswith("_")}
    for base in cls.__mro__:
        if base.__module__ != "builtins":
            names |= class_attribute_names(base, class_source_text(base))
    return frozenset(names)


def member_verdict(mro: Iterable[type], name: str, access: Mapping[type, object]) -> tuple[bool | None, bool]:
    """
    What the declarations along ``mro`` say about ``name``: ``(allowed, by_name)``. Only
    declarations on host classes take part; one on a builtin type adds to the level tables.

    1. From the object's class upward, the first declaration that speaks decides. A reject
       list speaks only for the names it lists; an accept list speaks for every name its
       class has. ``by_name``: a list held the name itself.
    2. None speaks: the nearest declaration decides (accept refuses, reject allows).
    3. No declaration: ``(None, False)``.
    """
    nearest: TypeAccess | None = None
    for cls in mro:
        rule = access.get(cls)
        if not isinstance(rule, TypeAccess) or cls.__module__ == "builtins":
            continue
        nearest = nearest or rule
        if rule.accept is None:
            if name in rule.reject:
                return False, True
        elif name in rule.accept:
            return True, True
        elif name in type_attribute_names(cls):
            return False, False
    if nearest is None:
        return None, False
    return nearest.accept is None, False


def builtin_defined(mro: Iterable[type], name: str) -> bool:
    """Whether the first class along ``mro`` with ``name`` in its ``vars`` is a builtin."""
    return next((cls.__module__ == "builtins" for cls in mro if name in vars(cls)), False)


def member_allowed(
    mro: tuple[type, ...], name: str, access: Mapping[type, object], level_table: Mapping[type, Container[str]],
) -> bool | None:
    """
    Whether a value of a host class may use ``name``; ``None``: no declaration and no
    builtin definer, so the caller's import rule decides. A builtin's method follows the
    level table whatever the declarations allow by default: a declaration removes it, or
    adds it by naming it, except ``UNSAFE_BUILTIN_MEMBERS``.
    """
    allowed, by_name = member_verdict(mro, name, access)
    if not builtin_defined(mro, name):
        return allowed
    if name in UNSAFE_BUILTIN_MEMBERS or allowed is False:
        return False
    return (bool(allowed) and by_name) or any(name in level_table.get(cls, ()) for cls in mro)


def _importable_kind(obj: object) -> str | None:
    """``"module"`` for a ``ModuleType``; ``"class"`` for a ``type``; ``"callable"`` for any other
    callable; ``"constant"`` when ``type(obj)`` is in ``_SCALAR_TYPES``; else ``None``."""
    if isinstance(obj, ModuleType):
        return "module"
    if isinstance(obj, type):
        return "class"
    if callable(obj):
        return "callable"
    return "constant" if type(obj) in _SCALAR_TYPES else None


def outside_imports(module: ModuleType) -> tuple[frozenset[str], frozenset[str], bool] | None:
    """
    What ``module``'s source says it brought in from outside its own package:
    ``(outside, defined, star)``; ``None`` without readable source.

    A ``from`` import is its own when relative, or when it names the module's top-level
    package or that package's ``_`` accelerator. Top-level statements and the blocks of
    ``if``/``try``/``with``/loops are read, never a function or class body. ``outside``
    leaves out the ``def``/``class`` names (``defined``); ``star``: an outside ``*``.
    """
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError):
        return None
    top = module.__name__.partition(".")[0]
    outside: set[str] = set()
    defined: set[str] = set()
    star = False
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").partition(".")[0] in (top, f"_{top}"):
                continue
            star = star or any(alias.name == "*" for alias in node.names)
            outside.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        else:  # a compound statement: its blocks, handlers and cases
            pending.extend(
                child for child in ast.iter_child_nodes(node)
                if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case))
            )
    return frozenset(outside - defined), frozenset(defined), star


def _granted(module: ModuleType, values: dict[str, object]) -> dict[str, object]:
    """
    The part of a module import's bucket a script gets: the names in ``__all__`` when the
    module declares it; else everything but what ``outside_imports`` says came from
    outside (under an outside ``*``, also a callable from elsewhere the module does not
    define). Without readable source, everything.
    """
    declared = getattr(module, "__all__", None)
    if declared is not None:
        return {name: value for name, value in values.items() if name in declared}
    found = outside_imports(module)
    if found is None:
        return values
    outside, defined, star = found
    top = module.__name__.partition(".")[0]

    def own(value: object) -> bool:
        return (getattr(value, "__module__", None) or "").partition(".")[0] in (top, f"_{top}")

    return {
        name: value for name, value in values.items()
        if name not in outside and not (star and name not in defined and callable(value) and not own(value))
    }


def banned_builtin(value: object, builtin_level: str) -> str | None:
    """
    The builtin's name when ``value`` is, by identity, one an import may not bring in: a
    ``NEVER_ALLOWED_BUILTINS`` member, or ``open`` below ``builtin_level="file"``.
    """
    refused = NEVER_ALLOWED_BUILTINS if builtin_level == "file" else NEVER_ALLOWED_BUILTINS | {"open"}
    return next((name for name in refused if value is getattr(builtins, name)), None)


def resolve_import(
    clause: ImportClause, import_level: str = "strict", builtin_level: str = "standard",
) -> ImportClause:
    """
    The clause with its ``values`` filled; imports on the host now.

    1. ``importlib.import_module(clause.module)`` (an ``ImportError`` propagates).
    2. Module form: under ``import_level="strict"`` the module declares ``__all__`` or is in
       ``VETTED_MODULES`` (else ``ValueError``); ``banned_builtin`` values are left out. ``values`` is the bucket: for each name in ``dir(module)`` not starting with
       ``_`` (a ``getattr`` that raises is skipped), keep the object when ``_importable_kind``
       is ``"class"`` (not one whose ``__module__`` is ``builtins``), ``"callable"`` or
       ``"constant"``; modules and everything else are left out. ``_granted`` then keeps
       what ``__all__`` lists, or without one what the module did not import from outside.
       A ``banned_builtin`` named in a from-form is a ``ValueError``.
    3. From-form: for each ``(target, alias)``: ``getattr(module, target)``, else the submodule
       ``module.target`` (neither: ``ValueError``). A module, or an object whose kind is
       ``None``, is a ``ValueError`` naming it and the fix. ``values`` maps ``alias or target``
       to the object.
    4. Return ``clause.with_values(values)``.
    """
    module = importlib.import_module(clause.module)
    values: dict[str, object] = {}
    if not clause.names:  # module form: the bucket
        if import_level == "strict" and getattr(module, "__all__", None) is None and module.__name__ not in VETTED_MODULES:
            raise ValueError(
                f"{clause.module!r} declares no __all__; write 'from {clause.module} import <name>', "
                "add __all__ to it, or use Sandbox(import_level='open')."
            )
        for name in dir(module):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(module, name)
            except Exception:
                continue
            kind = _importable_kind(obj)
            if kind in ("callable", "constant") or (kind == "class" and obj.__module__ != "builtins"):
                values[name] = obj
        return clause.with_values({
            name: value for name, value in _granted(module, values).items()
            if banned_builtin(value, builtin_level) is None
        })

    for target, alias in clause.names:
        bound = alias or target
        try:
            obj = getattr(module, target)
        except AttributeError:
            try:
                obj = importlib.import_module(f"{clause.module}.{target}")
            except ImportError:
                raise ValueError(f"module {clause.module!r} has no name {target!r}.") from None
        kind = _importable_kind(obj)
        if kind == "module":
            raise ValueError(
                f"{target!r} from {clause.module!r} is a module; write 'import {clause.module}.{target} as {bound}'."
            )
        if kind is None:
            raise ValueError(
                f"{target!r} from {clause.module!r} cannot be imported: only functions, classes and "
                "str/bytes/int/float/bool/complex/None constants can be imported."
            )
        banned = banned_builtin(obj, builtin_level)
        if banned is not None:
            need = " below builtin_level='file'" if banned == "open" else ""
            raise ValueError(f"{target!r} from {clause.module!r} is the builtin {banned!r}, which cannot be imported{need}.")
        values[bound] = obj
    return clause.with_values(values)


def _registered_import(node: ast.stmt, sandbox: Sandbox) -> bool:
    """Whether ``node`` is an import statement whose every alias is registered exactly as written
    (grouping does not matter; a relative import, a star import and a dotted ``import a.b`` are not registered)."""
    registered: set[tuple[str, ...]] = set()
    for clause in sandbox.imports:
        if clause.names:
            registered.update(("from", clause.module, target, alias or target) for target, alias in clause.names)
        else:
            registered.add(("import", clause.module, clause.module_alias))
    if isinstance(node, ast.Import):
        keys = [("import", alias.name, alias.asname or alias.name) for alias in node.names]
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        keys = [("from", node.module, alias.name, alias.asname or alias.name) for alias in node.names]
    else:
        return False
    return all(key in registered for key in keys)


def check_script(
    source: str,
    sandbox: Sandbox,
    *,
    tool_names: Iterable[str],
    context_names: Iterable[str],
) -> tuple[ast.Module | None, list[str]]:
    """
    The parsed tree of ``source`` and every problem with it; no problems means
    the script is clean.

    A syntax or compile error, an empty script, or a script nested past the
    recursion limit is reported alone, with no tree; every other problem is
    reported together, one ``line N: ...`` each in line order, with the tree
    (returned even when there are problems). ``source`` has no code fence.
    Pure; raises nothing for a bad script.
    """
    try:
        return _find_problems(source, sandbox, tool_names, context_names)
    except RecursionError:
        return None, [_TOO_DEEP]


def _find_problems(
    source: str,
    sandbox: Sandbox,
    tool_names: Iterable[str],
    context_names: Iterable[str],
) -> tuple[ast.Module | None, list[str]]:
    """``check_script`` without the recursion guard."""
    # 1. Parse and compile (compile rejects e.g. a top-level return)
    try:
        tree = ast.parse(source)
        compile(source, _FILENAME, "exec", flags=_FLAGS, dont_inherit=True)
    except SyntaxError as e:
        return None, [f"line {e.lineno or 1}: {e.msg}"]
    # 1b. Registered imports are already done: drop them (the other lines keep their numbers)
    tree.body = [node for node in tree.body if not _registered_import(node, sandbox)]
    if not tree.body:
        return None, ["no code found in the reply; reply with one ```python block."]

    # 2. What the script defines, anywhere: a definition may sit below its use
    tool_names = set(tool_names)
    nodes = list(ast.walk(tree))
    defined = {name for node in nodes if not _is_read(node) and (name := _identifier(node))}
    assigned_attrs = {
        node.attr for node in nodes
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
    }
    known_names = defined.union(
        sandbox.builtins, tool_names, context_names,
        (n for c in sandbox.imports for n in c.bound_names), {"__name__"},
    )
    known_attrs = defined | assigned_attrs | {"__name__"}  # a class's name is readable

    # 3. Check each node
    problems: set[tuple[int, str]] = set()
    for node in nodes:
        name = _identifier(node)
        kind = type(node).__name__
        if kind == "alias":
            continue  # reported through its Import
        if kind in ("Import", "ImportFrom") and sandbox.imports:
            text = (
                f"this import is {SANDBOX_REFUSAL}. Already imported: "
                f"{', '.join(sorted(n for c in sandbox.imports for n in c.bound_names))}. Do not write imports."
            )
        elif kind not in CODE_NODES:
            text = f"{kind} syntax is not available."
        elif _reads_in_pattern(node):
            text = "dotted-name patterns are not available in match."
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
            and node.attr not in sandbox.attr_names
        ):
            text = f"attribute {node.attr!r} is {SANDBOX_REFUSAL}."
        else:
            continue
        problems.add((node.lineno, text))
    for lineno in _local_result_lines(source):
        problems.add((lineno, (
            f"you define {SCRIPT_RESULT_NAME} locally here but never assign it at top level, "
            f"so it will be lost after execution; assign it at top level "
            f"(for example `{SCRIPT_RESULT_NAME} = main()`) or declare `global {SCRIPT_RESULT_NAME}` first."
        )))
    for node, name in _class_body_bindings(tree):
        if DUNDER_ATTRIBUTE_PATTERN.fullmatch(name) and name not in CLASS_DUNDERS:
            problems.add((node.lineno, f"defining {name!r} in a class is {SANDBOX_REFUSAL}."))
    for name, line in _module_binds(tree):  # a framework name is already reported above
        reason = None if name in _FRAMEWORK_NAMES else bound_name_reason(name, sandbox, tool_names)
        if reason:
            problems.add((line, f"cannot assign to {name!r}: it is {reason}."))
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                found = getattr(builtins, base.id, None) if isinstance(base, ast.Name) else None
                if isinstance(found, type) and issubclass(found, BaseException):
                    problems.add((node.lineno, f"a base of class {node.name!r} that is an exception class is {SANDBOX_REFUSAL}."))

    return tree, [f"line {line}: {text}" for line, text in sorted(problems)]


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


def gate_script(tree: ast.Module) -> CodeType:
    """
    Gate and compile a tree ``check_script`` returned; the tree is changed in
    place. Unrelated to the agent's rewrite budget (``rewrite_limit``). A tree
    nested past the recursion limit raises ``ValueError``.
    """
    try:
        _GateRewriter().visit(tree)
        ast.fix_missing_locations(tree)
        return compile(tree, _FILENAME, "exec", flags=_FLAGS, dont_inherit=True)
    except RecursionError:
        raise ValueError(_TOO_DEEP) from None


def _script_traceback(attempt: ScriptAttempt) -> str:
    """The script's own traceback lines, outermost first, then the error."""
    lines = attempt.source.split("\n")
    entries: list[str] = []
    for frame, number in traceback.walk_tb(attempt.error.__traceback__):
        if frame.f_code.co_filename != _FILENAME:  # tool and framework frames
            continue
        text = lines[number - 1].strip() if number <= len(lines) else ""
        entries.append(f"line {number}, in {frame.f_code.co_name}: {text}")

    # Recursion repeats one entry; show it once, and trim a long chain in the middle
    collapsed: list[str] = []
    for entry, run in groupby(entries):
        count = len(list(run))
        collapsed.append(entry if count == 1 else f"{entry} (repeated {count} times)")
    if len(collapsed) > 10:
        collapsed[1:-9] = [f"... {len(collapsed) - 10} more lines ..."]

    try:
        message = str(attempt.error)
    except Exception:  # a script's own exception class can fail here
        message = "<its message could not be read>"
    name = type(attempt.error).__name__  # the bare name: the model never sees module paths
    return "\n".join((*collapsed, f"{name}: {message}" if message else name))


def render_script_failure(attempt: ScriptAttempt, stdout_limit: int | None) -> str:
    """
    A failed attempt as the model reads it: the script, its traceback and what
    it printed (omitted when nothing was; marked when ``stdout_limit`` was reached).
    """
    parts = [
        CODEACT_FAILED_SCRIPT.format(source=attempt.source.rstrip("\n")),
        CODEACT_TRACEBACK.format(traceback=_script_traceback(attempt)),
    ]
    if attempt.stdout:
        output = attempt.stdout.rstrip("\n")
        if stdout_limit is not None and len(attempt.stdout) >= stdout_limit:
            output += "\n" + CODEACT_OUTPUT_CUT.format(limit=stdout_limit)
        parts.append(CODEACT_OUTPUT.format(output=output))
    return "\n\n".join(parts)
