from __future__ import annotations

import ast
import builtins
from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Optional

from ..constants.agents import (
    ALIAS_RETURNING_ATTR_METHODS,
    MUTATING_ATTR_METHODS,
    ATTR_ALIAS,
    DUNDER_ATTRIBUTE_PATTERN,
    KWARGS_UNPACK_KEY,
    PY_BUILTIN_ALIAS,
    PY_BUILTIN_NAMES,
    RESERVED_SCRIPT_NAMES,
    SUB_NAME_PREFIX,
    TASK_RESULT_PREFIX,
)
from ..constants.prompts import SANDBOX_REFUSAL
from ..exceptions import BlackboardParseError, ToolRegistrationError
from ..models.agents.statement_models import Statement, Step
from .agents import (
    evaluate_expr,
    extract_identifiers,
    reject_unsupported_forms,
    step_source,
    strip_code_fence,
)

if TYPE_CHECKING:
    from ..invokables.atomic_invokable import AtomicInvokable
    from ..models.agents.sandbox import SandboxProfile

__all__ = [
    "parse_statement",
    "parse_generation",
    "parse_first_statement",
    "dispatch_inputs",
    "check_script_tool_name",
    "is_script_reserved_name",
    "script_reserved_context_names",
    "script_context_clashes",
    "validate_references",
    "attr_name_possible",
]
# resolve_statement_args, check_call_bindings and build_usage_report live in
# utils/agents.py; the statement runner and renderers in utils/statements.py.


def attr_name_possible(name: str, profile: SandboxProfile) -> bool:
    """
    The by-name preflight: whether ``name`` is in some table entry of the
    profile or in its unknown-type names. A necessary condition only, never a
    permission -- the type-by-type check is the read and call gates at run
    time. Shared by method calls and attribute reads.
    """
    return any(name in names for names in (*profile.attr_table.values(), profile.unknown_attrs))


def _process_call_args(
    call_node: ast.Call,
    *,
    profile: SandboxProfile,
    counter: list[int],
    start_index: int,
    hoisted: list[Step],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """
    Build one call's final ``(args, kwargs)`` pair: hoists any nested call
    found in each positional or keyword value (appending synthesized steps
    to ``hoisted``), then validates each resulting dependency-free argument
    via a dry-run evaluation (raising early on a guaranteed-bad constant
    expression) without folding it -- the original expression form is
    always what gets stored. Shared by the top-level call and every
    recursively hoisted call.

    A positional entry that is an ``ast.Starred`` (a ``*expr`` unpack) is
    never eagerly folded, regardless of whether its own inner expr has
    dependencies -- its Starred-ness must survive to resolve time
    (``resolve_statement_args``), and an already-folded plain value has no way
    to carry that tag. It still gets the same dependency-free dry-run
    validation as every other argument category, applied to its inner
    expr before it's wrapped back in ``ast.Starred``. A keyword entry whose
    ``kw.arg is None`` (a ``**expr`` unpack) is stored under
    ``KWARGS_UNPACK_KEY`` -- at most one per call; a second one raises
    immediately.
    """
    args: list[Any] = []
    for arg_node in call_node.args:
        if isinstance(arg_node, ast.Starred):
            inner = _hoist_calls(
                arg_node.value, profile=profile, counter=counter,
                start_index=start_index, hoisted=hoisted,
            )
            deps = extract_identifiers(inner)
            if not deps:
                try:
                    evaluate_expr(inner, {})
                except Exception as e:
                    raise BlackboardParseError(
                        "* unpack is a constant expression that failed to "
                        f"evaluate: {e!r}"
                    ) from e
            args.append(ast.Starred(value=inner, ctx=ast.Load()))
            continue

        processed = _hoist_calls(
            arg_node, profile=profile, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        deps = extract_identifiers(processed)
        if not deps:
            try:
                evaluate_expr(processed, {})
            except Exception as e:
                raise BlackboardParseError(
                    "positional argument is a constant expression that "
                    f"failed to evaluate: {e!r}"
                ) from e
        args.append(processed)

    kwargs: dict[str, Any] = {}
    seen_unpack = False
    for kw in call_node.keywords:
        processed_value = _hoist_calls(
            kw.value, profile=profile, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        if kw.arg is None:
            if seen_unpack:
                raise BlackboardParseError(
                    "at most one ** unpack is supported per call."
                )
            seen_unpack = True
            key = KWARGS_UNPACK_KEY
        else:
            key = kw.arg

        deps = extract_identifiers(processed_value)
        if not deps:
            try:
                evaluate_expr(processed_value, {})
            except Exception as e:
                raise BlackboardParseError(
                    f"argument {key!r} is a constant expression that failed "
                    f"to evaluate: {e!r}"
                ) from e
        kwargs[key] = processed_value

    return tuple(args), kwargs


def _build_call_step(
    call_node: ast.Call,
    *,
    profile: SandboxProfile,
    name: Optional[str],
    counter: list[int],
    start_index: int,
    hoisted: list[Step],
) -> Step:
    """
    Build one tool ``Step`` for ``call_node``, branching on whether its
    ``func`` is a plain dotted-name chain (a registered tool/builtin id) or
    an ``ast.Attribute`` (a method call on some object). Shared by the
    top-level bare-unassigned-call and assignment (``name = call(...)``)
    statement shapes in ``parse_statement``, and by
    ``_hoist_calls``'s own nested-call hoisting -- the one place this
    branch lives, so all three call sites can never drift out of sync.

    For an attribute/method call: the method name (``call_node.func.attr``)
    is checked against ``DUNDER_ATTRIBUTE_PATTERN`` here, since the rejection
    scan only walks ``call_node.func.value``, not the callee itself. The object sub-expression (``call_node.func.value``) is run
    through ``_hoist_calls`` exactly like any other operand: each attribute
    read in a chain (``x.y.z``) and each embedded call
    (``x.y.method1()`` inside ``x.y.method1().z.method2()``) gets hoisted
    into its own prior step first, recursively, to any depth.

    ``profile`` supplies the builtin names and the method names a call may use.
    """
    if isinstance(call_node.func, ast.Attribute):
        method_name = call_node.func.attr
        if DUNDER_ATTRIBUTE_PATTERN.fullmatch(method_name):
            raise BlackboardParseError(
                f"dunder (double-underscore) attribute access is not permitted: "
                f"{ast.unparse(call_node.func)!r}."
            )
        # A name known to any type or to the unknown-type box passes; which
        # type it is allowed on is the run-time gate's check.
        if not attr_name_possible(method_name, profile):
            raise BlackboardParseError(
                f"method {method_name!r} is {SANDBOX_REFUSAL}: "
                f"{ast.unparse(call_node.func)!r}."
            )
        obj_expr = _hoist_calls(
            call_node.func.value, profile=profile, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        # Same dependency-free dry-run validation every other argument
        # category gets in _process_call_args -- without this, a guaranteed-
        # bad constant object expression (e.g. `(1/0).to_bytes(...)`) isn't
        # caught here at parse time; it instead surfaces later as an opaque
        # resolution failure in prepare().
        obj_deps = extract_identifiers(obj_expr)
        if not obj_deps:
            try:
                evaluate_expr(obj_expr, {})
            except Exception as e:
                raise BlackboardParseError(
                    "attribute/method call's object expression is a constant "
                    f"expression that failed to evaluate: {e!r}"
                ) from e
        positional, keyword = _process_call_args(
            call_node, profile=profile, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        return Step(
            kind="tool",
            tool=ATTR_ALIAS,
            name=name,
            args=(obj_expr, method_name, *positional),
            kwargs=keyword,
        )

    # call_node.func never itself reaches _hoist_calls in this branch (it's
    # used verbatim, via ast.unparse, as the tool id -- never hoisted or
    # rewritten) -- without this explicit call, a lambda/comprehension/
    # conditional/await/dunder-attribute used directly as a call's
    # own callee (e.g. `(lambda x: x)(1)`) would silently produce a
    # nonsense tool id instead of a clean rejection here.
    reject_unsupported_forms(call_node.func)
    tool_name = ast.unparse(call_node.func)
    if tool_name in RESERVED_SCRIPT_NAMES:
        raise BlackboardParseError(
            f"{tool_name!r} is reserved by the framework and cannot be called."
        )
    positional, keyword = _process_call_args(
        call_node, profile=profile, counter=counter,
        start_index=start_index, hoisted=hoisted,
    )
    # One of the profile's builtins dispatches through PY_BUILTIN_ALIAS with
    # its name spliced in as the leading argument. A registered tool cannot
    # share a name with a real builtin (check_script_tool_name), so there
    # is no precedence rule to apply.
    if tool_name in profile.builtins:
        return Step(
            kind="tool", tool=PY_BUILTIN_ALIAS, name=name,
            args=(tool_name, *positional), kwargs=keyword,
        )
    return Step(kind="tool", tool=tool_name, name=name, args=positional, kwargs=keyword)


def _build_read_step(
    attr_node: ast.Attribute,
    *,
    profile: SandboxProfile,
    name: str,
    counter: list[int],
    start_index: int,
    hoisted: list[Step],
) -> Step:
    """
    Build the ``ATTR_ALIAS`` read step for one attribute read (``obj.y``, not
    a call's own callee): ``args=(obj_expr, "y")`` with ``kwargs=None``, the
    ``Step`` marker the attribute gate treats as a read.

    1. The attribute name must be in some table entry or the unknown-type
       names (the by-name preflight; the type-by-type check is the gate's).
       Dunder names never get here: ``reject_unsupported_forms`` ran already.
    2. The object expression is hoisted first (a call or read inside it
       becomes an earlier step).
    3. A dependency-free object expression gets the same dry-run validation a
       method call's object gets.
    """
    attr = attr_node.attr
    if not attr_name_possible(attr, profile):
        raise BlackboardParseError(
            f"attribute {attr!r} is {SANDBOX_REFUSAL}: {ast.unparse(attr_node)!r}."
        )
    obj_expr = _hoist_calls(
        attr_node.value, profile=profile, counter=counter,
        start_index=start_index, hoisted=hoisted,
    )
    if not extract_identifiers(obj_expr):
        try:
            evaluate_expr(obj_expr, {})
        except Exception as e:
            raise BlackboardParseError(
                "attribute read's object expression is a constant expression "
                f"that failed to evaluate: {e!r}"
            ) from e
    return Step(kind="tool", tool=ATTR_ALIAS, name=name, args=(obj_expr, attr), kwargs=None)


def _reject_await(node: ast.expr) -> None:
    """
    Raise the one dedicated `await`-no-longer-supported parse error. Shared
    by `_hoist_calls`'s rejection scan (an `await` nested anywhere, or used
    as a bare/rhs-assign top-level expression that still routes through
    `_hoist_calls`) and `parse_statement`'s top-level bare-call
    shape (the sole position that never reaches `_hoist_calls`, since it
    reads the statement's own `Expr.value` directly rather than one of a
    call's own argument expressions). Keeps wording identical across both
    sites rather than risking drift between two independent raises.
    """
    raise BlackboardParseError(
        "'await' is not available: "
        f"{ast.unparse(node)!r} -- write the call as an ordinary statement."
    )


def _hoist_calls(
    node: ast.expr,
    *,
    profile: SandboxProfile,
    counter: list[int],
    start_index: int,
    hoisted: list[Step],
) -> ast.expr:
    """
    Post-order rewrite: replaces every ``Call`` node and every attribute read
    (``obj.y``, load context, not a call's own callee) found anywhere within
    ``node`` (at any depth -- a ``BinOp`` operand, another call's keyword
    value, an f-string's embedded expression, a container literal element,
    ...) with a ``Name`` reference to a newly synthesized, hoisted
    ``Step``, appended to ``hoisted`` in discovery order.

    ``ast.NodeTransformer.generic_visit`` recurses into a call's own
    children before ``visit_Call`` builds that call's own hoisted step, so
    doubly/triply-nested calls flatten correctly bottom-up. A read's object
    expression is processed before the read's own step (``x.a.b.upper(1)``
    becomes read ``x.a``, read ``.b``, then the call).

    Rejects (before any hoisting) every form ``reject_unsupported_forms``
    covers -- a conditional expression, an ``ast.Await``, a
    comprehension/lambda and a dunder attribute access, each anywhere
    (including inside a to-be-hoisted call's own object expression; closes
    the classic attribute-chaining sandbox-escape class,
    ``().__class__.__bases__[0].__subclasses__()``-style, which the
    ``{"__builtins__": {}}`` eval lockout elsewhere in this module does not
    defend against on its own). A nested call's ``func`` reaches the same
    check through ``reject_unsupported_forms``; only the top-level bare-call
    shape of ``parse_statement`` skips this function, and
    ``_build_call_step`` checks its callee itself.
    """
    reject_unsupported_forms(node)

    def _hoist_one_call(call_node: ast.Call) -> ast.Name:
        """Build one hoisted step for `call_node` (appended to `hoisted`,
        via `_build_call_step` -- handles both a plain tool/builtin id and
        an attribute/method call) and return a `Name` reference to it."""
        index = counter[0] + start_index
        counter[0] += 1
        hoisted_identifier = f"{SUB_NAME_PREFIX}{index}"

        hoisted.append(
            _build_call_step(
                call_node,
                profile=profile,
                name=hoisted_identifier,
                counter=counter,
                start_index=start_index,
                hoisted=hoisted,
            )
        )

        replacement = ast.Name(id=hoisted_identifier, ctx=ast.Load())
        return ast.copy_location(replacement, call_node)

    def _hoist_one_read(attr_node: ast.Attribute) -> ast.Name:
        """Build one hoisted read step for `attr_node` and return a `Name`
        reference to it."""
        index = counter[0] + start_index
        counter[0] += 1
        hoisted_identifier = f"{SUB_NAME_PREFIX}{index}"
        hoisted.append(
            _build_read_step(
                attr_node,
                profile=profile,
                name=hoisted_identifier,
                counter=counter,
                start_index=start_index,
                hoisted=hoisted,
            )
        )
        return ast.copy_location(ast.Name(id=hoisted_identifier, ctx=ast.Load()), attr_node)

    class _CallHoister(ast.NodeTransformer):
        def visit_Attribute(self, attr_node: ast.Attribute) -> ast.Name:
            # The object expression is hoisted inside _build_read_step, not
            # via this transformer's traversal, so its steps precede the read.
            return _hoist_one_read(attr_node)

        def visit_Call(self, call_node: ast.Call) -> ast.Name:
            # _build_call_step hoists the receiver, then the positionals, then
            # the keywords, in that order (via _process_call_args).
            return _hoist_one_call(call_node)

    return _CallHoister().visit(node)


def parse_statement(
    source: str, profile: SandboxProfile, *, ordinal: int = 0, start_index: int = 0,
) -> Statement:
    """
    Parse one raw generated statement string into a ``Statement``: any
    auto-hoisted steps first (in discovery/post-order), the statement's own
    step last.

    Three top-level statement shapes are accepted: an assignment, a bare
    (unassigned) call, and a ``return`` statement. Their ``kind`` is
    ``"assign"``, ``"call"`` and ``"return"``; the latter two have no
    ``target`` (nothing can reference either by name). An own step is a tool
    step when the statement's value is a call, else an eval step carrying the
    expression as ``args[0]``.

    ``profile`` is the sandbox the statement is parsed for (its builtins and
    method names).

    ``start_index`` keeps ``_SUB_N`` names unique across the statements of one
    generation: pass the running count of steps already emitted.

    Every call and every attribute read anywhere in the statement is hoisted
    and later executed, post-order and left to right (a call's receiver, then
    its positional arguments, then its keywords), including the operands of
    ``and``/``or``, comparisons and chained comparisons: nothing
    short-circuits, so a guard cannot protect a read. A conditional expression
    (``a if b else c``) is rejected whatever its branches hold. A name starting
    with ``SUB_NAME_PREFIX`` anywhere in the statement is rejected: those are
    the parser's scratch names.

    Raises ``BlackboardParseError`` for every rejection category (always via
    ``raise ... from e`` where an underlying exception exists) -- never
    silently repaired, never returned as an issues list.
    """
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as e:
        raise BlackboardParseError(str(e)) from e

    if len(tree.body) != 1:
        raise BlackboardParseError(f"expected exactly one statement; got {len(tree.body)}.")

    stmt = tree.body[0]
    for node in ast.walk(stmt):
        if isinstance(node, ast.Name) and node.id.startswith(SUB_NAME_PREFIX):
            raise BlackboardParseError(
                f"names starting with {SUB_NAME_PREFIX!r} are used internally by "
                f"the parser; choose another name: {node.id!r}."
            )
    normalized = ast.unparse(stmt)
    hoisted: list[Step] = []
    counter = [0]

    def build(kind: str, target: Optional[str], own: Step) -> Statement:
        return Statement(
            ordinal=ordinal, source=normalized, kind=kind, target=target,
            steps=(*hoisted, own),
        )

    def eval_step(expr: ast.expr, what: str) -> Step:
        processed = _hoist_calls(
            expr, profile=profile, counter=counter, start_index=start_index, hoisted=hoisted
        )
        if not extract_identifiers(processed):
            try:
                evaluate_expr(processed, {})
            except Exception as e:
                raise BlackboardParseError(
                    f"{what} is a constant that failed to evaluate: {e!r}"
                ) from e
        return Step(kind="eval", args=(processed,))

    # Terminal case: a bare `return <expr>` (or bare `return`, treated as
    # `return None`). No Python-grammar obstacle to a module-level Return
    # node here -- the "return outside function" check only fires at
    # compile()-to-bytecode time, which this pipeline never does to a whole
    # statement (only to bare expressions, via evaluate_expr).
    if isinstance(stmt, ast.Return):
        value = stmt.value if stmt.value is not None else ast.Constant(value=None)
        return build("return", None, eval_step(value, "return expression"))

    # A bare top-level `await ...` never reaches `_hoist_calls` (this
    # branch reads `stmt.value` directly, not one of a call's own argument
    # expressions) -- rejected explicitly here via the same shared helper.
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Await):
        _reject_await(stmt.value)

    # Bare (unassigned) call -- void-style tool calls the model doesn't
    # need a name for, still run and logged as a real statement.
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        own = _build_call_step(
            stmt.value, profile=profile, name=None, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        return build("call", None, own)

    # isinstance, not a looser check -- ast.AugAssign ("x += 1") is a
    # distinct node type and never satisfies this, rejecting it for free.
    if not isinstance(stmt, ast.Assign):
        raise BlackboardParseError(
            "expected an assignment (`x = ...`), a bare call, or a `return`; "
            f"got {type(stmt).__name__}."
        )

    if len(stmt.targets) != 1:
        raise BlackboardParseError("chained assignment (multiple targets) is not supported.")

    target = stmt.targets[0]
    if not isinstance(target, ast.Name):
        raise BlackboardParseError(
            "the assignment target must be a single bare identifier; got "
            f"{type(target).__name__}."
        )

    identifier = target.id
    if identifier.startswith(TASK_RESULT_PREFIX):
        raise BlackboardParseError(
            f"identifier {identifier!r} is reserved: `task_result_N` names are "
            "earlier runs' results and are read-only; choose another name."
        )
    if is_script_reserved_name(identifier):
        raise BlackboardParseError(
            f"identifier {identifier!r} is reserved: a framework or builtin name "
            "cannot be assigned; choose another name."
        )

    rhs = stmt.value
    if isinstance(rhs, ast.Call):
        # A call on the right: its own step is that call (plain tool,
        # builtin or method), shared with the bare-call shape above.
        own = _build_call_step(
            rhs, profile=profile, name=None, counter=counter,
            start_index=start_index, hoisted=hoisted,
        )
        return build("assign", identifier, own)

    # Any other expression: hoist the calls inside it (rejections, including
    # an `await`, a conditional expression and a comprehension, live in
    # _hoist_calls) and evaluate what is left in place.
    return build("assign", identifier, eval_step(rhs, "expression"))


def _compile_gate(nodes: list[ast.stmt]) -> None:
    """Compile ``nodes`` inside a function body, raising ``BlackboardParseError``
    on what the statement-level checks cannot catch (a duplicate keyword
    argument, assignment to ``__debug__``)."""
    shell = ast.parse("def _script():\n    pass")
    shell.body[0].body = nodes
    try:
        compile(shell, "<generation>", "exec")
    except SyntaxError as e:
        raise BlackboardParseError(f"line {e.lineno}: {e.msg}") from e


def parse_first_statement(
    raw_text: str, profile: SandboxProfile, *, ordinal: int = 0, start_index: int = 0,
) -> tuple[Statement, int]:
    """
    Parse one generation into the ``Statement`` of its FIRST statement, for
    the sandbox ``profile``. Raises ``BlackboardParseError`` for every rejection.

    Returns ``(statement, dropped)``: ``dropped`` is how many later statements
    were ignored.

    1. ``strip_code_fence``, ``ast.parse``.
    2. Drop leading bare-string statements (inert notes); none left is an
       error.
    3. Take the first statement; every later one is ignored unparsed.
    4. ``parse_statement``, then the compile gate.
    """
    text = strip_code_fence(raw_text)
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as e:
        raise BlackboardParseError(str(e)) from e

    body = list(tree.body)
    while (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    if not body:
        raise BlackboardParseError(
            "no statement found in the reply; reply with one ```python block."
        )

    first, dropped = body[0], len(body) - 1
    statement = parse_statement(
        ast.unparse(first), profile, ordinal=ordinal, start_index=start_index
    )
    _compile_gate([first])
    return statement, dropped


def dispatch_inputs(
    step: Step,
    tool: AtomicInvokable,
    positional: list[Any],
    keyword: dict[str, Any],
) -> dict[str, Any]:
    """Bind a resolved ``(positional, keyword)`` pair into the input dict of
    the tool that runs ``step``. A builtin or attribute-call step packs the
    real call's own arguments as one tuple and one dict, so a real argument
    named like the dispatcher's own parameter cannot collide; an attribute
    read (``kwargs`` of ``None``) binds just the object and the name.

    ``_args_kwargs_to_dict`` is private to ``AtomicInvokable`` on purpose: it is
    the binding ``__call__`` uses, and the framework reuses it so a statement's
    call binds exactly like a hand-written one."""
    if step.tool == PY_BUILTIN_ALIAS:
        return tool._args_kwargs_to_dict(positional[0], tuple(positional[1:]), keyword)
    if step.tool == ATTR_ALIAS:
        if step.kwargs is None:
            return tool._args_kwargs_to_dict(positional[0], positional[1])
        return tool._args_kwargs_to_dict(
            positional[0], positional[1], tuple(positional[2:]), keyword
        )
    return tool._args_kwargs_to_dict(*positional, **keyword)


def check_script_tool_name(name: str) -> None:
    """Raise ``ToolRegistrationError`` for a tool name script source cannot
    reach: a framework name (``RESERVED_SCRIPT_NAMES``), a ``_SUB_``-prefixed
    name (the parser's scratch names) or a real Python builtin, approved for
    the sandbox or not. Keywords never arrive here; the invokable name door
    rejects them."""
    if name in RESERVED_SCRIPT_NAMES:
        raise ToolRegistrationError(
            f"tool name {name!r} is reserved for the framework's own names "
            "and cannot be used as a registered tool name."
        )
    if name.startswith(SUB_NAME_PREFIX):
        raise ToolRegistrationError(
            f"tool name {name!r} starts with {SUB_NAME_PREFIX!r}: names with "
            "that prefix are the parser's scratch names and cannot be used as "
            "a registered tool name."
        )
    if name in PY_BUILTIN_NAMES:
        raise ToolRegistrationError(
            f"tool name {name!r} collides with a real Python builtin "
            "of the same name, approved or not -- a script could never "
            "reach a tool with this name. Build the tool with a different "
            "name via to_tool."
        )


def is_script_reserved_name(name: str) -> bool:
    """Whether a script may not bind this name: a framework name, a real
    Python builtin or a ``_SUB_``-prefixed name."""
    return (
        name in RESERVED_SCRIPT_NAMES
        or name in PY_BUILTIN_NAMES
        or name.startswith(SUB_NAME_PREFIX)
    )


def script_reserved_context_names(names: Iterable[str]) -> list[str]:
    """Sorted context-variable names a script cannot use: framework names,
    real Python builtins and ``_SUB_``-prefixed names (``is_script_reserved_name``)."""
    return sorted(n for n in names if is_script_reserved_name(n))


def script_context_clashes(names: Iterable[str], tool_ids: Collection[str]) -> list[str]:
    """Sorted context-variable names that are also registered tool ids: a name
    in call position would resolve to the tool, so a script could not use the
    variable unambiguously. Keywords cannot arrive (``ContextVariable`` rejects them)."""
    return sorted(n for n in names if n in tool_ids)


def parse_generation(
    raw_text: str, profile: SandboxProfile, *, start_ordinal: int = 0,
) -> list[Statement]:
    """
    Parse one whole generation (a fresh plan, or a repair-triggered
    continuation -- both use this same grammar; there is no separate
    "continuation mode") into its ``Statement``s, ordinals from
    ``start_ordinal``, for the sandbox ``profile``.

    The entire generation is parsed statement by statement, with two special
    any-position cases: a bare string-literal statement (a reasoning note --
    inert, never stored or dispatched, legal anywhere), and an ``ast.If``
    node, which always produces an error -- conditionals are permanently
    forbidden in this grammar.

    A ``return`` terminates immediately (whatever follows it is never
    parsed or compiled) -- a later real call must never run alongside the
    return, and a second ``return`` must never silently overwrite the first.

    Per-statement errors are collected, not fail-fast: one
    ``BlackboardParseError`` carries every error, one per line, as
    ``line N: ...`` (line numbers relative to the code after fence removal).
    A genuine ``ast.parse`` syntax error is fatal and reported alone. When no
    statement error was found, the consumed statements are compiled inside a
    function body as a final gate, catching what the statement-level checks
    cannot (a duplicate keyword argument, assignment to ``__debug__``);
    skipping the gate otherwise keeps a statement-level message from being
    shadowed by the compiler's wording.

    Falling off the end of the generation with neither a ``return`` nor an
    error simply means the plan is done as written.
    """
    text = strip_code_fence(raw_text)

    statements: list[Statement] = []
    hoist_index = 0

    if not text.strip():
        return statements

    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as e:
        raise BlackboardParseError(str(e)) from e

    errors: list[str] = []
    consumed: list[ast.stmt] = []

    for node in tree.body:
        consumed.append(node)

        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue

        if isinstance(node, ast.If):
            errors.append(
                f"line {node.lineno}: conditional statements are not available -- "
                "write straight-line statements and compute what you need directly."
            )
            continue

        try:
            statement = parse_statement(
                ast.unparse(node),
                profile,
                ordinal=start_ordinal + len(statements),
                start_index=hoist_index,
            )
        except BlackboardParseError as e:
            errors.append(f"line {node.lineno}: {e}")
            continue

        statements.append(statement)
        hoist_index += len(statement.steps)

        if statement.kind == "return":
            break

    if not errors:
        try:
            _compile_gate(consumed)
        except BlackboardParseError as e:
            errors.append(str(e))

    if errors:
        raise BlackboardParseError("\n".join(errors))

    return statements


def validate_references(
    statements: Sequence[Statement],
    known_tools: frozenset[str],
    context_names: frozenset[str],
    readonly_names: frozenset[str],
) -> list[str]:
    """
    Walk ``statements`` step by step, tracking every previously-bound name
    (a hoisted step binds its ``_SUB_n`` name, an own step the statement's
    target).

    For each tool step: its ``tool`` must be a registered tool id unless it is
    the builtin or method sentinel (a real but disallowed builtin name gets
    its own specific message instead of the generic "unregistered tool" one);
    every dependency in its ``args``/``kwargs`` must already be bound by an
    earlier step in this same walk or be a name in ``context_names`` (every
    variable in ``task.context``: conversation, runtime, input-bound,
    earlier-round bindings, ``task_result_N``), and must not be a registered
    tool id. An assignment target that names a read-only context variable
    (``readonly_names``) or a registered tool id is rejected; a writable
    context name is allowed (it updates the variable). A mutating method call
    (``MUTATING_ATTR_METHODS``) called or read on a read-only variable, or on
    a name assigned from one (directly, through an attribute read, or via
    ``get``/``pop``/``setdefault``), is also rejected. Comprehensive, not fail-fast: every unresolvable reference
    across the whole sequence is collected and returned, never just the
    first. The plan's tool-call budget is checked separately, by
    ``utils.statements.check_statements``.

    Returns ``[]`` if every reference resolves.
    """
    bound: set[str] = set()
    issues: list[str] = []
    # Names a mutating method call must not touch: the read-only context
    # variables plus any name that aliases one (see the end of the loop).
    protected: set[str] = set(readonly_names)
    # Each protected name's root: the readonly variable(s) the model wrote that
    # it traces back to, so a message never shows a scratch name.
    roots: dict[str, set[str]] = {name: {name} for name in readonly_names}

    for statement in statements:
        for step in statement.steps:
            bound_name = step.name if step.name is not None else statement.target
            if step.name is not None:
                label = f"sub-step `{step_source(statement, step)}`"
            else:
                label = statement.target if statement.target is not None else "(unassigned)"

            if (
                step.kind == "tool"
                and step.tool not in (PY_BUILTIN_ALIAS, ATTR_ALIAS)
                and step.tool not in known_tools
            ):
                if hasattr(builtins, step.tool):
                    issues.append(
                        f"statement producing {label} calls python builtin "
                        f"{step.tool!r}, which is {SANDBOX_REFUSAL}."
                    )
                else:
                    issues.append(
                        f"statement producing {label} calls unregistered tool {step.tool!r}."
                    )

            for ref in (*extract_identifiers(step.args), *extract_identifiers(step.kwargs or {})):
                if ref in known_tools:
                    # A registered tool id is never a resolvable value -- only
                    # reachable here since a method step made a bare tool name
                    # into a legal object expression (`sometool.attr()`).
                    issues.append(
                        f"statement producing {label} references {ref!r}, a "
                        "registered tool, as a value -- a tool can only be called, "
                        "never passed or used as an object; call it directly instead."
                    )
                elif ref not in bound and ref not in context_names:
                    issues.append(
                        f"statement producing {label} references undefined name {ref!r}; "
                        "only names assigned earlier or listed in RUNTIME CONTEXT exist."
                    )

            if step.tool == ATTR_ALIAS and step.args[1] in MUTATING_ATTR_METHODS:
                verb = "calls" if step.kwargs is not None else "reads"
                hit = protected & set(extract_identifiers(step.args[0]))
                for ref in sorted({root for name in hit for root in roots[name]}):
                    issues.append(
                        f"statement producing {label} {verb} mutating method "
                        f"{step.args[1]!r} on {ref!r}, a readonly variable "
                        "(or a name bound to one); copy it first, e.g. list(x)."
                    )

            if bound_name is not None:
                if bound_name in readonly_names:
                    issues.append(
                        f"statement assigns to {bound_name!r}, a readonly variable."
                    )
                elif bound_name in known_tools:
                    issues.append(
                        f"statement assigns to {bound_name!r}, a registered tool; "
                        "choose another name."
                    )
                # An assignment, an attribute read, or a get/pop/setdefault, from
                # a protected name may hand back the very same object (or a part
                # of it), so the new name is protected too. Methods that return
                # a new object (copy, split, keys, ...) and builtin calls are
                # not propagated.
                if step.kind == "eval":
                    source = step.args[0]
                elif step.tool == ATTR_ALIAS and (
                    step.kwargs is None or step.args[1] in ALIAS_RETURNING_ATTR_METHODS
                ):
                    source = step.args[0]
                else:
                    source = None
                hit = protected & set(extract_identifiers(source)) if source is not None else set()
                if hit:
                    protected.add(bound_name)
                    if bound_name not in readonly_names:
                        roots[bound_name] = {root for name in hit for root in roots[name]}
                elif bound_name not in readonly_names:
                    protected.discard(bound_name)
                    roots.pop(bound_name, None)
                bound.add(bound_name)

    return issues
