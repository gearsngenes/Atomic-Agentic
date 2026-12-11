from __future__ import annotations

import ast
import copy
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional


from ..constants.agents import (
    ATTR_ALIAS,
    CODE_FENCE_PATTERN,
    EMBEDDED_CODE_FENCE_PATTERN,
    DUNDER_ATTRIBUTE_PATTERN,
    KWARGS_UNPACK_KEY,
    LEADING_CODE_FENCE_PATTERN,
    PY_BUILTIN_ALIAS,
    TRAILING_CODE_FENCE_PATTERN,
    UNSUPPORTED_EXPR_LABELS,
)
from ..exceptions import BlackboardParseError
from ..models.agents.statement_models import Statement, Step
from ..models.results.agents import ToolUsageRecord, ToolUsageReport

if TYPE_CHECKING:
    from ..invokables.atomic_invokable import AtomicInvokable

logger = logging.getLogger(__name__)

__all__ = [
    "evaluate_expr",
    "extract_identifiers",
    "reject_unsupported_forms",
    "strip_code_fence",
    "tool_identity",
    "step_source",
    "counts_as_call",
    "is_attr_read",
    "build_usage_report",
    "resolve_statement_args",
    "check_call_bindings",
    "check_text",
    "check_text_list",
    "best_effort_copy",
]


def extract_identifiers(
    source: ast.expr | dict[str, Any] | tuple[Any, ...] | list[Any],
) -> list[str]:
    """
    Walk any ``ast.Name`` reference in ``source`` and return every referenced
    identifier, deduplicated in first-seen order (not a set: multiplicity
    isn't meaningful for a dependency list, but a list keeps a stable,
    orderable contract). Used by ``PlanActAgent`` (``utils/script.py``) to
    find a statement's real dependencies from its parsed argument tree.

    Accepts a single parsed expression node, a step's ``kwargs`` dict, or a
    step's ``args`` tuple/list -- in the dict/tuple/list forms, only values
    that are still unresolved ``ast.expr`` nodes contribute identifiers; an
    already-folded raw literal value contributes none. A ``Step``
    with both containers calls this once per container and merges the
    results -- this function stays single-container. An ``ast.Starred``
    entry (a ``*expr`` unpack in ``args``) is itself an ``ast.expr``
    subtype, so it's picked up by the plain expression branch below with no
    special-casing: ``ast.walk`` already recurses into its ``.value``.
    """
    raw: list[str] = []

    if isinstance(source, dict):
        for value in source.values():
            if isinstance(value, ast.expr):
                raw.extend(extract_identifiers(value))
    elif isinstance(source, (tuple, list)):
        for value in source:
            if isinstance(value, ast.expr):
                raw.extend(extract_identifiers(value))
    else:
        raw.extend(
            node.id
            for node in ast.walk(source)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )

    return list(dict.fromkeys(raw))


def strip_code_fence(raw_text: str) -> str:
    """
    Extract the code from a markdown code fence around generated text, if
    present. ``PlanActAgent`` and ``CodeActAgent`` ask for a single fenced
    block; this also tolerates a missing or one-sided fence and prose around
    the block. Generic to any language tag (or none) on the opening fence line.
    Used by ``PlanActAgent``'s statement parsing (``utils/script.py``) and
    ``CodeActAgent``'s vet step.

    1. A fully matched pair wrapping the whole text (``CODE_FENCE_PATTERN``)
       -- its inner text is used as-is.
    2. Exactly one fenced block elsewhere in the text, e.g. with a sentence
       before or after it (``EMBEDDED_CODE_FENCE_PATTERN``) -- its inner text;
       the prose outside is dropped. Two or more blocks are ambiguous and fall
       through to step 3 unchanged, so ``ast.parse`` rejects them.
    3. Otherwise a leading and/or trailing fence line is stripped
       independently (a model emitting only one side). A fence appearing only
       mid-text is left alone (``ast.parse`` will reject that on its own
       terms, as a real structural problem).
    """
    full_match = CODE_FENCE_PATTERN.match(raw_text)
    if full_match:
        return full_match.group(1)
    embedded = EMBEDDED_CODE_FENCE_PATTERN.findall(raw_text)
    if len(embedded) == 1:
        return embedded[0]
    text = LEADING_CODE_FENCE_PATTERN.sub("", raw_text, count=1)
    text = TRAILING_CODE_FENCE_PATTERN.sub("", text, count=1)
    return text


def evaluate_expr(node: ast.expr, namespace: dict[str, Any]) -> Any:
    """
    Evaluate one parsed expression node against a namespace, with no
    builtins available. Used by ``PlanActAgent`` (``utils/script.py``, safe
    because every arg reaching this function is guaranteed Call-free by its
    hoisting rule) -- nothing reachable through ``namespace`` can itself be
    invoked.

    Raises whatever the evaluation naturally raises (``TypeError``,
    ``ZeroDivisionError``, ``NameError``, ``KeyError``, ...), uncaught --
    callers decide whether to wrap (parse-time constant folding) or let it
    surface naturally (``resolve_statement_args``). An ``AttributeError`` gets
    a note naming the types of the values the expression refers to, so the
    model can see what each name actually holds.
    """
    expr_wrapper = ast.Expression(body=node)
    ast.fix_missing_locations(expr_wrapper)
    code = compile(expr_wrapper, filename="<expression>", mode="eval")
    try:
        return eval(code, {"__builtins__": {}}, namespace)
    except AttributeError as e:
        held = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in namespace})
        types = ", ".join(f"{name} is {type(namespace[name]).__name__}" for name in held)
        raise AttributeError(f"{e} ({types})" if types else str(e)) from e


def reject_unsupported_forms(node: ast.expr) -> None:
    """
    Walk ``node`` and raise on any of: an ``ast.Await`` anywhere, a
    conditional expression, comprehension or lambda
    (``UNSUPPORTED_EXPR_LABELS``) anywhere, or an ``ast.Attribute`` whose
    ``.attr`` matches ``DUNDER_ATTRIBUTE_PATTERN`` anywhere -- the exact set
    ``PlanActAgent`` (``utils/script.py``) needs.

    Raises before any hoisting/unparsing proceeds -- every check here is
    unconditional over the whole tree passed in, at any depth, regardless
    of whether it actually contains the form being checked for.
    """
    for candidate in ast.walk(node):
        if isinstance(candidate, ast.Await):
            raise BlackboardParseError(
                "'await' is not available: "
                f"{ast.unparse(candidate)!r} -- write the call as an ordinary "
                "statement."
            )

        label = UNSUPPORTED_EXPR_LABELS.get(type(candidate))
        if label is not None:
            raise BlackboardParseError(
                f"{label} expressions are not supported: "
                f"{ast.unparse(candidate)!r} -- rewrite as explicit "
                "statements instead."
            )

        if isinstance(candidate, ast.Attribute) and DUNDER_ATTRIBUTE_PATTERN.fullmatch(candidate.attr):
            raise BlackboardParseError(
                f"dunder (double-underscore) attribute access is not permitted: "
                f"{ast.unparse(candidate)!r}."
            )


def tool_identity(step: Step) -> str:
    """The registered tool name of a counted step (see ``counts_as_call``)."""
    return step.tool


def step_source(statement: Statement, step: Step) -> str:
    """
    The source of ``step`` with every scratch name replaced, recursively, by
    the source of the step that produced it -- what the model wrote, not the
    parser's ``_SUB_n``. The statement's own (unnamed) step renders as its own
    text, never as the statement's target.
    """
    produced = {s.name: ast.parse(s.text, mode="eval").body for s in statement.steps if s.name}

    class _Expand(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if node.id in produced:
                return self.visit(copy.deepcopy(produced[node.id]))
            return node

    expanded = _Expand().visit(ast.parse(step.text, mode="eval").body)
    return ast.unparse(expanded)


def is_attr_read(step: Step) -> bool:
    """Whether ``step`` is an attribute read (``obj.y``, not called): an
    ``ATTR_ALIAS`` step with ``kwargs`` of ``None``."""
    return step.tool == ATTR_ALIAS and step.kwargs is None


def counts_as_call(step: Step) -> bool:
    """Whether ``step`` is a registered-tool call for budget and usage
    accounting: a ``tool`` step whose tool is not a sandbox sentinel. Builtin,
    method and read steps run and stay in the record, but are not counted."""
    return step.kind == "tool" and step.tool not in (PY_BUILTIN_ALIAS, ATTR_ALIAS)


def build_usage_report(steps: Iterable[Step]) -> ToolUsageReport:
    """
    One ``ToolUsageRecord`` per distinct registered tool among the counted
    steps that ran or failed, in first-seen order across ``steps`` as given.
    ``total_dispatched`` counts those steps and ``total_failed`` the failed
    ones. A statement-level caller flattens ``statement.steps``; any trace of
    ``Step``s feeds it the same way. Shared by
    ``ToolStatementAgentRecord.usage_report()`` and the statement agents'
    ``result_payload_from_task``.
    """
    counts: dict[str, int] = {}
    total_failed = 0
    for step in steps:
        if not counts_as_call(step) or step.status == "not_run":
            continue
        identity = tool_identity(step)
        counts[identity] = counts.get(identity, 0) + 1
        total_failed += step.status == "failed"
    by_tool = tuple(ToolUsageRecord(tool_name=name, call_count=n) for name, n in counts.items())
    return ToolUsageReport(
        by_tool=by_tool,
        total_dispatched=sum(counts.values()),
        total_failed=total_failed,
    )


def best_effort_copy(name: str, value: Any, memo: dict[int, Any]) -> Any:
    """
    A copy of a context value for a task to work on, so the original is never
    changed in place. Never raises.

    1. ``copy.deepcopy(value, memo)``; the ``memo`` is shared across a task's
       variables, so two names holding one object still share it in the task.
    2. On any ``Exception``: the entries the failed attempt added to ``memo``
       are removed (a half-built object is never reused by a later variable)
       and the containers are rebuilt around the uncopyable object
       (``_rebuild``); only that object is shared, with a warning naming
       ``name``. The rebuilt copy is entered in ``memo``.
    """
    before = len(memo)
    try:
        return copy.deepcopy(value, memo)
    except Exception as error:
        for key in list(memo)[before:]:
            del memo[key]
        logger.debug(
            f"context variable {name!r} could not be deep-copied "
            f"({type(error).__name__}); rebuilding its containers"
        )
    rebuilt = _rebuild(name, value, {}, {})
    memo[id(value)] = rebuilt
    return rebuilt


def _rebuild(name: str, value: Any, local: dict[int, Any], cycles: dict[int, Any]) -> Any:
    """
    The fallback copy of ``best_effort_copy``, applied recursively. ``local`` is
    the deep-copy memo of this rebuild; ``cycles`` maps ``id(container)`` to its
    new shell so a container that holds itself ends.

    1. ``copy.deepcopy(value, local)``; returned when it works (a copyable
       sibling of an uncopyable object is still deep-copied).
    2. A tuple is rebuilt from its rebuilt items (a named tuple stays one); a
       dict, list or set is shallow-copied and refilled with rebuilt items.
    3. Anything else is ``copy.copy``-ed; if that fails too it is shared, with
       a warning.
    """
    before = len(local)
    try:
        return copy.deepcopy(value, local)
    except Exception:
        for key in list(local)[before:]:
            del local[key]
    if id(value) in cycles:
        return cycles[id(value)]
    if isinstance(value, tuple):
        make = getattr(type(value), "_make", tuple)
        return make([_rebuild(name, item, local, cycles) for item in value])
    if isinstance(value, (dict, list, set)):
        try:
            shell = copy.copy(value)
        except Exception:
            shell = None
        if shell is not None:
            cycles[id(value)] = shell
            if isinstance(value, dict):
                for key, item in list(dict.items(shell)):
                    shell[key] = _rebuild(name, item, local, cycles)
            elif isinstance(value, list):
                shell[:] = [_rebuild(name, item, local, cycles) for item in shell]
            return shell
    try:
        return copy.copy(value)
    except Exception as error:
        logger.warning(
            f"context variable {name!r} could not be copied "
            f"({type(error).__name__}); the task works on the original"
        )
    return value


def check_text(value: Any, label: str) -> str:
    """
    Check one question, answer or response text and return it stripped.

    A non-``str`` raises ``TypeError``; text that is empty after ``.strip()``
    raises ``ValueError``. ``label`` names the value in the message.
    """
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}.")
    text = value.strip()
    if not text:
        raise ValueError(f"{label} must not be blank.")
    return text


def check_text_list(value: Any, label: str) -> tuple[str, ...]:
    """
    Check a list or tuple of texts and return them stripped, as a tuple.

    Anything else (a bare ``str`` included) raises ``TypeError``; the first bad
    item raises through ``check_text`` with its position in the label. An empty
    list is allowed: the caller decides what empty means.
    """
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple of str, got {type(value).__name__}.")
    return tuple(check_text(item, f"{label}[{i}]") for i, item in enumerate(value))


def resolve_statement_args(
    step: Step, resolved: dict[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    """
    Resolve one step's ``args``/``kwargs`` into a plain
    ``(positional, keyword)`` pair ready to splat into
    ``tool._args_kwargs_to_dict(*positional, **keyword)`` (or, for an eval
    step, to read ``positional[0]`` directly). Handles ``ast.Starred`` (``*expr`` unpack) and
    ``KWARGS_UNPACK_KEY`` (``**expr`` unpack).

    Substitutes every ``ast.expr`` value with its concrete value from
    ``resolved`` (identifier -> value) via ``evaluate_expr``, passing
    through any already-plain (non-``ast.expr``) value unchanged (e.g. the
    spliced-in builtin or method name string). Purely transient -- never
    persisted back onto the step.

    Assumes every dependency is already present in ``resolved``; does not
    itself check readiness. A missing identifier is not defensively guarded
    against here -- it surfaces as whatever ``evaluate_expr`` naturally
    raises.
    """

    def resolve_one(value: Any) -> Any:
        return evaluate_expr(value, resolved) if isinstance(value, ast.expr) else value

    positional: list[Any] = []
    for entry in step.args:
        if isinstance(entry, ast.Starred):
            positional.extend(resolve_one(entry.value))
        else:
            positional.append(resolve_one(entry))

    keyword: dict[str, Any] = {}
    step_kwargs = step.kwargs or {}
    for name, value in step_kwargs.items():
        if name == KWARGS_UNPACK_KEY:
            continue
        keyword[name] = resolve_one(value)

    if KWARGS_UNPACK_KEY in step_kwargs:
        unpacked = resolve_one(step_kwargs[KWARGS_UNPACK_KEY])
        overlap = set(unpacked) & set(keyword)
        if overlap:
            raise TypeError(
                f"got multiple values for keyword argument(s): {sorted(overlap)!r}"
            )
        keyword.update(unpacked)

    return positional, keyword


def check_call_bindings(
    statements: Sequence[Statement],
    tools: Mapping[str, AtomicInvokable],
) -> list[str]:
    """
    Dry bind: catch argument-shape mistakes at plan time. For each tool step
    whose ``tool`` is a registered tool id (eval, builtin and method steps are
    skipped), bind placeholder values through the tool's
    ``_args_kwargs_to_dict`` and report a ``TypeError`` (too many positionals,
    unknown keyword, duplicate argument) as an issue.

    A step with a ``*`` unpack or a ``**`` unpack is skipped (arity unknown).
    No values are evaluated and nothing is dispatched. A missing required
    argument is not reported (binding does not check it); it still surfaces
    at invoke time. Returns ``[]`` when every checked call binds.
    """
    issues: list[str] = []
    for statement in statements:
        for step in statement.steps:
            if step.kind != "tool" or step.tool not in tools:
                continue
            if KWARGS_UNPACK_KEY in step.kwargs or any(
                isinstance(arg, ast.Starred) for arg in step.args
            ):
                continue
            try:
                # framework-internal: the same positional/keyword binding as AtomicInvokable.__call__
                tools[step.tool]._args_kwargs_to_dict(
                    *([None] * len(step.args)), **{key: None for key in step.kwargs}
                )
            except TypeError as e:
                label = (
                    f"sub-step `{step_source(statement, step)}`"
                    if step.name is not None
                    else statement.target or "(unassigned)"
                )
                issues.append(
                    f"statement producing {label} calls {step.tool!r} with arguments "
                    f"that do not fit its signature: {e}"
                )
    return issues
