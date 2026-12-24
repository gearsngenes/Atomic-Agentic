from __future__ import annotations

import builtins
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pprint import pformat
from typing import TYPE_CHECKING, Any

from ..constants.agents import FRAME_SUBJECTS
from ..constants.prompts import (
    CODEACT_SANDBOX_PREAMBLE,
    CONTEXT_PREAMBLE,
    SANDBOX_BUILTIN_EXTRA,
    SANDBOX_BUILTINS,
    SANDBOX_DEFINED_CLASSES,
    SANDBOX_EXCEPTION_ARGS,
    SANDBOX_EXCEPTIONS,
    SANDBOX_FILE_OBJECTS,
    SANDBOX_IMPORTS,
    SANDBOX_KIND_LINE,
    SANDBOX_NAMES_LINE,
    SANDBOX_NO_BUILTINS,
    SANDBOX_NO_TOOLS,
    SANDBOX_NO_TYPES,
    SANDBOX_OTHER_VALUES,
    SANDBOX_PREAMBLE,
    SANDBOX_TOOLS,
    SANDBOX_TYPES,
    SANDBOX_TYPES_READ_ONLY,
    SANDBOX_USER_TYPES,
    TOOLS_PREAMBLE,
)
from ..constants.sandbox import FILE_TYPES
from ..models.agents.context import ContextVariable
from ..models.agents.sandbox import TypeMembers
from ..models.agents.thoughts import QAThought

if TYPE_CHECKING:
    from ..agents.sandbox import Sandbox
    from ..invokables.atomic_invokable import AtomicInvokable

__all__ = [
    "stringify_value",
    "elide_markers",
    "frame_content",
    "render_context_entries",
    "render_task_block",
    "render_qa_thoughts",
    "render_tools",
    "render_sandbox",
]

_FRAME_MARKER = re.compile(
    r"==== (?:" + "|".join(re.escape(s) for s in FRAME_SUBJECTS) + r") \[(?:START|END)\] ===="
)


def stringify_value(
    value: Any,
    *,
    mode: str,
    limit: int | None = None,
) -> str:
    """Render ``value`` as LLM-facing text, then apply ``limit``.

    1. Format by ``mode`` (one of ``RENDER_MODES``; anything else raises
       ``ValueError``): ``s`` ``str``, ``r`` ``repr``, ``a`` ``ascii``,
       ``j`` ``json.dumps(indent=2, ensure_ascii=False)`` with ``repr`` for
       any sub-value JSON cannot encode (and for the whole value when JSON
       fails outright, e.g. a circular reference or non-basic dict keys -- a
       deliberate exception to "natural exceptions", since a context value is
       unrestricted and a presentation failure must not kill the LLM call),
       ``p`` ``pformat(indent=2, sort_dicts=False)``.
    2. Limit: ``None`` leaves the text; ``0`` gives ``"value hidden"``; a
       longer text is cut and the truncation marker appended.

    Already-rendered text is limited by passing it with ``mode="s"``. A context
    entry never passes ``0`` here: ``render_context_entries`` replaces the whole
    value row instead.
    """
    if mode == "s":
        text = str(value)
    elif mode == "r":
        text = repr(value)
    elif mode == "a":
        text = ascii(value)
    elif mode == "j":
        try:
            text = json.dumps(value, indent=2, ensure_ascii=False, default=repr)
        except (TypeError, ValueError):
            text = repr(value)
    elif mode == "p":
        text = pformat(value, indent=2, sort_dicts=False)
    else:
        raise ValueError(f"stringify_value: unknown mode {mode!r}.")

    if limit is None:
        return text
    if limit == 0:
        return "value hidden"
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...[truncated: {limit:,} of {len(text):,} chars shown]"


def elide_markers(text: str) -> str:
    """Replace every framing marker of a listed subject with ``[marker elided]``.

    1. ``return _FRAME_MARKER.sub("[marker elided]", text)``

    Structural protection only, and only for ``FRAME_SUBJECTS``: a marker with an
    unlisted subject, or a variant with different spacing or case, passes through
    untouched.
    """
    return _FRAME_MARKER.sub("[marker elided]", text)


def frame_content(body: str, subject: str) -> str:
    """Wrap ``body`` in a labeled frame.

    1. ``body = elide_markers(body)`` (forged markers of any listed subject)
    2. Return ``==== {subject} [START] ====``, the body and
       ``==== {subject} [END] ====``, each on its own line.

    ``subject`` must be one of ``FRAME_SUBJECTS`` (a frame whose subject is not
    listed would not have its forged markers elided). No runtime guard: every
    call site's forged-marker behavior is covered by tests. Pure wrap: no
    truncation or formatting. An empty body yields the two markers with an empty
    line between them. The caller decides whether to call it at all.
    """
    return f"==== {subject} [START] ====\n{elide_markers(body)}\n==== {subject} [END] ===="


def render_context_entries(
    context: Mapping[str, ContextVariable],
    *,
    limit: int | None,
) -> str:
    """Render ``context`` as ``---``-separated labeled entries, or ``""``.

    1. An empty mapping renders nothing.
    2. Order: readonly first, then writable; described before undescribed
       within each group; insertion order within a group (stable sort).
    3. Each entry is labeled lines -- ``name``, ``type``, ``readonly: yes``
       (only when readonly), ``description`` (only when present, collapsed to
       one line), then ``value:`` and the value text. The value comes from
       ``stringify_value`` with the variable's own ``render_mode`` and the
       effective limit -- the smaller of ``limit`` and the variable's own
       ``preview_limit`` (``None`` is unlimited). An effective limit of ``0``
       replaces the value row with ``value hidden``. A multi-line value is
       fenced with backticks longer than any backtick run inside it.
       Description and value are marker-elided.

    Pure function of its arguments: the same input renders byte-identically.
    """
    if not context:
        return ""

    ordered = sorted(
        context.values(), key=lambda v: (not v.readonly, v.description is None)
    )
    entries: list[str] = []
    for variable in ordered:
        lines = [f"name: {variable.name}", f"type: {variable.type}"]
        if variable.readonly:
            lines.append("readonly: yes")
        if variable.description is not None:
            one_line = " ".join(variable.description.split())
            lines.append(f"description: {elide_markers(one_line)}")

        caps = [c for c in (limit, variable.preview_limit) if c is not None]
        effective = min(caps, default=None)
        if effective == 0:
            lines.append("value hidden")
            entries.append("\n".join(lines))
            continue

        lines.append("value:")
        text = elide_markers(
            stringify_value(variable.value, mode=variable.render_mode, limit=effective)
        )
        if "\n" in text or "\r" in text:
            longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
            fence = "`" * max(3, longest + 1)
            text = f"{fence}\n{text}\n{fence}"
        lines.append(text)
        entries.append("\n".join(lines))

    return "---\n" + "\n---\n".join(entries) + "\n---"


def render_task_block(prompt: str, entries_text: str, preamble: str = CONTEXT_PREAMBLE) -> str:
    """Wrap ``prompt`` in the task frame and put the context frame before it.

    The task frame is always present. The context frame (preamble and entries)
    is present only when ``entries_text`` is non-empty (``preamble`` opens it; a
    tool agent passes its own). ``frame_content`` elides
    forged markers in both bodies; the entries were already elided field by
    field in ``render_context_entries``, and elision is idempotent.
    """
    task = frame_content(prompt, "USER TASK PROMPT")
    if not entries_text:
        return task
    context = frame_content(f"{preamble}\n\n{entries_text}", "RUNTIME CONTEXT")
    return f"{context}\n\n{task}"


def render_qa_thoughts(thoughts: Sequence[QAThought]) -> str:
    """Render question-and-answer thoughts as the body of the THOUGHTS frame.

    Each thought is ``Q: <question>`` then ``A: <answer>`` on the next line,
    pairs joined by a ``---`` line (none before the first or after the last).
    Text passes through unchanged. Called only with a non-empty sequence; the
    caller frames it with ``frame_content(..., "THOUGHTS")``, which elides forged
    markers.
    """
    return "\n---\n".join(f"Q: {t.question}\nA: {t.answer}" for t in thoughts)


def _render_docstring_block(description: str) -> str:
    """
    ``description`` as a 4-space-indented triple-quoted block. A single-line
    description closes on the same line; a multi-line one continues indented
    (blank lines left bare) with the closing triple-quote on its own indented line.
    """
    lines = description.splitlines() or [""]
    if len(lines) == 1:
        return f'    """{lines[0]}"""'

    continuation = "\n".join(f"    {line}" if line.strip() else line for line in lines[1:])
    return f'    """{lines[0]}\n{continuation}\n    """'


def render_tools(tools: Iterable[AtomicInvokable]) -> str:
    """
    Every tool for prompt injection, one block per tool (its ``signature``
    line plus an indented triple-quoted description), joined by a ``---``
    line; no tools renders ``""``. Every name is bare, never dotted.
    """
    return "\n---\n".join(
        f"{tool.signature}\n{_render_docstring_block(tool.description)}" for tool in tools
    )


def _render_type_blocks(
    rows: Iterable[tuple[str, TypeMembers]], kinds: tuple[str, ...] = ("accessors", "mutators", "attributes"),
) -> str:
    """One block per ``(label, members)`` row: the label, then a line per non-empty kind
    (methods written ``name()``, attributes bare), names sorted."""
    blocks = []
    for label, members in rows:
        lines = [label]
        for kind in kinds:
            names = sorted(getattr(members, kind))
            if names:
                shown = names if kind == "attributes" else [f"{name}()" for name in names]
                lines.append(SANDBOX_KIND_LINE.format(kind=kind, names=", ".join(shown)))
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _builtin_type_rows(sandbox: Sandbox) -> list[tuple[str, TypeMembers]]:
    """The rows of the builtin-type section (the level's tables; ``allow`` additions are
    listed apart), never an exception class or ``property``; rows with equal members share one block."""
    groups: list[tuple[list[type], TypeMembers]] = []
    for owner, members in sandbox.members.items():
        if owner is property or issubclass(owner, BaseException):
            continue
        for group_types, group_members in groups:
            if group_members == members:
                group_types.append(owner)
                break
        else:
            groups.append(([owner], members))
    return [
        (
            SANDBOX_FILE_OBJECTS if tuple(types) == FILE_TYPES else ", ".join(t.__name__ for t in types),
            members,
        )
        for types, members in groups
    ]


def _names_text(owner: type | None, names: Iterable[str]) -> str:
    """``names`` sorted, a method written ``name()`` (judged on ``owner``), an attribute bare."""
    return ", ".join(
        f"{name}()" if owner is not None and callable(getattr(owner, name, None)) else name
        for name in sorted(names)
    )


def _render_imports(sandbox: Sandbox) -> str:
    """The statements that make the registered imports: ``import`` lines, then one ``from`` line per exact module."""
    plain = sorted(b.clause.statement for b in sandbox.imports.values() if b.clause.target is None)
    grouped: dict[str, list[str]] = {}
    for bound in sandbox.imports.values():
        clause = bound.clause
        if clause.target is not None:
            grouped.setdefault(clause.module, []).append(
                clause.target + (f" as {clause.alias}" if clause.alias else "")
            )
    return "\n".join(plain + [f"from {module} import {', '.join(sorted(names))}" for module, names in sorted(grouped.items())])


def render_sandbox(sandbox: Sandbox) -> str:
    """
    The body of the ``PYTHON SANDBOX`` frame for ``sandbox``; ``Sandbox.render`` calls it.

    1. The opening preamble (CodeAct's or the statement family's, by the sandbox's flag).
    2. ``# BUILTINS``: the functions and types, then the exception classes on their own
       list; ``SANDBOX_NO_BUILTINS`` when there are none.
    3. ``# TOOLS``: the registered tools, or ``SANDBOX_NO_TOOLS``.
    4. ``# IMPORTS``, only when ``add_import`` added something: the import statements.
    5. ``# BUILTIN-TYPE METHODS``: accessor and mutator lines per builtin type (equal rows
       share a block); no exception or ``property`` rows; ``SANDBOX_NO_TYPES`` when the
       member level is ``none``. Names ``allow`` added to a builtin type follow, one line each.
    6. ``# USER-DEFINED TYPES``, only when ``allow`` declared a custom type or the unknown-type
       box: one ``names`` line each (the declared accept list, or the type's public names).
    7. ``# DEFINED CLASSES``, only when ``define`` added something: each class's
       source (or stub), in name order.
    8. The parts joined by a blank line. Pure text; the caller frames it.
    """
    preamble = CODEACT_SANDBOX_PREAMBLE if sandbox.is_codeact else SANDBOX_PREAMBLE

    exceptions = sorted(
        n for n in sandbox.builtins
        if isinstance(getattr(builtins, n, None), type) and issubclass(getattr(builtins, n), BaseException)
    )
    plain = sorted(n for n in sandbox.builtins if n not in exceptions)
    if plain or exceptions:
        builtins_part = SANDBOX_BUILTINS.format(names=", ".join(plain))
        if exceptions:
            note = SANDBOX_EXCEPTION_ARGS if BaseException in sandbox.attr_table else ""
            builtins_part += "\n" + SANDBOX_EXCEPTIONS.format(note=note, names=", ".join(exceptions))
    else:
        builtins_part = SANDBOX_NO_BUILTINS

    tools_text = render_tools(sandbox.values())
    if tools_text:
        tools_part = SANDBOX_TOOLS.format(preamble=TOOLS_PREAMBLE, tools=tools_text)
    else:
        tools_part = SANDBOX_NO_TOOLS

    rows = _builtin_type_rows(sandbox)
    if rows:
        template = SANDBOX_TYPES_READ_ONLY if sandbox.member_level == "read_only" else SANDBOX_TYPES
        types_part = template.format(blocks=_render_type_blocks(rows))
    else:
        types_part = SANDBOX_NO_TYPES

    extras = [
        SANDBOX_BUILTIN_EXTRA.format(type=owner.__name__, names=_names_text(owner, access.known))
        for owner, access in sandbox.user_access.items()
        if owner is not None and owner.__module__ == "builtins"
    ]
    if extras:
        types_part += "\n" + "\n".join(extras)

    parts = [preamble, builtins_part, tools_part]
    if sandbox.imports:
        parts.append(SANDBOX_IMPORTS.format(lines=_render_imports(sandbox)))
    parts.append(types_part)
    user_blocks = [
        f"{owner.__qualname__}\n" + SANDBOX_NAMES_LINE.format(names=_names_text(owner, access.known))
        for owner, access in sandbox.user_access.items()
        if owner is not None and owner.__module__ != "builtins"
    ]
    if None in sandbox.user_access:
        user_blocks.append(
            f"{SANDBOX_OTHER_VALUES}\n"
            + SANDBOX_NAMES_LINE.format(names=_names_text(None, sandbox.user_access[None].known))
        )
    if user_blocks:
        parts.append(SANDBOX_USER_TYPES.format(blocks="\n".join(user_blocks)))
    if sandbox.defined:
        parts.append(SANDBOX_DEFINED_CLASSES.format(
            blocks="\n\n".join(record.source for record in sandbox.defined.values()),
        ))
    return "\n\n".join(parts)
