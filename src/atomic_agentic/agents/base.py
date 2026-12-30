from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Set as AbstractSet
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
)
from dataclasses import replace
from uuid import uuid4
import logging

from ..invokables.atomic_invokable import AtomicInvokable
from ..models.parameters import Param
from ..llm.base import LLMEngine
from ..models.results import AgentResult
from ..adapters import to_tool
from ..invokables.prompt_template import PromptTemplate
from ..models.agents.records import AgentRecord, LLMRecord
from ..models.agents.context import ContextVariable, WorkingVariable
from ..models.agents.tasks import AgentTask
from ..models.agents.conversations import Conversation

from ..constants.agents import (
    DEFAULT_CONVERSATION_NAME,
    SCRIPT_RESULT_NAME,
    TASK_RESULT_PREFIX,
)
from ..constants.prompts import (
    CONTEXT_PREAMBLE,
    DEFAULT_PRE_INVOKE,
    EARLIER_WORK_FRAME_NAME,
    EMPTY_MESSAGE,
    SUMMARY_FRAME_NAME,
    SUMMARY_REQUEST,
)
from ..utils.binding import Binding, normalize_binding, slice_response
from ..utils.core import best_effort_copy, find_non_data, is_json_value, is_reserved_name, normalize_name_key, validate_name
from ..utils.parameters import (
    insert_by_category,
    build_parameter_reports,
    apply_parameter_reports,
)
from ..utils.rendering import (
    frame_content,
    render_context_entries,
    render_task_block,
    stringify_value,
)

logger = logging.getLogger(__name__)


# ───────────────────────────────────────────────────────────────────────────────
# Agent
# ───────────────────────────────────────────────────────────────────────────────
class Agent(AtomicInvokable, ABC):
    """
    Abstract base for schema-driven LLM agents.

    ``Agent`` owns the full invocation lifecycle shell as a sequence of
    named, public steps (``create_task``, ``summarize``, ``pre_process``,
    ``post_process``, ``record``) so a caller can assemble their own
    lifecycle by hand, but delegates the actual LLM work to the ``think``/
    ``act`` hooks (``think`` is an overridable no-op, ``act`` is abstract)
    that concrete subclasses implement. A family varies ``create_task`` only through the
    ``_TASK_CLS`` class attribute and the ``_seed_task`` hook --
    ``create_task`` itself is never overridden.

    Lifecycle
    ---------
    ``invoke``/``async_invoke`` are the inherited ``AtomicInvokable``
    templates. ``_invoke_impl`` runs the public steps (recipe below) and
    returns the result payload; each step can also be called by hand to
    assemble a custom lifecycle. Nothing is stored when ``record_enabled`` is
    false.

        task = self.create_task(inputs)
        task = self.summarize(task)
        task = self.pre_process(task)
        while not task.complete:
            task = self.think(task)
            task = self.act(task)
        payload = self.post_process(task)
        self.record(task)
        return payload

    Schema composition
    -------------------
    The agent's parameter schema is composed at construction time from these
    flat sources:

    - All ``pre_invoke`` parameters (``pre_invoke`` is always present; it
      defaults to the identity template ``"{prompt}"``, which contributes the
      single ``prompt`` parameter).
    - Post-only parameters not filled by a ``response_to_post`` destination
      (those leave the public signature unless pre_invoke or a parameter
      source also declares them), preserving their original declared kind (no
      forced ``KEYWORD_ONLY`` coercion).
    - The parameter sources ``_extra_parameter_sources()`` returns, in list
      order (e.g. ``BasicAgent`` returns its instructions, so their
      placeholders become agent inputs).

    The sources are reconciled together via one N-way compatibility report
    (``utils.parameters.build_parameter_reports``) rather than a pairwise
    fold: a name with no shared compatible type, or an incompatible kind,
    across the sources that declare it raises ``ValueError``; a
    compatible-but-not-identical overlap warns once per construction call,
    grouped across every such name — not one warning per name. The
    highest-priority declaring source (``pre_invoke`` > ``post_invoke`` >
    parameter sources in order) supplies ``kind``/``default``/``description``
    together; the constructed ``type`` is the full witness set of compatible
    type tokens, not just the winning source's own declared type. An
    identical overlap is silent. Grafting uses ``insert_by_category`` so every
    new parameter lands at the position that preserves a valid Python-style
    signature ordering, regardless of its declared kind.

    Binding routes
    --------------
    Two construction knobs say where values flow; context never feeds
    pre/post.

    - ``response_to_post``: a ``str`` (whole response), a collection of ``str``
      (those keys of a mapping response), or a ``{selector: name}`` dict. It
      fills ``post_invoke`` parameters (every destination must be one);
      nothing reaches the post stage by default.
    - ``context_map``: ``None``, a collection of names (each maps to itself)
      or a ``{source: destination}`` dict; assignable after construction.
      At ``create_task`` -- after input filtering, before ``pre_invoke`` --
      each present input that is a source replaces a writable context
      variable, skips a readonly one, or creates an absent one (no
      description, render mode ``"s"``). ``BasicAgent`` also writes the
      mapped keys of a collection response when its `act` produces it, the same
      way; the tool agents' bound names are written by their own loops.
      Only the mapped destinations persist: see ``record``. The map is never
      checked against the agent's parameters or schema.

    ``post_invoke=None`` means no post stage. Either stage may be a ``str``
    (a ``PromptTemplate``), a callable, or any ``AtomicInvokable``, agents
    included (recursion is allowed and unguarded).

    Variadics
    ---------
    At most one ``*args`` parameter and one ``**kwargs`` parameter across
    ``pre_invoke``, ``post_invoke`` and the parameter sources (any source may
    own either); a second of a kind raises ``ValueError``. The owner of
    ``**kwargs`` makes the agent's signature accept undeclared keywords and
    receives every input it does not name itself (including keys other slots
    declare); ``context_map`` can name a key of that payload. The ``*args``
    owner receives its explicit list or tuple payload under its own name.

    ``record_enabled`` / ``records_window``
    ----------------------------------------
    Two fully independent axes. ``record_enabled`` (write): ``True``
    persists the completed turn; ``False`` stores nothing, regardless of
    ``records_window``. ``records_window`` (read): ``0`` means no prior
    turns are read this call; ``N`` means the last ``N``; ``None`` means
    full history -- independent of ``record_enabled``.

        record_enabled=True,  records_window=None  -- read all, persist (default)
        record_enabled=False, records_window=0     -- read nothing, persist nothing
        record_enabled=False, records_window=None  -- read all, persist nothing (judge/probe)
        record_enabled=True,  records_window=0     -- read nothing, persist anyway

    ``read_summaries`` (default ``True``) is a third, read-side flag: when a
    record in the window carries a ``summary``, the latest such record starts
    the history (kept), and its summary stands in for every turn before it.
    ``False`` renders the plain window.

    ``summary_instructions`` (default ``None``) makes the agent write summaries:
    a slot (a ``str`` becomes a template; its parameters join the signature)
    fixed at construction. When the window is full and holds no summary, the
    agent's own engine summarizes it under those instructions and the reply is
    stored on the call's record. While it is set, ``records_window`` must be an
    int >= 2 and ``record_enabled`` must stay ``True``.

    Conversation storage
    --------------------
    History is stored per-conversation in ``self._conversations: dict[str,
    Conversation]``, seeded with a single empty ``"default"`` conversation
    at construction. Exactly one conversation is "active" at a time
    (``self._active_conversation``); an invocation always reads
    from and (when it commits) writes to whichever conversation is active at
    call time -- always its own current tail, never an arbitrary earlier
    record. Retargeting to an earlier point requires an explicit
    ``import_conversation`` (of a ``Conversation.slice``) or
    ``switch_conversation`` call before invoking (``get_conversation``/
    ``remove_conversation`` round out the rest of the explicit
    conversation-management API; a named conversation is built as
    ``Conversation(...)`` and registered with ``import_conversation``; records
    are looked up with ``agent.get_conversation().get_record(...)``).
    Context mutation goes through the conversation itself
    (``agent.get_conversation(name).remember(...)``).
    There is no implicit forking: two invocations racing to extend the same
    tail both append to their bound conversation in commit order
    (``Conversation.commit`` serializes the commits), each with ``prev`` set
    to the record it read.

    A conversation may be shared: ``import_conversation`` registers the same
    object under a key, so several agents (of any type) can read and extend
    one history and context. Each reader renders the records with its own
    ``render_turn``. The registry itself (which keys exist, which is active)
    is per-agent and unsynchronized: mutating it concurrently with an
    in-flight call is the caller's concern (``Conversation.commit`` is the one
    synchronized step).

    Context and recording
    ---------------------
    Context changes made during a call (the ``context_map`` destinations) are written back to the conversation by
    ``record`` -- the same ``commit`` that appends the turn. So with
    ``record_enabled`` False neither happens: such an agent (a judge or probe)
    never changes a conversation, and its bound values reach only the result,
    the post stage and the call's own rendering.
    """

    # ------------------------------------------------------------------ #
    # Class-level configuration
    # ------------------------------------------------------------------ #
    result_cls: ClassVar[type[AgentResult]] = AgentResult
    _CONTEXT_PREAMBLE: ClassVar[str] = CONTEXT_PREAMBLE

    # The only per-family variation ``create_task`` consults: which task
    # class to build. Further per-family seeding goes through ``_seed_task``.
    _TASK_CLS: type[AgentTask] = AgentTask

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        name: str,
        description: str,
        llm_engine: LLMEngine,
        pre_invoke: str | Callable[..., Any] | AtomicInvokable = DEFAULT_PRE_INVOKE,
        post_invoke: Optional[str | Callable[..., Any] | AtomicInvokable] = None,
        context_map: Iterable[str] | Mapping[Any, str] | None = None,
        response_to_post: str | Iterable[str] | Mapping[Any, str] = (),
        record_enabled: bool = True,
        records_window: Optional[int] = None,
        read_summaries: bool = True,
        summary_instructions: str | Callable[..., Any] | AtomicInvokable | None = None,
    ) -> None:
        # Set before the window and recording setters and before the parameter sources are read.
        self._summary_instructions: Optional[AtomicInvokable] = (
            None if summary_instructions is None
            else self._slot(
                summary_instructions,
                f"{name}_summary_instructions",
                f"Summary instructions of agent {name}",
            )
        )

        # ── Pre and post stages ──────────────────────────────────────────────
        # A str becomes a PromptTemplate, a callable a Tool, an invokable (a
        # sub-agent included) is used as is; anything else raises from to_tool.
        pre_tool = self._slot(
            pre_invoke,
            f"{name}_pre_invoke",
            f"The tool that preprocesses inputs into a string for Agent {name}",
        )
        post_tool = (
            None if post_invoke is None
            else self._slot(
                post_invoke,
                f"{name}_post_invoke",
                f"The tool that postprocesses outputs of Agent {name}",
            )
        )

        # ── Parameter sources ────────────────────────────────────────────────
        # Called once; subclasses have already set their instructions attributes.
        sources = self._extra_parameter_sources()

        # ── Variadics ─────────────────────────────────────────────────────────────
        # At most one *args owner and one **kwargs owner (the latter receives
        # every undeclared input).
        checked = [
            (pre_tool, "pre_invoke"),
            (post_tool, "post_invoke"),
            *((src, src.name) for src in sources),
        ]
        owners: dict[str, tuple[str, str]] = {}
        for tool, label in checked:
            for p in () if tool is None else tool.parameters:
                if p.kind not in (Param.VAR_POSITIONAL, Param.VAR_KEYWORD):
                    continue
                if p.kind in owners:
                    shown = "*args" if p.kind == Param.VAR_POSITIONAL else "**kwargs"
                    raise ValueError(
                        f"Agent.{label} parameter {p.name!r} is a {shown} parameter, "
                        f"but Agent.{owners[p.kind][0]} already declares "
                        f"{owners[p.kind][1]!r}; an agent accepts at most one of each. "
                        "Wrap one callable to drop it."
                    )
                owners[p.kind] = (label, p.name)

        # ── Bindings ─────────────────────────────────────────────────────────
        # A post parameter filled by response_to_post that no other source
        # declares is fed by the response alone, so it leaves the public
        # signature. One that pre_invoke or a source also declares stays in
        # the reconciliation below: when the response lacks its key, the
        # caller's value is what the post receives, so the declarations must be
        # compatible.
        post_params = list(post_tool.parameters) if post_tool is not None else []
        post_binding = self._normalize_binding(response_to_post, route="response_to_post")
        bound_post = (
            {post_binding} if isinstance(post_binding, str)
            else set(post_binding.values())
        )
        not_post = bound_post - {p.name for p in post_params}
        if not_post:
            raise ValueError(
                f"response_to_post destinations {sorted(not_post)} are not post_invoke "
                "parameters (or there is no post_invoke)."
            )
        pre_declared = list(pre_tool.parameters)
        source_params = [list(src.parameters) for src in sources]
        declared_elsewhere = {p.name for p in pre_declared} | {
            p.name for ps in source_params for p in ps
        }
        response_filled = bound_post - declared_elsewhere

        # ── Schema composition ───────────────────────────────────────────────
        # The sources are reconciled N-way (pre_invoke > post_invoke >
        # parameter sources in order), raising on the first genuine conflict and
        # warning once for compatible-but-not-identical names.
        post_only = [p for p in post_params if p.name not in response_filled]
        report_sources = [pre_declared, post_only, *source_params]
        labels = ["pre_invoke", "post_invoke", *(src.name for src in sources)]
        reports = build_parameter_reports(report_sources)
        constructed = apply_parameter_reports(
            reports, tuple(labels), stacklevel=4
        )
        agent_parameters = insert_by_category([], constructed)

        # Lifecycle components and the per-consumer name sets create_task slices by.
        self._pre_invoke: AtomicInvokable = pre_tool
        self._post_invoke: Optional[AtomicInvokable] = post_tool
        self._context_map: dict[Any, str] = self._normalize_context_map(context_map)
        self._response_to_post = post_binding  # str | dict[Any, str]; {} when unbound

        # Store Agent runtime configuration.
        self._llm_engine: LLMEngine = llm_engine
        self.record_enabled = record_enabled
        self.records_window = records_window
        self.read_summaries = read_summaries

        self._conversations: dict[str, Conversation] = {
            DEFAULT_CONVERSATION_NAME: self._new_conversation()
        }
        self._active_conversation: str = DEFAULT_CONVERSATION_NAME

        super().__init__(
            name=name,
            description=description,
            parameters=agent_parameters,
            return_type=(
                self._post_invoke.return_type if self._post_invoke is not None else ("Any",)
            ),
        )

    def _extra_parameter_sources(self) -> list[AtomicInvokable]:
        """Invokables whose declared parameters join this agent's signature,
        in priority order (an earlier one wins an overlap).

        Called once, from ``Agent.__init__``, so a subclass must set the
        attributes it reads before calling ``super().__init__()``. Subclasses
        extend the base list through ``super()``. The base has the summary
        instructions, when set.
        """
        return [] if self._summary_instructions is None else [self._summary_instructions]

    def _render_slots(self, task: AgentTask) -> None:
        """Render this agent's instructions into ``task`` fields.

        Called as the last step of ``pre_process``. A subclass with
        instructions overrides it (and its async twin), invoking each
        instructions invokable once per invoke. The base has none, so this is
        a no-op.
        """

    async def _async_render_slots(self, task: AgentTask) -> None:
        """Async twin of ``_render_slots``; the default is a no-op, so
        it runs inline. A subclass that overrides the sync hook must override
        this too (it awaits the instructions' ``async_invoke``)."""

    # ------------------------------------------------------------------ #
    # Agent lifecycle configuration and validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _slot(obj: Any, name: str, description: str) -> AtomicInvokable:
        """Coerce a prompt-slot argument: an invokable is used as is, a ``str``
        becomes a ``PromptTemplate``, anything else goes through ``to_tool``."""
        if isinstance(obj, AtomicInvokable):
            return obj
        if isinstance(obj, str):
            return PromptTemplate(template=obj, name=name, description=description)
        if obj is None:
            raise TypeError(f"{name!r} slot: expected a non-empty `component`.")
        return to_tool(obj, name=name, description=description)

    @staticmethod
    def _normalize_binding(value: Any, *, route: str) -> Binding:
        """Validate ``response_to_post`` and return its normalized form.

        1. ``None`` raises (pass an empty collection for no binding).
        2. The shape rules (str / iterable of names / mapping, empty,
           duplicates) are ``normalize_binding``'s; its ``TypeError``/``ValueError``
           propagate.
        3. Each destination must be a valid, non-keyword Python identifier,
           stored NFKC-normalized and never stripped, and must not start with
           ``TASK_RESULT_PREFIX``; two spellings of one destination are a
           duplicate.
        """
        if value is None:
            raise TypeError(
                f"{route} must not be None; pass an empty collection for no binding."
            )

        binding = normalize_binding(value, label=route)

        if binding == {}:
            return binding

        names = [binding] if isinstance(binding, str) else list(binding.values())
        checked: list[str] = []
        for n in names:
            checked.append(validate_name(n, f"{route} destination"))
            if is_reserved_name(checked[-1]):
                raise ValueError(
                    f"{route} destination {n!r} is reserved (a "
                    f"{TASK_RESULT_PREFIX!r} name)."
                )
        if len(set(checked)) != len(checked):  # two spellings of one name
            raise ValueError(f"{route} has duplicate destinations.")
        if isinstance(binding, str):
            return checked[0]
        return dict(zip(binding, checked))

    @staticmethod
    def _normalize_context_map(value: Any) -> dict[Any, str]:
        """Validate and normalize ``context_map``; ``{}`` for ``None``.

        1. A ``Mapping`` is ``{source: destination}``; any other iterable
           except ``str``/``bytes`` is a collection of names (each maps to
           itself, sorted when unordered); anything else raises ``TypeError`` or ``ValueError``.
        2. Each destination is a valid, non-keyword identifier stored
           NFKC-normalized, not a ``task_result_i`` name and not ``__result__``.
        3. A ``str`` source is validated and stored the same way; any other
           hashable source (an index) is kept as written. Duplicate sources
           raise; duplicate destinations are valid (a later entry wins).
        4. Never compared with the agent's parameters or schema.
        """
        if value is None:
            return {}
        if isinstance(value, Mapping):
            pairs = list(value.items())
        elif isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
            names = list(value)
            if isinstance(value, AbstractSet) and all(isinstance(n, str) for n in names):
                names.sort()
            pairs = [(n, n) for n in names]
        else:
            raise TypeError(
                "context_map must be None, a collection of names, or a "
                f"{{source: destination}} mapping; got {type(value).__name__}."
            )
        normalized: dict[Any, str] = {}
        for source, destination in pairs:
            dest = validate_name(destination, "context_map destination")
            if isinstance(source, str):
                source = validate_name(source, "context_map source")
            hash(source)
            if is_reserved_name(dest) or dest == SCRIPT_RESULT_NAME:
                raise ValueError(
                    f"context_map destination {destination!r} is reserved "
                    f"(a {TASK_RESULT_PREFIX!r} name or {SCRIPT_RESULT_NAME!r})."
                )
            if source in normalized:
                raise ValueError(f"context_map has duplicate source {source!r}.")
            normalized[source] = dest
        return normalized

    # ------------------------------------------------------------------ #
    # Agent Properties
    # ------------------------------------------------------------------ #
    @property
    def llm_engine(self) -> LLMEngine:
        """LLMEngine used for this agent."""
        return self._llm_engine

    @llm_engine.setter
    def llm_engine(self, engine: LLMEngine) -> None:
        if not isinstance(engine, LLMEngine):
            raise TypeError("llm_engine must be an instance of LLMEngine.")
        self._llm_engine = engine

    @property
    def record_enabled(self) -> bool:
        """Whether this agent persists each invocation's completed turn.

        Write-only axis, independent of ``records_window`` (the read
        axis). ``True``: the completed turn is appended to the conversation
        the call was bound to. ``False``: a normal ``AgentResult`` is still
        returned, but nothing is stored in any conversation for that
        invocation -- regardless of ``records_window``. Context write-back
        (the ``context_map`` destinations) is part of the
        same commit, so it is skipped too.
        """
        return self._record_enabled

    @record_enabled.setter
    def record_enabled(self, value: bool) -> None:
        if type(value) is not bool:
            raise TypeError("record_enabled must be a bool.")
        if not value and self._summary_instructions is not None:
            raise ValueError(
                "record_enabled must stay True while summary_instructions is set "
                "(the summary is stored on the record)."
            )
        self._record_enabled = value

    @property
    def records_window(self) -> Optional[int]:
        """Number of stored turns to select per invocation. ``None`` means all."""
        return self._records_window

    @property
    def read_summaries(self) -> bool:
        """Whether this agent shows the latest summary in its window in place of the turns before it
        (``create_task`` reads it once per call)."""
        return self._read_summaries

    @read_summaries.setter
    def read_summaries(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("read_summaries must be a bool.")
        self._read_summaries = value

    @records_window.setter
    def records_window(self, value: Optional[int]) -> None:
        if value is not None and type(value) is not int:
            raise TypeError("records_window must be an int or None.")
        if value is not None and value < 0:
            raise ValueError("records_window must be >= 0.")
        if self._summary_instructions is not None and (value is None or value < 2):
            raise ValueError(
                "records_window must be an int >= 2 while summary_instructions is set "
                "(the window is what gets summarized)."
            )
        self._records_window = value

    @property
    def active_conversation(self) -> str:
        """Key of the currently active conversation."""
        return self._active_conversation

    @property
    def conversation_names(self) -> list[str]:
        """Snapshot list of every existing conversation key."""
        return list(self._conversations.keys())

    @property
    def pre_invoke(self) -> AtomicInvokable:
        """Invokable that converts the input mapping into the prompt string.
        Never ``None``; the default is the identity template ``"{prompt}"``."""
        return self._pre_invoke

    @property
    def post_invoke(self) -> Optional[AtomicInvokable]:
        """Invokable that converts the response into the final output, or ``None``
        when there is no post stage (the response is returned as-is)."""
        return self._post_invoke

    @property
    def context_map(self) -> dict[Any, str]:
        """Normalized ``{source: destination}`` map (a copy); ``{}`` when empty."""
        return dict(self._context_map)

    @context_map.setter
    def context_map(self, value: Iterable[str] | Mapping[Any, str] | None) -> None:
        """Validate like the constructor and replace the map. A running call
        keeps the snapshot it took at ``create_task``."""
        self._context_map = self._normalize_context_map(value)

    @property
    def response_to_post(self) -> str | dict[Any, str]:
        """Normalized response -> ``post_invoke`` binding (a name, or ``{selector: name}``; ``{}`` when unbound)."""
        spec = self._response_to_post
        return dict(spec) if isinstance(spec, dict) else spec

    # ------------------------------------------------------------------ #
    # Agent Helpers
    # ------------------------------------------------------------------ #
    def render_turn(
        self,
        turn: AgentRecord,
        *,
        response_preview_limit: Optional[int] = None,
        prompt_preview_limit: Optional[int] = None,
        render_mode: str = "s",
        **kwargs: Any,
    ) -> List[Dict[str, str]]:
        """Render one canonical ``AgentRecord`` into LLM-facing messages.

        The assistant content is always ``turn.generated_response`` — the
        LLM's own raw output, never ``post_invoke``'s transformed result
        (not retained on the record at all). ``turn.user_prompt`` is the user
        message content — already a fully-resolved string, not a template.
        Each is cut by its limit (``None`` truncates nothing, ``0`` hides the
        text); ``summarize`` passes the bound conversation's limits and
        ``render_mode`` (how the response is formatted; the prompt is always a
        plain string), so called directly with no arguments nothing is
        truncated and the response is rendered with ``str``.

        ``**kwargs`` is accepted and ignored at this level — base rendering
        has no family-specific use for it. A subclass override consumes
        whatever keys it needs (e.g. ``ToolAgent``'s required ``index``)
        and forwards ``**kwargs`` (limits included) through its own
        ``super().render_turn`` call if it still wants this base behavior too.

        A message whose text is blank (an empty prompt, an empty reply) is
        rendered as ``EMPTY_MESSAGE``: engines reject blank content, and the
        history must still alternate user and assistant.
        """
        if not isinstance(turn, AgentRecord):
            raise TypeError(
                f"render_turn expected AgentRecord, got {type(turn)!r}"
            )

        prompt = stringify_value(turn.user_prompt, mode="s", limit=prompt_preview_limit)
        reply = stringify_value(
            turn.generated_response, mode=render_mode, limit=response_preview_limit
        )
        return [
            {"role": "user", "content": prompt if prompt.strip() else EMPTY_MESSAGE},
            {"role": "assistant", "content": reply if reply.strip() else EMPTY_MESSAGE},
        ]

    # ------------------------------------------------------------------ #
    # Task-lifecycle steps
    # ------------------------------------------------------------------ #
    # Every step of invoke()/async_invoke() is a public method (see invoke's
    # docstring for the sequence). create_task is concrete and never
    # overridden; a family varies it only through _TASK_CLS and the
    # _seed_task hook. think ships as a
    # no-op; act stays hard-abstract -- every subclass's advance-by-one-round
    # execution logic genuinely differs.
    def create_task(self, inputs: Mapping[str, Any]) -> AgentTask:
        """Build this invocation's task from the filtered ``inputs``.

        Reads: the active conversation (name and records), ``records_window``,
        ``inputs``. Writes (onto the new
        task): ``conversation`` (the active name, snapshotted here so a later
        ``switch_conversation`` cannot retarget this call), ``turns`` (a
        pinned copy of the window: ``records_window == 0`` -> ``[]``,
        ``None`` -> all, ``N`` -> the last ``N``), ``inputs`` (the same full
        mapping, untouched), ``context`` (``WorkingVariable``s of the bound
        conversation's context, each value a ``best_effort_copy``, built by
        ``_seed_context`` -- the seed point; a later ``remember()`` is not
        visible to the task), ``context_map`` (the call's snapshot),
        ``run_id`` (minted only when ``record_enabled``). Right after the task is built (before ``_seed_task``
        and ``pre_process``) ``_seed_context`` writes
        the mapped inputs into ``task.context``: a created variable
        persists only if it is a ``context_map`` destination (``record`` decides).
        ``BasicAgent.act`` writes the mapped response keys the same way
        (create or replace); any other writer must go through ``_write_context``.

        ``inputs`` is the one view: every slot (``pre_invoke``, the
        instructions, ``post_invoke``) is invoked over it and filters out its
        own names; the post stage also gets the ``response_to_post`` pieces
        overlaid.

        The task class comes from ``_TASK_CLS``; ``_seed_task`` then does any
        family-specific seeding. Not overridden by subclasses. Pure
        computation, no I/O.
        """
        active_key = self._active_conversation
        conversation = self._conversations[active_key]
        history = conversation.records
        window = self._records_window
        if window == 0:
            turns: list[AgentRecord] = []
        elif window is None:
            turns = list(history)
        else:
            turns = history[-window:]

        # the latest summary in the window (any agent's); ``summarize`` decides what to show
        summary = None
        if self._read_summaries:
            summary = next((t.summary for t in reversed(turns) if t.summary is not None), None)

        task = self._TASK_CLS(
            turns=turns,
            summary=summary,
            inputs=inputs,
            conversation=active_key,
            context={},
            context_map=dict(self._context_map),
            run_id=uuid4().hex if self._record_enabled else None,
        )
        memo = self._seed_context(task, conversation.context)
        self._seed_task(task, memo)
        return task

    def _seed_context(
        self, task: AgentTask, context: Mapping[str, ContextVariable]
    ) -> dict[int, Any]:
        """Build ``task.context``, once per call, and return the copy memo.

        1. Every variable of the conversation's ``context`` becomes a
           ``WorkingVariable`` in ``task.context`` (the task's working context
           holds any value; ``record`` saves only data back).
        2. ``task.context_map`` contributes each ``str`` source present in
           ``task.inputs`` (a defaulted one counts, since ``filter_inputs``
           already injected it), else in the ``**kwargs`` payload, under its
           destination; an absent source is skipped and a later entry wins a
           shared destination.
        3. One ``_write_context`` with ``create=True``: a writable variable is
           replaced, a readonly one skipped, an absent one created.
        4. Every value is replaced by ``best_effort_copy`` with one memo for the
           whole task (two names holding one object keep sharing it), so the
           task never works on an object the caller or a conversation holds;
           they change only through ``record`` after the task. The memo is
           returned for ``_seed_task``.
        """
        task.context.update(
            {name: WorkingVariable.from_variable(variable) for name, variable in context.items()}
        )
        kwargs_name = next(
            (p.name for p in self.parameters if p.kind == Param.VAR_KEYWORD), None
        )
        payload = task.inputs.get(kwargs_name, {})
        bound = {}
        for src, dest in task.context_map.items():
            if not isinstance(src, str):
                continue
            if src in task.inputs:
                bound[dest] = task.inputs[src]
            elif src in payload:
                bound[dest] = payload[src]
        self._write_context(task, bound, create=True)
        memo: dict[int, Any] = {}
        for name, variable in list(task.context.items()):
            task.context[name] = replace(variable, value=best_effort_copy(name, variable.value, memo))
        return memo

    def _seed_task(self, task: AgentTask, memo: dict[int, Any]) -> None:
        """Family-specific seeding of a freshly built task, in place.

        Called once by ``create_task`` after the context is copied; ``memo`` is
        that copy's memo (a family that copies more values uses it). Default:
        nothing to seed. ``ToolAgent`` seeds its ``task_result_i`` entries.
        """

    def summarize(self, task: AgentTask) -> AgentTask:
        """Write a summary if due, then render ``task.turns`` into ``task.historic_messages``.

        Reads ``task.turns`` and ``task.summary``; writes ``task.summary`` (when
        it generates one), ``task.llm_records`` and ``task.historic_messages``;
        returns ``task``.

        1. Generate, when ``summary_instructions`` is set, ``task.summary`` is
           empty, the window is full (``len(turns) == records_window``) and no
           turn carries a summary (the read switch does not matter): invoke the
           instructions over ``task.inputs`` (a non-``str`` result raises
           ``TypeError``); call the agent's own engine with a system message of
           that text and a user message: the window as plain ``role: text`` lines,
           one block per turn separated by ``---``, framed as EARLIER WORK, then
           ``SUMMARY_REQUEST`` (the base ``render_turn``, so no ``task_result`` labels);
           append the call's ``LLMRecord``; the reply is ``task.summary``.
           Failures propagate unwrapped.
        2. Shown turns: with reading on and ``task.summary`` set, the turns from
           the latest summary record on (that record included); none carries one
           when the summary was just generated, so none are shown. Otherwise all.
        3. The history opens with the recap pair (``SUMMARY_REQUEST`` and the
           framed summary, cut by the conversation's ``summary_preview_limit``)
           when a summary is shown, then each shown turn, rendered with its
           position in the whole window as ``index`` (so ``task_result_i``
           labels stay true). Each turn is limited by the conversation's
           ``prompt_preview_limit`` / ``response_preview_limit`` / ``render_mode``.
        """
        conv = self._conversations[task.conversation]
        turns = task.turns
        source = self._summary_instructions
        if (
            source is not None and task.summary is None and len(turns) == self._records_window
            and all(t.summary is None for t in turns)
        ):
            text = source.invoke(task.inputs).result
            if not isinstance(text, str):
                raise TypeError(
                    f"{self.full_name}: summary instructions ({source.name!r}) returned "
                    f"{type(text).__name__}; they must render to a str."
                )
            # the base render_turn on purpose: a ToolAgent's would add task_result labels
            rounds = "\n---\n".join(
                "\n".join(
                    f"{m['role']}: {m['content']}"
                    for m in Agent.render_turn(
                        self, t,
                        response_preview_limit=conv.response_preview_limit,
                        prompt_preview_limit=conv.prompt_preview_limit,
                        render_mode=conv.render_mode,
                    )
                )
                for t in turns
            )
            messages = [
                {"role": "system", "content": text},
                {"role": "user", "content": f"{frame_content(rounds, EARLIER_WORK_FRAME_NAME)}\n\n{SUMMARY_REQUEST}"},
            ]
            result = self._llm_engine.invoke({"messages": messages, "output_structure": None})
            task.llm_records.append(LLMRecord(messages=list(messages), llm_result=result))
            if not isinstance(result.result, str) or not result.result.strip():
                raise ValueError(f"{self.full_name}: the summary the engine returned is not a non-empty str.")
            task.summary = result.result

        shown = turns
        rendered: list[dict[str, str]] = []
        if self._read_summaries and task.summary is not None:
            anchor = next((i for i in range(len(turns) - 1, -1, -1) if turns[i].summary is not None), None)
            shown = [] if anchor is None else turns[anchor:]  # none: the summary was just generated
            rendered.append({"role": "user", "content": SUMMARY_REQUEST})
            rendered.append({"role": "assistant", "content": frame_content(
                stringify_value(task.summary, mode="s", limit=conv.summary_preview_limit),
                SUMMARY_FRAME_NAME,
            )})
        for i, turn in enumerate(shown, start=len(turns) - len(shown)):
            rendered.extend(
                self.render_turn(
                    turn,
                    index=i,
                    response_preview_limit=conv.response_preview_limit,
                    prompt_preview_limit=conv.prompt_preview_limit,
                    render_mode=conv.render_mode,
                )
            )
        task.historic_messages = rendered
        return task

    async def async_summarize(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``summarize``: the generation awaits the instructions' and the
        engine's ``async_invoke``; the rendering (pure computation) is ``summarize``'s,
        which skips generation because ``task.summary`` is then set."""
        conv = self._conversations[task.conversation]
        turns = task.turns
        source = self._summary_instructions
        if (
            source is not None and task.summary is None and len(turns) == self._records_window
            and all(t.summary is None for t in turns)
        ):
            text = (await source.async_invoke(task.inputs)).result
            if not isinstance(text, str):
                raise TypeError(
                    f"{self.full_name}: summary instructions ({source.name!r}) returned "
                    f"{type(text).__name__}; they must render to a str."
                )
            # the base render_turn on purpose: a ToolAgent's would add task_result labels
            rounds = "\n---\n".join(
                "\n".join(
                    f"{m['role']}: {m['content']}"
                    for m in Agent.render_turn(
                        self, t,
                        response_preview_limit=conv.response_preview_limit,
                        prompt_preview_limit=conv.prompt_preview_limit,
                        render_mode=conv.render_mode,
                    )
                )
                for t in turns
            )
            messages = [
                {"role": "system", "content": text},
                {"role": "user", "content": f"{frame_content(rounds, EARLIER_WORK_FRAME_NAME)}\n\n{SUMMARY_REQUEST}"},
            ]
            result = await self._llm_engine.async_invoke({"messages": messages, "output_structure": None})
            task.llm_records.append(LLMRecord(messages=list(messages), llm_result=result))
            if not isinstance(result.result, str) or not result.result.strip():
                raise ValueError(f"{self.full_name}: the summary the engine returned is not a non-empty str.")
            task.summary = result.result
        return self.summarize(task)

    def pre_process(self, task: AgentTask) -> AgentTask:
        """Produce the prompt, then render the instructions.

        1. Run ``pre_invoke`` over ``task.inputs``; always overwrites
           ``task.user_prompt``. A non-``str`` result raises ``TypeError``
           naming the stage; errors the stage raises propagate unchanged.
        2. Last step: ``_render_slots(task)`` renders the agent's
           instructions into the task's flat fields (a no-op without any).

        Returns ``task``.
        """
        logger.debug(f"Agent.{self.name}.pre_invoke preprocessing inputs")
        raw_prompt = self._pre_invoke.invoke(task.inputs).result
        if not isinstance(raw_prompt, str):
            raise TypeError(
                f"{self._pre_invoke.name!r} returned {type(raw_prompt).__name__}; "
                "the user prompt must be a string."
            )
        task.user_prompt = raw_prompt
        self._render_slots(task)
        return task

    async def async_pre_process(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``pre_process``; ends with
        ``_async_render_slots(task)``."""
        logger.debug(f"Agent.{self.name}.pre_invoke preprocessing inputs asynchronously")
        raw_prompt = (await self._pre_invoke.async_invoke(task.inputs)).result
        if not isinstance(raw_prompt, str):
            raise TypeError(
                f"{self._pre_invoke.name!r} returned {type(raw_prompt).__name__}; "
                "the user prompt must be a string."
            )
        task.user_prompt = raw_prompt
        await self._async_render_slots(task)
        return task

    def think(self, task: AgentTask) -> AgentTask:
        """Advance ``task``'s reasoning phase by one round.

        Concrete no-op passthrough — base ``Agent`` has no shared reasoning
        behavior. A family whose phase genuinely reasons before acting
        overrides it; every other family inherits this unchanged.
        """
        return task

    async def async_think(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``think``; the default is a no-op, so it runs inline.
        A family that overrides ``think`` must override this too."""
        return task

    @abstractmethod
    def act(self, task: AgentTask) -> AgentTask:
        """Advance ``task``'s execution phase by one round; may set
        ``task.complete``.

        The base lifecycle loop in ``invoke()``/``async_invoke()`` is
        ``task = think(task); task = act(task)``,
        repeated until ``task.complete``. Implementations must set
        ``task.generated_response`` and ``task.complete = True`` on the
        round that finishes the invocation. Hard-abstract — every concrete
        family performs genuine work here.
        """
        ...

    @abstractmethod
    async def async_act(self, task: AgentTask) -> AgentTask:
        """Async mirror of ``act``.

        Hard-abstract, no thread-offload default — every family that
        reaches this hook performs real work of its own, same rationale as
        ``act`` itself.
        """
        ...

    def render_task(
        self,
        task: AgentTask,
        *,
        additional_messages: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Build the exact send-payload message list for one LLM call.

        Concrete, class-independent pipeline shared by every phase and
        every family: system message, then historic turns, then this
        phase's own task messages. Family/phase-specific behavior lives
        entirely in ``_render_system_message`` and ``_render_task_messages``
        — this method never branches on a phase itself.

        ``additional_messages`` (``None`` treated as ``[]``) is appended
        directly onto whatever ``_render_task_messages`` returns.

        Pure computation, no I/O — the same method serves both the sync and
        async lifecycle paths; there is no ``_async_render_task``.
        """
        system = self._render_system_message(task)
        task_messages = self._render_task_messages(task)
        task_messages.extend(additional_messages or [])
        return system + task.historic_messages + task_messages

    @abstractmethod
    def _render_system_message(self, task: AgentTask) -> list[dict[str, str]]:
        """Return this call's system message: ``[]`` for none, otherwise a
        single ``{"role": "system", "content": ...}`` dict.

        Hard-abstract: the base has no prompt of its own. A pure function of
        the agent and the task. Reads fields the pre stage rendered; valid only
        after ``pre_process``.
        """
        ...

    @abstractmethod
    def _render_task_messages(self, task: AgentTask) -> list[dict[str, str]]:
        """Build this round's phase-specific task messages.

        Build-once contract (``additional_messages`` passed to ``render_task``
        extend the stored list, so they persist across retries within a phase;
        a family that has several phases, such as ``ThinkingAgent``, clears the
        list between them):

        1. If ``task.task_messages`` is already non-empty, this phase's
           messages are already built for this round — return it as-is
           (``render_task`` extends it with ``additional_messages`` next).
        2. Otherwise, build this phase's content from scratch and store it
           onto ``task.task_messages``.
        3. Return ``task.task_messages`` — the same list object now stored
           on the task, not a copy.

        Hard-abstract, no shared content — base ``Agent`` has no phase of
        its own to render generically. A family whose task message carries
        the prompt and context builds its text with ``_render_task_block``.
        """
        ...

    def _render_task_block(self, task: AgentTask) -> str:
        """Build the single user-message text for a context-aware task.

        The wrapped current prompt, preceded by a context block.
        Private and overridable; ``BasicAgent`` calls it from
        ``_render_task_messages``, and later passes reuse it for the other
        families.

        1. ``limit`` is the bound conversation's ``context_preview_limit``,
           read now (not cached), so an edit made before this render is seen.
           A removed conversation raises ``KeyError``, as in ``summarize``
           (known hazard).
        2. ``render_context_entries`` over ``task.context`` (the call's working
           copy, never a first-round snapshot) with this family's name prefix.
        3. ``render_task_block`` wraps ``task.user_prompt`` and puts the
           context block (opened by ``_CONTEXT_PREAMBLE``) before it.

        Never modifies ``task.user_prompt`` or ``task.context``. The prompt is
        always wrapped; the context block appears only when ``task.context`` is
        non-empty (a variable with a hidden value still counts); the prompt is
        never truncated. A pure function of the task and the conversation's
        limit.
        """
        limit = self._conversations[task.conversation].context_preview_limit
        entries = render_context_entries(task.context, limit=limit)
        return render_task_block(task.user_prompt, entries, self._CONTEXT_PREAMBLE)

    def _bind_response(self, task: AgentTask) -> dict[str, Any]:
        """Slice the generated response per ``response_to_post`` and return the
        pieces (every destination is a post parameter, checked at construction).

        The response is sliced with ``slice_response`` (skipping missing
        selectors), so a bad response shape raises before anything runs. A
        ``str``/``bytes``/``bytearray`` response with selectors raises
        ``TypeError``.
        """
        response = task.generated_response
        return slice_response(
            response, self._response_to_post, label="response_to_post", on_missing="skip"
        )
    @staticmethod
    def _write_context(
        task: AgentTask, bound: Mapping[str, Any], *, create: bool = False
    ) -> None:
        """Context sink: write each bound name into ``task.context``.

        An existing writable variable has its value replaced (description and
        flags kept); a readonly one is skipped. An absent name is created as a
        ``WorkingVariable`` (no description, render mode ``"s"``) when
        ``create`` is set, else ignored. Nothing marks a write: ``record``
        sweeps the whole context. Per-call state, so no lock.
        """
        for name, value in bound.items():
            variable = task.context.get(name)
            if variable is None:
                if create:
                    task.context[name] = WorkingVariable(name=name, value=value)
            elif not variable.readonly:
                task.context[name] = replace(variable, value=value)

    def post_process(self, task: AgentTask) -> dict[str, Any]:
        """Resolve response bindings, run ``post_invoke`` and build the result.

        1. Slice ``task.generated_response`` per ``response_to_post``
           (can raise before anything runs).
        2. With no post stage the response is the result; otherwise ``post_invoke``
           runs over ``task.inputs`` with those pieces overlaid.
        3. Build the result payload from the task.
        Errors from steps 1-2 propagate unchanged, before ``record``, so
        nothing is written and the turn is not recorded.
        """
        logger.debug(f"Agent.{self.name}.post_invoke postprocessing result")
        pieces = self._bind_response(task)
        if self._post_invoke is None:
            result = task.generated_response
        else:
            result = self._post_invoke.invoke({**task.inputs, **pieces}).result
        return self.result_payload_from_task(task, result)

    async def async_post_process(self, task: AgentTask) -> dict[str, Any]:
        """Async mirror of ``post_process``."""
        logger.debug(f"Agent.{self.name}.post_invoke postprocessing result asynchronously")
        pieces = self._bind_response(task)
        if self._post_invoke is None:
            result = task.generated_response
        else:
            result = (await self._post_invoke.async_invoke({**task.inputs, **pieces})).result
        return self.result_payload_from_task(task, result)

    def _record_base_fields(self, task: AgentTask) -> dict[str, Any]:
        """Common ``AgentRecord`` kwargs for a finished task.

        Identity comes from the task; ``prev`` is the last turn this
        call read (``task.turns[-1]``), ``None`` when it read none;
        ``agent_name`` names this agent as the writer. Family overrides of
        ``_build_record_from_task`` splat this and add their own fields.
        """
        return {
            "user_prompt": task.user_prompt,
            "generated_response": task.generated_response,
            "run_id": task.run_id,
            "inputs": task.inputs,
            "llm_records": tuple(task.llm_records),
            "prev": task.turns[-1] if task.turns else None,
            "agent_name": self.full_name,
            # a summary read from the window is never copied; one generated this call is
            "summary": task.summary if all(t.summary is None for t in task.turns) else None,
        }

    def _build_record_from_task(self, task: AgentTask) -> AgentRecord:
        """Assemble a complete AgentRecord from a finished AgentTask.

        ``BasicAgent`` uses this base implementation as-is; ``PlanActAgent``/
        ``ReActAgent``/``ThinkingAgent`` each override it
        to return their own richer record subclass, built from
        ``_record_base_fields`` plus their own fields.
        """
        return AgentRecord(**self._record_base_fields(task))

    # ------------------------------------------------------------------ #
    # Result payload
    # ------------------------------------------------------------------ #
    def result_payload_from_task(self, task: AgentTask, result: Any) -> dict[str, Any]:
        """Build the ``result_cls`` payload from a finished task; the override
        point for a family's extra result fields.

        ``result`` is the post-``post_invoke`` value (distinct from
        ``task.generated_response``); ``run_id`` is ``None`` when not
        recording; ``llm_model_data`` comes from the engine config so a task
        with no LLM call still builds.
        """
        llm_token_usage = tuple(r.llm_result.token_usage for r in task.llm_records)
        return {
            "result": result,
            "llm_token_usage": llm_token_usage,
            "llm_model_data": self._llm_engine.model_data,
            "run_id": task.run_id,
        }

    def record(self, task: AgentTask) -> None:
        """Build this invocation's ``AgentRecord`` from the task and commit it.

        Reads the task's record fields and bound conversation name; returns
        nothing. Shared by ``invoke`` and ``async_invoke``.

        The record is built first (independent of the result). With
        ``record_enabled`` False nothing is stored. Otherwise the conversation
        bound at ``create_task`` is looked up (even if the active one has since
        changed) and committed; see ``commit`` for the append, ``children``
        link and context write-back rules. There is no implicit forking: branching happens only
        through explicit ``import_conversation``.

        Context write-back offers ``commit`` the task's context, swept at this
        point (``_context_to_commit``): readonly and ``task_result_i`` entries
        are never offered, nor a value that is not data, and only a
        ``context_map`` destination (the call's snapshot) is. A mapped variable
        the call left untouched is written back with its (equal) value; an
        in-place change persists. A mapped name is created, or re-created if
        forgotten mid-call (the call's output wins); any unmapped name is
        dropped, even one the conversation holds.

        ``prev`` is "the last turn this call read" (``task.turns[-1]``) and is
        provenance only: turn selection never uses it. ``children`` is
        likewise provenance, shared by every conversation that contains a
        record, so a record continued by two racing calls or two agents simply
        has two children. With ``records_window == 0`` the record is a chain
        root (``prev=None``).
        """
        if not self._record_enabled:
            return
        record = self._build_record_from_task(task)

        conv = self._conversations[task.conversation]
        conv.commit(record, self._context_to_commit(task, conv))

    def _context_to_commit(self, task: AgentTask, conv: Conversation) -> dict[str, ContextVariable]:
        """The variables ``record`` offers the conversation.

        Skipped: a readonly variable and a reserved name (``task_result_i``,
        never written back); a name that is not a ``context_map`` destination of
        this call (an unmapped name is scratch); a value that
        is not data (it stays in the task). The rest become plain
        ``ContextVariable``s.
        """
        destinations = set(task.context_map.values())
        offered: dict[str, ContextVariable] = {}
        for name, variable in task.context.items():
            if variable.readonly or is_reserved_name(name):
                continue
            if name not in destinations:
                continue
            if find_non_data(variable.value) is not None:
                continue
            offered[name] = variable.to_context_variable()
        return offered

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def clear_memory(self) -> None:
        """Factory-reset all conversation storage to the just-constructed state.

        Every conversation is unregistered from this agent, including its
        context and preview limits (a conversation shared with another agent
        stays intact there); ``self._conversations`` becomes a single fresh
        ``"default"`` built by ``_new_conversation()`` and the active
        conversation resets to ``"default"``. It differs from
        ``remove_conversation("default")`` by also resetting the active
        pointer and dropping every other conversation.
        Not synchronized: an in-flight call whose ``record`` looks up a key
        this reset removed raises ``KeyError``.
        """
        self._conversations = {
            DEFAULT_CONVERSATION_NAME: self._new_conversation()
        }
        self._active_conversation = DEFAULT_CONVERSATION_NAME

    def _new_conversation(self) -> Conversation:
        """Build one fresh, empty default conversation for this agent.

        1. return ``Conversation()`` -- all default limits and render_mode
           ``"s"``.
        2. pure: no I/O, no lock, and it must not read ``AtomicInvokable``
           state or anything a subclass sets after ``Agent.__init__`` (it runs
           inside ``Agent.__init__`` before the invokable parts are
           initialized).

        The single source of every default conversation this agent builds: the
        initial ``"default"``, the one rebuilt by ``clear_memory()``, the one
        rebuilt by ``remove_conversation("default")``. A subclass
        overrides it to give its conversations different defaults
        (``BasicAgent``: render_mode ``"j"`` when it has a response_schema).
        """
        return Conversation()

    def _check_new_conversation_name(self, name: str) -> str:
        """Return the normalized ``name``; ``TypeError`` if not a ``str``; ``ValueError`` if badly shaped or already taken."""
        normalized = validate_name(name, "import_conversation: conversation name")
        if normalized in self._conversations:
            raise ValueError(
                f"import_conversation: conversation {normalized!r} already exists."
            )
        return normalized

    def get_conversation(self, conversation_id: str | None = None) -> Conversation:
        """Return the stored conversation itself (not a snapshot).

        Context is changed through the returned object
        (``agent.get_conversation().remember(...)``), whose mutators are
        atomic under the conversation's own lock; its preview limits are
        assigned directly
        (``agent.get_conversation().response_preview_limit = 500``).
        ``conversation_id`` is a registry key, not a record identity: a
        single ``AgentRecord`` can belong to more than one conversation's
        list, and one conversation object can be registered in several agents.

        ``conversation_id=None`` resolves to the active conversation; any
        other id matches any NFKC-equivalent spelling. An unknown key raises
        ``KeyError``.
        """
        if conversation_id is None:
            key = self._active_conversation
        else:
            key = normalize_name_key(conversation_id)
        if key not in self._conversations:
            raise KeyError(f"get_conversation: unknown conversation {key!r}.")
        return self._conversations[key]

    def import_conversation(self, conversation: Conversation, *, name: str) -> None:
        """Register ``conversation`` (the SAME object, shared) under ``name``.

        ``conversation`` is typically another agent's ``get_conversation``
        result, so two agents (of any type) can share one history and
        context. Never copies; to copy a range:
        ``b.import_conversation(a.get_conversation("x").slice(2, 5), name="y")``.
        Never activates; returns ``None``.

        Not a ``Conversation`` raises ``TypeError`` (before anything is
        registered). ``name`` is validated and collision-checked
        (``ValueError``); the same object already
        registered under another key of this agent also raises ``ValueError``.
        """
        if not isinstance(conversation, Conversation):
            raise TypeError(
                "import_conversation: expected a Conversation, "
                f"got {type(conversation)!r}."
            )

        name = self._check_new_conversation_name(name)
        if any(c is conversation for c in self._conversations.values()):
            raise ValueError(
                "import_conversation: conversation is already registered here."
            )
        self._conversations[name] = conversation

    def switch_conversation(self, key: str) -> None:
        """Switch the active conversation (any NFKC-equivalent spelling of ``key``). Unknown key raises ``KeyError``."""
        key = normalize_name_key(key)
        if key not in self._conversations:
            raise KeyError(
                f"switch_conversation: unknown conversation {key!r}."
            )
        self._active_conversation = key

    def remove_conversation(self, key: str) -> Conversation:
        """Unregister ``key`` (any NFKC-equivalent spelling) and return the popped conversation.

        Other agents that share the conversation keep it. ``"default"`` is
        never actually removed -- regardless of whether it is currently
        active, removing it stores a fresh empty conversation built by
        ``_new_conversation()`` under that key, leaves the active key
        unchanged and returns the prior one. Any other key is refused while it is the active
        conversation (switch first); otherwise it is popped and returned. An
        unknown key raises ``KeyError``.
        """
        key = normalize_name_key(key)
        if key not in self._conversations:
            raise KeyError(
                f"remove_conversation: unknown conversation {key!r}."
            )
        if key == DEFAULT_CONVERSATION_NAME:
            old = self._conversations[key]
            self._conversations[key] = self._new_conversation()
            return old
        if key == self._active_conversation:
            raise ValueError(
                f"remove_conversation: cannot remove the active "
                f"conversation {key!r}; switch first."
            )
        return self._conversations.pop(key)

    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the lifecycle (class docstring) and return the result payload."""
        # 1. seed and pre-process the task
        task = self.create_task(inputs)
        task = self.summarize(task)
        task = self.pre_process(task)

        # 2. the think/act loop
        logger.debug(f"Agent.{self.name} performing logic")
        while not task.complete:
            task = self.think(task)
            task = self.act(task)

        # 3-5. payload, then record; a raise before record stores nothing
        payload = self.post_process(task)
        self.record(task)
        return payload

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Async twin: ``async_summarize``/``async_pre_process``/``async_think``/
        ``async_act``/``async_post_process``; ``create_task`` and
        ``record`` are sync."""
        task = self.create_task(inputs)
        task = await self.async_summarize(task)
        task = await self.async_pre_process(task)

        logger.debug(f"Agent.{self.name} performing async logic")
        while not task.complete:
            task = await self.async_think(task)
            task = await self.async_act(task)

        payload = await self.async_post_process(task)
        self.record(task)
        return payload

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> dict[str, Any]:
        """
        The settings that rebuild this agent. No conversations or records.

        1. the held components, each as a ref (``None`` for an unset one).
        2. the bindings, a mapping as ``[source, destination]`` pairs.
        3. the record settings.
        """
        d = super()._to_entry(ref)

        # 1. Components.
        d["llm_engine"] = ref(self.llm_engine)
        d["pre_invoke"] = ref(self.pre_invoke)
        d["post_invoke"] = None if self.post_invoke is None else ref(self.post_invoke)
        d["summary_instructions"] = (
            None if self._summary_instructions is None else ref(self._summary_instructions)
        )

        # 2. Bindings.
        d["context_map"] = self._write_binding(self.context_map)
        binding = self.response_to_post
        d["response_to_post"] = binding if isinstance(binding, str) else self._write_binding(binding)

        # 3. Record settings.
        d["record_enabled"] = self.record_enabled
        d["records_window"] = self.records_window
        d["read_summaries"] = self.read_summaries
        return d

    def _write_binding(self, binding: Mapping[Any, str]) -> list[list[Any]]:
        """``binding`` as ``[source, destination]`` pairs; a source that is not JSON raises ``ValueError``."""
        for source in binding:
            if not is_json_value(source):
                raise ValueError(f"{self.full_name}: the binding source {source!r} cannot be written as JSON.")
        return [[source, destination] for source, destination in binding.items()]
