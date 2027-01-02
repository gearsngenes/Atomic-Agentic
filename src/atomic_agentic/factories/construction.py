"""``build_from``: a ``to_config()`` dict back into a live object.

One table, ``_KINDS``, holds what differs between classes: the fields an entry has, which of them
name other components, how the constructor is called and what is linked afterwards. Components a
constructor needs are built first. A ``Sandbox``'s tools and a ``Graph``'s nodes are added once
every object exists, which is how a config with a cycle is built.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..a2a import A2AClientHub, A2ATool
from ..agents import (
    BasicAgent,
    CodeActAgent,
    PlanActAgent,
    PlanAskAgent,
    ReActAgent,
    Sandbox,
    ScratchpadAgent,
    SelfAskAgent,
)
from ..composites import Graph, Pipeline, Router
from ..invokables import AtomicInvokable, PromptTemplate, Tool
from ..llm import (
    AnthropicEngine,
    GeminiEngine,
    LiteLLMEngine,
    LLMEngine,
    LlamaCppEngine,
    MistralEngine,
    OpenAIEngine,
)
from ..mcp import MCPClientHub, MCPTool
from ..models.parameters import Param
from ..utils.serialization import Serializable

__all__ = ["build_from"]

Get = Callable[[Mapping[str, str]], Any]  # a ``{"ref": key}`` to the object built for it


def _no_refs(entry: Mapping[str, Any]) -> list[Any]:
    return []


@dataclass(frozen=True)
class _Kind:
    """How one class is built from its entry."""

    cls: type
    fields: frozenset[str]  # every key its entry has, ``type`` and ``needs`` aside
    make: Callable[[type, Mapping[str, Any], Get, dict[str, Any]], Serializable]
    refs: Callable[[Mapping[str, Any]], list[Any]] = _no_refs       # the constructor needs these
    late_refs: Callable[[Mapping[str, Any]], list[Any]] = _no_refs  # added afterwards
    link: Callable[[Any, Mapping[str, Any], Get], None] | None = None
    optional_needs: frozenset[str] = frozenset()


def build_from(config: Mapping[str, Any], supply: Mapping[str, Any] | None = None) -> Serializable:
    """
    The object ``config`` (a ``to_config()`` dict) describes. Conversations, records and
    attachments are not part of a config. Load only configs you trust: building imports the
    modules they name.

    ``supply`` is keyed by component (the top object's key is its name, or its type when it has
    none). A value is a dict of the settings the entry's ``needs`` names (an engine's ``client``
    may be left out), or a ready object of the entry's type and name, used as is.

    1. ``config`` and ``supply`` must be mappings (``TypeError``).
    2. Check everything; any problem raises one ``ValueError`` listing all, before anything is built.
    3. Build the top object, then link what is added afterwards.
    4. On any failure close the hubs this call built, and re-raise.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"build_from: config must be a mapping, got {type(config).__name__}.")
    supply = {} if supply is None else supply
    if not isinstance(supply, Mapping):
        raise TypeError(f"build_from: supply must be a mapping, got {type(supply).__name__}.")

    top_entry = {key: value for key, value in config.items() if key != "components"}
    top = top_entry.get("name") or top_entry.get("type")
    entries = {**config.get("components", {}), top: top_entry}
    problems = _check(entries, top, supply)
    if problems:
        raise ValueError("build_from: cannot build this config:\n- " + "\n- ".join(problems))

    built: dict[str, Any] = {}
    pending: list[str] = []  # built keys whose late links are not made yet
    hubs: list[Any] = []

    def build(key: str) -> Any:
        if key in built:
            return built[key]
        supplied = supply.get(key)
        if isinstance(supplied, Serializable):  # before ``Mapping``: a ``Sandbox`` is one too
            built[key] = supplied
            return supplied
        entry = entries[key]
        kind = _KINDS[entry["type"]]
        for child in kind.refs(entry):
            build(child["ref"])
        obj = kind.make(kind.cls, {k: v for k, v in entry.items() if k != "hide_defaults"}, get, dict(supplied or {}))
        if "hide_defaults" in entry:  # it changes only what this object shows, so set it once built
            if type(entry["hide_defaults"]) is not bool:
                raise TypeError(f"build_from: hide_defaults must be a bool, got {entry['hide_defaults']!r}.")
            obj._hide_defaults = entry["hide_defaults"]
        built[key] = obj
        if isinstance(obj, (MCPClientHub, A2AClientHub)):
            hubs.append(obj)
        if kind.link is not None:
            pending.append(key)
        return obj

    def get(ref: Mapping[str, str]) -> Any:
        return build(ref["ref"])

    try:
        result = build(top)
        while pending:
            key = pending.pop(0)
            entry = entries[key]
            kind = _KINDS[entry["type"]]
            for child in kind.late_refs(entry):
                get(child)
            kind.link(built[key], entry, get)
    except BaseException:
        for hub in hubs:
            hub.close()
        raise
    return result


def _check(entries: Mapping[str, Any], top: str, supply: Mapping[str, Any]) -> list[str]:
    """Every problem a walk from ``top`` finds. A supplied object is not walked into."""
    problems: list[str] = []
    done: set[str] = set()
    path: list[str] = []  # the constructor chain being walked, to find a cycle in it
    later: list[str] = [top]

    def visit(key: str) -> None:
        if key in path:
            problems.append(f"{key!r}: needs itself to be constructed ({' -> '.join([*path, key])}).")
            return
        if key in done:
            return
        done.add(key)
        entry = entries[key]
        supplied = supply.get(key)
        if isinstance(supplied, Serializable):
            found = (type(supplied).__name__, getattr(supplied, "name", None))
            wanted = (entry.get("type"), entry.get("name"))
            if found != wanted:
                problems.append(f"{key!r}: the supplied object is {found}, the config says {wanted}.")
            return
        kind = _KINDS.get(entry.get("type"))
        if kind is None:
            problems.append(f"{key!r}: unknown type {entry.get('type')!r}; supply the object.")
            return
        missing = sorted(kind.fields - set(entry))
        optional = {"type", "needs"}
        if issubclass(kind.cls, AtomicInvokable):  # absent: the constructor's own default
            optional.add("hide_defaults")
        unknown = sorted(set(entry) - kind.fields - optional)
        if missing or unknown:
            problems.append(f"{key!r}: missing fields {missing}, unknown fields {unknown}.")
            return
        _check_needs(key, entry, kind, supplied, problems)
        path.append(key)
        for child in _keys(key, kind.refs(entry)):
            visit(child)
        path.pop()
        later.extend(_keys(key, kind.late_refs(entry)))

    def _keys(holder: str, refs: list[Any]) -> list[str]:
        keys = []
        for ref in refs:
            if isinstance(ref, Mapping) and ref.get("ref") in entries:
                keys.append(ref["ref"])
            else:
                problems.append(f"{holder!r}: {ref!r} refers to no component.")
        return keys

    while later:
        visit(later.pop(0))
    for key in supply:
        if key not in done:
            problems.append(f"{key!r}: supplied, but nothing being built uses it.")
    return problems


def _check_needs(key: str, entry: Mapping[str, Any], kind: _Kind, supplied: Any, problems: list[str]) -> None:
    """The settings supplied for ``key`` against its ``needs``."""
    if supplied is not None and not isinstance(supplied, Mapping):
        problems.append(f"{key!r}: supply a dict of settings or a ready object, not {type(supplied).__name__}.")
        return
    given = set(supplied or ())
    needs = set(entry.get("needs", ()))
    if given - needs:
        problems.append(f"{key!r}: supplied {sorted(given - needs)}, which it does not need.")
    if needs - given - kind.optional_needs:
        problems.append(f"{key!r}: needs {sorted(needs - given - kind.optional_needs)}.")


# ---------------------------------------------------------------------- #
# Invokables and hubs
# ---------------------------------------------------------------------- #
def _fields(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key not in ("type", "needs")}


def _parameters(specs: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The ``parameters=`` argument, left out when the config records no override."""
    return {} if specs is None else {"parameters": [Param.from_dict(spec) for spec in specs]}


def _binding(written: str | list[list[Any]]) -> Any:
    return written if isinstance(written, str) else dict(written)


def _make_tool(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Tool:
    module, _, qualname = entry["function"].partition(":")
    function = importlib.import_module(module)
    for part in qualname.split("."):
        function = getattr(function, part)
    if isinstance(function, Tool):  # ``@to_tool`` puts a Tool where the function was
        function = function.function
    return cls(function, name=entry["name"], description=entry["description"])


def _make_prompt(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> PromptTemplate:
    return cls(entry["template"], name=entry["name"], description=entry["description"],
               **_parameters(entry["parameters"]))


def _make_remote_tool(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Any:
    tool = cls(get(entry["client_hub"]), entry["remote_name"])
    if tool.name != entry["name"]:
        raise ValueError(f"build_from: the remote tool is now named {tool.name!r}, not {entry['name']!r}.")
    tool.description = entry["description"]
    return tool


def _make_hub(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Any:
    return cls(**_fields(entry), **supplied)


def _make_engine(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Any:
    """Constructor arguments, then the flags and runtime parameters, which have none."""
    runtime = dict(entry["runtime_parameters"])
    arguments = dict(entry.get("llama_config", {}))
    for key, value in supplied.items():
        group, dot, name = key.partition(".")
        if dot and group == "runtime_parameters":
            runtime[name] = value
        else:
            arguments[name if dot and group == "llama_config" else key] = value
    engine = cls(model=entry["model"], name=entry["name"], description=entry["description"], **arguments)
    for flag in ("strict", "block_separator"):
        if flag in entry:
            setattr(engine, flag, entry[flag])
    if runtime:
        engine.update_runtime_parameters(**runtime)
    return engine


# ---------------------------------------------------------------------- #
# Agents
# ---------------------------------------------------------------------- #
_AGENT_REFS = ("llm_engine", "pre_invoke", "post_invoke", "summary_instructions", "instructions")


def _agent_refs(*more: str) -> Callable[[Mapping[str, Any]], list[Any]]:
    """The ref fields of an agent entry that are set; ``questions_supplier`` may be a plain list."""
    def refs(entry: Mapping[str, Any]) -> list[Any]:
        return [
            entry[field] for field in (*_AGENT_REFS, *more)
            if entry[field] is not None and not isinstance(entry[field], list)
        ]
    return refs


def _make_agent(*more: str) -> Callable[..., Any]:
    def make(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Any:
        arguments = _fields(entry)
        for field in (*_AGENT_REFS, *more):
            if isinstance(arguments[field], Mapping):
                arguments[field] = get(arguments[field])
        arguments["context_map"] = _binding(arguments["context_map"])
        arguments["response_to_post"] = _binding(arguments["response_to_post"])
        return cls(**arguments)
    return make


# ---------------------------------------------------------------------- #
# Composites and the sandbox
# ---------------------------------------------------------------------- #
def _make_pipeline(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Pipeline:
    return cls(
        entry["name"], entry["description"], [get(step) for step in entry["steps"]],
        {index: _binding(written) for index, written in entry["state_maps"]},
        **_parameters(entry["parameters"]),
    )


def _make_router(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Router:
    return cls(
        entry["name"], entry["description"], get(entry["selector"]),
        {key: get(branch) for key, branch in entry["routes"]},
        **_parameters(entry["parameters"]),
    )


def _make_graph(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Graph:
    return cls(
        entry["name"], entry["description"], returns=entry["returns"],
        max_traversal_depth=entry["max_traversal_depth"], **_parameters(entry["parameters"]),
    )


def _graph_refs(entry: Mapping[str, Any]) -> list[Any]:
    return [*entry["nodes"].values(), *(target for _, target in entry["edges"] if not isinstance(target, str))]


def _link_graph(graph: Graph, entry: Mapping[str, Any], get: Get) -> None:
    if entry["nodes"]:
        graph.add_nodes({name: get(ref) for name, ref in entry["nodes"].items()})
    if entry["state_maps"]:
        graph.set_state_maps({name: _binding(written) for name, written in entry["state_maps"].items()})
    if entry["edges"]:
        graph.add_edges([
            (source, target if isinstance(target, str) else get(target)) for source, target in entry["edges"]
        ])
    graph.set_start(entry["start"])
    graph.set_collision_handling_order(entry["collision_handling_order"])


def _make_sandbox(cls: type, entry: Mapping[str, Any], get: Get, supplied: dict[str, Any]) -> Sandbox:
    sandbox = cls(
        is_codeact=entry["is_codeact"], builtin_level=entry["builtin_level"],
        member_level=entry["member_level"], keep_instances=entry["keep_instances"],
        import_level=entry["import_level"],
    )
    if entry["imports"]:
        sandbox.add_import(entry["imports"])
    for declared in entry["member_access"]:
        sandbox.set_member_access(declared["type"], **{k: v for k, v in declared.items() if k != "type"})
    return sandbox


def _link_sandbox(sandbox: Sandbox, entry: Mapping[str, Any], get: Get) -> None:
    sandbox.register_tools([get(ref) for ref in entry["tools"]])


# ---------------------------------------------------------------------- #
# The table
# ---------------------------------------------------------------------- #
def _named(*fields: str) -> frozenset[str]:
    return frozenset(("name", "description", *fields))


def _engine(cls: type, *fields: str, client: bool = True) -> _Kind:
    return _Kind(
        cls, _named("model", "runtime_parameters", *fields), _make_engine,
        optional_needs=frozenset({"client"}) if client else frozenset(),
    )


_HUB_FIELDS = ("name", "location", "transport_mode", "persistent", "include_names", "exclude_names")

_AGENT_FIELDS = _named(
    "llm_engine", "pre_invoke", "post_invoke", "summary_instructions", "instructions",
    "context_map", "response_to_post", "record_enabled", "records_window", "read_summaries",
)


def _agent(cls: type, *fields: str, refs: tuple[str, ...] = ()) -> _Kind:
    return _Kind(cls, _AGENT_FIELDS | frozenset(fields) | frozenset(refs), _make_agent(*refs), _agent_refs(*refs))


def _thinking(cls: type, *fields: str, refs: tuple[str, ...] = ()) -> _Kind:
    return _agent(cls, "response_schema", *fields, refs=("thinking_instructions", *refs))


def _tool_agent(cls: type, *fields: str) -> _Kind:
    return _agent(cls, "regeneration_limit", "trace_tool_calls", *fields, refs=("sandbox",))


_KINDS: dict[str, _Kind] = {kind.cls.__name__: kind for kind in (
    _Kind(Tool, _named("function"), _make_tool),
    _Kind(PromptTemplate, _named("template", "parameters"), _make_prompt),
    _Kind(MCPTool, _named("remote_name", "client_hub"), _make_remote_tool, lambda e: [e["client_hub"]]),
    _Kind(A2ATool, _named("remote_name", "client_hub"), _make_remote_tool, lambda e: [e["client_hub"]]),
    _Kind(MCPClientHub, frozenset((*_HUB_FIELDS, "args", "read_timeout_seconds")), _make_hub),
    _Kind(A2AClientHub, frozenset((*_HUB_FIELDS, "timeout_seconds", "relative_card_path")), _make_hub),
    _engine(OpenAIEngine, "strict"),
    _engine(MistralEngine, "strict"),
    _engine(AnthropicEngine, "block_separator"),
    _engine(GeminiEngine),
    _engine(LiteLLMEngine, client=False),
    _engine(LlamaCppEngine, "llama_config", client=False),
    _agent(BasicAgent, "response_schema"),
    _thinking(ScratchpadAgent, "thinking_rounds", "stop_early"),
    _thinking(PlanAskAgent, refs=("questions_supplier",)),
    _thinking(SelfAskAgent, "thinking_rounds", "stop_early", refs=("opening_question",)),
    _tool_agent(ReActAgent, "statements_limit"),
    _tool_agent(PlanActAgent, "statements_limit", "replanning_limit"),
    _tool_agent(CodeActAgent, "rewrite_limit", "timeout", "stdout_hint_limit"),
    _Kind(Pipeline, _named("steps", "state_maps", "parameters"), _make_pipeline, lambda e: list(e["steps"])),
    _Kind(Router, _named("selector", "routes", "parameters"), _make_router,
          lambda e: [e["selector"], *(branch for _, branch in e["routes"])]),
    _Kind(
        Graph,
        _named("nodes", "state_maps", "edges", "start", "returns", "max_traversal_depth",
               "collision_handling_order", "parameters"),
        _make_graph, late_refs=_graph_refs, link=_link_graph,
    ),
    _Kind(
        Sandbox,
        frozenset(("is_codeact", "builtin_level", "member_level", "import_level", "keep_instances", "tools",
                   "imports", "member_access")),
        _make_sandbox, late_refs=lambda e: list(e["tools"]), link=_link_sandbox,
    ),
)}
