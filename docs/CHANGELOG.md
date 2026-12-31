# Changelog

All notable changes to Atomic-Agentic are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Atomic-Agentic's v2 line is currently pre-1.0 alpha (`2.0.0aN`).

## [2.0.0a40] - 2026-12-31

Saving and rebuilding (Stage 13). Invokables, client hubs and `Sandbox` now write their configuration with `to_config()`, and `atomic_agentic.factories.build_from` builds a working object back from it, with secrets and live objects supplied by the caller. MCP and A2A tools leave the `Tool` hierarchy, `Tool` moves to `invokables/`, and the sandbox's public surface is simplified so it can be saved. This release carries many breaking changes, including the removal of `to_dict()` from almost every class.

### Added

- `to_config()` on invokables, client hubs and `Sandbox` returns the object's current configuration: one entry for the object and one top-level `components` map for everything under it, shared objects written once and referred to by `{"ref": key}`. Secrets and live objects are left out and listed under `needs`.
- `atomic_agentic.factories.build_from(config, supply=None)` builds the object from that configuration. `supply` is keyed by component and gives the missing settings or a ready object; every problem is reported before anything is built, and hubs it built are closed if building fails. It builds AA's own classes only. Load only configs you trust: a config can name any importable function, and loading imports it.
- A README section, "Saving and Rebuilding".

### Changed

- breaking: `atomic_agentic.tools` is removed; use `from atomic_agentic import Tool`.
- breaking: `MCPProxyTool` is `MCPTool` and `A2AProxyTool` is `A2ATool`, imported from `atomic_agentic.mcp` and `atomic_agentic.a2a`. Neither subclasses `Tool`, so they have no `function`, `module`, `qualname`, `to_arg_kwarg`, `execute` or `async_execute`. Their `name` argument is `remote_name`, and `A2AProxyToolResult` is `A2AToolResult`.
- breaking: `Tool` takes plain callables only. `to_tool` returns an invokable unchanged and raises `TypeError` for a `name` or `description` given with one. `Tool.module` and `Tool.qualname` are removed.
- breaking: `to_dict()` is `to_config()` on invokables, client hubs and `Sandbox`. Records, results and other value models, and `A2AtomicExecutor`, no longer have `to_dict()`; only `Param` and `A2AtomicSkillMetadata` keep it. `dataclasses.asdict` raises `RecursionError` on the records of a conversation with two or more turns.
- breaking: The configuration has a new shape: held components are refs into `components`, invokables no longer write `parameters` or `return_type`, hubs write rebuild settings and `needs` in place of the `has_*` and key-list fields, engines write `model`, flags and runtime parameters with no endpoint, secret-looking values are withheld instead of written as `"***"`, mappings are `[source, destination]` pairs and `Pipeline` drops `step_count`.
- breaking: A `Tool` can be saved only if its function has a `module:qualname` path: for a lambda, nested function, instance method, `partial`, or a function defined in a notebook or a script run as `__main__`, `to_config()` raises `ValueError`.
- breaking: `PlanAskAgent.questions_supplier` is a tuple of `str` for a fixed list, no longer an invokable.
- breaking: `Sandbox.define`, `undefine`, `defined`, `defined_attrs` and `instance_level="retain"` are removed; give a script a class with `add_import`. A script can no longer set attributes on or subclass a host class, and no class source is shown to the model.
- breaking: `Sandbox.allow` and `revoke` are `set_member_access(name, accept=|reject=)`, which takes an imported name or a builtin type name; calling it with neither list removes the declaration. Declarations no longer add up along a class hierarchy (the nearest declared class in the MRO decides alone), and `remove_import` can drop or hand down a declaration.
- breaking: `Sandbox(instance_level=...)` is `keep_instances: bool`, default `False`.
- breaking: `LLMEngine` requires `model`, so custom engine subclasses must pass it. `LiteLLMEngine` takes no `client`, and `to_llm` accepts no `litellm.Router`.
- breaking: `LLMEngine.require_usage` is removed. A response with no usage object never raises, and `LLMResult.token_usage` and the entries of `AgentResult.llm_token_usage` may be `None`.
- breaking: `AtomicInvokable._extra_description` and `A2AtomicSkillMetadata.extra_description` are removed (an older server's field is ignored). Generic `A2ATool` guidance is part of its default description, so replacing the description replaces it.
- `Tool` lives in `atomic_agentic.invokables`, beside `PromptTemplate`.
- Fallback descriptions of remote tools drop the word "proxy", and a rejected remote tool name is labelled "tool name".
- The MCP and A2A tool examples are renamed to `04_MCPTool.py` and `05_A2ATool.py`, and `03_Tool_wrapping_test.py` is removed.

### Fixed

- A wrapping tool no longer prints parameter descriptions twice.

## [2.0.0a39.post4] - 2026-12-29

Statement agents on `Sandbox.run`. `ReActAgent` and `PlanActAgent` now vet and run each statement through the same sandbox call as `CodeActAgent`, so the three tool agents share one vet, one attribute and builtin gate and one tool-call trace. The statement parser, hoisting, concurrency and the second gate module are gone. `PlanActAgent` runs its plan one statement at a time and both families share one `statements_limit` budget. `Sandbox.run` now returns a filtered namespace. This release carries breaking changes.

### Added

- `Sandbox(..., is_codeact=False)` sandboxes (ReAct and PlanAct) vet under a statement grammar: one assignment or one call per statement, a name bound before it is used, no `def`, `class`, `lambda`, `for`, `if`, `try`, comprehension, conditional expression, walrus or augmented assignment. `and`/`or` short-circuit. `add_import` and `define` work on these sandboxes.
- `PlanActAgent(statements_limit=...)`, default `None` (no cap): the most statements a whole run may spend, repairs included, one per statement whether or not it calls a tool. A plan longer than the statements left is rejected and costs a regeneration.
- `ReActAgent` and `PlanActAgent` keep one `ScriptAttempt` per statement on the task and the record (`attempts`); `usage_report` and `failed_call_count` read from them.
- An opt-in live suite, `tests/integration/test_live_tool_agents.py`, runs ReAct and PlanAct against OpenAI, Anthropic and Mistral models (`AA_RUN_LIVE_LLM_TESTS=1`, models from `AA_TEST_*_MODEL`) and prints a table of regenerations, statements and failed calls.

### Changed

- breaking: `Sandbox.run` returns a new namespace holding the context variables, every other name the code assigned (callables and the script's own functions and classes included) and `__result__`. It leaves out the names the sandbox binds itself (tools, defined classes, imported names) and every dunder but `__result__`. It shares the context values as given, and after a failure it clears the live namespace itself. `CodeActAgent` copies its context first.
- breaking: `PlanActAgent` and `ReActAgent` take `statements_limit` and no longer accept `tool_calls_limit`; `statement_concurrency_limit` is removed. Statements run one at a time, in order; there are no batches and no concurrency.
- breaking: an empty `PlanActAgent` plan, or a plan of only notes, is rejected.
- breaking: records and tasks hold `attempts` (one `ScriptAttempt` per statement) in place of `statements` and `failed_statements`. `ToolStatementTask` is removed, and a `ScriptAttempt` call dict no longer carries `kind`, `name` or `text`.
- breaking: `ImportClause` is reshaped (a clause owns the names it binds), `import math` binds a facade of the module's public names, a from-import of a module or of a non-builtin instance raises, and `to_dict()["imports"]` is a list.
- breaking: the names `py_builtin` and `_SUB_` are no longer reserved.
- breaking: a script may not bind a name the sandbox owns (a tool, a defined class, an imported name or a builtin) at module scope, in all three tool-agent families: `line N: cannot assign to 'len': it is a builtin.` Parameters and names inside a function stay free.
- breaking: a context variable named like a defined class or an import raises `ValueError` before any model call, as a tool-name clash already did.
- `ReActAgent` and `PlanActAgent` prompts describe the real runtime (sequential statements, real short-circuit, the statements budget, `__result__` ending the run, one failure per round). The repair round's heading is `# THE STATEMENT THAT FAILED:`, and the shared RUNTIME CONTEXT paragraph in all three prompts says every assigned name becomes a variable and `__result__` is the one reserved for the final answer.
- The refusal for a `try` statement tells the model to write no handler, and the one for a conditional expression points to `and`/`or` or to choosing after seeing the value.
- Statement agents run a readonly variable as a copy, so an in-place change to it (`xs.append(9)`) is discarded and it keeps its starting value; a name bound to a callable (`f = add`) stays in the task context as an ordinary variable and never reaches the conversation.
- `ReplanningBudgetError.limit` carries `statements_limit` when the statements ran out, and `replanning_limit` when the repairs did.

### Fixed

- An invocation whose wall clock stepped back no longer fails: `ended_at` is never earlier than `started_at`.

### Removed

- breaking: `Sandbox.async_run`.
- The statement parser, hoisting and step builder (`utils/script.py`, `utils/statements.py`), `agents/statement_gates.py` and `models/agents/statement_models.py` are deleted; their checks live in the shared sandbox gate and the statement vet.

## [2.0.0a39.post3] - 2026-12-26

Sandbox run, class and import ergonomics, result addressing and conversation compaction. `Sandbox` can now vet and run a script by itself (`vet`, `run`, `async_run`), accept real classes by name (`define`), registered imports (`add_import`), a rule for instances that outlive a run (`instance_level`) and class rules that let scripts write ordinary classes with `super()`. Agents can summarize a long conversation: set `summary_instructions` and the agent's own model writes a summary into the call's record, and later calls show it in place of the turns before it. This release carries breaking changes to the sandbox's public surface (`attr_level`, `allow`, the member tables), to what a CodeAct run saves, and to which class bases a script may use.

### Added

- `Sandbox.vet(script, context)` returns a script's problems as `line N: ...` strings, and `run` / `async_run` check, run and return `(namespace, attempt)` without an agent. A failed run does not raise; the error is in `attempt.error`. `CodeActAgent` uses them.
- `Sandbox.define(real_class)` and `undefine(name)` (CodeAct sandboxes) register a real class by name: scripts build it, the model is shown its source, and an instance of it, or of a class the script wrote, runs through its public names. `Sandbox.defined` lists them.
- `Sandbox.add_import`, `imports` and `remove_import(alias)`, with `ImportClause(module, target, alias)`: a registered import is resolved on the host and bound by alias, a matching import statement in a script is dropped, and any other import is reported.
- `Sandbox.instance_level` (`"forget"` default, `"remember"`, `"retain"`) decides whether an instance of a script-written class may leave its run. Under `forget` it fails with a `ScriptContainmentError` and the model rewrites; `retain` turns the script's classes into defined classes.
- `allow(type_, accept=[...])` and `allow(type_, reject=[...])` take an accept list or a reject list per type; a type given neither allows every public name. `Sandbox.attr_rules` and `attr_names` replace the member tables.
- Scripts may write classes with `__init__`, the operator, comparison, conversion, container and context-manager methods, `super()` and `Base.__init__(self, ...)`; the dunders that would run script code where no time limit applies stay refused.
- `summary_instructions` on `Agent` and every family (`str` or invokable, fixed at construction): when the window holds no summary, the agent's own model writes one and it is stored on the call's record. The call's tokens are counted in the result's usage.
- `read_summaries` (default `True`, changeable), `AgentRecord.summary`, `AgentTask.summary` and `Conversation.summary_preview_limit`: an agent shows the latest summary in its window as a framed recap in place of the turns before it, whoever wrote it.
- `task_result_i` is seeded for every turn in the window, numbered by window position, so a turn a summary covers stays reachable by name.
- `examples/Agent_Examples/10_Summaries.py`, a "Long Conversations: Summaries" README section, `test_code/summaries_smoke_test.py`, and `03_CodeActAgent.py` cases for `define`, imports and `retain`.

### Changed

- breaking: `Sandbox(attr_level=...)` and its property are `member_level`.
- breaking: `allow(type_, accessors=, mutators=, attributes=)` is replaced by `accept=` and `reject=`; `allow(None, ...)` and the unknown-type box are removed, and `revoke(type_)` no longer takes names. A built-in type takes an accept list only.
- breaking: `TypeMembers`, `Sandbox.members`, `unknown_members`, `user_members`, `attr_table` and `unknown_attrs` are removed, replaced by `attr_rules` and `attr_names`.
- breaking: `CodeActAgent` saves data only: a class or function a script defines is never saved to context, and a variable that cannot be deep-copied is skipped with a logged warning. Hold a class across runs with `define` or `instance_level="retain"`.
- breaking: a script cannot subclass an exception class at any level, and `CodeActTask.code` and the tuple return of the draft step are removed (`rewrite_script` is internal as `gate_script`).
- The RUNTIME CONTEXT block no longer lists `task_result_*` entries, since the history already shows each as `task_result_i: <type> = <value>`; the history statement about them is shared by every `ToolAgent` family.
- Tool arguments are documented as untrusted: an instance of a script's class passes a `str` annotation, so a tool that needs a real `str` checks `type(x) is str`.

## [2.0.0a39.post2] - 2026-12-21

Error boundaries and guard audit (Stage 12). Sixteen exception classes become six: definition-time and reply-shape errors are now Python builtins, a tool's own failure, an SDK failure and a provider failure surface as themselves instead of being wrapped, and the only AA-specific errors left are the three LLM-call budget errors under `LLMCallBudgetError`, `TraversalLimitError` and `ScriptTimeoutError`. `ReActAgent` now treats `__result__` as an early-stop marker instead of a required last statement. About 30 redundant guards are removed. This release is breaking for any code that catches a removed class or relies on a particular exception kind.

### Changed

- breaking: the extra-LLM-call budgets raise `RegenerationBudgetError` (every `ToolAgent` family), `ReplanningBudgetError` (`PlanActAgent`) and `RewriteBudgetError` (`CodeActAgent`), all under `LLMCallBudgetError(RuntimeError)` with a keyword-only `limit`. The message is the headline (`failed after N regeneration(s)`, plus the last feedback for regeneration); the draft, script and failure rendering are no longer in it, and a rewrite or replan error stays chained from the real failure.
- breaking: a `Graph` that reaches `max_traversal_depth` with nodes still ready raises `TraversalLimitError(RuntimeError)` with `limit` and `pending`, in place of a bare `RuntimeError`.
- breaking: `ReActAgent` treats `__result__ = <expr>` as an early stop. A run that reaches `statements_limit` without one ends with `None` and a logged warning instead of raising; the last statement is no longer forced to assign it, and `LAST_STATEMENT_ISSUE` is removed. `REACTOR_PROMPT` says so.
- breaking: model text the parser rejects raises a plain `ValueError` (same message) in place of `BlackboardParseError`, and the `compile_statements` dispatcher is removed (`PlanActAgent` calls `parse_generation`, `ReActAgent` `parse_first_statement`).
- breaking: a tool no longer wraps its callable's failure: the original exception surfaces, with its type, message and traceback, in place of `ToolInvocationError`. `Tool`, `to_tool`, `Sandbox.register`, `Graph` and `Router` definition errors are `TypeError` (wrong kind) or `ValueError` (invalid value) in place of `ToolDefinitionError` and `ToolRegistrationError`. An MCP result with `isError` raises `RuntimeError` carrying the payload, and a malformed envelope raises `ValueError`.
- breaking: `MCPClientHub` and `A2AClientHub` no longer wrap SDK or transport failures; the SDK, `httpx` or OS exception surfaces as raised. `get_tool` and `get_skill` raise `KeyError` for an unknown name. A failed A2A task raises `RuntimeError` carrying the remote message; a malformed reply raises `ValueError`.
- breaking: the six LLM engines no longer wrap provider failures in `LLMEngineError`; the provider exception surfaces. A missing SDK raises `ImportError`, a response with missing or malformed usage raises `ValueError`, and a non-list `messages` raises `TypeError`. `atomic_agentic.llm` no longer exports `LLMEngineError`.
- breaking: agent errors raised as `AgentError`, `AgentInvocationError` and `ToolAgentError` are builtins: a bad setter value is `TypeError` or `ValueError`, an unknown conversation key is `KeyError`, and a thinking reply of the wrong shape (`ScratchpadAgent`, `SelfAskAgent`) is `ValueError`. Schema errors raise `ValueError` in place of `SchemaError`, and `apply_parameter_reports` no longer takes `error_cls`.
- breaking: wrong-kind arguments raise `TypeError` where they raised `ValueError`: hub `location`, `args`, `client_kwargs`, `session_kwargs`, `inputs` and `remote_name`, `A2AClientHub` `relative_card_path` and `parts`, hub timeouts and headers, name filters, `A2AtomicExecutor` strings, the `AtomicInvokable.description` setter, `Agent` `records_window` and `record_enabled`, `Conversation` `records` and `context`, and `ToolUsageRecord` and `ToolUsageReport` counts. An empty or out-of-range value still raises `ValueError`.
- breaking: a reserved parameter name and a parameter whose `index` does not match its position raise `ValueError` instead of `TypeError`, and a duplicate parameter name in `AtomicInvokable(parameters=...)` raises `ValueError` (it was `TypeError`) with the message of `_validate_parameter_order`.
- Redundant guards are removed where an earlier layer already guaranteed the check: the second input-shape checks in `AtomicInvokable._dict_to_args_kwargs`, the return-type checks in `LLMEngine.extract` (`LLMResult` validates them), the positional-argument guards on MCP and A2A tools, the unreachable schema-parser branches, and several others. `AtomicInvokable.__init__` and `Agent.__init__` share the `_validate_parameter_order` and setter checks instead of repeating them.

### Fixed

- A failed A2A task's remote message reaches the caller; `send_parts` used to drop it.
- `A2AtomicExecutor` reports a result it cannot convert as a failed task instead of raising out of `execute`.

### Removed

- breaking: `LLMEngineError`, `ToolError`, `ToolDefinitionError`, `ToolInvocationError`, `AgentError`, `AgentInvocationError`, `ToolAgentError`, `ToolRegistrationError`, `BlackboardParseError`, `DependencyFailedError`, `SchemaError`, `RemoteInvocationError`, `MCPError`, `MCPConnectionError`, `MCPToolError` and `A2AProxyError`, with no alias. `exceptions` keeps `LLMCallBudgetError`, `RegenerationBudgetError`, `ReplanningBudgetError`, `RewriteBudgetError`, `TraversalLimitError` and `ScriptTimeoutError`.

## [2.0.0a39.post1] - 2026-12-17

Binding, naming and grammar rework, landed before the error-boundary and serialization work so those stages see the final constructor shapes. `PlanActAgent` and `ReActAgent` now end a run with `__result__ = <expr>` instead of `return`; every agent takes one mutable `context_map` in place of `inputs_to_context` and `response_to_context`, and `use_runtime_context` is gone; `ParamSpec` becomes `Param` with a separate `OptionalParam`, and `NO_VAL` is removed; `Graph` and `Pipeline` take their bindings through a `state_maps` argument, with new `Graph` mutators; and the A2A and MCP proxies are fixed, including an `A2ASendResult` from `send_parts`. This release is breaking for agent constructors, scripts the model writes, parameter declarations and composite construction.

### Changed

- breaking: `Agent.prepare` and `async_prepare` are removed. A custom agent that overrode the step drops it.
- breaking: `PlanActAgent` and `ReActAgent` scripts end with `__result__ = <expr>` in place of `return <expr>`, with the same rules `return` followed: it is the last statement of a PlanAct plan, it ends a ReAct run, and the last statement `statements_limit` allows must assign it. A plan with no `__result__` returns `None`; a ReAct run has no fallback. Any `return` is a repairable parse error that names `__result__ =`. `__result__` is never written to the context and is still rejected as a tool name and a context variable name. `Statement.kind` is removed (a bare call has no target; the run end is the `__result__` target), and the prompts are reworded without `return`.
- breaking: `AgentTask.pre_inputs`, `post_inputs` and `agentic_inputs` are removed; read `task.inputs`. Every slot is invoked over the full inputs and filters its own names, so the `**kwargs` owner receives every input it does not name itself (including keys other slots declare), and `context_map` can name a key of that payload.
- breaking: `inputs_to_context` and `response_to_context` are replaced by one mutable `context_map` on every agent: `None`, a list of names, or `{source: destination}` (no plain `str`; assignable after construction, each call snapshots it). A mapped input is read into context at the start of a call; `BasicAgent` writes the mapped keys of a collection response at the end (absent keys and non-collection responses are skipped); PlanAct, ReAct and CodeAct keep binding every target and the map decides what persists. `record` now persists only mapped destinations, so an unmapped name no longer persists even if the conversation holds it. `__result__` and `task_result_i` are reserved destinations. For a whole-text reply use a one-field `response_schema` or `remember()`. Construction no longer checks sources against the agent's parameters.
- breaking: `use_runtime_context` and the `runtime_context` parameter are removed from every agent (`RUNTIME_PARAM` too). A parameter named `runtime_context` is an ordinary name, and an agent accepts at most one `*args` and one `**kwargs` parameter across `pre_invoke`, `post_invoke` and its parameter sources (a second of a kind raises `AgentError`). For per-call variables, update the conversation (`remember`) or declare an input and map it with `context_map`.
- breaking: `A2AClientHub.send_parts` / `async_send_parts` return an `A2ASendResult` (`parts`, `task_id`, `context_id`, `state`) instead of a tuple of parts, and take keyword-only `task_id` / `context_id`. A completed or input-required task returns its status-message parts followed by every artifact's parts; `input-required` no longer raises. `call_atomic_skill` and `A2AProxyToolResult` are unchanged.
- breaking: the generic `A2AProxyTool` takes `context_id` and `task_id` and returns a dict `{parts, task_id, context_id, state}` (return type `dict`). A part item may be a bare string (a text part) and needs only its one content key; the shape guidance is now the tool's extra description, so a remote card description no longer hides it.
- `A2AtomicExecutor` accepts a text-only message when the skill has exactly one required `str` parameter, and fails the task when more than one `DataPart` is sent.
- `MCPProxyTool` no longer sends omitted optional arguments to the remote as `None`, returns `content_blocks` results as plain dicts, and drops its call-time `extraction_mode` check.
- breaking: `ParamSpec` is renamed `Param`.
- breaking: `Param` is a required parameter and has no `default` attribute; the new `OptionalParam` adds a keyword-only `default` (which may be `None`). `has_default` tells them apart, and `with_default(value)` / `without_default()` convert between them.
- breaking: `NO_VAL` and `NO_VAL_REPR` are removed. `set_defaults({name: NO_VAL})` is gone (use `remove_defaults`), and `Step.value`, `Statement.value` and `AgentTask.generated_response` are `None` when unset.
- breaking: in an MCP tool's schema the `required` list now beats a property `default`: a required name is a `Param` and its schema `default` is ignored.
- breaking: `to_tool(None)` is the decorator form instead of an error.
- breaking: `Graph` nodes and `Pipeline` steps are plain invokables or callables. The `(entry, binding)` tuple form is removed (a tuple raises `TypeError`), and so is the `str` member of the entry type hints (a `str` was already rejected). Bindings now go in the new `state_maps` argument: `Graph(..., state_maps={node_name: binding})` and `Pipeline(..., state_maps={step_index: binding})`. A node or step with no state map merges a mapping response whole, as before.
- breaking: the `Graph` mutators are replaced. `add_node`, `add_edge`, `remove_node`, `remove_edge`, `update_node`, `disconnect_node`, `add_sequence` and `add_parallel` are removed. Use `add_nodes`, `add_edges`, `remove_nodes`, `remove_edges`, `replace_node(name, invokable, state_map=None)` and `set_state_maps`. `replace_node` discards the old state map unless one is passed. `add_sequence(repeat_until=...)` and the `start_from` / `end_at` / `fan_out` / `fan_in` bridges are gone; a loop is a router passed to `add_edges`. An empty argument to any of these raises `ValueError`.
- breaking: `Graph.remove_nodes` removes the fixed edges that point at the removed node (the old `remove_node` raised while any existed). `Graph.Node.binding` is renamed `state_map`.
- breaking: the last `Pipeline` step takes no state map (`ValueError`); its raw response is the result and `return_type` is that step's own. `Pipeline.Step` is removed and `Pipeline.steps` is a tuple of invokables. `Pipeline.to_dict()` writes `"steps"` as plain invokable dicts and `"state_maps"` as `[index, binding]` pairs; `Graph.to_dict()` writes `"nodes"` as plain invokable dicts and `"state_maps"` by node name.
- The README and the `examples/` tree use `Param`, `context_map` and `state_maps`; the Graph and Pipeline examples are rewritten around the new mutators and state maps.

### Added

- `OptionalParam` (`atomic_agentic.OptionalParam`).

## [2.0.0a39] - 2026-12-11

Agent expansion (the rest of Stage 11). Three agents are new: `PlanAskAgent` and `SelfAskAgent`, two thinking agents that reason through question-and-answer rounds before replying, and `CodeActAgent`, a tool agent that writes one Python script per attempt, with loops, conditionals and classes, and runs it in a sandbox. To carry the third, the tool-agent family is split into a generic `ToolAgent`, a `ToolStatementAgent` for the statement-based `PlanActAgent` and `ReActAgent`, and `CodeActAgent`, and the `ToolBox` is replaced by one level-driven `Sandbox`. This release carries breaking changes for anyone who builds tool agents with `tools=`, reads `agent.toolbox`, or imports the removed sandbox helpers.

### Added

- `PlanAskAgent`: a thinking agent whose questions are fixed before thinking starts. `questions_supplier` is a list or tuple of strings, or an invokable (a function or an agent) that returns a list of strings and is called once per invoke; each question gets one thinking round, and an empty list goes straight to the reply.
- `SelfAskAgent`: a thinking agent whose model writes each next question after seeing the last answer. Rounds reply `{response, followup}`, and the last round `{response}`. `opening_question` (a string or invokable, default `"{opening_question}"`), `thinking_rounds` and `stop_early` (a blank or null followup ends thinking early) control the run; it needs a provider with structured output.
- `QAThought` (`atomic_agentic.models.agents.thoughts`): one question and its answer, stored in `task.thoughts` and in `ThinkingAgentRecord.thoughts`, which now converts each thought with `to_dict()`.
- `ThinkingAgent` hooks and slots shared by the three thinking agents: a `thinking_instructions` slot, and a `_render_thinking_directive(task)` hook for the last message of a thinking round.
- `CodeActAgent`: the model writes one Python script per attempt, with loops, conditionals, `try`/`except`, functions, classes and `async`; registered tools are plain functions, context variables are plain names, and the answer is the module-level `__result__`. Keywords: `rewrite_limit` (default 0), `timeout` (default 30 seconds, `None` for no limit), `stdout_hint_limit` (default 2000 characters), `regeneration_limit` and `trace_tool_calls`. A failed run writes nothing to the context and, within `rewrite_limit`, is shown to the model so it can write a new script. Imports are not available, and there is no tool-call budget.
- `CodeActAgentResult` (with `rewrites_used` and `usage_report`) and `CodeActAgentRecord` (with the script `attempts`).
- `Sandbox` (`atomic_agentic.agents`): the tools an agent may call plus what its scripts may use. A builtin level (`"none"`, `"standard"`, `"file"`), an attribute level for built-in types (`"none"`, `"read_only"`, `"read_mutate"`) and `allow`/`revoke` for your own types. `eval`, `exec`, `getattr`, `setattr`, `delattr`, `vars`, `globals`, `locals` and `__import__` are never available. `ToolAgent`, `PlanActAgent`, `ReActAgent` and `CodeActAgent` take `sandbox=` and expose `.sandbox`.
- `ToolStatementAgent`: the shared base of `PlanActAgent` and `ReActAgent`.
- `trace_tool_calls` on the tool agents: `False` turns off call tracing, and `usage_report` is then `None`.
- `remote_llms` extra: every API-reached provider with nothing compiled. `all_llm` is now `remote_llms` plus `llama`, and the README has Windows and macOS `llama-cpp-python` install guidance.
- Examples: `examples/Thinking_Examples/` (one file per thinking agent), `examples/ToolAgent_Examples/` (PlanAct, ReAct, CodeAct and a cross-turn chat) and `examples/MCP_Examples/`.

### Changed

- breaking: `PlanActAgent`, `ReActAgent` and `ToolAgent` take `sandbox=` in place of `tools=` (a `Sandbox` or a list of tools), and `agent.toolbox` is now `agent.sandbox`.
- breaking: in `PlanActAgent` and `ReActAgent` scripts, a plain attribute read such as `result.name` is gated like a method call: the name must be allowed for the value's type, and a read spends no tool-call budget.
- breaking: the `AVAILABLE TOOLS` prompt frame is now `PYTHON SANDBOX`, and the `PlanActAgent` and `ReActAgent` prompts are reworded.
- breaking: context values are data only. `ContextVariable` raises on a callable that is not a class, on an iterator that is not a collection, and on a coroutine, also inside a list, tuple, set, frozenset or dict. A statement that binds such a value fails in PlanAct and ReAct, and a declared `response_to_context` refuses it.
- Every agent seeds `task.context` in one pass, as isolated copies. `record` writes the whole writable context back, so an in-place change such as `items.append(4)` persists in `PlanActAgent`, `ReActAgent` and `CodeActAgent` when recording is on; readonly variables, `task_result_i` and non-data values are never written. The `changed_context` task field is removed.
- A blank history prompt, a blank reply or a blank model draft is replaced by `EMPTY_MESSAGE`, and `BasicAgent` sends no system message when its instructions render blank.
- `ScratchpadAgent`, `PlanAskAgent` and `SelfAskAgent` share one `thinking_instructions` implementation on `ThinkingAgent`.
- The `examples/` tree is regrouped: `PlanAct_Examples`, `ReAct_Examples` and the four `ScratchpadAgent` files are replaced by `ToolAgent_Examples`, `MCP_Examples` and `Thinking_Examples`.

### Removed

- breaking: `ToolBox` and the `agents.toolbox` and `agents.tools` modules. The sandbox gates now live in `agents.statement_gates` and the tool registry in `Sandbox`.
- breaking: `ALLOWED_PY_BUILTINS` is no longer in `atomic_agentic.constants.agents` (it moved to `atomic_agentic.constants.sandbox`, where the sandbox's builtin levels read it), and `ATTR_CALL_ALIAS` is replaced by `ATTR_ALIAS` (`"__attr__"`).

## [2.0.0a38.post2] - 2026-12-02

Naming. Parameters, context variables, tools, graph nodes, conversations, hubs and A2A skills now follow one name rule, Python's own, enforced by a single `validate_name` util: any valid Python identifier (international letters included), not a keyword or `__debug__`, NFKC-normalized and never stripped. Names are stored in their NFKC form and every lookup matches any NFKC-equivalent spelling. This release carries breaking changes: names that used to be accepted (keywords as parameter or context names, padded names) now raise, and the three ASCII name patterns are removed.

### Added

- `validate_name(name, what="name")` in `atomic_agentic.utils.core`: one check for every package name. A non-`str` raises `TypeError`; an empty, non-identifier, keyword or `__debug__` name raises `ValueError`; the NFKC form is returned and stored. Soft keywords (`match`, `case`, `type`, `_`) stay legal, and so do `state`, `_x` and `__x__`.
- `normalize_name_key(name)` in `atomic_agentic.utils.core`: the NFKC form of a name, for keys that need not be identifiers.
- International names work end to end: a tool, parameter or context variable named in Telugu, Hindi, Cyrillic or CJK runs through PlanAct and ReAct scripts, prompts, JSON schemas and `Graph`/`Pipeline` state, whether typed composed or decomposed.
- A "Naming Rules" section in the README, and offline tests for international names with a fake engine.

### Changed

- breaking: parameter names, context variable names, graph node names, conversation names, A2A skill names and hub names must pass `validate_name`. A Python keyword (`class`, `return`, `None`, ...) or `__debug__` is rejected for all of them; `return`, `class` and the like were accepted as parameter and context names before.
- breaking: names are never stripped. A padded name raises instead of being repaired, for `ParamSpec` and schema names, context variables and their bindings, `Tool(name=...)`, and hub names. Descriptions, locations and transport settings still strip.
- breaking: padded remote names are rejected: the MCP `call_tool` remote name, `ToolResult.remote_name`, the A2A `call_atomic_skill` name, and `include_names`/`exclude_names` entries (which are now matched exactly after NFKC).
- breaking: names are stored NFKC-normalized. Two spellings of one name are one name: two spellings of one context variable in a binding are a duplicate, two spellings of one `Graph` or `Pipeline` state key in one write raise `ValueError`, and two spellings of one input key in a call raise `ValueError`. A `Graph` or `Pipeline` result keyed by a decomposed spelling comes back under its composed form.
- breaking: a caller's input key spelled in a non-NFKC form now reaches the matching parameter (it was dropped as an unknown key), and `**kwargs` extras arrive normalized.
- breaking: a prompt-template field named after a keyword, such as `{class}` or `{None}`, is literal text; it used to become a parameter.
- breaking: `script_context_clashes` returns a sorted list of tool-id clashes (it returned a mapping and had a keyword clause), and a toolbox tool name is now checked only against the parser sentinels and allowed builtins, because keywords are rejected earlier.
- breaking: a remote tool that declares a keyword or otherwise invalid parameter name is rejected at registration with an error naming the tool and the parameter. An MCP or A2A tool whose own name is not a valid identifier (`get-weather`) is rejected with an error that names it and suggests `exclude_names`; MCP hubs apply their name filter first, so excluding the tool keeps the hub usable.
- breaking: `import_conversation` raises `TypeError` for a non-`str` name, with one error message; `get_skill` and `normalize_name_key` raise `TypeError` for a non-`str`. The runtime-context key error is reworded.
- Lookups match any NFKC-equivalent spelling: conversation `get`, `switch` and `remove`, `Conversation.update`/`describe`/`forget`, `ToolBox` lookups and removal, A2A skill routing, and `PromptTemplate` `parameters` entries.

### Removed

- breaking: `IDENTIFIER_PATTERN` and `IDENTIFIER_PATTERN_TEXT` (`constants.core`) and `CONVERSATION_NAME_PATTERN` (`constants.agents`), with no alias.
- breaking: `normalize_optional_identifier` in `utils.core`, replaced by `validate_name`.

## [2.0.0a38.post1] - 2026-11-29

Tool-agent rework (Stage 11, parts A and C). `PlanActAgent` and `ReActAgent` now write tool calls as restricted Python statements instead of the JSON `$`-sigil grammar: `PlanActAgent` plans a whole script and runs it in dependency batches, and `ReActAgent` produces one statement per round and sees each outcome before the next. Both run on one shared statement core, and the tool registry moves out of `ToolAgent` into a `ToolBox`. The JSON agents, `ScriptActAgent`, `to_invokable` and `to_invokables` are removed. The release is breaking for every tool-agent constructor, record and registry call; each breaking change is marked `breaking:` below. `SelfAskAgent` and `CodeActAgent` are not part of this release.

### Added

- `ToolBox` (`atomic_agentic.agents.toolbox`), a `Mapping[str, AtomicInvokable]` that holds a tool agent's registered tools; reach it as `agent.toolbox` and use its `register_tool`, `register_tools`, `remove_tool` and `clear_tools`.
- `Statement` and `Step` frozen records in `atomic_agentic.models.agents`. A statement holds one step per call (innermost first) plus a final `eval` step when it is not itself a call; each tool step keeps its resolved inputs and the full `AtomicResult`.
- `PlanActAgent` runs independent statements concurrently on the async path, up to `statement_concurrency_limit` (default `1`, so sequential unless raised). Statements that share a name dependency never share a batch; calls inside one statement run in order.
- `PlanActAgent` repair rounds: `replanning_limit` (default `0`, one shot) grants that many repair rounds after a statement fails; the default raises on failure.
- `ReActAgent` `statements_limit` (default `20`, `None` for unbounded); the last available statement must be a `return`.
- Directive, repair and feedback message templates in `constants/prompts.py`.
- `examples/PlanAct_Examples/` holds eight examples (`01` to `08`) under the final agent names.

### Changed

- breaking: `PlanActAgent` is the plan-then-act agent that was `ScriptActAgent` (restricted Python statements, builtin allow-list, dependency batching). `ReActAgent` is the Python-style ReAct: one statement per round in a fenced `python` block, only the first statement of a reply is used, and `return` ends the run. Neither takes JSON tool-call structures any more.
- breaking: `ToolAgent` no longer takes `tool_calls_limit`, `tool_concurrency_limit` or `fail_fast`. `PlanActAgent` takes `tool_calls_limit` (counts tool calls only), `statement_concurrency_limit` (replaces `tool_concurrency_limit`) and `replanning_limit`, and has no `fail_fast`. `ReActAgent` takes `statements_limit` in place of `tool_calls_limit` (which defaulted to `25`), has no `fail_fast`, and always raises `ToolAgentError` when it fails.
- breaking: `ToolAgentRecord.statements` and `failed_statements` hold `Statement` objects; `ToolStatement` is replaced and `models/agents/blackboard_models.py` is now `statement_models.py`. `ScriptActAgentRecord` and `ScriptActAgentResult` are renamed `PlanActAgentRecord` and `PlanActAgentResult`, and `ScriptActAgentTask` is removed (`PlanActTask` remains), with no aliases.
- breaking: the registry methods on `ToolAgent` (`register_tool`, `register_tools`, `list_tools`, `has_tool`, `get_tool`, `remove_tool`, `clear_tools`, `actions_context`) are gone; use `agent.toolbox`, which is a mapping, and its registration methods.
- breaking: a bare `str` as a `Graph`, `Pipeline` or `Router` node, step, selector or route, or as a toolbox entry, raises `ToolDefinitionError` instead of becoming a `PromptTemplate` (or raising `TypeError`). A bare `str` still means a `PromptTemplate` in an agent's prompt slots (`pre_invoke`, `post_invoke`, `instructions`, `thinking_instructions`). `register_tools` no longer wraps conversion failures in `ToolRegistrationError`, which stays for collisions and reserved names.
- The planner and reactor prompts tell the model that a name already is its value, never a wrapper object (no `.value`).

### Fixed

- `examples/PlanAct_Examples/03_agentic_story_builder.py` no longer crashes on a model writing `.value` after a variable name.

### Removed

- breaking: the JSON `PlanActAgent` and `ReActAgent`, `ScriptActAgent` (no alias) and the `ScriptActAgentToolUsage` record.
- breaking: the `$`-sigil layer (`utils/sigils.py`), the JSON snapshot renderers, and the `make_dict`, `make_sequence` and `return_tool` tools in `agents/tools.py`.
- breaking: `to_invokable` and `to_invokables` (`adapters` exports `to_tool`, `to_tools` and `to_llm`), with no alias.
- `examples/ScriptAct_Examples/` and the JSON-agent examples `PlanAct_Examples/00_plan_test.py` and `01_plugins_test.py`.

## [2.0.0a38] - 2026-11-24

Remote-proxy and engines release (Stages 9 and 10). `MCPClientHub`, `A2AClientHub`, `MCPProxyTool` and `A2AProxyTool` share one construction surface (`location`, `transport_mode`, keyword-only options, and a hub `name` that prefixes the tool names), and each hub owns a fixed catalog and an explicit close lifecycle. Every LLM engine takes `(model, name, description, client, **client_kwargs)`, generation settings move to `runtime_parameters` set through `update_runtime_parameters`, the engine retry machinery and `timeout_seconds` are gone, attachments belong to the four engines that support them, and `to_llm` builds an engine from a pre-built SDK client. The release is breaking for every hub, proxy tool and engine constructor; each breaking change is marked `breaking:` below.

### Added

- `MCPClientHub.stdio`, `.sse` and `.http` and `A2AClientHub.jsonrpc`, `.rest` and `.grpc` secondary constructors, and `async_create` on both hubs. A2A card resolution is HTTP(S) for all three transports, so `location` is the card base URL for `.grpc` as well.
- `name` on both hubs, an identifier fragment that prefixes every proxy tool built from the hub (`<hub name>_<remote name>`); an unnamed hub keeps raw remote names. `A2AProxyTool(hub)` with no name is generic mode, named `<hub name>_send_parts` or `send_parts`.
- `client_kwargs` on both hubs (the transport SDK's options on MCP, httpx options on A2A) and `session_kwargs` on `MCPClientHub`.
- Hub catalog accessors: `get_tool(name)` on `MCPClientHub`, `list_skills()` and `get_skill(name)` on `A2AClientHub`; `refresh()` is valid with no arguments on both. Both hubs gain `async_close()` and `is_connected`, and `A2AClientHub` supports `with` and closes at interpreter exit.
- `to_llm(client, model=None, name=None, description=None)` in `atomic_agentic.adapters` builds the engine that matches an `OpenAI`, `AsyncOpenAI`, `Anthropic`, `AsyncAnthropic`, `google.genai.Client`, `Mistral`, `litellm.Router` or `llama_cpp.Llama` client. A `Llama` client takes no `model`; every other client requires one; an unsupported object raises `TypeError` listing the supported clients and any SDK that could not be imported.
- `runtime_parameters` (a deep-copy read-only property) and `update_runtime_parameters(**kwargs)` on every engine. A `None` value removes a key, all keys are validated before any is applied, and keys the engine owns (model, messages, the structured-output field, `stream`) raise. `LlamaCppEngine` and `GeminiEngine` validate keys against the provider's own signature.
- `require_usage` on every engine (default `True`): a response with no usage object raises, or with `require_usage = False` returns all-zero token usage.
- `strict` (`OpenAIEngine`, `MistralEngine`) and `block_separator` (`AnthropicEngine`) as validated settable attributes.
- `LlamaCppEngine(model=None, name=None, description=None, llm=None, **client_kwargs)` with a preloaded `llm=` and `LlamaCppEngine.from_pretrained(repo_id, filename, ...)`; `LiteLLMEngine(client=Router)` routes calls through a `litellm.Router`.
- `@to_tool`, `@to_tool()` and `@to_tool(name=..., description=...)` decorator forms.
- `examples/LLM_Examples/06_engine_configuration_demo.py` and an "Engine configuration" README section.

### Changed

- breaking: `MCPClientHub` and `A2AClientHub` construct as `(location, transport_mode, *, name=None, persistent=False, headers=None, ...)`; every option after `transport_mode` is keyword-only, and `args` raises for a non-stdio transport and `headers` for stdio. `location` replaces the stdio command, the MCP URL and the A2A `base_url`. `persistent` now defaults to `False` on `A2AClientHub` (it was required).
- breaking: `A2AClientHub`'s `timeout` is renamed `timeout_seconds`, and `get_atomic_skills` is renamed `list_skills`. `call_atomic_skill` and its async twins take `remote_name` where they took `skill_id`; the protocol routing key on the wire is still `skill_id`.
- breaking: `MCPProxyTool(hub, name)` and `A2AProxyTool(hub, name=None)` replace `remote_name`, `skill_id` and `description` as constructor arguments. `description` is derived and stays settable. A proxy's tool name is `<hub name>_<name>` for a named hub, so tools from a named hub are renamed.
- breaking: `to_tool(hub, name)` takes the remote tool or skill name in `name`, and its `remote_name=` keyword is removed.
- breaking: `MCPToolResult` and `A2AProxyToolResult` report `location` in place of `endpoint`, `command` and `base_url`; `A2AProxyToolResult` reports `remote_name` in place of `skill_id`, and no longer carries `persistent`.
- breaking: an `MCPClientHub` fetches its tool catalog once at construction (a persistent hub on its live session, a non-persistent hub in a throwaway connection), so an unreachable server fails construction; `list_tools()` returns a local deep copy and `to_tools` builds MCP proxies from it with no network call. The catalog changes only through `refresh(...)`, which rolls back completely on failure.
- breaking: `mcp` is pinned to `>=2,<3`.
- breaking: engine constructors are `XEngine(model, name=None, description=None, client=None, **client_kwargs)`. `client` is a pre-built SDK client, `client_kwargs` go unchanged to the SDK client constructor, and giving both raises. Timeouts and retries are the SDK's own client settings. The named generation parameters (`temperature`, `max_output_tokens`, `max_tokens`, `thinking_config`, `reasoning`, `truncation`, `stop_sequences`, `extra_body`) become runtime-parameter keys under the provider's own names, and AA no longer translates them.
- breaking: the `LLMEngine` base takes only `name` and `description`; each engine declares its own `model`. `LlamaCppEngine.model_path` is renamed `model`, and `to_dict` emits `model`.
- breaking: the Gemini and Mistral default `temperature=0.1` is dropped (the provider default applies), and OpenAI no longer suppresses `temperature` when `reasoning` is set.
- breaking: `LLMEngine` validates messages: a non-empty list of mappings with string `role` (`system`, `user` or `assistant`) and `content`, at least one `user` message, and non-blank content on every message, except that a `user` message may be blank while the engine holds attachments. The "create a user turn" fallbacks are gone. A violation raises `LLMEngineError`. The agent paths that can still send a blank system, history or retry message (`BasicAgent`, `ScratchpadAgent`, `ScriptActAgent`, turn rendering in `Agent`) raise it until Stage 11 fixes them.
- breaking: missing or empty provider text is `""` on every engine; a structured call returns the parsed value (`None` only for the JSON text `null`) and the raw text on a parse failure.
- breaking: `LiteLLMEngine` calls `litellm.completion`, or `router.completion` with a `Router`, and the `supports_response_schema` capability gate is deleted: the schema goes through unmodified and fails natively on a provider without support.
- Engine error messages share the prefix `<Class>.invoke: ...`. A text attachment that cannot be read raises instead of inlining an error string.
- `validate_name_filter` stores stripped names.

### Fixed

- `MCPClientHub` with `read_timeout_seconds` set crashed; the value now reaches the SDK as float seconds.
- A paginated MCP server no longer loses tools silently: the listing follows every page.
- `A2AClientHub` closes the client it opened when a connect or refresh fails, rolls back its background loop on a failed connect, and serializes `refresh` and `close`; `close()` always stops the loop and clears state, and a second call does nothing.
- Copying or pickling a `ParamSpec` no longer breaks `is NO_VAL` checks, because `NO_VAL` now copies to itself.

### Removed

- breaking: hub `endpoint`, `command` and `base_url` views, `MCPClientHub.async_list_tools` and the `MCPClientHub.headers` setter are removed; use `location`, `list_tools()` and `refresh(headers=...)`.
- breaking: `Tool.of`, `MCPProxyTool.of` and `A2AProxyTool.of` are removed with no alias; use `@to_tool`. `to_tool(None)` still raises `ToolDefinitionError`, and `to_tool("name")` raises `ToolDefinitionError` with a keyword-only hint (it was a `TypeError`).
- breaking: the engine retry machinery is removed: `max_retries`, `retry_backoff_base`, `retry_backoff_max`, `_should_retry` and the retry wrappers, with their `to_dict` keys. Retry is the SDK's own client setting.
- breaking: `timeout_seconds` is removed from every engine constructor and from the `LLMEngine` base; use the SDK client's own `timeout`, `http_options` or `timeout_ms`.
- breaking: the base `LLMEngine` attach API (`attach`, `detach`, `clear_attachments`, `_prepare_attachment`, the `attachments` key in `to_dict`) is removed. `OpenAIEngine`, `AnthropicEngine`, `GeminiEngine` and `MistralEngine` keep their own `attach` and `detach`; `LlamaCppEngine` has none, and `LiteLLMEngine` no longer supports attachments (use a native engine for file input).
- breaking: `inline_cutoff_chars` is removed everywhere; text attachments inline whole.
- breaking: the `LiteLLMEngine` `provider` argument is removed; the provider in model data is derived from the model string.
- `examples/LLM_Examples/04_litellm_attach_demo.py` is removed.

## [2.0.0a37] - 2026-11-22

Remote-and-layout release (Stages 9 part 1 and 8). The unmaintained `python-a2a` surface is removed, so `a2a-sdk` (`A2AtomicExecutor`, `A2AClientHub`, `A2AProxyTool`) is the only A2A path, and the package is reorganized around a new `atomic_agentic.adapters` package that holds the conversion functions, now named `to_tool`, `to_tools`, `to_invokable` and `to_invokables`. `atomic_agentic.utils` exposes only the parameter API, and `Tool.of` adds a decorator form of the `Tool` constructor. This release carries several breaking changes; each is marked `breaking:` below.

### Added

- `atomic_agentic.adapters` package with `to_tool`, `to_tools`, `to_invokable` and `to_invokables`. `to_tool` turns one component (callable, invokable, `MCPClientHub` or `A2AClientHub`) into a `Tool`; `to_tools` converts a batch and expands a hub into one proxy tool per remote tool or skill.
- `to_invokable` takes optional `name` and `description`: a callable infers them, an `AtomicInvokable` passes through unchanged, and a `str` (which becomes a `PromptTemplate`) still needs both. `to_invokables` converts a batch for a toolbox, expanding hubs and rejecting strings with the item's index.
- `Tool.of`, the decorator form of the constructor: `@Tool.of` or `@Tool.of(name=..., description=...)`, keyword-only arguments, name and description inferred as in `Tool(...)`. It is not supported on `MCPProxyTool` or `A2AProxyTool`.
- An `AtomicInvokable` passed to `Tool(...)` takes its own name and description by default.
- `A2AProxyTool` skill mode shows the remote extra description.

### Changed

- breaking: `toolify`, `batch_toolify` and `to_invokable` move from `atomic_agentic.tools` (module `tools.toolification`) to `atomic_agentic.adapters`, with no alias.
- breaking: `toolify` is renamed `to_tool`, `batch_toolify` is renamed `to_tools`, and the batch invokable converter is `to_invokables`; the `ToolDefinitionError` messages that began `toolify:` now begin `to_tool:`.
- breaking: `extract_io` moves from `atomic_agentic.invokables` to `atomic_agentic.utils` and takes only callables; it no longer unwraps an `AtomicInvokable` (use its `.parameters` and `.return_type`).
- breaking: `parameter_overlap` and `parameter_collisions` move to `atomic_agentic.utils` and take `Sequence[Sequence[ParamSpec]]`.
- breaking: `to_paramspec_list` is renamed `to_parameter_list`, with no alias.
- breaking: `atomic_agentic.utils` re-exports only the parameter API (seven names). The async-loop helpers, `normalize_headers`, the name-filter helpers and `dataclass_record_to_dict` import from `atomic_agentic.utils.core`. `atomic_agentic.invokables` no longer exports `extract_io`, `parameter_overlap` or `parameter_collisions`.
- breaking: a callable with no usable name passed to `Tool(...)` (or to `Tool.of` or `to_tool`) raises `ToolDefinitionError`; it used to be named `unnamed_callable`. A callable with no docstring gets the description `"No description available."` everywhere.
- `ToolAgent.register_tool` and `register_tools` convert through the shared converter; the `tools` hint on the `ToolAgent` family is `MCPClientHub | A2AClientHub`.
- The three A2A host-server examples now use `A2AtomicExecutor`, and `06_to_tool_example.py` replaces `07_toolify_example.py` without its `python-a2a` sections.

### Removed

- breaking: `PyA2AtomicHost`, `PyA2AtomicClient`, `PyA2AtomicTool`, `PyA2AtomicToolResult`, `PyA2AtomicError` and `PyA2AtomicConnectionError` are removed, with `atomic_agentic.constants.python_a2a` and the `python-a2a` and `extras` install extras. Use `A2AtomicExecutor`, `A2AClientHub` and `A2AProxyTool`.
- breaking: servers deployed as `PyA2AtomicHost` cannot be reached by `A2AClientHub`; re-host them with `A2AtomicExecutor`.
- breaking: not carried over from the removed surface: runtime `register`/`remove` on a host (the executor registry is fixed at construction), a one-call `run_server`, a free-form `capabilities` mapping, the remote class name `invokable_type`, the `headers` setter (use `refresh(headers=...)`), and the proxy-tool `agent_card`, `headers` and `remote_metadata` properties (use `tool.client_hub`). An `A2AProxyError` for a failed remote task names the task state only.
- breaking: `to_tool`, `to_tools` and `ToolAgent.register_tools` no longer accept a `PyA2AtomicClient`.
- The `python-a2a` CI flavor, `examples/Tool_Examples/05_PyA2AtomicTool.py` and `atomic_agentic/invokables/core_api.py` are removed.

## [2.0.0a36] - 2026-11-21

Composites release (Stage 7). The five workflow classes become three in the new `atomic_agentic.composites` package: a mutable `Graph`, and `Pipeline` and `Router`, which are frozen and built over a private `Graph`. All three use the shared binding grammar from `utils/binding.py`. The `core` package was renamed `invokables` earlier in this release. The release is breaking for anyone who imports `atomic_agentic.workflows`, `atomic_agentic.core`, or any of the removed classes and exceptions below.

### Added

- `Graph` is a mutable node graph. Nodes are named by valid invokable names, edges are `(source, target)` pairs (a `str` target is a node, a callable or invokable target is a router), and `start` names the first nodes. Knobs are `returns` (`None` for the whole state, a `str` for one key, a list for a subset dict), `collision_handling_order` and `max_traversal_depth`. `return_type` is always `Any`. Nodes, edges and knobs change through mutators that validate before changing anything. Its result is `GraphResult`, whose `trace` holds the node names fired per superstep and is always populated.
- `Graph.add_sequence(nodes, *, start_from, end_at, repeat_until)` adds a chain, optionally bridged to existing nodes and looped until every `repeat_until` key matches state. `Graph.add_parallel(nodes, *, fan_out, fan_in)` adds independent branches.
- `Pipeline` is a frozen ordered chain of steps (each an entry or `(entry, binding)`) over a private `Graph`. It returns the plain `AtomicResult`. `Router` is a frozen selector plus a dict of routes over a private `Graph`; its `RouterResult` carries `route` (the selector's value) and `branch` (the chosen branch's name), and its `return_type` is the union of the branch types. Both accept an optional `parameters=` to declare inputs the first step or the selector does not.
- The shared binding grammar in `atomic_agentic.utils.binding` is used by graph nodes and pipeline steps as well as by `Agent`.
- `examples/Composite_Examples/` (five files) and three integration test files for the composites.

### Changed

- A `Pipeline` last step with a `str` binding returns the stored value typed `Any`, a list or dict binding returns a dict of the destination keys, and a bare last step returns its own response and return type.
- `SchemaError` is now a `ValueError`.
- `AtomicPipelineResearcher` replaces `AtomicWorkflowResearcher` in `examples/Agentic_Research/`.
- breaking: the `core` package is renamed `invokables`, with no alias.
- breaking: reaching `max_traversal_depth` with nodes still ready now raises `RuntimeError`; the `raise_on_depth_limit` knob is gone.

### Removed

- breaking: `SequentialFlow`, `ParallelFlow`, `RoutingFlow`, `IterativeFlow` and `GraphFlow`, the `Workflow` base, `WorkflowResult` and its subclasses, `StatePolicySpec` and the `include_trace` option are removed. Use `Graph`, `Pipeline` and `Router`.
- breaking: `atomic_agentic.workflows` and `atomic_agentic.models.workflows` are removed; import from `atomic_agentic.composites`.
- breaking: `WorkflowError`, `ValidationError` and `ExecutionError` are removed.
- The private helper `_simplify_type_set` is removed.
- `examples/Workflow_Examples/` is removed in favor of `examples/Composite_Examples/`.

## [2.0.0a35] - 2026-11-18

Prompts release (Stage 6). `PromptConfig` is replaced by `PromptTemplate`, an invokable, and every prompt-bearing parameter of an agent (`instructions`, `thinking_instructions`, `pre_invoke`, `post_invoke`) now takes a string, a callable or any `AtomicInvokable` through one conversion, so an agent can be used in any of them. `role_prompt` is renamed `instructions`, `pre_invoke` defaults to `"{prompt}"` and rejects `None`, and subclasses declare extra parameters through a `_extra_parameter_sources()` hook instead of an `extra_parameters` argument. The family prompts and the prompt defaults move into `atomic_agentic.constants.prompts`. The release is breaking for anyone who passes `role_prompt`, `extra_parameters` or `pre_invoke=None`, reads `ToolAgent.instructions` as a string, or imports prompt constants from their old modules.

### Added

- `atomic_agentic.core.PromptTemplate` is an invokable that renders a template string and returns `str`. Clean `{name}` fields (also `{name!r}`, `{name:spec}`) become parameters, in order of first appearance, of kind `POSITIONAL_OR_KEYWORD` and type `Any`; every other brace region is escaped into literal text. An explicit `parameters` list is exclusive and may carry `ParamSpec` entries. A blank template raises `ValueError`.
- `atomic_agentic.tools.to_invokable(obj, *, name, description)` turns a `str` into a `PromptTemplate`, a callable into a `Tool` and leaves an invokable unchanged; anything else raises `TypeError` naming the item.
- `instructions`, `thinking_instructions`, `pre_invoke` and `post_invoke` accept `str | callable | AtomicInvokable`. An agent may be used in any of them; it runs once per call of the outer agent and its parameters join the outer agent's signature. There is no cycle guard. The README gains an "Agents Inside Agents" section.
- `Agent._extra_parameter_sources()` returns the invokables whose parameters join the agent's signature, in priority order. `ToolAgent` and `ScratchpadAgent` use it for their instructions.
- `atomic_agentic.constants.prompts` (with `__all__`) holds the family prompts, the frame and thinking prose, and `DEFAULT_INSTRUCTIONS`, `DEFAULT_THINKING_INSTRUCTIONS` and `DEFAULT_PRE_INVOKE`.

### Changed

- `pre_invoke` defaults to the template `"{prompt}"`, so `prompt` is an ordinary discovered parameter (type `Any`, no description) and `agent(5)` reaches the model as `"5"`. Descriptions for template parameters come from building the `PromptTemplate` yourself.
- Discovered placeholder parameters are `POSITIONAL_OR_KEYWORD` (they were `KEYWORD_ONLY`), so `agent("hi")` works with the default pre stage.
- Instructions are rendered once per invoke, before the model call, and each receives only the parameters it declares. A string is used as written (no stripping); a required `instructions` of `None` or a blank string raises.
- `post_invoke` may still be `None`; a `str` post stage becomes a `PromptTemplate` named `<agent>_post_invoke`.

### Removed

- breaking: `PromptConfig` and `atomic_agentic.models.agents.prompts` are removed. Use `PromptTemplate`.
- breaking: `role_prompt` is renamed `instructions` on `BasicAgent` and `ScratchpadAgent`, with no alias. The `to_dict` key follows, and the `DEFAULT_ROLE_PROMPT` and `DEFAULT_THINKING_PROMPT` class attributes become the module constants `DEFAULT_INSTRUCTIONS` and `DEFAULT_THINKING_INSTRUCTIONS`.
- breaking: the `extra_parameters` argument is removed. Subclasses override `_extra_parameter_sources()` and set their attributes before `super().__init__()`.
- breaking: `pre_invoke=None` raises `TypeError`, `agent.pre_invoke` is never `None`, and `PROMPT_PARAM` is removed. A `str` stage is a `PromptTemplate`.
- breaking: `ToolAgent.instructions` returns an invokable (or `None`), not a string, and the agents' `to_dict` nests the invokable's own `to_dict`.
- breaking: `atomic_agentic.agents.prompts` is removed. Import the family prompts and the prompt constants (`DEFAULT_*`, the preambles and the directives) from `atomic_agentic.constants.prompts`, no longer from `atomic_agentic.constants.agents`.
- breaking: a non-`str` result from the instructions, the thinking instructions or the pre stage raises `TypeError` naming the item and the type (it was `AgentInvocationError`); a wrong-typed or `None` instructions argument raises `TypeError` at construction.

## [2.0.0a34.post2] - 2026-11-17

Agent binding and conversation API release (Stage 5). The response-binding
grammar that `Agent` used internally is now one shared helper, and the missing-
selector rule is explicit: agents skip a selector their response lacks, so the
caller's value stays as the fallback. Conversation management gets smaller:
`Agent.create_conversation` and `Agent.get_record` are removed, and a record is
looked up on the `Conversation` itself. The release is breaking for anyone who
calls either removed method.

### Added

- `Conversation.get_record(*, run_id=None, index=None)` returns one record by
  `run_id` (first match; none raises `ValueError`) or by `index` (negative
  indexes work; out of range raises `IndexError`). Exactly one argument is
  required.
- `atomic_agentic.utils.binding` holds the shared binding grammar:
  `normalize_binding` and `slice_response`. `slice_response` takes a required
  `on_missing` of `"skip"` or `"raise"`. `Agent` uses it with `"skip"`; workflows
  and graph nodes reuse it in a later release.

### Changed

- A conversation built by hand (`Conversation(...)`) and registered with
  `import_conversation` keeps `Conversation`'s own defaults. A `BasicAgent` with
  a `response_schema` still defaults its own conversations to `render_mode="j"`,
  but that default no longer reaches hand-built ones.

### Removed

- breaking: `Agent.create_conversation` is removed. Build the conversation and
  register it: `agent.import_conversation(Conversation(...), name=...)`. The
  preview limits and `render_mode` are `Conversation` constructor arguments.
- breaking: `Agent.get_record` is removed, along with its `conversation=` and
  `index=` forms and the scan across every conversation. Use
  `agent.get_conversation(name).get_record(run_id=...)` or `index=...`;
  `get_conversation()` with no name is the active conversation.

## [2.0.0a34.post1] - 2026-11-16

Signature sweep release (Stage 4). Every constructor now follows one rule: the
functional core first (`llm_engine`, `function`, the hub or client, the steps),
then the stages and bindings, then memory, then a `*` and the class-specific
knobs. `namespace` is gone from every invokable, `return_type` is a tuple of
type names, tool aliases are gone, and agents record by default. The release is
breaking for anyone who passes `namespace`, relies on the old positional order
of an agent or proxy-tool constructor, registers tools with `alias=`, or reads
`AgentRecord.agent_id`.

### Added

- `("Any",)` is the `return_type` of an agent that has no post stage.
- Auto-wrapped stages carry their agent's name: `<agent>_pre_invoke` and
  `<agent>_post_invoke`. A stage that is already an invokable keeps its own name.

### Changed

- breaking: `namespace` is removed from every constructor (tools, agents,
  engines, workflows), from `to_dict`, `toolify` and `batch_toolify`.
  `full_name` is the derived `Type.name`, used for logs, errors and
  `invoker_id`.
- breaking: `return_type` is a sorted, deduplicated tuple of strings, like
  `ParamSpec.type`. It accepts a string (one member), or a tuple, list or set of
  strings. Remote metadata (A2A skill, PyA2A and MCP tool metadata) carries it as
  a list. The MCP `List[ContentBlock]` return type is now `list[ContentBlock]`.
- breaking: `MCPProxyTool` and `PyA2AtomicTool` take the hub or client first:
  `(client_hub, remote_name, name=None, description=None)`. `name` defaults to the
  remote name and `description` to the remote tool's own. `toolify(component,
  name, description, *, remote_name)` takes `name` and `description` positionally.
- breaking: agent constructors follow one order: `name, description, llm_engine`,
  the prompt slot (`role_prompt` or `instructions`), `thinking_instructions` and
  `tools` where they exist, `pre_invoke, post_invoke`, the three binding knobs,
  `use_runtime_context`, `record_enabled`, `records_window`, then `*` and the
  class-specific knobs (limits, `fail_fast`, `response_schema`, `thinking_rounds`,
  `stop_early`). Positional callers past `llm_engine` must switch to keywords.
- breaking: `inputs_to_context`, `response_to_context` and `response_to_post`
  default to `()`. `None` raises `AgentError`, and an empty binding is exposed as
  `{}` instead of `None`.
- breaking: `record_enabled` defaults to `True` on `ToolAgent`, `PlanActAgent`,
  `ReActAgent` and `ScriptActAgent`; pass `record_enabled=False` for the old
  behavior.
- breaking: `AgentRecord.agent_id` is renamed `agent_name`. It still holds the
  writing agent's `full_name`.
- breaking: the toolbox key is always `tool.name`. `register_tool` and
  `register_tools` lose `alias` and `aliases`, and `register_tool` loses
  `description`. Build a differently named tool with `toolify(fn, name=...)`.
  The `actions_context` prompt renders each tool's own signature.
- breaking: the subclass hook `_validate_effective_tool_id` is renamed
  `_validate_tool_name`.
- breaking: `IterativeFlow.max_iterations` and `Workflow.include_trace` are
  keyword-only.
- A duplicate tool name inside one `register_tools` batch raises "duplicate tool
  name in incoming batch".

### Removed

- breaking: `AtomicInvokable.fullname_signature`. `signature` is unchanged apart
  from rendering the tuple return type.
- breaking: the constants `RETURN_TOOL_FULL_NAME` and `RETURN_TOOL_NAMESPACE`.
- The construction-time check that `pre_invoke` returns a string.

## [2.0.0a34] - 2026-11-15

Invocation lifecycle release. `AtomicInvokable.invoke` and `async_invoke` are now
concrete: they log, filter inputs once, stamp timing and build the result, while
subclasses supply only the work in `_invoke_impl` and `_async_invoke_impl`,
which return a payload dict. Result envelopes lose `run_id` and `instance_id`,
and `elapsed_s` becomes the derived `elapsed_time`. The release is breaking for
anyone who subclasses `AtomicInvokable`, `Tool`, `Agent` or `Workflow`, or who
reads `run_id`, `elapsed_s` or `instance_id` from a non-agent result.

### Added

- `AtomicResult.elapsed_time`, derived from `started_at` and `ended_at`.
- A per-instance `log_level` on every invokable (default `DEBUG`, `None`
  disables the start and finished logs).

### Changed

- breaking: subclasses of `AtomicInvokable` implement `_invoke_impl` and
  `_async_invoke_impl` instead of overriding `invoke`/`async_invoke`. Each hook
  receives already-filtered inputs and returns a payload dict with a required
  `result` key plus any fields its result class adds.
- breaking: the result class is a `result_cls` class attribute. `make_result`
  is removed from every class, including the MCP and A2A proxy tools.
- breaking: `Tool.execute` and `async_execute` return a payload dict
  (`{"result": ...}`), not the bare value.
- breaking: `run_id` is removed from `AtomicResult`. It exists only on agent
  results (`AgentResult`) and agent records, where it still keys
  `get_record(run_id=...)`.
- breaking: `elapsed_s` is replaced by the derived `elapsed_time`.
- breaking: `instance_id` is removed. `invoker_id` on a result is the
  invokable's `full_name`, and `AgentRecord.agent_id` is the writing agent's
  `full_name`.
- breaking: `Agent.result_from_task` is renamed `result_payload_from_task` and
  returns a payload dict instead of a result.
- Start and finished messages are logged at `DEBUG` instead of `INFO`.
- Workflows keep their `_run`/`_async_run` protocol and `ExecutionError`
  wrapping; each flow's fixed result fields are now returned from those methods.

### Removed

- breaking: `AtomicInvokable._invoke_lock` and the agent registry locks.
- Per-class `make_result` overrides and the default thread-offload
  `async_invoke`.

## [2.0.0a33.post2] - 2026-11-15

Invokable cleanup release. `Command` and `StructuredInvokable` are removed
along with their result classes and `PackagingError`, so `AtomicInvokable` is
the only class left in the invokable module. A `Tool` whose parameter defaults
are set now covers the fixed-input case `Command` served, through two new
`AtomicInvokable` methods. Seven modules were renamed to snake_case. The release
is breaking: the removed classes, and the deep-path imports of the renamed
modules.

### Added

- `AtomicInvokable.set_defaults(mapping)` and `remove_defaults(names)` set or
  clear parameter defaults after construction. Each validates the final state
  and applies it in one step (`ValueError` for an unknown or variadic name,
  `SchemaError` for a parameter-order violation), and a wrapper's defaults never
  reach the invokable it wraps.
- README "Shaping a Step's Output" (the dict-returning step pattern for
  workflows) and "Running the Tests" (offline suite and coverage commands).

### Changed

- breaking: the modules were renamed, so deep-path imports must change:
  `atomic_agentic.core.Invokable` to `core.atomic_invokable`, `tools.Toolify` to
  `tools.toolification`, `mcp.MCPClientHub` to `mcp.mcp_client_hub`,
  `a2a.A2AClientHub` to `a2a.a2a_client_hub`, `a2a.A2AtomicExecutor` to
  `a2a.a2atomic_executor`, `a2a.PyA2AtomicClient` to `a2a.py_a2atomic_client` and
  `a2a.PyA2AtomicHost` to `a2a.py_a2atomic_host`. Imports from the packages
  (`from atomic_agentic.a2a import A2AClientHub`) are unchanged.
- The `AtomicInvokable` constructor copies the parameter list it is given, so a
  subclass never aliases the caller's list. `ParamSpec` documents that defaults
  are shared by reference, like Python function defaults.
- `SchemaError` is documented as the error for a malformed parameter schema or
  a parameter-order violation.
- The workflow examples and tests build steps from plain dict-returning `Tool`s,
  or an agent's `post_invoke` with `response_to_post`. The agent-pipeline
  integration tests were renamed `test_agent_basic_pipeline.py` and
  `test_live_agent_basic_pipeline.py`.

### Removed

- breaking: `Command` and `CommandResult`. Use a `Tool` with defaults set
  through `set_defaults`. Parameters that have a default stay visible to a
  `ToolAgent`'s model.
- breaking: `StructuredInvokable` and `StructuredResult`. Return a dict from the
  step function, or give an agent a `post_invoke` and `response_to_post`. The
  `RAISE`/`DROP`/`FILL` packaging controls have no replacement.
- breaking: `PackagingError`. The exceptions package exports 21 classes.
- `examples/Invokable_Examples/` and the README "Structured Output" section.

## [2.0.0a33.post1] - 2026-11-15

Packaging release. LLM provider SDKs leave the core install and become
per-provider extras, and their version caps were verified against live
providers across every SDK major in range. A CI workflow now tests the core
install and each extra on its own. The release is breaking in three ways:
provider SDKs are no longer installed by default, `AnthropicEngine` no longer
takes `temperature`, `top_p` or `top_k`, and the minimum Python is now 3.11.

### Added

- Per-provider extras: `openai`, `anthropic`, `gemini`, `mistral`, `litellm`,
  `llama`, plus `all_llm` for every provider. `dev` (test tooling) and
  `extras` (`python-a2a` plus `dev`) are also defined.
- `.github/workflows/tests.yml`: the offline suite on Python 3.11 and 3.12
  across core only, each single extra, and all providers together (llama is
  left out because it builds from source).
- Tests that need an optional SDK skip when it is not installed, so each extra
  can be tested on its own.

### Changed

- breaking: LLM provider SDKs are no longer core dependencies. Core is `mcp`,
  `a2a-sdk[grpc]` and `httpx`; install `atomic-agentic[openai]` (or the
  matching extra) for the engine you use.
- breaking: `AnthropicEngine` no longer takes `temperature`, `top_p` and
  `top_k`; pass them through `extra_body`. `anthropic` 2.x rejects all three
  sampling fields.
- breaking: the minimum Python is now 3.11 (was 3.10); CI covers 3.11 and 3.12.
- `huggingface-hub` cap for the `llama` extra raised to `<3` (2.x verified for
  `hf_hub_download`). `litellm` caps it at `<2`, so installing `llama` together
  with `litellm` (or `all_llm`) resolves to 1.x; `llama` alone gets 2.x.
- Caps raised after live per-major verification: `anthropic<3`,
  `google-genai<4`, `mistralai<4`; `litellm>=1.108`; `httpx` is declared
  explicitly with its cap relaxed to `<1`.
- A missing or unimportable provider SDK now raises an error that names the
  package and the extra to install.
- `GeminiEngine`: a caller's `http_options` no longer discards the engine's
  timeout (the caller's value wins). On `google-genai` 3.x the SDK defaults to
  API `v1`; pass `http_options={"api_version": "v1beta"}` for the Gemini 2.5
  models.
- `MistralEngine` retries raw `httpx`/`httpx2` transport errors.
- README installation section rewritten around the extras.
- Examples pin `http_options={"api_version": "v1beta"}` for Gemini 2.5 models,
  and the `python-a2a` examples note the extra they need.

### Fixed

- `examples/Tool_Examples/a2a_sdk_atomic_host_server.py` filtered for `sqrt` and
  `mean` in a list that did not contain them; it now searches all three math
  tool lists.
- `AnthropicEngine` text and code attachments now send `media_type:
  "text/plain"` on the `document` block.

### Deprecated

- `PyA2AtomicClient` and `PyA2AtomicHost` (the `python-a2a` surface) are now
  behind the optional `python-a2a` extra and emit a `DeprecationWarning` on
  construction. They are removed in the final 2.0.0 release; use
  `A2AClientHub` and `A2AtomicExecutor` (a2a-sdk) instead.

### Removed

- `requirements.txt` (stale; `pyproject.toml` is the single source of
  dependencies).

## [2.0.0a33] - 2026-11-11

This release gives agents durable, conversation-owned memory. A `Conversation`
now owns its records, its named context variables and its rendering budgets;
the agent owns policy: what to bind into context, from where, and in what
order to show it. Context is rendered to the model as a labeled, marker-framed
block, the invoke lifecycle is a sequence of public steps, and one
conversation can be shared by several agents of any type. The tool-calling
families (`PlanActAgent`, `ReActAgent`, `ScriptActAgent`) now keep their
result bindings and constants in that same context, and `ThinkingAgent`
becomes an abstract base with a new concrete `ScratchpadAgent`. This is a
breaking release across most of the agent memory surface: conversation
management, record shape, binding parameters, tool-agent construction and
the bundled prebuilt tools all change.

### Added

- `Conversation` model: owns `records`, a `context` of named variables, three
  preview limits (`response_preview_limit`, `prompt_preview_limit`,
  `context_preview_limit`; `None` unlimited, `0` hidden) and a history
  `render_mode`. It has its own lock and can be shared by several agents of
  any type.
- `ContextVariable` (`name`, `value`, `description`, `readonly`, `render_mode`,
  `preview_limit`): `readonly` variables are never overwritten;
  `preview_limit` can only tighten the conversation's limit.
- Conversation context API: `remember` (add only), `update`, `describe`
  (both return `False` for a readonly variable), `forget`, and atomic
  `remember_many`/`forget_many`.
- `Agent.import_conversation(conversation, *, name)` to share a conversation
  between agents, `Conversation.slice(start, end)` for an independent copy,
  `Agent.switch_conversation`, `Agent.remove_conversation`, and
  `Agent.get_record(run_id=, conversation=, index=)`.
- Three explicit binding routes on every agent: `inputs_to_context`,
  `response_to_context` and `response_to_post`. `use_runtime_context=True`
  adds a `**runtime_context` parameter whose keys are written to context for
  that call.
- `pre_invoke` and `post_invoke` are optional. With no pre stage the prompt
  comes from a built-in `prompt` parameter; with no post stage the generated
  response is returned as-is.
- Context rendering: the current prompt is always wrapped in
  `==== USER TASK PROMPT [START] ====` markers, preceded (when the call has
  context) by a `RUNTIME CONTEXT` block of labeled entries, with value
  formats `s`/`r`/`a`/`j`/`p`, truncation notes, and forged markers elided
  from prompts, values and descriptions.
- `ScratchpadAgent`: the concrete thinking agent (the former `ThinkingAgent`
  body), with a required construction-time `thinking_rounds` and an optional
  `stop_early` mode where the model decides when to stop thinking.
- `ThinkingAgentResult.thoughts_produced`.
- `LLMEngine.model_data`: configured model identity, available without an LLM
  call.
- `AgentRecord.run_id`, `started_at`, `ended_at` and `agent_id` (the writing
  agent).
- New examples: `Agent_Examples/09_Shared_Conversation_Context.py`,
  `Thinking_Examples/04_ScratchpadAgent_StopEarly.py`, and a single shared
  `examples/shared_engine.py`.

### Changed

- breaking: `Agent.get_conversation()` returns the stored `Conversation`
  object instead of a list of records; its `turns` argument is gone.
- breaking: `create_conversation(name, *, ...)` returns the new
  `Conversation` and raises `ValueError` on a bad or taken name (it used to
  return `False` on a collision). Conversation names no longer have a
  "must not end in `_<digits>`" rule.
- breaking: `set_active_conversation` is now `switch_conversation`;
  `delete_conversation` is now `remove_conversation` and returns the removed
  `Conversation`.
- breaking: `context_enabled` is now `record_enabled` (the write axis);
  `records_window` stays the read axis, and the two are independent.
- breaking: `post_result_key` is replaced by `response_to_context`,
  `response_to_post` and `inputs_to_context`. A bound name that matches a
  `post_invoke` parameter no longer doubles as a context name; context never
  feeds `pre_invoke`, `post_invoke` or system-prompt placeholders.
- breaking: `**kwargs` is rejected in `pre_invoke`/`post_invoke`, except a
  parameter named `runtime_context`.
- breaking: `response_preview_limit` moves from `Agent.__init__` and every
  agent family onto the conversation
  (`agent.get_conversation().response_preview_limit = 500`).
- breaking: `render_turn` takes `response_preview_limit`,
  `prompt_preview_limit` and `render_mode` from the conversation.
- breaking: history now replays prior responses with `render_mode="s"` by
  default, so a dict or list response appears as Python `str` syntax; a32
  replayed it as JSON. Set `conversation.render_mode = "j"` to get JSON back
  (`BasicAgent` does this by default when it has a `response_schema`). A cut
  response now ends with `...[truncated: N of M chars shown]` instead of a
  bare `...`.
- breaking: `AgentRecord.final_result` is removed; capture the processed
  result from `invoke()`'s return. `LLMRecord.system_prompt_name` is removed.
- breaking: `ThinkingAgent` is an abstract base; the concrete agent is
  `ScratchpadAgent`. `thinking_rounds` is a required construction argument
  (no longer an invoke parameter), `thinking_llm_engine` and
  `thinking_rounds_limit` are removed, and `ThinkingAgentResult
  .thinking_rounds_used` is now `thoughts_produced`.
- breaking: the tool-calling families (`PlanActAgent`, `ReActAgent`,
  `ScriptActAgent`) no longer have a constants API (`constants`,
  `constant_aliases`, `constant_descriptions`, `register_constant*`); put a fixed value in a readonly context variable
  with `conversation.remember(name, value, readonly=True)`. `K_`-prefixed
  constant names are gone, and `tool_instructions` is now `instructions`.
  Result bindings live in the call's context, shown to the model as
  `$name` entries; each earlier turn's result is a hidden, readonly
  `task_result_i` entry.
- breaking: `regeneration_limit` counts rejected attempts per generation
  (the run total stays on `regenerations_used`), `tool_concurrency_limit` is
  no longer a `ReActAgent` parameter, and `PlanActAgent` rejects tools
  registered as `return` or `rhs_assign`.
- breaking: `ScriptActAgent` allows an explicit list of Python builtins
  instead of everything except a blocklist.
- breaking: `Agent.to_dict()` no longer includes `conversations`.
- `AgentRecord.children` can gain siblings from different agents on a shared
  conversation; `prev`/`children` are provenance only, and turn selection
  never reads them.
- Concurrent commits to one conversation append in commit order under the
  conversation's lock; there is no implicit fork.
- The agent invoke lifecycle is public steps: `filter_inputs`, `create_task`,
  `summarize`, `pre_process`, a `think`/`prepare`/`act` loop,
  `post_process`, `record`.
- Examples reorganized: `ThinkingAgent_*` examples renamed
  `ScratchpadAgent_*`, the per-directory `shared_engine.py` files merged, and
  the `record_enabled` examples renamed.

### Removed

- breaking: `fork_conversation` and implicit fork-on-invoke. To branch, share
  or copy a conversation with `import_conversation` and `slice`.
- breaking: `run_id` as an `invoke()` parameter (it remains on every result
  and on `get_record`).
- breaking: `build_messages`, `get_reserved_parameters`, `stringify_result`
  and the underscore lifecycle helpers (`_initialize_task`,
  `_resolve_context`, `_commit_emit`, `_render_historic_messages`,
  `build_result_from_record`), with no aliases.
- breaking: `atomic_agentic.tools.prebuilt` (`BASIC_MATH_TOOLS` and the
  console tools). The same tools now live in `examples/prebuilt_tools.py`.
- breaking: `AgentTask.cache` and `AgentTask.constant_values`; use
  `task.context`.

## [2.0.0a32] - 2026-10-05

This release rewrites `PlanActAgent` and `ReActAgent` from the ground up onto
a single shared, sigil-based JSON call grammar, renames `ScriptAgent` to
`ScriptActAgent`, and introduces a new abstract `ToolAgent` base class that
unifies tool/constant registration, execution knobs, and shared rendering
across all three concrete tool-calling agent families (replacing a
short-lived, now-removed `JsonToolAgent` tier introduced earlier in this
release's own development). Both rewritten agents move from hand-parsed,
prompted JSON onto native `output_structure` strict-mode schemas, gain real
per-tool usage reporting, and `ScriptActAgent` drops its voluntary `# PAUSE`
self-continuation in favor of a bounded, framework-driven repair mechanism. A
new, optional `tool_instructions` construction-time field lets any
`ToolAgent` bake standing behavioral guidance into construction instead of
repeating it in every task prompt. An exploratory fourth agent family
(`DagAgent`) was fully built and live-tested across five providers during
this release's design process, then removed once its design was fully
absorbed into the rewritten `PlanActAgent`/`ReActAgent`. This is a breaking
release: `ScriptAgent` no longer exists (renamed `ScriptActAgent`),
`JsonToolAgent` no longer exists (absorbed into `ToolAgent`), and
`batch_register` is removed in favor of `register_tool`/`register_tools`.

### Added

- `tool_instructions: str | PromptConfig | None` -- new optional
  construction-time field on `ToolAgent`, shared by `PlanActAgent`/
  `ReActAgent`/`ScriptActAgent`. Lets a user describe standing rules for how
  an agent should use its registered tools (e.g. "always call the outliner
  first, then alternate reviewer/writer") once at construction instead of
  repeating it in every task prompt. Any `{name}`-style placeholder it
  contains becomes a real, per-invocation agent parameter rendered against
  that invocation's own inputs -- mirrors `BasicAgent.role_prompt`/
  `ThinkingAgent.thinking_instructions`.
- New abstract `ToolAgent(Agent, ABC)` base class -- the shared ancestor of
  `PlanActAgent`, `ReActAgent`, and `ScriptActAgent`. Owns tool registration
  (`register_tool`/`register_tools`/`list_tools`/`has_tool`/`get_tool`/
  `remove_tool`/`clear_tools`), constant registration, and the execution
  knobs common to all three (`tool_calls_limit`, `regeneration_limit`,
  `tool_concurrency_limit`).
- `ToolAgentRecord.usage_report()` / `ToolAgentResult.usage_report` -- a
  shared, per-tool-name dispatch/failure usage report now available on every
  `ToolAgent` family, not just `ScriptActAgent`'s own prior breakdown.
- New examples: `ReAct_Examples/04_incident_responder.py`,
  `ScriptAct_Examples/06_replanning_demo.py`; a shared, provider-switchable
  `shared_engine.py` added to the `PlanAct_Examples/` and `ReAct_Examples/`
  directories (`ScriptAct_Examples/` already had its own).

### Changed

- breaking: `ScriptAgent` is renamed `ScriptActAgent`; its examples moved
  from `examples/ScriptAgent_Examples/` to `examples/ScriptAct_Examples/`.
- breaking: `PlanActAgent` and `ReActAgent` are substantially rewritten --
  both move from a hand-rolled, prompted-JSON placeholder grammar onto a
  native `output_structure` strict-mode JSON schema with `$name`-sigil value
  resolution (the same resolution mechanism `ScriptActAgent` already used).
  Their task/record/result shapes, system prompts, and internal call
  representation all changed; their public construction and
  `.invoke()`/`.async_invoke()` contracts are unchanged.
- breaking: `JsonToolAgent` (a short-lived intermediate tier introduced
  earlier in this release's own development) no longer exists -- its
  registration/constants/limits surface was absorbed directly into the new
  `ToolAgent` base.
- breaking: `batch_register` is removed. Use `register_tool`/`register_tools`
  (alias-based, available uniformly on every `ToolAgent`) instead.
- `ScriptActAgent` no longer supports a voluntary `# PAUSE` self-continuation
  -- a plan either completes or fails and triggers a bounded,
  framework-driven repair round (`replanning_limit`), matching the recovery
  mechanism `PlanActAgent`/`ReActAgent` also use for execution failures.
- breaking: `CodeStatement` is renamed/generalized to `ToolStatement` -- now
  the shared statement representation across all three tool-calling agent
  families, each concrete statement representable as both a JSON dict and
  reconstructed Python source.
- Registered constants keep their `K_`-prefixed wire name, but a new result
  name is now rejected only if it actually collides with a real registered
  constant or an actual `task_result_N` entry this run -- not merely for
  looking `K_`-prefix-shaped.

### Fixed

- Six unconditional debug `print()` statements left in `PlanActAgent`/
  `ReActAgent` from this release's own development (dumping raw
  LLM-generated plan/step JSON to stdout every round) replaced with proper
  `logger.debug(...)` calls.
- `tools/prebuilt.py`'s `log_trace` tool called a `logging.TRACE` level that
  does not exist in Python's standard library -- always raised
  `AttributeError`. Removed outright, along with its entry in
  `CONSOLE_TOOLS`.
- `examples/Tool_Examples/math_host_server.py` and
  `inter_agent_host_server.py` still called the removed `batch_register` API
  and would crash immediately -- updated to `register_tools(...)`.
- `README.md`'s `ScriptAgent` quickstart was left over from `v2.0.0a30` and
  never updated for this rename -- it imported the no-longer-existing
  `ScriptAgent`/`MATH_TOOLS` names and pointed at the old
  `examples/ScriptAgent_Examples/` path. Fixed to `ScriptActAgent`/
  `BASIC_MATH_TOOLS`/`examples/ScriptAct_Examples/`, and its stale "superseded
  by ScriptAgent" note on `PlanActAgent`/`ReActAgent` replaced with an
  accurate description of the two classes' actual difference.

### Removed

- `examples/ScriptAgent_Examples/05_reactive_codewriter.py` -- removed, not
  carried over into `ScriptAct_Examples/` (the directory's remaining
  examples were renumbered after its removal).
- `tools/prebuilt.py`'s dead `is_in`/`if_else_select` functions (never
  wrapped in a `Tool` or registered anywhere).
- `utils/agents.py::extract_dependencies` -- fully dead code referencing
  placeholder constants that no longer exist anywhere in `src/`.
- The exploratory `DagAgent` class, its dedicated models/utils, and its wire
  schema -- fully built and live-tested across five providers during this
  release, then removed once its design (native `output_structure`
  strict-mode planning, `$name`-sigil resolution) was fully absorbed into
  the rewritten `PlanActAgent`/`ReActAgent` instead of shipping as a
  separate fourth agent family.

## [2.0.0a31] - 2026-09-17

This release rebuilds `SelfAskAgent` into `ThinkingAgent`: a renamed,
substantially reworked reasoning agent with a genuinely free-form thinking
phase, an optional secondary "thinking" LLM engine, optional schema-
constrained thinking rounds, a reserved per-invocation `thinking_rounds`
parameter that replaces the old round-count/early-exit mechanism entirely,
and a new construction-time ceiling protecting against runaway cost when
the agent is registered as a tool under an orchestrating LLM. Alongside
it, `BasicAgent` gains a `response_schema` knob for schema-constrained
replies, AA's LLM-result type contract widens to cover every JSON-
decodable type, the long-standing `assistant_response_source` knob is
removed, and the `openai`/`anthropic`/`mcp` provider adapters are verified
and repaired against their latest major SDK versions. A dedicated code-
integrity audit also found and fixed a real bug where structured replies
were corrupting multi-turn conversation history. This is a breaking
release: `SelfAskAgent` no longer exists (renamed and substantially
reshaped as `ThinkingAgent`), and `assistant_response_source` is removed
entirely.

### Added

- `ThinkingAgent` (renamed from `SelfAskAgent`) gains three new
  construction-time knobs: `thinking_llm_engine` (optional secondary
  engine used for thinking rounds only, mutable, falls back to the main
  engine); `thinking_schema` (optional, frozen structured-output schema
  applied to thinking rounds, fully independent of `response_schema`);
  and `thinking_rounds_limit` (optional, mutable ceiling on the runtime
  `thinking_rounds` parameter -- exceeding it raises, and the limit is
  surfaced to an orchestrating LLM via a new description addition).
- `BasicAgent`/`ThinkingAgent` gain `response_schema: dict | None` -- a
  construction-time, frozen structured-output schema applied to the reply
  phase.
- New examples: `examples/Agent_Examples/08_Response_Schema_Demo.py` and
  a fully rewritten `examples/Thinking_Examples/01-03_ThinkingAgent_*.py`
  (replacing the old `SelfAsk` examples).

### Changed

- breaking: `SelfAskAgent` is renamed `ThinkingAgent`, with a
  substantially reworked thinking phase:
  - `max_thinking_rounds`/`thoughts_per_round` construction parameters are
    removed. Round count is now the reserved, per-invocation
    `thinking_rounds` runtime parameter (default `1`), passed to
    `invoke()`/`async_invoke()` the same way `run_id` is.
  - The model's voluntary early-exit signal (`STOP_THINKING_SENTINEL`) is
    removed entirely -- an invocation always runs exactly the requested
    number of thinking rounds, with no early exit.
  - Category-marked (`[CATEGORY] content`) thought parsing and the
    `AgentThought` class are removed. A thinking round's stored value is
    now the engine's raw output directly -- a `str` by default, or any
    JSON-decodable value when `thinking_schema` is set.
  - `get_thoughts()` and the `thoughts` property are removed. Thought
    content is now read directly off `ThinkingAgentRecord.thoughts` (e.g.
    `agent.get_conversation(turns=1)[0].thoughts`) instead of a dedicated
    lookup method.
  - `ThinkingAgentRecord`'s `thoughts_start`/`thoughts_end` span-index
    fields are replaced by a `thoughts: tuple[...]` field holding the
    actual content; `ThinkingAgentResult`'s equivalent span fields are
    replaced by a derived `thinking_rounds_used: int`.
  - `ThinkingAgentError` is removed -- a thinking round's output is stored
    unconditionally now, with no failure mode left to raise for.
- breaking: `assistant_response_source` (`"raw" | "final"`) is removed
  from `Agent` and every subclass -- turn history always renders the
  LLM's own raw output now.
- `LLMEngine.extract()`/`LLMResult.result`/`BasicAgent`'s reply-phase
  result guard widen to accept the full JSON-decodable closure (`str,
  int, float, bool, list, dict, None`), not just `str, list, dict`.
- `openai`, `anthropic`, and `mcp` provider adapters verified and
  repaired against their latest major SDK versions; dependency pins
  widened accordingly (`openai>=2.45,<4`, `anthropic>=0.116.0,<2`,
  `mcp>=1.25,<3`).

### Fixed

- `Agent.render_turn` rendered a structured (non-`str`) `generated_response`
  via Python's `repr()` instead of JSON when replaying it into multi-turn
  history, producing invalid JSON syntax that was fed back into the model
  on the next call. Now renders it as proper JSON.
- Removed a confirmed-dead, unreachable type guard in `BasicAgent.act`/
  `async_act` (already enforced upstream by `LLMEngine`/`LLMResult`).

## [2.0.0a30] - 2026-09-13

This release ships `ScriptAgent`, a new agent family that plans by writing
native, restricted-grammar Python statements instead of JSON tool calls --
combining CodeAct-style code-writing with call-dependency-graph batching so
independent calls in the same plan execute concurrently. It also
rearchitects `Agent`'s conversation history from one flat record list into
named, forkable conversations, and moves MCP/A2A tool- and skill-discovery
filtering down into the client hub itself. This is a breaking release:
conversation-history storage and lookup changed shape, and
`ToolAgent.batch_register`'s `remote_names` filtering was removed in favor
of the new hub-level filters.

### Added

- `ScriptAgent` (`agents/script.py`) -- a new `Agent` subclass that plans in
  one adaptive generation: the model writes a sequence of Python-style
  statements (assignments, bare calls, a terminal `return`) calling
  registered tools, a curated set of approved Python builtins, and
  attribute/method access on already-resolved values. Statements with no
  data dependency on each other are batched and dispatched concurrently,
  inferred automatically from a call-dependency graph over the plan;
  `tool_concurrency_limit` bounds how much of that inferred concurrency is
  actually used (`None` = fully concurrent, `1` = fully sequential, matching
  a CodeAct-style posture). The model self-inserts `# PAUSE` markers
  wherever it's genuinely uncertain the remaining plan still holds; a parse
  failure, an argument-resolution failure, or a tool-execution failure all
  trigger the same reactive-continuation mechanism automatically, re-
  invoking the planner with a snapshot of the work already done rather than
  aborting the run. Construction-time surface: `tools=`/`constants=`/
  `constant_aliases=`/`constant_descriptions=` for registration,
  `tool_calls_limit` (a silent structural backstop, no prompt-visible
  budget), `planning_rounds_limit` (default `25`), `regeneration_limit`
  (default `5`), `tool_concurrency_limit`. The grammar accepts positional,
  keyword, `*args`, and `**kwargs` unpacking mirroring real Python calling
  conventions, but deliberately rejects `for`/`while` loops, comprehensions,
  and lambdas outright -- no loop/control-flow semantics are supported.
  New `BlackboardParseError`/`DependencyFailedError` exceptions.
- `examples/ScriptAgent_Examples/` -- six new example scripts (approved-
  builtin usage, async planning, an agentic story builder, a planner/
  delegator pipeline, a reactive writer/reviewer loop resolved via
  checkpoint continuation, and a cross-invocation trig chatbot) plus a
  shared engine-construction helper.
- `MCPClientHub`, `A2AClientHub`, and `PyA2AtomicClient` gain construction-
  time `include_names`/`exclude_names` allow/deny-list filtering on their
  tool/skill discovery surface (`list_tools`/`get_atomic_skills`/
  `list_invokables`). Filtering is discovery-only -- it does not gate
  `call_tool`/`call_atomic_skill`/`call_invokable` directly.
- `Agent` conversation-management API: `create_conversation(name)`,
  `fork_conversation(conversation_id, run_id, fork_name=None)`,
  `set_active_conversation(key)`, `delete_conversation(key)`, plus new
  `active_conversation`/`conversation_names` read-only properties.
- `AgentRecord.children: list[AgentRecord]` -- the forward-pointing
  counterpart to the existing `prev` field, making record history a
  doubly-linked tree rather than a singly-linked chain. A record with more
  than one child marks a fork point where more than one conversation
  continued from the same point in history.
- `ToolAgent`, `PlanActAgent`, and `ReActAgent` now emit a `FutureWarning`
  on construction, naming `ScriptAgent` as the forward migration path (no
  removal timeline committed, no behavior change).

### Changed

- breaking: `Agent`'s history storage is rearchitected from one flat
  `records` list into named, independently-addressable conversations
  (`self._conversations: dict[str, list[AgentRecord]]`, seeded with a
  single `"default"` conversation at construction). The `records` property
  is removed.
- breaking: `Agent.get_conversation()`'s first parameter is renamed
  `conversation_id` and changes meaning -- it now selects a conversation by
  name (a plain dict-key lookup) rather than a starting record by `run_id`
  (a `prev`-chain walk). An unknown conversation raises
  `AgentInvocationError`.
- breaking: `run_id` passed to `invoke()`/`async_invoke()` now resolves
  only within the *active* conversation; an unresolvable `run_id` now
  raises `ValueError` (previously `AgentInvocationError`). Continuing from
  a record that already has children now automatically forks a new
  conversation instead of extending the existing one in place.
- breaking: `Agent.clear_memory()` now resets *all* conversations back to a
  single empty `"default"` conversation, rather than clearing one flat
  record list.
- breaking: `context_enabled=False` (or `records_window=0`) invocations no
  longer store any record anywhere -- previously a record was still
  appended for observability even with context disabled.
- breaking: `ToolAgent.batch_register()`'s `remote_names` parameter is
  removed -- use the new hub-level `include_names`/`exclude_names`
  filtering instead.
- `AtomicInvokable` gains a `fullname_signature` property alongside the
  existing `signature`, and both now correctly render `/`/`*` calling-
  convention markers (positional-only, keyword-only) instead of showing
  every non-variadic parameter identically.

## [2.0.0a29] - 2026-08-21

Every LLM provider adapter now supports provider-native, schema-constrained
structured output through one consistent mechanism on the base `LLMEngine`
class — no new engine subclasses. This is a breaking release:
`LLMEngine.return_type` widens unconditionally for every instance, and the
abstract text-extraction hook subclass authors must implement is renamed
and re-signatured. An internal schema auto-pruning mechanism was built
during development and removed again before release, in favor of
forwarding caller schemas unmodified and letting an illegal keyword fail as
that provider's own native error.

### Added

- `output_structure: dict[str, Any] | None` — new runtime parameter on
  every `LLMEngine.invoke()`/`async_invoke()` call, requesting
  schema-constrained structured output for that call. Supported across all
  six engines: `OpenAIEngine`, `GeminiEngine`, `AnthropicEngine`,
  `MistralEngine`, `LlamaCppEngine`, `LiteLLMEngine`.
- `OpenAIEngine`/`MistralEngine` gain a mutable `strict: bool` property
  governing structured-output schema-conformance strictness, read fresh at
  call time (not baked in at construction).
- New example `examples/LLM_Examples/05_structured_output_demo.py`,
  demonstrating `output_structure` end to end across all five non-LiteLLM
  engines.
- `LLAMA_MODEL_PATH` environment variable, read by every example that
  constructs `LlamaCppEngine`: when set, the local model file is used
  directly instead of being re-resolved through Hugging Face on every run.

### Changed

- breaking: `LLMEngine.return_type` widens unconditionally from `"str"` to
  `"str | list[Any] | dict[str, Any]"` for every engine instance, whether
  or not a given caller ever uses `output_structure`.
- breaking: the abstract `LLMEngine._extract_text(response) -> str` hook
  subclasses must implement is renamed to `_extract_result(response,
  requested_structured) -> str | list[Any] | dict[str, Any]`. Any direct
  `LLMEngine` subclass outside this package must update its override.
- `LLMResult.result` now accepts `str | list | dict` (was `str`-only).

## [2.0.0a28] - 2026-08-17

New, additive `a2a-sdk`-backed A2A integration (`A2AClientHub`,
`A2AtomicExecutor`, `A2AProxyTool`) alongside the existing
`python_a2a`-backed host/client/tool. `python_a2a`'s host and client are
behaviorally untouched; `PyA2AtomicTool`'s constructor is not — see
"Changed" below. `MCPClientHub` gains a real persistent-connection
option, fixing per-call subprocess/session-reopen overhead. Every
remote-proxy tool (new and existing) now lands on one consistent,
client/hub-only construction convention.

### Added

- `A2AClientHub` (`a2a/A2AClientHub.py`) — connectivity to any
  spec-compliant A2A server over JSON-RPC/REST/gRPC. Required
  `persistent: bool` selects a dedicated background-loop-owned
  persistent connection or a per-call open/use/close cycle (mirrors
  `MCPClientHub`). Detects any remote's published Atomic skills and can
  call them directly (`get_atomic_skills()`, `call_atomic_skill(...)`).
- `A2AtomicExecutor` (`a2a/A2AtomicExecutor.py`) — hosts a registry of
  local `AtomicInvokable`s over `a2a-sdk`, publishing each one's full
  parameter schema so `A2AClientHub` can discover and call it with a
  typed signature, not just free-form messages.
- `A2AProxyTool` (`tools/a2a_sdk.py`) — proxies an `A2AClientHub` as a
  normal `Tool`. Skill mode (bound to one discovered Atomic skill, typed
  signature) or generic mode (`parts`/`metadata`, for talking to
  arbitrary/foreign A2A agents). `toolify(hub, remote_name=...)` and
  `batch_toolify([hub])` both support it; `ToolAgent.batch_register(
  client=...)` now accepts an `A2AClientHub` too.
- `MCPClientHub` gains a required `persistent: bool` connection option
  — holding the transport/session open across calls instead of
  reopening it on every single tool call. Measured payoff: ~14.7s →
  0.03s for 6 repeated `stdio` calls in internal testing.
- New example pair `a2a_sdk_atomic_host_server.py`/
  `a2a_sdk_foreign_host_server.py`, plus `06_A2AProxyTool.py` and new
  sections in `07_toolify_example.py` (renamed from
  `06_toolify_example.py`) demonstrating the new routes end to end.

### Changed

- breaking: `MCPProxyTool`/`PyA2AtomicTool` constructors no longer
  accept raw transport parameters (`transport_mode`/`endpoint`/
  `command`/`args`/`headers`/`persistent` for MCP; `url`/`headers` for
  A2A) — construct the client/hub explicitly and pass it as
  `client_hub=`/`client=` instead. Matches `A2AProxyTool`'s convention
  from the start; no capability loss, just one construction path
  instead of two. (`MCPProxyTool` briefly gained a `persistent`
  passthrough alongside `MCPClientHub`'s new option above, then lost it
  again here — it never shipped as part of this release's actual public
  surface.)
- `A2AProxyTool`'s default namespace, when not explicitly provided, is
  now derived from the remote agent's own card name (sanitized into a
  valid identifier) where possible, falling back to `"a2a"` only when
  that isn't usable — was previously always `"a2a"`.

### Fixed

- README: `BasicAgent`/`PlanActAgent` quickstart examples were missing
  the required `namespace` argument and would raise `TypeError` on
  construction; the "install from source" instructions referenced a
  wheel filename pattern that never matched a real build.

## [2.0.0a27] - 2026-08-13

Parameter-reconciliation release: `ParamSpec.type` becomes a structural
`tuple[str, ...]`, and every family that composes multiple `AtomicInvokable`
declarations into one schema — `Agent`, `SelfAskAgent`, `ParallelFlow`,
`RoutingFlow`, `GraphFlow` — is rebuilt around one shared N-way
reconciliation primitive instead of five independent pairwise folds.
`IterativeFlow`/`GraphFlow`'s per-item topology records move out of
`models/` into `NamedTuple`s nested inside their owning workflow class. A
closing cleanup sweep promotes several reconciliation primitives to public
API and relocates the parameter-kind vocabulary into `constants/`; a
handful of example scripts also get fixed along the way.

### Added

- `ParameterReport` (`models/parameters.py`) + `build_parameter_reports`/
  `apply_parameter_reports` (`utils/parameters.py`) — the new canonical
  N-way parameter reconciliation layer. Groups declarations by name across
  any number of priority-ordered sources; computes a compatible type
  witness set, joint kind compatibility, and a winning source per name;
  `apply_parameter_reports` then does raise-or-construct-or-warn in one
  traversal, emitting at most one grouped `UserWarning` per construction
  call (not one per name) for compatible-but-not-identical overlaps.
- `n_way_type_witness`/`n_way_kind_compatible` (`utils/parameters.py`) —
  the pure N-way compatibility primitives `build_parameter_reports` is
  built on.
- `constants/parameters.py` — new module: canonical parameter-kind
  vocabulary (`POSITIONAL_ONLY`, `POSITIONAL_OR_KEYWORD`, `VAR_POSITIONAL`,
  `KEYWORD_ONLY`, `VAR_KEYWORD`), `VALID_KINDS`, `KIND_PRIORITY`.
  `ParamSpec`'s own class-level kind constants become read-only shims onto
  these values — public surface (`ParamSpec.POSITIONAL_ONLY`, etc.)
  unchanged for every existing caller.
- `core/core_api.py`: `parameter_overlap(sources: Sequence[Callable], *,
  unanimous_only: bool = False)` and `parameter_collisions(sources:
  Sequence[Callable])` — public, N-way-generalized replacements for the old
  pairwise versions, relocated alongside `extract_io` (same
  `AtomicInvokable`-awareness/circular-import justification). Curated into
  `core/__init__.py` and the root package's public exports alongside
  `semantically_compatible`/`semantically_identical` (unchanged,
  `utils/parameters.py`).
- `GraphFlow.Node` — new `NamedTuple` nested inside `GraphFlow`
  (`invokable`, `incoming`, `outgoing`, `routers`, `priority: int`),
  replacing the `models/workflows/graph.py`-owned `GraphFlowNode` dataclass.
- `IterativeFlow.Checker` — new `NamedTuple` nested inside `IterativeFlow`
  (`judge`, `approval_value`), used internally only; external
  constructor/property surface stays plain `tuple[AtomicInvokable, Any] |
  None` per body-step position (position *is* the index — no separate
  `index` field, unlike the deleted `CheckerSpec`).
  `IterativeFlow.update_checker(index, approval_value)` added alongside
  `add_checker`/`remove_checker`.
- `GraphFlow.parameters` — no longer validation-only: now exactly `start`'s
  own parameter names, each name shared with another node widened to the
  whole-graph compatible type witness set (`kind`/`default`/`description`
  always stay `start`'s own).
- `RoutingFlow`: branches may now introduce parameters the router doesn't
  declare, unconditionally. Every such name gets `default=None` with
  `"None"` unioned into its type, unless every declaring branch shares the
  exact same real (non-`NO_VAL`) default, in which case that shared value
  wins instead.

### Changed

- breaking: `ParamSpec.type` is now `tuple[str, ...]` (was `str`) — sorted,
  deduplicated at construction. Every call site across `src/`,
  `AtomicInvokable.signature` (now `" | ".join(spec.type)`), `to_dict()`/
  `from_dict()`, and every type-comparison utility updated accordingly.
- breaking: `Agent.__init__`'s `pre_invoke`/`post_invoke`/`extra_parameters`
  reconciliation rebuilt around `build_parameter_reports`/
  `apply_parameter_reports`, replacing the old asymmetric 2-tier scheme —
  `extra_parameters` can now raise on a genuine conflict, not just
  warn-and-drop.
- breaking: `SelfAskAgent.__init__`'s hand-rolled `role_prompt`/
  `thinking_instructions` reconciliation reworked onto the same primitives
  (matching `Agent.__init__`'s own idiom), fixing a per-name-vs-grouped
  warning inconsistency and a missing type-widening gap in the process.
- breaking: `ParallelFlow`'s branch-parameter reconciliation rebuilt from an
  order-dependent left-fold into true N-way peer reconciliation.
- breaking: `RoutingFlow.schema_mode` (`STRICT`/`PARTIAL`/`OPEN`) removed
  entirely — two design iterations within this release: first collapsed to
  a binary `strict_schema: bool`, then dropped altogether once a
  branch-specific required parameter forcing itself onto unrelated routing
  calls was judged unintuitive (only one branch ever runs per invocation).
  Router-shared reconciliation (the old STRICT case) is unaffected:
  per-branch witness union against the router, still raises on genuine
  conflict.
- breaking: `CheckerSpec`/`GraphFlowNode` (`models/workflows/`) removed —
  replaced by `IterativeFlow.Checker`/`GraphFlow.Node`, the first nested
  classes in this codebase, so neither needs a `TYPE_CHECKING`-only
  `AtomicInvokable` import workaround.
- `GraphFlow.Node.priority` is a plain `int` field (`set_priority` rebuilds
  the entry via `_replace()`). Originally shipped this release as a
  single-item mutable `list[int]` "box," mutated in place; found before
  release to leak mutability straight through the documented-read-only
  `nodes` property (`MappingProxyType` only guards the outer dict, not a
  mutable list nested inside each entry), letting a caller bypass
  `set_priority`'s own type check entirely and corrupt state that then
  failed later, confusingly, deep inside the collision-tiebreak path.
  Corrected before release: plain `int`, whole-entry replacement — trades
  node-identity-preservation across a `set_priority` call for closing the
  leak.

### Fixed

- `examples/Tool_Examples/01_Tool.py`/`03_Tool_wrapping_test.py`/
  `Agent_Examples/05_Passthrough_Test.py`: the same recurring sentinel-check
  defect previously fixed in `04_MCPProxyTool.py` (a21) and
  `07_Prompt_Parameters.py` (a22) — `param.default.__class__.__name__ ==
  "NO_VAL"`/`"_NO_VAL"`, always `False` — reintroduced in a further-widened
  set of files. Required-parameter display never showed "(no default)" for
  any parameter, required or not. Restored to `param.default is NO_VAL`.
- `examples/Workflow_Examples/04_IterativeFlow.py`/`05_GraphFlow.py`:
  missing `output_dir.mkdir(exist_ok=True)` before writing generated
  output, unlike the sibling `PlanAct_Examples`/`ReAct_Examples` scripts
  that write to the same (`.gitignore`d) directory — a fresh checkout would
  have hit `FileNotFoundError` running either script first.
- `examples/Agent_Examples/05_Passthrough_Test.py`: stale `#
  05_Auto_Graft_Test.py` header comment corrected to match the file's
  actual name.
- Stray `"extract_io"` leftover `__all__` entry in `utils/parameters.py`,
  dead since `extract_io`'s a25 relocation to `core/core_api.py`.
- Stale docstring/comment references to symbols deleted this release
  (`models/parameters.py`'s `ParameterReport` docstring referenced the
  deleted `ParamNameReport`; `workflows/routing.py`'s `_group_by_equality`
  docstring referenced the deleted `n_way_parameter_report`).

### Removed

- breaking: `n_way_parameter_report`/`ParamNameReport`
  (`utils/parameters.py`/`models/parameters.py`) — this release's own
  earlier primitives, fully superseded by
  `build_parameter_reports`/`ParameterReport`; zero remaining `src/`
  callers confirmed before deletion.
- breaking: `variadic_compatible` (`utils/parameters.py`) — superseded,
  zero remaining callers; the resulting trade-off is documented directly in
  `workflows/parallel.py`.
- `agents/base.py`'s `_PARAM_SOURCE_LABELS` module constant — inlined at
  its one call site.

## [2.0.0a26] - 2026-08-07

Workflow revision: removes `Workflow`'s checkpoint/run-history mechanism in
favor of a per-run trace on the result envelope, and ships `GraphFlow` —
the first cyclic, dynamically-routed workflow kind.

### Added

- `GraphFlow` — a new `Workflow` kind for cyclic, dynamically-routed node
  graphs. Construction: `nodes: dict[str, AtomicInvokable]` (alias → node),
  `edges: list[tuple[str, str | None | AtomicInvokable]]` (a fixed edge, an
  explicit dead-end marker, or a router attachment — multiple routers per
  node fall out of the same flat list), a single `start: str`. Execution is
  superstep-batched: everything ready runs concurrently against a frozen
  state snapshot each round, and nothing merges until the whole round
  completes. A node can loop back to an earlier node based on a runtime
  routing decision — the capability none of the other five workflow kinds
  support. State flows through one shared, accumulating pool of named
  values (every node must return a dict); same-round write collisions are
  resolved via per-key `raise_on_collision`/`tiebreak` policy plus
  per-node, mutable `priority`. `max_edge_traversals` bounds runaway
  cycles; `stop_early` opts into stopping as soon as everything requested
  is already available. Returns a `GraphFlowResult` with `edge_traversals`
  (which nodes fired, round by round — always populated, independent of
  `include_trace`) and `termination_reason`
  (`"queue_empty"`/`"cap_hit"`/`"early_exit"`). See
  `examples/Workflow_Examples/05_GraphFlow.py`.
- `Workflow.include_trace: bool = True` — every workflow kind now exposes a
  mutable toggle for whether its result populates `trace` (see Changed).
- `IterativeFlow.checkers` — a list of `CheckerSpec` (judge + approval
  value tied to a specific body-step position), mutable post-construction
  via `add_checker`/`remove_checker`, replacing the old single fixed judge.
  `result_setting_indices` (plural) replaces `return_index`, letting more
  than one body step contribute to the running "current answer."
- `RoutingFlow.schema_mode` (`STRICT`/`PARTIAL`/`OPEN`, default `STRICT`) —
  controls how far a branch's own parameters may diverge from the
  router's, replacing the old `parameters` constructor override.
- `ParallelFlow.result_mode`/`selected_branches`/`result_keys` — replaces
  `output_type`/`output_indices`/`output_range`; automatic N-way
  cross-branch parameter reconciliation replaces the old `parameters`
  constructor override.

### Changed

- breaking: `Workflow`'s checkpoint/run-history mechanism is removed
  entirely — `checkpoints`, `get_checkpoint()`, `clear_memory()` no longer
  exist on any workflow. In its place, every `*FlowResult` carries a
  `trace: tuple[AtomicResult, ...] | None` field (the actual child results
  produced by that run, in true execution order), populated whenever
  `include_trace=True` (the default).
- breaking: `IterativeFlow`'s loop body now executes step-by-step directly
  (no nested `SequentialFlow`), letting a checker's early exit fire
  mid-body instead of only after the whole body completes each iteration.
- `IterativeFlowResult`/`RoutingFlowResult`/`ParallelFlowResult` gain
  fields reflecting the above (`exited_early`, `triggering_step`,
  `selected_branch`, `result_mode`, `selected_indices`, etc.) — see each
  class's own docstring for the full field list.

### Removed

- breaking: `BasicFlow` and `BasicFlowResult` — deleted outright.
  `BasicFlow`'s only reason to exist beyond calling its wrapped component
  directly was giving that component a `get_checkpoint()` method; once
  checkpoints are gone, nothing needs a `Workflow`-typed wrapper around a
  plain `AtomicInvokable` child anymore. `Sequential`/`Parallel`/`Routing`/
  `Iterative` now accept any `AtomicInvokable` step/branch/judge directly,
  no wrapping.
- breaking: `ParallelFlow.get_branch_results()`/`get_branch_result()`,
  `SequentialFlow.get_step_results()`/`get_step_result()`,
  `RoutingFlow.get_router_decision()`, `IterativeFlow.get_iteration_results()`
  — all removed outright (relied on the removed checkpoint mechanism). Use
  the new `trace` field on the result envelope instead.

## [2.0.0a25] - 2026-08-04

Cleanup release: four independent, low-risk tracks bundled into one pass
(not a single signature feature the way a24 was).

### Added

- `AtomicInvokable.__call__`/`async_call` gain `return_atomic_result_object:
  bool = False` — a keyword-only opt-in for the full `AtomicResult` envelope;
  guarded at construction time against colliding with a declared parameter
  name.
- `tests/fake_engines.py` — canonical `FakeLLMEngine` (dual response mode:
  dynamic `response_fn` or static `responses` list, with a friendly
  exhaustion error) plus an `echo_latest_user(prefix=...)` helper,
  consolidating 5 independently-duplicated fake-LLM-engine fixtures
  scattered across `tests/`. Includes a real `_call_provider_async`
  override — none of the prior fixtures supported scripted async responses.
  Test-only; not exported from `src/`.

### Changed

- breaking: `AtomicInvokable.__call__`/`async_call` now return the
  unwrapped `.result` payload by default instead of the full `AtomicResult`
  envelope — pass `return_atomic_result_object=True` to get the envelope
  back.
- `AtomicInvokable.__name__`/`__doc__` are now kept in sync with
  `.name`/`.description` (refreshed on every `description` mutation, not
  just at construction), letting `Tool` treat any `AtomicInvokable` as an
  already-well-behaved plain callable with no special-case branch — except
  one narrow, deliberate exception: `Tool.async_execute` dispatches through
  `async_call` for an `AtomicInvokable` target, so the real async path is
  awaited instead of silently thread-offloading the sync `__call__`.
- `extract_io` relocated from `utils/parameters.py` to new
  `core/core_api.py` (resolves a real circular-import constraint — `utils`
  sits below `core` in the layered dependency topology) and gained a direct
  `AtomicInvokable` branch that reuses declared `parameters`/`return_type`
  instead of falling back to signature introspection. Remains a public root
  export.
- `toolify()` / `ToolAgent.register()` / `batch_register()`: wrapping an
  existing `AtomicInvokable` (`Tool` subclasses included) with identity
  overrides is now delegation-by-reference — a new `Tool` that calls the
  original's real `.invoke()`/`__call__` under the hood, never mutating the
  original — instead of raising `ToolRegistrationError`.
- breaking: `filter_extraneous_inputs: bool` removed as a constructor
  parameter across every `AtomicInvokable` subclass (`Tool`, `MCPProxyTool`,
  `PyA2AtomicTool`, every `Workflow` kind, every `Agent` kind, every
  `LLMEngine` adapter) — `invoke()`/`async_invoke()` now always silently
  drop unrecognized input keys; there is no longer a way to opt into a
  hard-reject `TypeError` on extras via that path. (`__call__`/`async_call`'s
  own keyword-argument binding was already unconditionally strict,
  independent of this flag, and required no change.)
- `Command`'s runtime-input handling softened: caller-supplied inputs to
  `invoke()`/`async_invoke()` are now silently ignored (never merged into
  `fixed_inputs`) instead of raising `TypeError`.
- `toolify()`/`batch_toolify()` and `ToolAgent.register()`/`batch_register()`
  drop their own `filter_extraneous_inputs`/`batch_filter_inputs` override
  parameters.
- A2A wire protocol: `PyA2AtomicHost` no longer emits
  `filter_extraneous_inputs` in remote invokable metadata;
  `PyA2AtomicClient.get_invokable_metadata()` no longer requires it as a
  response key. MCP unaffected (never referenced it).

### Fixed

- `MCPProxyTool.execute()` / `PyA2AtomicTool.execute()` now wrap their
  transport call in the same `try/except -> ToolInvocationError` handling
  their `async_execute()` overrides already had — a sync/async
  exception-parity gap identified during the a24 hygiene audit, dormant for
  every internal `ToolAgent` call path (always dispatches via
  `async_invoke`) but real for any caller invoking one of these proxy tools
  directly.
- `Tool._extra_description()` — restored the override (lost during the
  `AtomicInvokable`-as-plain-callable rework) that chains into a wrapped
  `AtomicInvokable`'s own `_extra_description()`. Wrapping a
  `Workflow`/`Command`/`StructuredInvokable` in a `Tool` — directly, via
  `toolify()`, or via `register(name=..., description=...)` — was silently
  dropping that descriptive text (e.g. "Output schema: [...]") from both
  `.description` and A2A metadata. Found by a post-implementation
  code-integrity audit, not by the test suite: the regression test that
  would have caught it was deleted rather than adapted during the rework.
- Stale docstrings/comments describing the removed `filter_extraneous_inputs`
  dual-mode behavior (`core/Invokable.py`'s `filter_inputs()` docstring,
  `tools/Toolify.py`'s existing-Tool route comment).
- `examples/Agent_Examples/03_Schema_Test.py`'s "STRICT vs PERMISSIVE"
  narrative — this file never referenced `filter_extraneous_inputs` directly
  so it was invisible to the grep-based casualty sweep, but its premise
  (unknown keys raise on the "strict" tool) broke once filtering became
  unconditional; rewritten to describe the real distinction (required
  keyword-only params with no `**kwargs` sink vs. a permissive `**kwargs`
  catch-all).
- `examples/Invokable_Examples/02_Command.py`: a pre-existing bug where
  `multiply_6_by_7()`'s `__call__` result — now unwrapped by default per
  this release's own `__call__` change — was still accessed via `.result`.

### Removed

- `AtomicInvokable.filter_extraneous_inputs` property/setter.

## [2.0.0a24] - 2026-08-02

### Added

- `SelfAskAgent` rebuilt from scratch as a direct `BasicAgent` subclass:
  adaptive, free-flowing self-questioning (`[CATEGORY] content` lines, no
  JSON) that produces one or more categorized thoughts per round
  (`OBSERVATION`/`QUESTION`/`CLARIFICATION`/`ASSUMPTION`/`REASON`/
  `INSTRUCTION`/`OTHER`) until it signals it's done or hits
  `max_thinking_rounds`. `thoughts_per_round` caps how many thoughts survive
  each round — set it to `1` to force a task through multiple rounds
  structurally rather than by instruction alone. `thinking_instructions`
  accepts its own parameterized `PromptConfig`, reconciled against
  `role_prompt`'s own parameters at construction time. A public `thoughts`
  property exposes the full per-round thought history.
- Three new example scripts under `examples/Thinking_Examples/` (easy,
  medium, and a structurally-sequential hard puzzle demonstrating the
  multi-round guarantee).

### Changed

- Every agent (`BasicAgent`, `ToolAgent`, `PlanActAgent`, `ReActAgent`,
  `SelfAskAgent`) now runs a unified three-hook lifecycle — `think`/
  `prepare`/`act` (+ async mirrors) — in place of the single `_progress`/
  `_async_progress` hook introduced in a23. `Agent.render_task()` is now a
  concrete, shared method on the base class; subclasses implement only a
  small `_render_task_messages` hook instead of rebuilding the whole render
  pipeline.
- `PlanActAgent`/`ReActAgent`'s generation-retry loops (render → call LLM →
  decode → validate → retry-with-feedback) now share one implementation.
  Retry feedback messages no longer duplicate the raw model output or a
  failed step's text a second time in the same turn.
- `tools/prebuilt.py`'s `safe_eval` now uses `ast.literal_eval` instead of a
  stripped-down `eval`, so it only ever accepts literal Python values
  (strings, numbers, containers, booleans, `None`) instead of arbitrary
  expression syntax.

### Removed

- The `ThinkingAgent`/`PlanAskAgent` classes and the JSON-based batch
  self-questioning approach they implemented — fully superseded by the
  single `SelfAskAgent` above.

## [2.0.0a23] - 2026-07-25

### Added

- Unified **task-oriented agent lifecycle**: a new `AgentTask` hierarchy
  (`ToolAgentTask`/`PlanActTask`/`ReActTask`) plus `Agent._initialize_task`/
  `_progress` hooks replace the old per-subclass `_invoke`/`_ainvoke` shell
  and the `ToolAgentRunState`/`PlanActRunState`/`ReActRunState` family it
  relied on. Every agent type — `BasicAgent`, `PlanActAgent`, `ReActAgent`
  — now runs through one shared loop in `Agent.invoke()`/`async_invoke()`:
  `while not task.complete: task = progress(task)`.
- `Agent.render_task(task, ...) -> list[dict[str, str]]` — new per-subclass
  hook that builds the exact message list sent to the LLM for a given
  phase, replacing ad hoc inline message construction. `AgentTask` gains
  `system_prompt_name`, `historic_messages`, and `task_messages` fields.
- `ToolAgent._compile_batches_from_deps`/`_check_cascade_failure` — shared
  batch-preparation and cascade-failure helpers, generalized from logic
  that previously lived only in `PlanActAgent`.

### Changed

- `LLMRecord.messages` now stores a full, self-contained copy of every
  message built for a given generation attempt (growing across retries),
  rather than only the newest delta on top of prior calls.
- `ReActAgent`'s per-round prompt content tightened for reliability on
  cheaper models: the running-plan snapshot shown each round is now a
  directive-free data block, and the final per-round instruction drops
  rules already covered by the system prompt in favor of an explicit
  reminder not to redo work already available via cache or existing
  placeholders.
- `PlanActAgent`'s task prompt is now visually separated (wrapped in a
  `===== CURRENT TASK =====` banner) from the planning instruction that
  follows it, instead of the two being glued into one unstructured block.

### Fixed

- `ToolAgent.clear_tools()` no longer removes the mandatory return tool.
- A missing required field on the base agent task-construction path, found
  during this release's test repair.

### Removed

- The old `ToolAgentRunState`/`PlanActRunState`/`ReActRunState` family and
  the `_invoke`/`_ainvoke`/`make_result` lifecycle it backed, fully
  superseded by the task-oriented lifecycle above.
- `ReActKAgent`, a K-fixed-batch step-planning agent that was built out in
  full and live-tested, then removed after testing showed it less reliable
  than the existing `PlanActAgent`/`ReActAgent` strategies — reasoning that
  informs later steps in a fixed batch isn't reliably persisted or
  inferable across separate LLM calls the way it is within a single
  planning call or a single-step reactive call.

## [2.0.0a22] - 2026-07-17

### Added

- `AtomicInvokable._extra_description()` — new overridable hook (default
  `""`) composed into the `description` getter after any parameter-description
  bullets. Implemented across every local wrapper-shaped class (`Tool`,
  `Command`, `BasicFlow`, `SequentialFlow`, `IterativeFlow`, `ParallelFlow`,
  `RoutingFlow`) so each surfaces its wrapped component's extra description
  content per its own "source of truth" for `return_type`.
- `PyA2AtomicHost`/`PyA2AtomicTool` — new `extra_description` wire field so a
  remote wrapper's real extra description content survives the A2A round trip.
- `PromptConfig.field_specs: dict[str, dict[str, Any]] | None` — sparse
  per-field `{description, type, default}` spec, replacing the old flat
  `defaults` map. A field is required iff its entry omits `default`.
- `Agent.get_reserved_parameters()` — new overridable classmethod for
  subclasses to declare additional reserved parameter names beyond the base
  `run_id`.
- New `utils/parameters.py` primitives: `semantically_compatible`/
  `semantically_identical`, `parameter_overlap`/`parameter_collisions`, a
  variadic cross-source compatibility check, and `insert_by_category` (a
  stable-sort-based parameter-graft helper superseding the old
  keyword-only-before-`**kwargs` insertion).
- `_normalize_prompt_template` / `_try_parse_clean_field` (`utils/parameters.py`)
  — construction-time template scanner: malformed/non-identifier brace shapes
  are brace-escaped into inert literal text instead of raising or silently
  mis-parsing.

### Changed

- `Agent.__init__`'s `context_properties` constructor param renamed to
  `extra_parameters` and normalized via `to_paramspec_list` (declared kinds
  preserved, no forced `KEYWORD_ONLY` coercion). Reserved-name reconciliation
  against `pre_invoke`/`post_invoke`/`extra_parameters` now runs through the
  new `utils/parameters.py` primitives.
- `Agent._invoke`/`_ainvoke` (and every concrete subclass's override):
  `context: dict` renamed to `inputs: dict`, now receiving the full filtered
  inputs dict rather than a context-only slice.
- `AgentRecord.user_prompt`: `PromptConfig` reverted to plain `str` (already
  fully rendered at invocation time — no more redundant re-render in
  `render_turn`). `AgentRecord.context` renamed to `inputs`.
- `ToolAgentRunState`/`PlanActRunState`/`ReActRunState` gain a required
  `inputs: dict[str, Any]` field, threaded through each `_initialize_run_state`/
  `_ainitialize_run_state` override.
- `PromptConfig.render()` collapsed to a single resolve-or-collect-missing pass
  (raises one `ValueError` naming every missing required field, not
  fail-on-first).
- `PromptConfig.to_dict()` emits `"parameters"` (full `ParamSpec.to_dict()` per
  field) instead of the old `"defaults"` key.
- `StructuredInvokable`'s `description` setter override removed — fully
  inherits the base setter's unified `ValueError`-for-both-cases contract
  (previously split `TypeError`/`ValueError`, uniquely among invokable types).
- `PlanActAgent`/`ReActAgent.__init__`: `context_enabled` moved from a
  keyword-only parameter to positional-or-keyword, matching
  `Agent.__init__`/`ToolAgent.__init__`'s parameter ordering.

### Fixed

- `PlanActAgent._generate_plan`/`_agenerate_plan`: retry attempts now capture
  both the model's failed output and the injected feedback message in the
  `LLMRecord` delta (previously captured only the last message, silently
  dropping the feedback message from the record on every retry).
- `ToolAgent.make_result`: removed a dead defensive `is not None` filter over
  `llm_records`' token usage — `LLMResult.token_usage` is a required,
  non-`None`-validated field, so the guarded state could never occur.
- `PyA2AtomicHost`'s metadata payload previously sent the *rendered*
  description (parameter bullets already baked in); now sends the raw
  description plus a separate `extra_description` field, preventing duplicated
  bullet content after a remote round trip.
- `examples/Agent_Examples/07_Prompt_Parameters.py`'s required-parameter
  display used an incorrect sentinel check (`param.default.__class__.__name__
  == "_NO_VAL"`, always `False`) and always showed a bogus default value for
  the demo's required parameter — same defect class previously fixed in
  `examples/Tool_Examples/04_MCPProxyTool.py` (a21), reintroduced in this
  release's rewrite of the file; now uses the correct `param.default is
  NO_VAL` identity check.
- Six example files (`Agent_Examples/03_Schema_Test.py`,
  `05_Passthrough_Test.py`, `06_Branching_Conversations.py`,
  `PlanAct_Examples/01_plugins_test.py`, `03_agentic_story_builder.py`,
  `Tool_Examples/06_toolify_example.py`) had pre-existing UTF-8 mojibake
  corruption (multi-generation mis-decode/re-encode of em-dashes,
  multiplication signs, box-drawing characters, smart quotes) repaired at the
  byte level — no logic or behavior changes.

### Removed

- `Agent.update_prompt` (base) and its `BasicAgent`/`PlanActAgent`/
  `ReActAgent` overrides — zero real callers anywhere in `src/`/`examples/`.
- `BasicAgent`'s `extra_context_properties` constructor param, `role_prompt`
  setter, `set_context_properties`, `set_extra_context_properties` — role-prompt
  placeholders are now `BasicAgent`'s sole `extra_parameters` source;
  `role_prompt` is read-only post-construction, matching every other
  `AtomicInvokable`'s fixed-topology invariant.
- `ToolAgent.__init__`'s `context_properties` param — no legitimate extra-
  parameter source exists for `ToolAgent` today, so it was dropped rather than
  renamed.
- `Agent._validate_pre_post_overlap_shapes`, `_warn_reserved_name_collisions`,
  `_compose_agent_parameters` (+ `_insert_before_varkw`),
  `_update_context_param`, `_set_context_properties`, public
  `set_context_properties`; module-level `CONTEXT_PARAM`,
  `normalize_context_properties`, `build_context_description`. No `context:
  dict` schema parameter exists anywhere in base `Agent` anymore.
- `PromptConfig`'s `strict` construction-time toggle — traced dead on the only
  call path that mattered (`Agent`'s own required-context-property check
  already raises before `render()` is reached).

## [2.0.0a21] - 2026-07-12

### Added

- `MCPClientHub` — `read_timeout_seconds`, `client_kwargs`, `session_kwargs`
  constructor params: `client_kwargs` forwards into whichever transport
  constructor is active (`StdioServerParameters`/`sse_client`/
  `streamable_http_client`); `session_kwargs` + converted
  `read_timeout_seconds` forward into `ClientSession`.
- `MCPClientHub.async_list_tools`/`async_call_tool` — public API (renamed
  from private `_alist_tools`/`_acall_tool`); `call_tool`/`list_tools` are
  now thin sync wrappers over these.
- `MCPError`, `MCPConnectionError`, `MCPToolError` typed exceptions.
- `PyA2AtomicClient` — `timeout: float = 600`, `google_a2a_compatible: bool
  = False` constructor params (matching `A2AClient`'s full signature), with
  read-only `timeout`/`google_a2a_compatible` properties.
- `PyA2AtomicClient.async_create(...)` — non-blocking construction
  (including the agent-card fetch) via `asyncio.to_thread`.
- `PyA2AtomicError`, `PyA2AtomicConnectionError` typed exceptions.
- `PyA2AtomicHost` — dict-form construction (`invokables: Mapping[str,
  AtomicInvokable]`) and `register(invokable, remote_name=None)`: the
  registry key is now a registry-local `remote_name` alias, independent of
  an invokable's intrinsic `.name`. Reserved wire function names
  (`list_invokables`, `get_invokable_metadata`) are now rejected as
  `remote_name`s across all registration paths.
- `dataclass_record_to_dict` — public util in `utils/core.py` (relocated).

### Changed

- `MCPClientHub.refresh(headers=None, client_kwargs=None,
  session_kwargs=None)` — raises `ValueError` if all three are `None`;
  each provided bucket wholesale-replaces the corresponding stored value.
- `PyA2AtomicClient.refresh(headers=None, timeout=None,
  google_a2a_compatible=None)` — raises `ValueError` if all three are
  `None`; mutates the existing `A2AClient` in place rather than
  reconstructing a new one.
- `PyA2AtomicHost`'s `get_invokable_metadata`/`list_invokables` responses
  report the registry key (remote name) in their `"name"` field, not
  necessarily the invokable's intrinsic `.name`.

### Fixed

- MCP and A2A transport/protocol/tool failures now raise typed exceptions
  instead of a bare `RuntimeError`, letting callers distinguish connection
  failures from malformed responses from remote-side errors.
- `PyA2AtomicClient.__init__` no longer silently swallows a construction-time
  agent-card fetch failure (removed unreachable dead-code try/except around
  a method that can never raise).
- `PyA2AtomicHost` no longer silently drops invokables that share an
  intrinsic `.name` across different namespaces — same-name invokables can
  now be registered under distinct `remote_name`s.
- `MCPClientHub._awith_session` no longer double-wraps exceptions that were
  already typed by the inner operation.
- `MCPClientHub.async_call_tool`'s input validation now runs consistently
  on both the sync and async call paths (previously async-only calls could
  bypass it).
- **`MCPClientHub.refresh()` and `PyA2AtomicClient.refresh()` no longer
  partially apply a failed refresh.** Both previously mutated stored
  state before the one step that could fail (a validation check /  the
  agent-card re-fetch), so a raised exception left the new — possibly
  invalid — config committed anyway. Both now validate/roll back before
  any state change is visible to callers.
- `PyA2AtomicClient.url` now reflects the live transport endpoint instead
  of a value cached at construction — `python_a2a`'s `A2AClient` rewrites
  its own endpoint after a successful call, which the cached copy never
  picked up.
- `examples/Tool_Examples/04_MCPProxyTool.py`'s required-parameter display
  used an incorrect sentinel check and always showed a bogus default value
  for required params.

### Removed

- `MCPProxyTool.headers` setter (getter-only; mutate via
  `client_hub.headers = ...` or `client_hub.refresh(...)`).
- `PyA2AtomicTool.headers` setter (getter-only; mutate via `client.headers
  = ...` or `client.refresh(...)`).

## [2.0.0a20] - 2026-07-11

### Added

- `AnthropicEngine` — new `llm/` adapter using the Anthropic Messages API.
  Single injected/auto-built `Anthropic`/`AsyncAnthropic` client; inline-only
  attachment pipeline (base64 image/PDF/document blocks, no Files API yet);
  `thinking_config`, `stop_sequences`, `top_p`, `top_k` request-level knobs;
  `block_separator` constructor param controlling how multiple response text
  blocks are rejoined (defaults to `""`, matching Anthropic's own
  streaming-SDK text-reconstruction convention).
- `LiteLLMEngine` — new `llm/` adapter over litellm's `completion`/
  `acompletion`, the first genuinely provider-agnostic gateway in this
  family. No injectable client (litellm exposes bare module functions);
  `provider`/`model` combine at call time into litellm's `f"{provider}/
  {model}"` convention; `drop_params` constructor knob controls whether
  litellm silently drops or raises on provider-unsupported generation
  params; inline attachment pipeline mirrors `AnthropicEngine`'s, with a
  documented gap for inline PDF attachments against `provider="mistral"`.
- `LLMEngine` base gained native async infrastructure: `_call_provider_async`,
  `_call_model_async`, `_call_with_retries_async`, and `async_invoke` (mirrors
  the sync path; remote engines override with native async SDK clients where
  available).
- `TokenUsage.response_tokens: int` — new required base field: the
  visible-reply token count, distinct from hidden reasoning/thinking tokens
  folded into `generated_tokens`. Populated by every engine (trivial equality
  for providers with no reasoning concept, exact subtraction/native passthrough
  otherwise).
- `AnthropicTokenUsage`, `LiteLLMTokenUsage` result records.
- Per-engine `_should_retry` overrides recognizing each provider SDK's real
  transient-error shape (connection/timeout exceptions, retryable HTTP status
  codes) — the shared base default never matched any real provider exception
  hierarchy and was effectively dead code.
- `inline_cutoff_chars` constructor param added to `AnthropicEngine` and
  `LiteLLMEngine`, matching the existing OpenAI/Mistral text-attachment
  truncation behavior.
- `constants/llm.py` and `utils/llm.py` (renamed from `constants/engines.py` /
  `utils/engines.py`): shared attachment extension/MIME-prefix policy and the
  `validate_attachment_path` helper used by every engine.

### Changed

- `engines/LLMEngines.py` split into a dedicated `llm/` package with one
  module per provider (`base.py`, `openai_engine.py`, `gemini_engine.py`,
  `mistral_engine.py`, `llama_engine.py`, plus the two new adapters above).
  Clean break, no compatibility shim.
- `OpenAIEngine`, `GeminiEngine`, `MistralEngine` repaired and upgraded to the
  new async infrastructure: single injectable sync-or-async client with
  isinstance-based call routing, `temperature: float | None` (omits the
  param when `None` instead of a fragile model-name string match), broken/
  bare exception handling replaced with real SDK exception types.
- `LlamaCppEngine` constructor overhauled: identity params moved to the top
  of the signature, generation defaults made explicit and `None`-omitted,
  Hugging Face download options made keyword-only, remaining Llama
  constructor surface absorbed into `**llama_kwargs`.
- Attachment placement standardized across all five remote engines: content
  is now appended to the **last** user turn (previously a 3-vs-2 split
  between prepending to the first user turn and appending to the last).
- `LiteLLMEngine`'s `timeout_seconds` default changed from 30s to 600s,
  matching every other remote engine.
- `LLMEngine.invoke`/`async_invoke` now include the original exception's
  message text in the wrapped `LLMEngineError`, not just a generic
  "...invoke failed" string.

### Fixed

- **`MistralEngine._extract_token_usage` crashed on every real call** —
  accessed `usage.prompt_tokens_details` as a plain attribute, which the real
  `mistralai.UsageInfo` model never declares. Masked in tests by a
  `SimpleNamespace` fixture that always had the attribute present.
- **`AnthropicEngine._extract_token_usage` crashed whenever extended
  thinking actually returned thinking-token data** — called `.get(...)` on
  `output_tokens_details`, which the real SDK types as a Pydantic model with
  no `.get()` method, not a dict.
- Inconsistent attachment-error wrapping: `AnthropicEngine`/`LiteLLMEngine`
  now wrap unexpected `_prepare_attachment` exceptions into `LLMEngineError`,
  matching the existing `OpenAIEngine`/`MistralEngine` behavior.
- `OpenAIEngine.to_dict()` no longer hardcodes a redundant `"type"` key
  (the base `to_dict()` already sets it generically).

### Removed

- `engines/LLMEngines.py` (fully replaced by the `llm/` package split).
- 13+ dead read-only accessor properties on `LlamaCppEngine`.
- Redundant per-subclass `response_tokens` declarations on
  `OpenAITokenUsage`/`MistralTokenUsage`/`LlamaCppTokenUsage`, and
  `GeminiTokenUsage.candidates_token_count` (now the base `response_tokens`
  field, populated natively for Gemini).

## [2.0.0a19] - 2026-07-04

### Added

- `context_properties: list[str] | list[ParamSpec] | None` constructor parameter
  on all agent types (`BasicAgent`, `ToolAgent`, `PlanActAgent`, `ReActAgent`).
  Declares which entries a caller must supply (required) or may optionally supply
  (with defaults) in the `context` dict input. Missing required properties raise
  `AgentInvocationError` before `pre_invoke` runs; optional properties have their
  defaults injected into the context dict automatically.
- `Agent.set_context_properties(properties)` — public API for post-construction
  context schema updates. Normalizes, re-indexes, stores, and refreshes the
  `context` parameter description in one call. `ToolAgent` subclasses inherit
  directly; `BasicAgent` overrides to raise (use `set_extra_context_properties()`
  or `update_prompt("role", ...)` instead).
- `BasicAgent.extra_context_properties` constructor parameter and
  `set_extra_context_properties(properties)` mutation method for declaring context
  schema entries beyond what the role prompt auto-discovers.
- `BasicAgent.role_prompt` setter — accepts `str | PromptConfig | None`; delegates
  to `update_prompt("role", ...)`.
- `AgentRecord.context: dict` — the context dict at invocation time is now stored
  on every record, enabling exact replay of prompt rendering from history.
- `normalize_context_properties` and `normalize_role_prompt` exported from
  `atomic_agentic.utils.agents`.
- `PlanActAgent.update_prompt` guard: raises `ToolAgentError` when key is
  `"plan_first"` (the built-in planning prompt). Other keys pass through to base.
- `ReActAgent.update_prompt` guard: raises `ToolAgentError` when key is
  `"reason_then_act"` (the built-in orchestrator prompt). Other keys pass through
  to base.
- `AtomicInvokable` instances passed as `pre_invoke` or `post_invoke` are stored
  as-is; raw callables still go through `toolify()`.
- `PromptConfig.to_dict()` serialization method.

### Changed

- **Context parameter model redesigned.** `context_keys: list[str]` replaced by
  `context_properties: list[str] | list[ParamSpec] | None`. Callers no longer
  pass each context entry as an individual keyword argument — a single
  `context: dict` parameter carries all context entries.
- `AgentRecord.user_prompt` type changed from `str` to `PromptConfig`. The
  pre-render config is stored on the record; `render_turn()` re-renders it against
  the stored context dict for exact replay.
- `BasicAgent.update_prompt` behavior changed: `"role"` key is now **allowed**
  (triggers context schema rebuild); any other key **raises** `AgentError`.
  Previously `"role"` raised and other keys were accepted.
- `ToolAgent`, `PlanActAgent`, `ReActAgent` system prompt ownership fully migrated
  to subclass hooks. `tool_instructions` and `prompt_key` constructor parameters
  removed from `ToolAgent`; `PlanActAgent` owns `"plan_first"` and `ReActAgent`
  owns `"reason_then_act"` in their respective `_system_prompts` registries.
- `PromptConfig.render()` passes non-identifier brace expressions (`{0}`, `{}`,
  `{'a':b}`) through as literal text rather than raising.
- `_initialize_run_state` hook signature on `ToolAgent`, `PlanActAgent`, and
  `ReActAgent` loses the `context: dict` parameter — it was silently ignored in
  all concrete implementations.
- `post_result_key` now rejects `"context"` and `"run_id"` (reserved agent
  parameter names).

### Fixed

- `BasicAgent` context property rebuild now correctly re-indexes the combined
  role + extra param list. Previously two independent zero-based index ranges were
  concatenated without normalization, producing colliding indices.
- `invoke` and `async_invoke` context dict is always a fresh copy, preventing
  aliasing against the `ParamSpec` default `{}` sentinel.
- Optional context property default injection now present on the sync `invoke`
  path (was missing; `async_invoke` already had it).

## [2.0.0a18] - 2026-07-04

### Changed

- `agents/tool_agents.py` split into three dedicated modules:
  `agents/toolagent.py` (base `ToolAgent` only), `agents/planact.py`
  (`PlanActAgent`), and `agents/react.py` (`ReActAgent`). No behavior changes.
- `agents/__init__.py` updated to re-export `ToolAgent`, `PlanActAgent`, and
  `ReActAgent` from their new module locations. Public import surface unchanged.
- Test suite reorganized to mirror the module split: `tests/agents/conftest.py`
  (shared fixtures), `test_tool_agent.py`, `test_planact.py`, `test_react.py`.
  Monolithic `test_tool_agents.py` deleted.
- Module docstrings added to `planact.py` and `react.py`; `__init__` docstrings
  added to both subclasses; `toolagent.py` module docstring updated with file
  paths for concrete subclasses; minor documentation normalization across all
  three files (section labels, separator style, missing parameter entries).

### Fixed

- `planact.py` and `react.py`: `NO_VAL` now imported from `..constants.core`
  (was incorrectly referenced via `..core`, which does not re-export it).
- `react.py`: `import pprint` (module) replaces `from pprint import pprint`
  (function), fixing an `AttributeError` on `pprint.pformat(...)`.

## [2.0.0a17] - 2026-07-04

### Added

- `generation_retries: int = 0` constructor parameter on `ToolAgent`, `PlanActAgent`,
  and `ReActAgent`. `N` means N additional attempts beyond the first; default `0`
  preserves all existing behavior. Stored as `self._generation_retries`; exposed via
  `ToolAgent.generation_retries` read-only property. Added to `to_dict()`.
- `PlanActAgent` generation retry loop inside `_generate_plan` / `_agenerate_plan`:
  two error categories — JSON-decode failure (raw LLM output injected as context) and
  spec-validation failure (clean re-serialized plan injected). Each attempt produces its
  own `LLMRecord`; all are accumulated in `state.llm_records`.
- `ReActAgent` generation retry loop inside `_generate_next_step` / `_agenerate_next_step`:
  same two-category feedback scheme. Budget is **shared across all step generations in
  one invoke** via `ReActRunState.retries_used`. Budget exhaustion mid-run raises
  `ToolAgentError` regardless of `fail_fast`.
- `ReActRunState.retries_used: int = 0` field — cumulative retry count across all
  step-generation turns in a single run.
- `ToolAgentRunState.valid_cache_indices: frozenset[int]` and `failed_cache_indices:
  frozenset[int]` — conversation-scoped index sets computed once at run-init time in
  `_invoke` / `_ainvoke` by walking `ToolAgentRecord.blackboard_start/end` spans in
  the `turns` chain. Neither set is ever recomputed during a run.
- `ToolAgent._compute_cache_index_sets(turns)` helper — produces both frozensets from
  the conversation's `ToolAgentRecord` history; returns empty frozensets when
  `context_enabled=False`.
- Three-category cache-ref validation in both `PlanActAgent._validate_planned_slots`
  and `ReActAgent._process_next_step_output`:
  1. **Out-of-range** — index does not exist in the cache at all.
  2. **Failed-in-conversation** — index is in `failed_cache_indices`; error message
     includes the tool name and stored error string from the slot.
  3. **Out-of-conversation** — index is in range but was not produced in this
     conversation (not in either frozenset).
  All three categories produce retry-injectable feedback strings.
- `ReActAgent._build_react_messages` (B1): `FAILED` running-blackboard slots are now
  included in the step snapshot rendered to the LLM, with `status="FAILED"` and
  `error` fields and no `result_ref`. Previously these slots were silently omitted
  under `fail_fast=False`, making failures invisible to the LLM for subsequent steps.
- Pre-gather tool-existence check in `_execute_prepared_batch` (sync path) — validates
  all tools in the prepared batch before any execution begins, matching the existing
  async path behavior.
- `examples/ReAct_Examples/03_context_enabled_reactor.py` — new example demonstrating
  a context-enabled `ReActAgent` across multiple invocations.

### Changed

- All LLM-facing validation failures in the planning pipeline (`_validate_tool_step_dict`,
  `_normalize_planned_slots`, `_validate_planned_slots`, `_process_plan_output`,
  `_process_next_step_output`) now return feedback strings instead of raising
  `ToolAgentError`. This makes every validation category retryable without special
  exception handling in the retry loop.
- `cache_blackboard` on `RunState` is now a snapshot copy
  (`[slot.copy() for slot in self.blackboard]`), not a live reference to
  `self._blackboard`. Mutations during a run no longer affect the persisted blackboard.
- Removed `slot.step = i` mutations in `PlanActAgent._setup_plan_init` and
  `ReActAgent._initialize_run_state` that were silently mutating persisted blackboard
  slots as a side effect of starting a run.
- `max_duration` is now computed once per ReAct step turn in `_prepare_next_batch` /
  `_aprepare_next_batch` and passed explicitly to both `_build_react_messages` and
  `_generate_next_step` / `_agenerate_next_step`. Neither method independently
  recomputes it.
- `_generate_next_step` and `_agenerate_next_step` now accept and thread
  `valid_cache_indices` and `failed_cache_indices` into `_process_next_step_output`.
- Unknown-tool check in `_process_next_step_output` now uses `self.has_tool()` for
  parity with `PlanActAgent._validate_planned_slots`.
- `_generate_plan` / `_agenerate_plan` and `_build_planact_run_state` thread frozensets
  through to `PlanActRunState`.
- `_extract_from_json_string`: parse failures now raise `json.JSONDecodeError` (was a
  plain `ToolAgentError`), allowing retry loops to distinguish JSON errors from
  engine-contract violations cleanly.
- Running-plan snapshot header in `_build_react_messages` updated to acknowledge that
  steps may be `EXECUTED` or `FAILED`.

### Fixed

- `_agenerate_plan` JSON-exhaustion error message now matches the sync path:
  `"Last error: {feedback}"` (was `"Last error is a JSONDecodeError: {exc}"`).
- `_tool_step_dict_to_slot` docstring corrected — it is a converter, not a field-set
  validator; upstream `_validate_tool_step_dict` owns field validation.
- `_compute_cache_index_sets` accessed `self.blackboard` (the property, which returns
  a full copy of `_blackboard`) twice per slot — once for the length guard, once to
  read the slot. Both calls replaced with direct `self._blackboard` access. An
  `ToolAgentError` is now raised for any slot with unexpected status (PLANNED/PREPARED/
  EMPTY) in a persisted blackboard span — these are framework invariant violations that
  were previously silently skipped.
- `_setup_plan_init` (PlanActAgent) and `ReActAgent._initialize_run_state` both
  constructed `cache_blackboard` as `[slot.copy() for slot in self.blackboard]`.
  Because `self.blackboard` (the property) already returns copies, this produced
  copies-of-copies. Replaced with `[slot.copy() for slot in self._blackboard]`.
- `_apply_react_step_result` no longer independently recomputes `max_duration` — it
  now receives it as a keyword-only parameter from `_prepare_next_batch` /
  `_aprepare_next_batch`, which remain the single authoritative computation site.
- `_validate_tool_step_dict` error message for an invalid `await` value type now names
  the LLM-facing field `'await'` instead of the internal field name `'await_step'`.
- `render_turn` all-executed header format standardized to `CACHED STEPS [N, ..., M]
  PRODUCED:` to match the mixed-path (executed+failed) format (was `CACHED STEPS #N-M
  PRODUCED:`).
- `_async_execute_prepared_batch` error message wording unified with the sync path:
  `"tool call failed at step {idx}"` (was `"at index {idx}"`).
- `ScriptedToolAgent._initialize_run_state` (test harness): `cache_blackboard` now
  built with `[slot.copy() for slot in self._blackboard]` instead of `list(self._blackboard)`,
  preventing test code from holding shared references into agent-internal state.

### Removed

- Dead guard D1: `isinstance(idx, int)` before slot lookup in `_execute_prepared_batch`
  and `_async_execute_prepared_batch` — `prepared_steps: list[int]` guarantees int
  indices by contract.
- Dead guard D2: `isinstance(slot.step, int)` prefix on the step-mismatch check — the
  `isinstance` prefix inverted the guard (non-int skipped check instead of raising).
- Dead guard D3: `isinstance(state, ToolAgentRunState)` in `_invoke` / `_ainvoke` —
  `_initialize_run_state` is abstract; the return type is always a valid subclass.
- Dead guard D4: `isinstance(state, ReActRunState)` in `_prepare_next_batch` /
  `_aprepare_next_batch` — internal contract; inconsistent with PlanAct (no such guard).
- Dead guard D5: `isinstance(generated_slot, BlackboardSlot)` in
  `_apply_react_step_result` — `_generate_next_step` always returns a validated slot
  or raises.

## [2.0.0a16] - 2026-07-03

### Added

- `fail_fast: bool = True` constructor parameter on `ToolAgent`, `PlanActAgent`,
  and `ReActAgent`. Default preserves all existing behavior. With `fail_fast=False`,
  individual tool-call failures are recorded as `FAILED` blackboard slots rather
  than aborting the run immediately.
- `ToolAgentResult.exception_records: tuple[tuple[int, Exception], ...]` — reports
  the global blackboard index and stored exception for every `FAILED` slot produced
  during a `fail_fast=False` run; empty tuple when `fail_fast=True`.
- Cascade `FAILED` propagation (`PlanActAgent._prepare_next_batch` and
  `ReActAgent._apply_react_step_result`): when `fail_fast=False`, any slot whose
  `args` reference a `FAILED` step via `<<__sN__>>` is cascade-marked `FAILED` and
  skipped before preparation. Return-step cascade-fail is always fatal regardless
  of `fail_fast`.
- FAILED cache-ref detection in `_validate_planned_slots` (`PlanActAgent`) and
  `_process_next_step_output` (`ReActAgent`): a plan referencing a `<<__cN__>>`
  slot that is `FAILED` in the persisted cache now raises `ToolAgentError` at
  plan-processing time, before any execution.
- `ToolAgent.fail_fast` read-only property.
- `"fail_fast"` key added to `ToolAgent.to_dict()`.
- `batch_register`: `remote_names` entries not found on the client now raise
  `ToolRegistrationError`; previously they were silently ignored.

### Changed

- `update_blackboard` is now called unconditionally at the end of `_invoke` and
  `_ainvoke`, regardless of `context_enabled`. `context_enabled` continues to
  control only whether prior-run slots are loaded as `cache_blackboard`.
  `ToolAgentRecord.blackboard_start` / `blackboard_end` are now always integers.
- `update_blackboard` persists all non-empty slots — `EXECUTED` and `FAILED` —
  preserving global index continuity across runs.
- `render_turn`: when the blackboard span contains `FAILED` slots, the assistant
  content is split into a `CACHED STEPS` section (executed slots, full data) and
  a `FAILED STEPS` section (step index, tool name, truncated error string — no
  args). All-executed spans retain the existing single-section format.
- `_resolve_placeholders`: cache-ref error message now branches on status —
  "permanently FAILED" for `FAILED` slots, "not executed" otherwise, removing the
  misleading "not yet" phrasing for a terminal state.
- Sync `_invoke` loop violation message corrected: `"prepared_indices"` →
  `"prepared_steps"` to match the async path and the actual field name.
- `_validate_react_prepare_state` docstring updated to reflect the relaxed
  invariant: the previous step must be processed (executed, or `FAILED` when
  `fail_fast=False`).

### Fixed

- `render_turn` with `peek_at_cache=True` no longer crashes when a `FAILED` slot
  is present in the blackboard span (`FAILED` slots carry `result = NO_VAL`;
  result access is now gated inside `is_executed()`).

### Removed

- Dead code DA: unreachable post-`super()` guard in `ReActAgent.__init__`.
- Dead code DB: unreachable step-mismatch guard in `_apply_react_step_result`.
- Dead code DC: unreachable return-tool identity check at end of
  `_normalize_planned_slots`.

## [2.0.0a15] - 2026-07-01

### Added

- `ParamSpec.description: str | None = None` — new field on the frozen
  dataclass. Validated on construction (type check, whitespace-strip,
  empty-string → None); serialized conditionally in `to_dict()` (omitted
  when None); round-tripped in `from_dict()`; preserved through all
  `to_paramspec_list` copy paths.
- `_unwrap_annotated` helper in `utils/parameters.py` — extracts the base
  type and first bare string from `Annotated[T, ...]` metadata, enabling
  `Annotated[T, "description string"]` as the AA-native inline description
  convention for `extract_io`-instrumented callables.
- `extract_io` now calls `get_type_hints(fn, include_extras=True)` and
  unwraps `Annotated` types per-parameter and for the return annotation; a
  `NameError` fallback is preserved. TypedDict path in `to_paramspec_list`
  gains the same treatment.
- `_format_annotation` NoneType fix: `type(None)` now renders as `"None"`.
- `_build_mcp_tool_metadata` in `utils/mcp.py` — extracts per-property
  descriptions from a FastMCP tool's JSON schema; normalizes non-string and
  whitespace-only values to None.
- `AtomicInvokable.description` getter augmented: collects parameters with
  non-None descriptions and appends a `"- {name}: {description}"` bullet
  list (blank-line separated). Invokables with no described parameters
  return `_description` unchanged.
- `StructuredInvokable.description` getter now calls `super().description`
  before appending the output-schema summary, so parameter bullets and
  schema notes stack correctly.
- `StructuredInvokable.PASSTHROUGH[0]` (`"__passthrough_mapping__"` `ParamSpec`)
  carries a description explaining its passthrough-without-field-checks
  semantics.
- `PLANNER_PROMPT` strengthened: two explicit rules now prohibit
  `<<__cN__>>` when no "CACHE STEPS" section is visible in the
  conversation, preventing LLM-generated plans that reference out-of-range
  cache indices on fresh runs.

### Changed

- `AtomicInvokable.to_dict()` emits `self._description` (raw stored value)
  rather than the getter output, preventing augmented text from being baked
  into serialized records or wrapper descriptions.
- Four double-wrap copy sites updated to use `._description` instead of
  `.description`: `Tool.__init__`, `toolify()`, `BasicFlow.__init__`, and
  `StructuredInvokable.__init__`.
- `_compose_agent_parameters` now preserves `description` when rebuilding
  `ParamSpec` objects during the four-tier parameter graft.
- `_warn_reserved_name_collisions` `semantically_equal` check extended to
  include `param.description == RUN_ID_PARAM.description`.
- MCP example servers updated to use `Annotated[T, Field(description="...")]`
  (pydantic `FieldInfo`) for parameter descriptions; `04_MCPProxyTool.py`
  updated to print parameter descriptions.

### Removed

- `Agent.description` getter and setter override — the base
  `AtomicInvokable.description` getter now handles all description
  augmentation; the prior hardcoded `run_id`-usage note appended in the
  override is removed.
- `Agent.to_dict()` raw-description guard — now handled uniformly by the
  base `to_dict()`.

## [2.0.0a14] - 2026-06-29

### Added

- `BasicAgent` — concrete single-turn LLM agent exposed from
  `atomic_agentic.agents`. Accepts `role_prompt: str | PromptConfig | None`;
  renders the role prompt (with optional placeholder context) before each LLM
  call. Replaces direct instantiation of `Agent`, which is now abstract.
- `PromptConfig` — frozen dataclass in `models/agents/prompts.py` pairing a
  format-string template with metadata and per-placeholder defaults; parameters
  are auto-discovered from `{placeholder}` slots; `render(inputs)` fills them.
  Exported from `atomic_agentic.models.agents`.
- `LLMRecord.system_prompt_name: str | None` — records which `system_prompts`
  key produced the system prompt for a given LLM call (`None` for static /
  legacy callers).
- `Agent.context_keys` — constructor parameter
  `(list[str] | list[ParamSpec] | None)` declaring which inputs are consumed by
  role-prompt context rendering rather than forwarded to `pre_invoke`.
- `Agent.system_prompts` read-only property and `Agent.update_prompt(key,
  config)` for per-key prompt management; `BasicAgent.update_prompt` raises
  `AgentError` for the reserved `"role"` key.
- `RUN_ID_PARAM` — canonical `ParamSpec` constant in `constants/agents.py`
  defining the framework-reserved `run_id` keyword argument grafted onto every
  agent's composed schema.
- `AtomicInvokable.filter_inputs` now injects defaults for absent non-variadic
  parameters with non-`NO_VAL` defaults, removing the need for call-site
  duplication in `Agent._split_inputs`.
- All three blackboard rendering surfaces now include `run_id` for every
  executed slot: `ToolAgent.blackboard_serialized()`, `ToolAgent.render_turn()`,
  and `ReActAgent._build_react_messages()`. Unexecuted (PLANNED/EMPTY) slots
  carry no `run_id` key.
- `PLANNER_PROMPT` and `ORCHESTRATOR_PROMPT` updated to document the `run_id`
  field in step records and clarify it is a plain quoted string literal, not a
  `<<__sN__>>` placeholder.

### Changed

- breaking: `Agent` is now an abstract base class (`ABC`). Direct instantiation
  raises `TypeError`; use `BasicAgent` instead.
- breaking: `passthrough_inputs` constructor parameter removed from `Agent`.
  Post-invoke parameters beyond the result key are now auto-grafted into the
  agent schema from the `post_invoke` callable's signature — no explicit
  declaration needed.
- breaking: framework-reserved parameter renamed `continue_from` → `run_id`
  across all agents, examples, and tests.
- breaking: `run_id="new"` mode removed. To start a context-free invocation use
  `context_enabled=False`; for a parallel conversation root use a separate
  agent instance.
- `Agent._invoke` / `_ainvoke` signature changed to
  `(turns, prompt, context: dict)`; `context` carries inputs consumed by
  role-prompt rendering.
- `Agent.description` property overridden to append a `run_id`-usage note when
  the agent is registered as a sub-tool, ensuring orchestrating LLMs see
  correct argument semantics in the registered schema.

### Removed

- Direct `Agent` instantiation — class is now abstract.
- `Agent.passthrough_inputs` constructor parameter and the internal
  `_normalize_passthrough_inputs` / `_validate_passthrough_parameter_shapes`
  helpers.
- Redundant default-fill loop from `Agent._split_inputs` — superseded by
  `filter_inputs` default injection.

### Fixed

- `examples/Workflow_Examples/05_IterativeFlow.py`: `gpt-5-mini` typo
  corrected to `gpt-4o-mini`.

## [2.0.0a13] - 2026-06-27

### Added

- `ToolAgent` now accepts any `AtomicInvokable` (Tool, Agent, Workflow, remote
  proxy) directly in `register()` — stored under its own `full_name` with no
  wrapping or mutation. Registering an `AtomicInvokable` with `name` or
  `description` overrides raises `ToolRegistrationError`.
- `batch_register()` redesigned: accepts a `tools` list of
  `AtomicInvokable | Callable`, a remote `client`, or both in one call; new
  `remote_names` whitelist param for selective client registration; intra-batch
  duplicate `full_name` detection always raises regardless of
  `name_collision_mode`.

### Changed

- `ToolAgent._toolbox` widened from `dict[str, Tool]` to
  `dict[str, AtomicInvokable]`; `list_tools()` and `get_tool()` return types
  updated accordingly.
- `register()` simplified: `namespace`, `filter_extraneous_inputs`, and
  `remote_name` params removed; `MCPClientHub` / `PyA2AtomicClient` input
  routes removed (use `batch_register(client=...)` instead); callable route
  uses `self.name` as the tool namespace.
- `batch_register()` old `(sources: List[...], batch_namespace)` signature
  replaced by `(tools, client, *, remote_names, name_collision_mode,
  batch_filter_inputs)`.

### Removed

- `batch_toolify` removed from `tool_agents.py` internal imports.

### Documentation

- `StructuredInvokable` class docstring expanded to a narrative covering the
  absent-value mode contract (RAISE / DROP / FILL); `__init__` docstring
  expanded with full 13-param Parameters section.
- `ToolAgent.__init__` docstring added; documents all 16 constructor
  parameters.

## [2.0.0a12] - 2026-06-26

### Fixed

- `ToolAgent` sync `invoke` crash when called from within a running event loop
  — replaced `asyncio.run(...)` with `run_coro_sync(...)`.
- `ToolAgent` `TypeError` when a placeholder resolves to an unhashable value
  in a set-typed argument — set comprehension replaced with a list comprehension.
- `LLMRecord` construction: `messages` was passed as a list literal where
  `LLMRecord.__post_init__` requires a tuple; corrected in `Agent._ainvoke` and
  `Agent._invoke`.
- `OpenAIEngine._extract_token_usage`: unguarded `output_tokens_details` and
  `input_tokens_details` attribute access — now guarded before accessing
  sub-fields.
- `AgentRecord.__post_init__` now enforces that `prev`, when set, points to a
  completed record (`final_result is not None`).
- `ToolAgentRecord` was missing a `to_dict()` override; `blackboard_start` and
  `blackboard_end` fields were silently dropped from serialization.

### Added

- Native async paths for `ToolAgent` hooks: `_ainitialize_run_state` and
  `_aprepare_next_batch` on the `ToolAgent` base (default: `asyncio.to_thread`
  wrap); `PlanActAgent._agenerate_plan` / `_ainitialize_run_state` and
  `ReActAgent._agenerate_next_step` / `_aprepare_next_batch` use `async_invoke`
  directly, avoiding thread-pool dispatch on every LLM call.
- `ReActStepMeta` dataclass — consolidates `observable: int` and
  `description: str` per step slot in `ReActRunState`, replacing former parallel
  lists.

### Changed

- `AzureOpenAIEngine` and `BedrockEngine` stub classes (which raised a
  confusing `TypeError` on instantiation) removed.
- Dead `token_usage is not None` filter in `Agent.make_result` removed —
  `LLMResult.token_usage` is always a `TokenUsage` instance.
- Redundant `tool_calls_limit` runtime guards in `ReActAgent._initialize_run_state`,
  `_generate_next_step`, and `_agenerate_next_step` removed — the invariant is
  enforced once at `__init__`.
- `prepared_steps` reset idiom unified to `= []` throughout `tool_agents.py`.

### Removed

- `LLMEngine.invoke_messages` — pre-v2 text-only wrapper that bypassed
  `LLMResult` and emitted `DeprecationWarning`.

### Documentation

- Docstrings added to `ToolAgent.register()`, `ToolAgent.batch_register()`,
  `ReActAgent._initialize_run_state`, `ToolAgent.blackboard`,
  `ToolAgent.peek_at_cache`, and all six toolbox query/mutator methods
  (`list_tools`, `has_tool`, `get_tool`, `remove_tool`, `clear_tools`,
  `clear_memory`).
- `LLMEngine._on_detach` abstract-method docstring corrected — removed
  `# Intentionally a no-op by default` comment that contradicted
  `@abstractmethod + raise NotImplementedError`.
- `StructuredInvokable.map_single_fields` property docstring corrected —
  semantics were inverted (True/False meanings were swapped).
- Stale, misleading, and duplicate docstring content cleaned up across
  `engines/LLMEngines.py`, `agents/base.py`, `agents/tools.py`,
  `exceptions/core.py`, and `core/Invokable.py`.

## [2.0.0a11] - 2026-06-25

### Changed

- `LLMRecord.user_prompt: str` replaced by `messages: tuple[dict[str, str], ...]`
  — the delta of messages appended on top of the rendered conversation history
  immediately before each LLM call; system message and prior rendered turns are
  excluded. `to_dict()` serializes this field as `"messages"` (a list of dicts).
- `LLMRecord` validation hardened: rejects strings/bytes passed as `messages`,
  empty sequences, non-dict elements, empty dicts, and non-string keys or values;
  list inputs are normalized to tuple.
- `Agent._invoke` / `_ainvoke`: `LLMRecord` is now constructed with
  `messages=[messages[-1]]` (the current user message dict) instead of
  `user_prompt=prompt`.
- `PlanActAgent._generate_plan`: same one-element delta.
- `ReActAgent._generate_next_step`: accepts a new keyword-only
  `delta: list[dict[str, str]]` parameter; uses it for `LLMRecord` construction.
- `ReActAgent._prepare_next_batch`: computes a three-element delta
  `[state.messages[-1], working_messages[-2], working_messages[-1]]` — original
  task, running-plan snapshot, step-request stub — before each
  `_generate_next_step` call.

## [2.0.0a10] - 2026-06-25

### Added

- `LLMEngine.timeout_seconds` — read-only property exposing the per-call timeout
  baked into provider SDK clients at construction; previously accessible only as
  the private `_timeout_seconds`.

### Changed

- `OpenAIEngine.inline_cutoff_chars` and `MistralEngine.inline_cutoff_chars` are
  now frozen (read-only property backed by `_inline_cutoff_chars`). These values
  are consumed at `attach()` time — the truncated text is baked into stored
  attachment metadata — so changing them mid-session previously created silent
  state inconsistency.
- `LlamaCppEngine`: source/download parameters (`model_path`, `repo_id`,
  `filename`, `revision`, `cache_dir`, `local_dir`, `local_files_only`,
  `force_download`) and model-load parameters (`n_ctx`, `n_threads`,
  `n_threads_batch`, `n_gpu_layers`, `chat_format`, `verbose`) are now frozen
  as `_private` + read-only properties. All were consumed once at construction
  by `Llama(...)` and could not retroactively affect the loaded model. External
  property names are unchanged.
- `OpenAIEngine.llm`, `GeminiEngine.client`, `MistralEngine.client`: renamed to
  `_llm`/`_client` (fully private, no public property). These SDK client objects
  are construction-time artifacts; direct access is no longer part of the public
  API.

### Removed

- `Agent.attach`, `Agent.detach`, `Agent.clear_attachments`, `Agent.attachments`
  — attachment state is engine-coupled; access via `agent.llm_engine` directly.
- `ToolAgent.preview_limit` compatibility alias (and equivalent aliases on
  `PlanActAgent`, `ReActAgent`).
- `refresh()` and other lifecycle methods from `MCPProxyTool` and
  `PyA2AtomicTool` — tools are static once constructed.
- Mutable `headers` setters from `MCPClientHub` and `PyA2AtomicClient` — header
  ownership belongs to the proxy tools, not the client helpers.

**Frozen (no setter, construction-time only):**
- `AtomicInvokable`: `name`, `namespace`, `parameters`, `return_type`.
- `Agent` family: `response_preview_limit`, `assistant_response_source`,
  `peek_at_cache`, `blackboard_preview_limit`.

## [2.0.0a9] - 2026-06-22

### Added

- `namespace: str` as a constructor parameter and read-only property on
  `AtomicInvokable`; propagated to all derived classes (`Command`,
  `StructuredInvokable`, `Agent`, `ToolAgent`, `PlanActAgent`, `ReActAgent`,
  all `Workflow` kinds, `LLMEngine` and its adapters).
- `full_name` property unified to `Type.namespace.name` format across all
  invokable types — replaces per-class overrides.
- `to_dict()` extended with `"namespace"` on all classes.

### Changed

- breaking: `namespace` is now a **required** positional-or-keyword parameter
  (no default) on all identity-owning classes: `AtomicInvokable` base,
  `Agent`, `ToolAgent`, `PlanActAgent`, `ReActAgent`, `Workflow` base,
  `SequentialFlow`, `ParallelFlow`, `RoutingFlow`, and `IterativeFlow`.
  `namespace` appears immediately after `name` in all signatures.
- LLM engine adapters (`LLMEngine`, `OpenAIEngine`, `GeminiEngine`,
  `MistralEngine`, `LlamaCppEngine`) receive `namespace: str = "llm"` — a
  meaningful categorical default; no change required at call sites.
- Wrapper classes (`Tool`, `Command`, `StructuredInvokable`, `BasicFlow`)
  retain `namespace: Optional[str] = None`; namespace resolution from the
  wrapped component or `"default"` fallback is preserved.
- All `examples/` files updated: `namespace=` added to every identity-owning
  constructor; convention `"examples"` for agent/workflow examples,
  `"research"` for `Agentic_Research/` files.

### Removed

- `Tool`'s independent `_namespace` storage, `namespace` property setter, and
  `full_name` override — `Tool` now inherits the read-only `namespace`
  property from `AtomicInvokable` base.

## [2.0.0a8] - 2026-06-20

### Added

- `AgentRecord.prev: AgentRecord | None` — each record carries a pointer to
  the last record used as context when it was created, forming a conversation
  chain within the flat `_records` list.
- `AgentRecord.to_dict()` emits `prev_run_id`: the `run_id` of the predecessor
  record, or `None` for chain roots.
- `Agent.get_conversation(run_id=None, turns=None) -> list[AgentRecord]` —
  public method that walks the `prev` chain from a target record, returning
  results oldest-first. `run_id=None` starts from the most-recent record;
  `turns=None` returns the full chain; `turns=0` raises `ValueError`;
  unresolvable `run_id` raises `AgentInvocationError`.
- `continue_from: str | None = None` — reserved `KEYWORD_ONLY` parameter
  grafted onto every `Agent`'s input schema. Three modes:
  - `None` (default) — standard tail-of-history behavior, respecting
    `records_window`.
  - `"new"` — parallel fresh root: no prior context is sent; the committed
    record's `prev` is `None`. The record is still appended to `_records`.
  - `<run_id>` — forks from the identified record: `get_conversation` resolves
    the branch chain from that turn.
- `AgentRecord.llm_records: tuple[LLMRecord, ...]` — per-invocation LLM call
  records now live on the record, populated in the completion `replace` step.

### Changed

- `AgentResult`: `llm_records` replaced by `llm_token_usage:
  tuple[TokenUsage, ...]` (one entry per LLM call, ordered) — the result
  carries derived token-usage accounting; full records live on `AgentRecord`.
- `Agent.make_result`: derives `llm_token_usage` from metadata `llm_records`
  rather than receiving records directly.
- `Agent.records_window` (formerly `history_window`) — constructor parameter,
  public property, and private variable (`_records_window`) renamed throughout
  `base.py`, `tool_agents.py`, examples, and tests.
- `Agent.to_dict()`: `"history"` key removed; `"turn_history"` key renamed to
  `"records"`; rendered-history build loop removed.
- `LLMRecord` re-homed to `models/agents/records.py` (moved back from
  `models/results/agents.py`); re-exported from `models/agents`.

### Removed

- `Agent.history` deprecated property (and the `import warnings` it required).
- `LLMRecord` from `models/results` exports — import from `models/agents`
  instead.

## [2.0.0a7] - 2026-06-19

### Added

- `MCPToolResult` (`ToolResult` subclass): remote-identity fields
  `transport_mode`, `endpoint` / `command`, and `remote_name`; emitted by
  `MCPProxyTool.make_result`.
- `PyA2AtomicToolResult` (`ToolResult` subclass): fields `url`, `remote_name`,
  `invokable_type`; emitted by `PyA2AtomicTool.make_result`.
- `ToolUsageRecord` dataclass: `tool_name: str`, `call_count: int`; tracks
  non-return tool calls for a single `ToolAgent` invocation, ordered by
  first-call order.
- `ToolAgentResult` (`AgentResult` subclass): new result type for `ToolAgent`
  invocations; carries `tool_usage: tuple[ToolUsageRecord, ...]` alongside the
  full `AgentResult` envelope.
- `LLMRecord` re-homed to `models/results/agents.py` and re-exported from
  `models/results`; eliminates a latent circular import between
  `models/agents/` and `models/results/`.

### Changed

- `AgentResult` enriched: `llm_records: tuple[LLMRecord, ...]` replaces the
  former `llm_token_usage` field — per-call LLM records now travel with the
  result rather than the record.
- `AgentRecord` simplified: `final_response` renamed to `final_result:
  AgentResult | None`; `run_id` and `llm_records` fields removed; draft
  records carry `None`, completed records carry the `AgentResult`.
- `Agent._invoke` / `_ainvoke` return a 2-tuple `(draft_record, metadata_dict)`
  instead of a bare `AgentRecord`; metadata carries `llm_records` and
  `llm_model_data` for `make_result`.
- `ToolAgent._invoke` / `_ainvoke` compute `tool_usage` during the execution
  loop and include it in the returned metadata dict.
- `Agent.make_result` accepts `llm_records` and `llm_model_data` via metadata
  kwargs; UUID minted via `AtomicResult.__post_init__`; emits `AgentResult`.
- `ToolAgent.make_result` override additionally accepts `tool_usage` and emits
  `ToolAgentResult`; no derivation from the record — direct construction only.
- `invoke` / `async_invoke` complete the draft via
  `dataclasses.replace(draft, final_result=agent_result)` before appending to
  turn history.
- A2A typed error serialization: remote exception class names are now preserved
  across the wire instead of surfacing as bare `RuntimeError`.

## [2.0.0a6] - 2026-06-18

### Added

- `exceptions/` top-level package with `exceptions/core.py` as the canonical
  definition site for all 13 exception classes; `exceptions/__init__.py` is
  the single import surface (`from atomic_agentic.exceptions import X`).
- `constants/` top-level package — pure literals and sentinels subdivided by
  originating domain (`core.py`, `agents.py`, `a2a.py`).
- `models/` top-level package — dataclasses subdivided by kind:
  `models/parameters.py` (`ParamSpec`), `models/results/` (the full
  `AtomicResult`-family, relocated wholesale), `models/agents/` (agent
  records/runstates/blackboard, split from the former `data_classes.py`),
  `models/workflows/` (`WorkflowCheckpoint`).
- `utils/` top-level package — pure functions subdivided by domain:
  `utils/core.py` (async bridging, header normalization), `utils/parameters.py`
  (parameter extraction and validation), `utils/mcp.py` (MCP conversion
  helpers), `utils/agents.py` (dependency extraction).
- `agents/tools.py` — identity pre/post tools and return-tool helpers
  extracted from `agents/base.py` and `agents/tool_agents.py`.
- `workflows/tools.py` — fallback judge factory extracted from
  `workflows/iterative.py`.
- package topology table and "What's New in v2" section added to `README.md`.

### Changed

- `core/` narrowed to the shared invocation contract only (`AtomicInvokable`,
  `Command`, `StructuredInvokable`); all other former `core/` residents moved
  to their respective concern packages above.
- `tools/prebuilt.py` — renamed from `tools/Plugins.py`; reflects its actual
  role as a prebuilt tool-instance collection.
- `mcp/utils.py` removed; its helpers relocated to `utils/mcp.py`.
- test suite restructured to mirror the new layout (`tests/constants/`,
  `tests/models/`, `tests/models/agents/`, `tests/utils/`, `tests/exceptions/`).
- breaking (type-annotation only): `ToolAgent` de-Genericed — `Generic[RS]`
  and the `RS` TypeVar removed; no runtime behavior change.

### Removed

- `core/Exceptions.py` shim (callers now import from `atomic_agentic.exceptions`).
- `mcp/utils.py` (merged into `utils/mcp.py`).

## [2.0.0a5] - 2026-06-14

### Added

- `AtomicResult`-family return contract: every invokable (`Tool`, `Command`,
  `StructuredInvokable`, `Agent`, `ToolAgent`, every `LLMEngine`, and every
  `Workflow` kind) now returns a typed result object from `invoke` /
  `async_invoke` / `__call__` / `async_call` — `ToolResult`, `CommandResult`,
  `StructuredResult`, `AgentResult`, `LLMResult`, and the `*FlowResult` family
  (`BasicFlowResult`, `SequentialFlowResult`, `ParallelFlowResult`,
  `RoutingFlowResult`, `IterativeFlowResult`). `.result` is the caller-facing
  payload; `run_id`, `started_at` / `ended_at`, `elapsed_s`, and `invoker_id`
  carry timing and provenance.
- `LLMResult` carries per-call token-usage and model-identity data for every
  supported engine (OpenAI, Gemini, Mistral, LlamaCpp).
- `AgentResult` reports the LLM activity (token usage, model data) behind a
  single Agent invocation. `Agent.turn_history` now stores typed
  `AgentRecord` memory entries (`ToolAgentRecord` for `ToolAgent`s), linked to
  their `AgentResult` by `run_id`.

### Changed

- breaking: `invoke` / `async_invoke` / `__call__` / `async_call` return an
  `AtomicResult`-family object instead of a raw dict — unwrap `.result` to
  get the value that was previously returned directly.
- breaking: workflow result classes are named `*FlowResult`
  (`SequentialFlowResult`, `RoutingFlowResult`, etc.), not `*WorkflowResult`.
- breaking: blackboard entries used by `ToolAgent`s now store `AtomicResult`
  objects directly instead of raw dict slots.
- `StructuredInvokable` now packages its output as a `StructuredResult`
  envelope, replacing the interim plain-dict output introduced in
  `2.0.0a4`.
- the local A2A host's `_invoke_registered_invokable` now returns the
  invoked component's unwrapped `.result` rather than its result envelope.

### Removed

- `StructuredResultDict`, deprecated in `2.0.0a4`.

## [2.0.0a4] - 2026-06-01

### Changed

- `BasicFlow` is now the general `Workflow | AtomicInvokable` adapter;
  `SequentialFlow`, `ParallelFlow`, `RoutingFlow`, and `IterativeFlow`
  normalize any non-workflow step through it.
- `StructuredInvokable` is an explicit output-shaping/projection adapter, no
  longer a required or privileged workflow child type.

### Deprecated

- `StructuredResultDict`, retained temporarily as a compatibility surface
  (removed in `2.0.0a5`).

## [2.0.0a3] - 2026-05-29

### Removed

- `AdapterTool` (`tools/adapter.py`) — superseded by `Tool` / `toolify(...)`.
- the `EmbedEngines` embedding-engine subsystem.

## [2.0.0a2] - 2026-05-29

### Added

- `Tool` wraps plain callables and other `AtomicInvokable` instances
  directly.

### Changed

- `toolify(...)` is the single normalization entry point for callables and
  `AtomicInvokable` instances.
- breaking: re-wrapping an already-wrapped callable/invokable with `Tool` /
  `toolify(...)` produces a new `Tool` rather than mutating the existing one.

## [2.0.0a1] - 2026-05-25

### Changed

- breaking: removed deprecated parameter aliases across the public API.
- `ParamSpec` is now an immutable (frozen) dataclass.

### Removed

- dead pre-v2 compatibility shim modules.

## [1.4.1] - 2026-05-23

### Fixed

- the `function` property on PyA2A and MCP proxy tools is now read-only,
  reducing risk of accidental mutation.

## [1.4.0] - 2026-05-23

### Added

- `Tool` can wrap a plain callable or an `AtomicInvokable` instance directly;
  `Tool.wraps_invokable` indicates which.

### Changed

- invokable-backed `Tool`s reuse the wrapped invokable's declared parameters
  and return type instead of introspecting the callable.
- async execution for invokable-backed `Tool`s dispatches through
  `async_call()`.

### Deprecated

- `AdapterTool`, superseded by `Tool`'s direct invokable wrapping (removed in
  `2.0.0a3`).

## [1.3.1] - 2026-05-22

### Fixed

- assorted documentation, method, and error-message cleanups throughout the
  codebase.

## [1.3.0] - 2026-05-22

### Added

- forward-looking deprecation warnings ahead of the planned `2.0.0` cleanup.

### Changed

- `ParamSpec` construction validates names, indices, kinds, and defaults more
  strictly.
- mapping-style `ParamSpec` access (`__getitem__`-style dict access) now
  emits a `FutureWarning` (removed in `2.0.0a1`).
- `StructuredInvokable` constants normalized to uppercase.
- `AdapterTool` construction hardened.

## [1.2.0] - 2026-05-21

### Added

- `Command`, an `AtomicInvokable` adapter that pairs an executor with a fixed,
  validated set of inputs.

### Changed

- `StructuredInvokable` and `StructuredResultDict` relocated into
  `core/Invokable.py` alongside the other core adapters.

## [1.1.2] - 2026-05-18

### Changed

- frequently used values consolidated into per-module `constants.py` files.

## [1.1.1] - 2026-05-15

### Changed

- `Agent.build_messages()` made more stateless via improved message wiring.

## [1.1.0] - 2026-05-13

### Added

- configurable post-processing routing via `post_result_key`.
- `passthrough_inputs`, letting selected inputs bypass `pre_invoke`
  processing.
- construction-time configuration of pre/post-invoke lifecycle behavior.

### Changed

- composed Agent input schemas to support post-invoke passthroughs.
- improved PlanAct/ReAct prompt instructions.

## [1.0.9] - 2026-05-11

### Changed

- stricter `AtomicInvokable` input-filtering contract, with clearer
  input-representation methods.

## [1.0.8] - 2026-05-07

### Added

- `ConstantSpec`, a dataclass for symbolic placeholders in `ToolAgent` plans.

### Changed

- ReAct run cycle refactored with duration tracking and a "next best tool"
  producer pattern.

## [1.0.7] - 2026-05-03

### Added

- dedicated generation helpers for `ToolAgent` planning.

## [1.0.6] - 2026-05-02

### Changed

- `BlackboardSlot` became the central `ToolAgent` planning dataclass.

## [1.0.5] - 2026-04-30

### Changed

- Agent memory restructured into discrete per-invocation "turns".

## [1.0.4] - 2026-04-28

### Fixed

- sync tools failing to load correctly into threads during async invocation.

## [1.0.3] - 2026-04-26

### Changed

- `pyproject.toml` dependencies pinned to explicit versions.

## [1.0.2] - 2026-04-26

### Deprecated

- `EmbedEngines`, the embedding-engine subsystem (removed in `2.0.0a3`).

## [1.0.1] - 2026-04-26

### Added

- a `tests/` suite (unit and integration), mirroring the `src/atomic_agentic/`
  layout, at roughly 89% coverage.

## [1.0.0] - 2026-04-12

### Added

- `Workflow` split into five classes: `BasicFlow`, `SequentialFlow`,
  `ParallelFlow`, `RoutingFlow`, and `IterativeFlow`.
- `StructuredInvokable`, a stateless wrapper for output packaging.
- native async support (`async_invoke` / `async_call`) for invokables.

### Changed

- `ToolAgent`s reworked around a unified prepare-and-execute pattern, with
  PlanAct and ReAct agents distinguished by initialization and
  step-preparation.
