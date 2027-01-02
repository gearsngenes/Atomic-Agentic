# Atomic-Agentic

## Introduction

**Atomic-Agentic** is an agentic AI framework that addresses two
structural problems in real-world AI systems:

-   prompts overloaded with deterministic runtime logic
-   heterogeneous interfaces between tools, engines, agents, and
    composites that require significant plumbing to scale

Atomic-Agentic acts as an **adapter-first execution substrate** that
moves runtime responsibilities out of natural language and into
mandatory, testable code paths and places all executable components
behind a single, dictionary-based interface. The result is cleaner
composition, less integration friction, and systems that are easier to
reason about and extend.

Through Atomic-Agentic, users can build **agentic systems** out of four
composable primitives:

-   **Tool** -- A *dict-first adapter layer* for functions, methods, and
    remote endpoints (such as MCP tools or A2A agents).
-   **LLM Engine** -- A provider adapter that wraps LLM APIs behind a
    common contract for generating the next message from a sequence of
    messages.
-   **Agent** -- An autonomous reasoning component that uses LLM Engines
    and Tools to complete tasks and interact with its environment.
-   **Composite** -- An **orchestration** layer that composes tools,
    engines, agents and other composites into graphs, pipelines and
    routers.

Together, these primitives form a composable system where **LLMs handle
reasoning while deterministic execution logic lives in code.**

------------------------------------------------------------------------

## Installation

The core install carries only the protocol libraries (`mcp`, `a2a-sdk`,
`httpx`). LLM provider SDKs are optional extras, so install only the ones you
use:

``` bash
pip install "atomic-agentic[openai]"      # OpenAIEngine
pip install "atomic-agentic[anthropic]"   # AnthropicEngine
pip install "atomic-agentic[gemini]"      # GeminiEngine
pip install "atomic-agentic[mistral]"     # MistralEngine
pip install "atomic-agentic[litellm]"     # LiteLLMEngine
pip install "atomic-agentic[remote_llms]" # every provider above that is reached over an API
pip install "atomic-agentic[llama]"       # LlamaCppEngine (local models; see below)
pip install "atomic-agentic[all_llm]"     # remote_llms plus llama
```

For a first install, use a virtual environment and one provider (or
`remote_llms`). `llama` is the one extra that can fail: PyPI has no
`llama-cpp-python` wheel for Windows or macOS, so pip compiles it, which needs
CMake and a C++ toolchain (and, on Windows, long-path support). Install the
prebuilt CPU wheel instead, then the rest:

``` bash
pip install "llama-cpp-python>=0.3.16,<0.4" huggingface-hub \
    --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

`all_llm` includes `llama`, so on Windows or macOS prefer `remote_llms` plus
that command. Constructing an engine whose SDK is missing raises an error that
names the extra to install. The only other extra is `dev` (test tooling).

`LiteLLMEngine` can also talk to a LiteLLM proxy over HTTP (`base_url`). The
proxy server is a separate program: install it with `litellm[proxy]`, ideally
in its own environment.

### Install directly from GitHub

``` bash
pip install "atomic-agentic[openai] @ git+https://github.com/gearsngenes/Atomic-Agentic.git"
```

### Install from source

Clone the repository and install from the generated build artifacts:

``` bash
git clone https://github.com/gearsngenes/Atomic-Agentic
cd Atomic-Agentic

pip install --upgrade build
python -m build
pip install ./dist/atomic_agentic-*.whl
```

Once installed, explore the `examples/` directory for complete
demonstrations of **Tools, Engines, Agents, and Composites**.

------------------------------------------------------------------------

![](images/AtomicInvokable.gif)

------------------------------------------------------------------------

## Quickstart A: Tools

`Tool` wraps a Python callable and exposes a **dict-first** interface.
Tools adapt functions, methods, MCP endpoints, A2A services, and other
callables into the Atomic-Agentic invocation contract.

``` python
from atomic_agentic import Tool

accounts = [
    {"name": "Alice Johnson", "birthdate": "1985-03-15", "account_balance": 15750.50, "annual_interest_rate": 0.025},
    {"name": "Bob Smith", "birthdate": "1990-07-22", "account_balance": 42300.75, "annual_interest_rate": 0.030},
    {"name": "Caleb Donavan", "birthdate": "1974-09-08", "account_balance": 36130.01, "annual_interest_rate": 0.027},
]

def get_account_details(index: int) -> dict:
    """Retrieve bank account details by index."""
    return accounts[index]

tool = Tool(
    function=get_account_details,
    name="get_account_details",
    description="Retrieve bank account details by index."
)

print(tool.full_name)
print(tool.signature)
print(tool.parameters)

result = tool.invoke({"index": 0})
print(result.result)
```

------------------------------------------------------------------------

## Quickstart B: LLM Engines

`LLMEngine` classes wrap model providers behind a standardized
message-based interface. They receive a sequence of messages and
generate the next response message.

``` python
from atomic_agentic.llm import OpenAIEngine

engine = OpenAIEngine(model="gpt-4o-mini")

response = engine.invoke({
    "messages": [
        {"role": "user", "content": "Explain Newton's third law."}
    ]
})

print(response.result)
```

LLM Engines intentionally remain **thin adapters**.\
They standardize provider APIs but do not perform reasoning or
orchestration. Those responsibilities belong to agents.

------------------------------------------------------------------------

### Engine configuration

**Messages.** `messages` is a non-empty list of `{"role", "content"}`
mappings with string values. The role must be `system`, `user` or
`assistant` (case-insensitive), at least one `user` message is required, and
every message needs non-blank content, except that a `user` message may be
blank while the engine has attachments. A system message is optional.
Anything else raises `TypeError` or `ValueError`. A missing reply text is `""`; a
structured call returns `None` only for a JSON `null`.

**Runtime parameters.** Generation settings are the provider's own call
parameters under that provider's own names (the snippet below uses OpenAI's),
set after construction. `None` removes a key, every key is validated before
any is applied, and the value is copied on the way in. `stream` is not
supported on any engine.

``` python
engine.update_runtime_parameters(temperature=0.2, max_output_tokens=512)
engine.update_runtime_parameters(temperature=None)   # removes the key
print(engine.runtime_parameters)                      # a deep copy
```

**Engine attributes.**

- `strict` (`OpenAIEngine`, `MistralEngine`): whether structured output
  uses strict schema conformance; default `True`.
- `block_separator` (`AnthropicEngine`): the string inserted between
  multiple response text blocks; default `""`.

A response with no usage object leaves `token_usage` as `None`, so skip
`None` entries when totalling an agent's `llm_token_usage`.

**From an SDK client.** `to_llm(client, model)` builds the matching engine
from a pre-built SDK client, for example `to_llm(OpenAI(...), "gpt-4o")`
returns an `OpenAIEngine`. A `llama_cpp.Llama` client takes no `model`; every
other client requires one, and an unsupported client raises `TypeError`.
Further settings go on the returned engine (`update_runtime_parameters`).

**Attachments.** `OpenAIEngine`, `AnthropicEngine`, `GeminiEngine` and
`MistralEngine` can hold files that ride along on every call:
`engine.attach(path)`, `engine.detach(path)`, `engine.clear_attachments()`.
`LlamaCppEngine` and `LiteLLMEngine` have no attach API. See
[`examples/LLM_Examples/06_engine_configuration_demo.py`](examples/LLM_Examples/06_engine_configuration_demo.py).

------------------------------------------------------------------------

## Quickstart C: Basic Agents

`Agent` is an autonomous unit that uses an LLM Engine to complete tasks.
Agents may also use Tools to interact with their environment.

``` python
from atomic_agentic.agents import BasicAgent
from atomic_agentic.llm import OpenAIEngine

accounts = [
    {"name": "Alice Johnson", "birthdate": "1985-03-15", "account_balance": 15750.50, "annual_interest_rate": 0.025},
    {"name": "Bob Smith", "birthdate": "1990-07-22", "account_balance": 42300.75, "annual_interest_rate": 0.060},
    {"name": "Carol Davis", "birthdate": "1988-11-08", "account_balance": 28900.25, "annual_interest_rate": 0.028},
]

def format_finance_request(account_index: int, sector: str) -> str:
    account = accounts[account_index]
    return f"""
Customer: {account['name']} (DOB: {account['birthdate']})
Capital: ${account['account_balance']:,.2f}
Rate: {account['annual_interest_rate']*100:.1f}%
---
Desired Sector to invest: {sector.capitalize()}
"""

engine = OpenAIEngine(model="gpt-4o-mini")

advisor = BasicAgent(
    name="finance_advisor",
    description="Investment advisor.",
    llm_engine=engine,
    instructions="""You are an expert financial advisor at a bank. 
When you receive customer banking data and a desired sector,
provide a bulleted list of relevant investment tickers.""",
    pre_invoke=format_finance_request,
)

result = advisor.invoke({"account_index": 0, "sector": "technology"})
print(result.result)
```

------------------------------------------------------------------------


## Quickstart D: Tool-Calling Agents

Atomic-Agentic's tool-calling agents write their work as restricted Python
statements: a call to a registered tool (`total = add(a=6, b=7)`), a call to an
approved Python builtin or method (`len(items)`, `names.append(x)`), plain
arithmetic around the results, and `__result__ = ...` for the answer. A name is the value itself, and
the grammar rejects loops, comprehensions, lambdas and `if` statements outright --
it is not a general code-execution sandbox.

`PlanActAgent` writes one whole plan up front. The plan is vetted as a whole and its
statements run one at a time. The plan ends with `__result__ = ...` (assigning it ends the run
and drops the rest of the plan); a plan without one ends with `None`.

```python
from atomic_agentic.agents import PlanActAgent
from atomic_agentic.llm import OpenAIEngine

def add(a: float, b: float) -> float:
    """Return the sum of two numbers."""
    return a + b

def multiply(a: float, b: float) -> float:
    """Return the product of two numbers."""
    return a * b

engine = OpenAIEngine(model="gpt-4.1-mini")

agent = PlanActAgent(
    name="planner",
    description="Plans and solves tasks using tools.",
    llm_engine=engine,
    sandbox=[add, multiply],
)

result = agent.invoke({"prompt": "Compute (6*7) + 5. Return only the number."})
print(result.result)
```

The `sandbox` argument takes a list of tools, as above, or a `Sandbox` you build
yourself. A `Sandbox` holds the tools and the limits on what a script may do:
`builtin_level` (`"none"` for tools only, `"standard"`, `"file"` which adds
`open`) and `member_level` (`"none"`, `"read_only"`, `"read_mutate"`, the default)
for the methods a script may call on built-in types, and
`set_member_access(name, accept=[...])` / `set_member_access(name, reject=[...])`
for the attributes of one type, named as a script would write it: an imported class
(`"date"`, `"datetime.date"`) or a built-in type (`"str"`). An accept list names
exactly what a script may use, a reject list allows every public name but those, and
calling it with neither removes the declaration (names starting with an underscore
never work). A built-in type takes an accept list only, which adds names to what
`member_level` permits. `agent.sandbox` is the agent's own; give one `Sandbox` to
several agents and they share its tools and settings.
`print(agent.sandbox.render())` shows exactly what the model is told about it.

To give a script a class of your own, import it: `add_import("from shop.models import
Order")` (the module must be importable on the host). The model is told that the name is
imported, not shown the class's source, so describe how to use it in the agent's
`instructions`. The sandbox runs none of the class's code and vets none of it: what a
method does is your responsibility, as with a tool. A script cannot subclass an imported
class or set attributes on it or its instances.

A class a script writes may define `__init__`, the operator, comparison, conversion,
container and context-manager methods, `__str__`, `__repr__`, `__hash__`, `__eq__` and
`__getitem__`; it may not define `__getattr__`, `__setattr__`, `__getattribute__`,
`__delattr__`, `__del__`, `__init_subclass__`, the copy and pickle methods, or `__slots__`
(none has a use inside a run, or each would run script code where no time limit applies).
The framework itself can call `__str__`, `__repr__`, `__hash__`, `__eq__` and `__getitem__`
on an instance that survives the run, outside any time limit. `keep_instances=False` makes
that unlikely, not impossible (see below). `super()` and `Base.__init__(self, ...)`
work for script bases and the builtin bases a script may subclass; `super()` reaches only
names an ordinary read of that base would. A script cannot subclass an exception class at
any level.

On either kind of sandbox, `add_import("import math\nfrom datetime import date, timedelta")`
(or an `ImportClause`, or a list of either) gives a script those names without an import
statement. Each is imported on the host when you register it, and a script that writes the
same import has it dropped (any other import is reported, with the list of what is
imported). One clause is one import statement, whichever form it takes:

- `import math` (and `import a.b as ab`; plain `import a.b` is refused, Python would bind
  `a`) binds a facade over the module's bucket: its public functions, classes and
  constants (str, bytes, int, float, bool, complex and `None` values). A name outside the
  bucket, a submodule, another module the module imported and every name starting with an
  underscore are not reachable, so `random._os` is refused. Which modules this form takes
  is set by `Sandbox(import_level=...)`, fixed at construction. `"strict"` (the default)
  takes a module that declares `__all__`, and gives the names listed there, or one of
  `math`, `cmath`, `itertools` and `time`; anything else raises, so use the `from` form.
  `"open"` takes any module: without `__all__`, what it imported from outside its own
  package is left out, and a module with no source (a compiled one) is given whole, which
  can hand a script far more than its name suggests. `__all__` is not a safety list: `os`
  and `io` declare one. At either level and in either form, `eval`, `exec`, `getattr` and
  the other never-allowed builtins cannot be imported under any name, and `open` only at
  `builtin_level="file"`.
- `from datetime import date as d, timedelta` binds exactly the names it lists. Each must
  be a function, a class or one of those constants; a module (`from os import path`: write
  `import os.path as path`) or any other object (`from sys import path`) raises when you
  register it. Relative and star imports are refused.

A class an import brings in is trusted: a script may read the public names of the class
and of its instances and subclass instances with nothing else declared (so
`from datetime import datetime, timedelta` is enough). Nothing else is trusted by path:
what an imported function returns of another type follows the normal rules, so import that
type too. `set_member_access` narrows an imported class. A rule applies to the class and its
subclasses: from a value's class upward, the first declaration that speaks about a name
decides. A `reject=` list speaks only for the names it lists; an `accept=` list speaks for
every name its class has. So a subclass can tighten freely, and re-opens a refused name only
by listing it in its own `accept=`. A name no declaration speaks about follows the nearest
one (`accept=` refuses, `reject=` allows). A method a builtin type defines on your subclass
(`lower`, `append`) still follows `member_level`, and `format` is never allowed. A method
read off a class (`Order.total(x)`) obeys the object passed in: if it is an `Order`, or its
class has a rule and a `total`, the script must be allowed to read `x.total`.
`remove_import` keeps a declaration while another import still names the class; otherwise it
drops it, and subclasses lose that limit. A bound name
must be a legal script name and not a tool or a builtin; registering a
name an identical source already bound is skipped, and a different source under it
raises. A batch is all or nothing. `remove_import(name)` drops that one bound name (a
`from` clause keeps its other names). An import runs the module's own code with your
permissions: register only modules you would let a script call. A call into an imported
function, like a tool call, finishes before the script's time limit is checked
(`time.sleep(60)` waits the full minute).

A `Sandbox` also vets and runs a CodeAct-style script on its own, with no agent
(build it with `is_codeact=True`; the flag picks the builtin and attribute
tables):

```python
from atomic_agentic.agents import Sandbox

def add(a: float, b: float) -> float:
    """Return the sum of two numbers."""
    return a + b

sandbox = Sandbox([add], is_codeact=True)
print(sandbox.vet("x = add(1, 2)"))              # []: no problems
namespace, attempt = sandbox.run("x = add(1, 2)")
print(namespace["x"], attempt.error)             # 3 None
```

`vet` returns the problems, one `line N: ...` string each; its second argument is the
context: a mapping of variables (a statement sandbox reads each value's `readonly`
flag) or an iterable of names. A sandbox built without `is_codeact` vets the statement
grammar instead: a script is a sequence of statements, each `name = expression`, one
bare call, or a bare string; every other statement, a lambda, a comprehension, a
conditional expression and a call through anything but a builtin, tool,
imported name or attribute member is a problem. `run` checks the
script again, so an unvetted script never runs. A failed run does not raise: it
returns the namespace as it stood (whatever bound before the error) and the error
in `attempt.error`. The returned namespace is a new dict: the context variables, every
other name the script assigned (aliases and the script's own functions and classes
included) and `__result__`. It leaves out the names the sandbox binds itself (its
tools and imports) and every dunder name but `__result__`. `run` shares
the values you pass in, so a script that changes one in place changes your object; copy
the context first if you need the original. After a clean run the script's own globals
stay alive (a returned function still works); after a failure `run` clears them.

Its knobs: `statements_limit` (the most statements a whole run may spend, failed ones
included and counted across repairs; a plan longer than what is left is rejected; `None`,
the default, for no limit) and `replanning_limit` (how many repair rounds follow a failed
statement; the default `0` raises instead -- a repair plan covers only what is left).
The statements run one at a time.

------------------------------------------------------------------------

## Quickstart E: ReAct Agents

`ReActAgent` decides one statement per round and reacts to each result before
choosing the next. It spends one round per statement (`statements_limit`,
default 20, `None` for unbounded) and ends by assigning `__result__`; if it
spends every round without one, the run ends with `None` and a warning is logged.

```python
from atomic_agentic.agents import ReActAgent
from atomic_agentic.llm import OpenAIEngine

def add(a: float, b: float) -> float:
    """Return the sum of two numbers."""
    return a + b

engine = OpenAIEngine(model="gpt-4.1-mini")

agent = ReActAgent(
    name="reactor",
    description="Solves tasks one statement at a time, using tools.",
    llm_engine=engine,
    sandbox=[add],
    statements_limit=10,
)

result = agent.invoke({"prompt": "Compute 6 + 7, then add 5. Return only the number."})
print(result.result)
```

Each round's statement is vetted and run in the sandbox, and the run is filed as one
`ScriptAttempt` on `record.attempts`, failed ones included (`attempt.error` is set; the
model sees the last failure next round). After every run, whatever the statement left in
its namespace is written to the task's variables: a new name is created, a writable one is
rebound, and a readonly one is skipped (a statement works on a copy of a readonly value, so
an in-place change to it is discarded). A callable such as an alias (`f = add`) stays in the
task for later statements but never reaches the conversation; only data is saved there.
`__result__` ends the run and is never saved as a variable.

Neither agent needs tools to be useful: allowed Python builtins such as
`print`, `len` and `sorted` are available, and context variables set with
`agent.get_conversation().remember(...)` can be referenced by name. See
`examples/ToolAgent_Examples/`: `01_PlanActAgent.py` (delegation between
planners, a story builder, builtin-only planning, repair rounds), `02_ReActAgent.py` (a build and review loop, incident
response, math), `03_CodeActAgent.py` (a story script, orchestration with a
rewrite, a class of your own, imports) and `04_cross_turn_chat.py` (a chat with any of the
three tool agents). Pick cases by name on the command line; shared pieces live
in `examples/shared_helpers.py` and `examples/story_agents.py`. Plus
`examples/MCP_Examples/` for MCP tools.

------------------------------------------------------------------------

## Quickstart F: CodeAct Agents

`CodeActAgent` writes one Python script per task and runs it: loops,
conditionals, its own functions and classes, and your tools called as plain
functions. The answer is whatever the script assigns to `__result__`.

```python
from atomic_agentic.agents import CodeActAgent
from atomic_agentic.llm import OpenAIEngine

def price_of(item: str) -> float:
    """Price in USD of one menu item: coffee or tea."""
    return {"coffee": 4.0, "tea": 3.0}[item]

agent = CodeActAgent(
    name="coder",
    description="Solves tasks by writing a script.",
    llm_engine=OpenAIEngine(model="gpt-4.1-mini"),
    sandbox=[price_of],
    rewrite_limit=2,
)

result = agent.invoke({"prompt": "What do three coffees and two teas cost?"})
print(result.result)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `regeneration_limit` | 5 | Replies rejected before running (bad syntax, a name or attribute outside the sandbox) |
| `rewrite_limit` | 0 | New scripts after a failed run, shown the script, its traceback and its output |
| `timeout` | 30 | Seconds one script may run; `None` for no limit |
| `stdout_hint_limit` | 2000 | Characters of `print` output kept; `None` for all |
| `trace_tool_calls` | `True` | Record each registered-tool call for `usage_report` (every tool agent has this setting; `False` gives `usage_report=None`) |

Conversation variables are available to the script by name, as copies (every agent works on copies of its context values, so a change to a readonly value is never saved; PlanAct, ReAct and CodeAct all save the final values of the writable variables they hold, in-place changes included; a value that is not data, such as an open file or an iterator, works during the run and is not saved. Copying the script's own objects at the end has no timeout: a class's own `__getattr__`, `__new__` or `__hash__` can run during it). After a
successful run, the script's data variables are written back to the names in the agent's
`context_map` (read-only ones excepted); a name outside it is scratch, even one the conversation holds. A class or function a script defines is never saved (context holds data only), and a variable that cannot be deep-copied is skipped with a logged warning, never shared. To give the model a
class of your own, import it with `agent.sandbox.add_import`. See `examples/ToolAgent_Examples/03_CodeActAgent.py` (a story-builder script with loops, a rewrite after a failed script, a class of your own).

`sandbox.keep_instances` decides whether the exit check rejects instances of the script's classes. The check is a guard against accidents, not a containment guarantee:

| Value | Meaning |
| --- | --- |
| `False` (default) | A run that ends with one in a variable (`__result__` included), directly or in a place the check reads (below), fails with a `ScriptContainmentError` and the model rewrites with plain data. The only value a statement sandbox (`is_codeact=False`) takes |
| `True` | Saved like any data. The class is not trusted later: a later script that uses the instance's attributes is refused |

The check looks only through lists, tuples, sets and dicts, a bound method's receiver, a builtin exception's arguments and an imported instance's own `__dict__`. **Instances held any other way get out**, for example in an iterator or generator, a `dict.values()` view, a closure, a `slice`, a `property`, a `deque` or `__slots__`. Script functions and classes are not checked at all, and a returned one can call the run's tools later, untraced and with no time limit. A saved instance keeps the whole namespace of its run alive, and the tool calls its methods make later are not traced. Either way, an exception a script raises has any script-class instance in its arguments replaced by a placeholder (`<instance of Name>`) before it is shown or logged.

**Tool arguments are untrusted.** An instance of a script's class (or a `str` subclass) passes a tool's `str` annotation; a tool that needs a real `str` should check `type(x) is str`.

### Limits

The sandbox is an allowlist inside your process, **not** OS-level isolation. Do
not treat it as a boundary against a hostile author.

- Memory is not capped. The timeout is checked between a script's own lines only; it cannot
  interrupt a line that is already running, so one long builtin or tool call (`sum(range(10**9))`, `10**10**7`, `list(iter(int, 1))`) runs to its end, or forever, and a
  script can outlast the timeout (`finally: continue`).
- `getattr`, `eval` and the other builtins that get around the gates are never allowed at any level.
- An import is trusted as a whole: a module import gives the script every public function and class of that module, a
  from-import the names it lists, and what they do runs outside the attribute gate. A name that reads attributes by name
  gets around the gate (`operator.attrgetter('__class__')(x)` and `string.Formatter().format('{0.__class__}', x)` both
  work once `operator` or `string.Formatter` is imported), and a module that reaches the system (`os`, `subprocess`)
  gives the script that reach. Import only what you would put in a tool.
- Tool calls are not undone when a script fails, so a rewrite can repeat them.
- A script calls tools synchronously, and `async_invoke` runs it in a worker
  thread: a tool holding a client bound to your event loop can fail there.
- A saved instance (`keep_instances=True`) or a returned function keeps access to the tools of its run, also in another agent that
  receives it through context; those later calls are not counted in that agent's `usage_report`.
- No family interrupts a tool call that is slow. `PlanActAgent` and `ReActAgent` run no loops of the
  model's own, so only a tool, or a constant the parser folds (`10**10**7`), can make them wait.
- A script class's `__new__`, `__hash__`, `__eq__`, `__repr__`, `__str__` and `__getitem__` can also run
  when the framework copies, previews or indexes a saved value or the answer, outside the timeout.
- A returned object, function or generator keeps running the model's code with no timeout, wherever it
  is used: your own `str(result)` or `result.method()`, and the history render of the next turn (a
  `__str__` that loops or raises there hangs or fails that turn).
- A context object that cannot be deep-copied is shared with the script, not
  copied (the lists, dicts and sets around it are still copies); a script's own variable that cannot be copied is not saved by `CodeActAgent` (`PlanActAgent` and `ReActAgent` still share such an object when they save).
- With tracing on, tool outputs stay in memory as long as the record does.

------------------------------------------------------------------------

## Security Model

The sandbox behind `CodeActAgent`, `PlanActAgent` and `ReActAgent` is a **language-level sandbox that runs in
your own process**. It narrows what a model's script can reach; it is not an operating-system boundary, and it has
not had an independent security review. Treat it as one layer, not the only one.

**What it does.** A script is checked as a whole before anything runs (`Sandbox.vet`). Builtins are default-deny
(no `open`, `eval`, `exec`, `compile`, `getattr`, `setattr`, `globals` or `__import__`; `type` is gated). Every
attribute read goes through a run-time gate that checks the value's type and the name against the sandbox's accept
and reject rules, so dunder and unlisted routes are refused. Imports are explicit grants that bind a facade of what you granted, and
registered tools are the only way a script reaches outside itself. A script cannot rebind a name the sandbox
owns at module scope, and a failed run's error is scrubbed before the model sees it.

**What it does not do.**
- **No memory limit.** One native operation such as `"a" * 10**10` or `[0] * 10**10` can exhaust the host's memory.
- **The timeout is cooperative.** `timeout` raises between script lines, so one long native call (for example
  `sum(range(300_000_000))` or `3 ** 20_000_000` on a single line) runs to completion first: a 0.3 second limit
  can take many seconds. A running Python thread cannot be killed, so there is no hard stop.
- **Same process, same authority.** An escape from the gates, or a tool or imported module that reaches the
  system, runs with your user's permissions and your process's credentials and memory. Tools run with the host's
  authority whatever the model asked.
- **Prompt injection is not a sandbox concern.** A model that has read hostile text can ask a tool to do anything
  the tool allows; check what each tool is allowed to do.

**For untrusted models, shared services or public inputs,** add isolation outside AA:
- Run the agent process in a container or a separate process with CPU, memory and process-count limits, no
  network unless a tool needs it, no mounted secrets, and a wall-clock kill.
- Give the sandbox the fewest tools and imports you can, and write tools that validate their own arguments
  (a model's arguments are untrusted input).
- Do not put credentials in context variables a script can read.

Other agent SDKs that run model-written code in-process (for example smolagents' local executor) document the
same limits and recommend a container or a hosted sandbox for untrusted use.

------------------------------------------------------------------------

## Shaping a Step's Output

A pipeline step passes a mapping to the next step, so a step's function returns a dict whose keys are the next step's parameter names.

```python
from atomic_agentic import Tool
from atomic_agentic.composites import Pipeline

def add(x: int, y: int) -> dict[str, int]:
    return {"value": x + y}

def double(value: int) -> dict[str, int]:
    return {"result": value * 2}

pipeline = Pipeline(
    name="add_then_double",
    description="Add two numbers, then double the sum.",
    steps=[Tool(add), Tool(double)],
)
print(pipeline.invoke({"x": 2, "y": 3}).result)  # {'result': 10}
```

A step that returns something other than a mapping needs a state map, a `state_maps` entry keyed by the step's index. A `str` stores the whole response under that key, a list keeps only those keys of a mapping response and a dict renames them. The last step takes none: its response is the result, so a final function reshapes it.

```python
def triple(x: int) -> int:
    return x * 3

def label(value: int) -> str:
    return f"value={value}"

pipeline = Pipeline(
    name="triple_then_label",
    description="Triple a number, then label it.",
    steps=[Tool(triple), Tool(label)],
    state_maps={0: "value"},
)
print(pipeline.invoke({"x": 2}).result)  # value=6
```

A `Graph` takes the same maps by node name, `Graph(..., state_maps={"triple": "value"})`, and `set_state_maps` changes them later.

An agent does the same through `post_invoke` (with `response_to_post="result"`): the function receives the agent's reply and returns the dict.

------------------------------------------------------------------------

## Long Conversations: Summaries

An agent that records its turns can keep a long conversation inside a model's window by summarizing it. Give it `summary_instructions` and a `records_window` of at least 2; the agent's own model writes the summary:

```python
agent = ReActAgent(
    name="researcher",
    description="Answers research questions.",
    llm_engine=engine,
    tools=[search],
    records_window=6,  # the history the agent reads, and the span it summarizes
    summary_instructions=(
        "Summarize the conversation so far in at most 150 words. Keep the user's "
        "goal, decisions made, facts and values found, and anything unfinished. "
        "Reply with the summary only."
    ),
)
```

When the last six turns hold no summary, the next call first asks the model for one (the turns as plain `user:` / `assistant:` text, your instructions as the system message), stores it on that call's record, and shows the history as that summary alone. The following calls show the summary and the records from it on, until the window slides past it and a new summary is written. A summary never summarizes an earlier summary, so memory stays inside the window. Nothing is deleted: every record stays stored, and an earlier answer is still reachable as `task_result_i` (tool agents number it by its position in the window).

- `summary_instructions` is a prompt like any other: a `str` becomes a template (a `{placeholder}` becomes an input of the agent) or pass any invokable. It is fixed when the agent is built. With it set, `records_window` must be an int of at least 2 and `record_enabled` must stay `True`.
- `read_summaries` (default `True`, changeable) decides whether an agent shows the latest summary in its window. Reading and writing are independent: an agent without `summary_instructions` only reads summaries other agents wrote to the same conversation, and one with `read_summaries=False` still writes them but keeps showing the plain window.
- `conversation.summary_preview_limit` cuts a summary where it is shown; the stored record keeps the whole text. Keeping a summary short is the job of your instructions.
- The extra model call is counted in the result's usage, and a failure in it raises with nothing stored.

A runnable version is `examples/Agent_Examples/10_Summaries.py`.

## Agents Inside Agents

`instructions`, `thinking_instructions`, `pre_invoke` and `post_invoke` each accept a string (a prompt template), a callable, or any `AtomicInvokable`, agents included. An agent used this way is invoked once per call of the outer agent, and its parameters join the outer agent's signature. There is no cycle guard, so avoid an agent that (directly or not) uses itself.

```python
from atomic_agentic.agents import BasicAgent
from atomic_agentic.llm import OpenAIEngine

engine = OpenAIEngine(model="gpt-4o-mini")

# The persona writer is an agent with its own pre_invoke template. Its two
# placeholders, `persona` and `tone`, become parameters of whoever uses it.
persona_writer = BasicAgent(
    name="persona_writer",
    description="Writes the system prompt for a persona.",
    llm_engine=engine,
    instructions=(
        "You write system prompts. Given a persona and a tone, reply with two or three "
        "sentences that tell an assistant who it is, how it speaks and what it avoids. "
        "Reply with the system prompt only."
    ),
    pre_invoke="Persona: {persona}\nTone: {tone}",
    record_enabled=False,  # a helper agent: keep no per-call records
)

# The assistant's instructions are that agent, so its system message is written
# fresh on every call. Its own pre_invoke template shapes the user task.
assistant = BasicAgent(
    name="assistant",
    description="Answers in a persona another agent wrote.",
    llm_engine=engine,
    instructions=persona_writer,
    pre_invoke="Topic: {topic}\nQuestion: {question}",
)

print([p.name for p in assistant.parameters])  # ['topic', 'question', 'persona', 'tone']

result = assistant.invoke({
    "topic": "navigation",
    "question": "How do I find north without a compass?",
    "persona": "a retired pirate captain",
    "tone": "gruff but encouraging",
})
print(result.result)
```

`topic` and `question` come from the assistant's own `pre_invoke` template and make up the user task. `persona` and `tone` come from the `persona_writer` and shape only the system message. The assistant's signature lists all four. A helper agent keeps a record of every call by default, so set `record_enabled=False` on one that runs inside another agent.

------------------------------------------------------------------------

## Composites

Composites orchestrate Atomic-Agentic primitives deterministically. Every step, node, selector or route is an invokable or a callable (wrapped as a `Tool`), so tools, agents and other composites mix freely.

| Class | What it is | Returns |
|---|---|---|
| `Graph` | Mutable nodes, edges and a `start`; nodes run in supersteps over a shared state and may loop back | `GraphResult` (`trace` of node names per superstep) |
| `Pipeline` | Frozen ordered steps; each step feeds the next | plain `AtomicResult` |
| `Router` | Frozen selector plus routes; only the chosen branch runs | `RouterResult` (`route`, `branch`) |

`Pipeline` and `Router` are built over a private `Graph`. A `Graph` loop is a node with a router that sends the run back until a condition holds:

```python
from atomic_agentic import Tool
from atomic_agentic.composites import Graph

def step(count: int) -> dict[str, int]:
    return {"count": count + 3}

def until_nine(count: int) -> str | None:
    return None if count >= 9 else "step"

graph = Graph(name="count_up", description="Add 3 until the count reaches 9.", returns="count")
graph.add_nodes({"step": Tool(step)})
graph.add_edges([("step", until_nine)])
graph.set_start("step")

result = graph.invoke({"count": 0})
print(result.result)  # 9
print(result.trace)   # (('step',), ('step',), ('step',))
```

A `Router` runs its selector, looks the response up in its routes and runs that branch:

```python
from atomic_agentic import Tool
from atomic_agentic.composites import Router

def kind(n: int) -> str:
    return "even" if n % 2 == 0 else "odd"

router = Router(
    name="parity",
    description="Describe a number by its parity.",
    selector=Tool(kind),
    routes={
        "even": lambda n: f"{n} is even",
        "odd": lambda n: f"{n} is odd",
    },
)
out = router.invoke({"n": 7})
print(out.result, out.route, out.branch)  # 7 is odd odd parity_route_1
```

**Results:** `GraphResult.trace` lists node names (routers do not appear), `RouterResult.route` is the selector's value and `RouterResult.branch` the chosen branch's name, and `Pipeline` returns the plain `AtomicResult`. A non-final `Pipeline` step must return a mapping unless it has a state map; see Shaping a Step's Output. A `Graph` that still has nodes ready when it reaches `max_traversal_depth` raises `RuntimeError`.

**For practical usage and advanced patterns, see the examples in:**
`examples/Composite_Examples/`

------------------------------------------------------------------------

## Hiding Default Values

A default value is printed wherever a signature is, including the prompt a model
reads and any value you wired in with `set_defaults`. Pass `hide_defaults=True`
when you build a tool, prompt, composite or agent (or to `to_tool`) to print
`...` in its place:

```python
from atomic_agentic.adapters import to_tool


def query(sql: str, dsn: str = "", limit: int = 10) -> str:
    return f"{sql} (limit {limit})"


tool = to_tool(query, hide_defaults=True)
tool.set_defaults({"dsn": "postgres://user:password@host/db"})
print(tool.signature)  # ... sql: str, dsn: str = ..., limit: int = ...
print(tool.invoke({"sql": "SELECT 1"}).result)  # SELECT 1 (limit 10)
```

Only `signature` and `str()` print differently; parameter types and defaults are
unchanged, and `parameters` still returns the real values. A hiding object also
reads a `None` for an optional parameter as "use the default", unless the
parameter's type allows `None` (`int | None`, `Any`), where `None` is passed on.
The setting is fixed at construction and saved in the config; the default is
`False`. It
hides a value but does not lock it: a caller that passes the parameter replaces
it. To lock a value, use it inside your function instead of taking a parameter.

An `A2AtomicExecutor` card is separate: with or without the flag it carries no
default values. Every optional parameter reads `None` there, and a `None` sent
for one gets your default.

A `Pipeline` that is not given the argument follows its first step, and a
`Router` its selector, as long as you pass no `parameters=` or ones equal to that
source's; with different ones it is `False`. An agent never follows: set it
yourself. Anything else built
over a hidden tool copies its real values and shows them unless it sets the flag.

## Saving and Rebuilding

`to_config()` returns the settings that describe an engine, prompt, tool, hub,
agent, composite or sandbox, as plain JSON. `build_from` turns them back into
an object.

```python
import json
from pathlib import Path

from atomic_agentic.factories import build_from

Path("agent.json").write_text(json.dumps(agent.to_config()))

# later, in another process
config = json.loads(Path("agent.json").read_text())
agent = build_from(config, supply={
    "OpenAIEngine": {"client": client},  # settings for one component
})
```

A component's `needs` entry names what its config leaves out, such as keys and
headers. `supply` is keyed by component name; each value is a dict of those
settings, or a ready object used instead of building one. Only an engine's
`client` may be left out, in which case the engine creates its own. Every
problem is reported together, before anything is built.

A tool can be saved only if its function has an import path: define it with
`def` at the top level of a module you import. For a lambda, a nested function,
an instance method, or a function in a notebook or the script you run,
`to_config()` raises.

Conversations, records and attachments are not part of a config, and only
AA's own classes are built (supply an object for your own). **Load only
configs you trust:** building imports the modules they name. A hub's
`location` and `args` are written as given, including any token in them.

------------------------------------------------------------------------

## Naming Rules

Tool names, parameter names, context variables, graph nodes and conversation
names all follow Python's own rule, so one name works the same everywhere:

- Any valid Python identifier, international letters included (`క్లయింట్`, `имя`).
- Not a Python keyword (`class`, `return`, ...) and not `__debug__`. Soft keywords such as `match` and `type` are fine.
- NFKC-normalized: encodings of the same name are unified (a decomposed Telugu vowel sign, fullwidth letters). Names are never transliterated, and never stripped, so a padded name is rejected.
- `_x`, `__x__` and `state` are legal.
- Hub names and A2A remote names follow the same rule. Lookups by name (conversations, sandbox tools, A2A skills, input keys) match any NFKC-equivalent spelling.
- An MCP tool's `remote_name` stays the server's raw spelling (not normalized); a padded one is rejected.
- A remote tool whose name is not a valid identifier (`get-weather`) is rejected at registration with an error that names it; leave it out with the hub's `exclude_names`.

A few kinds add their own limits: a sandbox tool name may not be a framework
name (`__attr__`, `__result__`, `__builtins__`) or any real Python builtin; a parameter may not be named
`return_atomic_result_object`; a context variable may not start with
`task_result_` when the caller writes it. PlanAct and ReAct also reject a
context variable named like a builtin or a framework name, at the
start of a run.

------------------------------------------------------------------------

## What's New in v2

v2 is a deliberate breaking-change line with two headline improvements:

**Reorganized package structure.** `src/atomic_agentic/` is now
organized into concern-based layers — `exceptions/`, `constants/`,
`models/`, and `utils/` sit below the domain packages (`agents/`,
`composites/`, `llm/`, `mcp/`, `a2a/`), with `invokables/`
holding the shared invocation contract, `Tool` and `PromptTemplate`. The dependency topology
is explicit and there are no cross-layer back-edges.

**AtomicResult-family return contract.** Every `AtomicInvokable` —
Tool, Agent, ToolAgent, Composite, Engine
— now returns a typed `AtomicResult`-family envelope from
`invoke()`/`async_invoke()`. The `.result` field is always the
caller-facing payload; envelope fields (`started_at`, `ended_at`, derived `elapsed_time`,
`invoker_id` -- the invokable's `full_name` -- and subclass-specific fields
like token usage, step traces, and tool-call accounting) carry timing
and provenance. `run_id` appears only on agent results. Composites return `GraphResult` (with a node-name
`trace`) or `RouterResult` (with `route` and `branch`); `Pipeline` returns
the plain `AtomicResult`.

**Conversation memory that scales.** Agents keep their turns in named conversations, share them, branch them, and (`summary_instructions`) summarize a long one so the model reads a short recap instead of every turn; see [Long Conversations: Summaries](#long-conversations-summaries).

For a full breakdown of breaking changes and a v1→v2 migration guide:
- [`docs/MIGRATION.md`](docs/MIGRATION.md) — v1→v2 migration guide *(coming soon)*
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — full release history

------------------------------------------------------------------------

## Repository Structure

```
Atomic-Agentic/
|-- examples/
|   |-- Agent_Examples/
|   |-- Agentic_Research/
|   |-- Composite_Examples/
|   |-- LLM_Examples/
|   |-- MCP_Examples/
|   |-- Thinking_Examples/
|   |-- ToolAgent_Examples/
|   |-- Tool_Examples/
|
|-- docs/
|   |-- CHANGELOG.md
|
|-- images/
|
|-- src/
|   |-- atomic_agentic/
|       |-- a2a/
|       |-- adapters/
|       |-- agents/
|       |-- composites/
|       |-- constants/
|       |-- exceptions/
|       |-- factories/
|       |-- invokables/
|       |-- llm/
|       |-- mcp/
|       |-- models/
|       |-- utils/
|       |-- __init__.py
|       |-- _version.py
|       |-- py.typed
|
|-- tests/
|-- README.md
|-- pyproject.toml
```

### Package topology

The subpackages of `src/atomic_agentic/` form a strict layered
dependency hierarchy — no back-edges:

```
{exceptions, constants} → models → utils → invokables → {agents, composites, llm, mcp, a2a}
```

| Layer | Packages | What lives here |
|---|---|---|
| Base | `exceptions/`, `constants/` | Exception classes and pure literals/sentinels; zero dependencies |
| Data | `models/` | Dataclasses: `Param`, runtime records, result envelopes |
| Functions | `utils/` | Pure functions: async bridging, parameter ops, MCP and agent helpers |
| Contract | `invokables/` | Shared invocation contract (`AtomicInvokable`), `Tool` and `PromptTemplate` |
| Domain | `agents/`, `composites/`, `llm/`, `mcp/`, `a2a/` | Behavior implementations |
| Factories | `factories/` | `build_from`, above everything it builds |

------------------------------------------------------------------------

## Running the Tests

Install the test tooling (`pytest`, `pytest-cov` and the A2A HTTP server)
from a source checkout, then run from the repository root:

``` bash
pip install -e ".[dev]"

pytest -m "not llm and not network" -q    # offline suite (what CI runs)
pytest tests/composites -q                # one folder
pytest tests/core/test_invokable.py -q    # one file
pytest -m llm                             # live tests; need API keys in .env
```

Coverage (`pytest-cov`; branch coverage is on, and `pyproject.toml` sets
the source and exclusions):

``` bash
pytest -m "not llm and not network" --cov=atomic_agentic --cov-report=term-missing
pytest -m "not llm and not network" --cov=atomic_agentic --cov-report=html   # open htmlcov/index.html
```

------------------------------------------------------------------------

## Changelog

See [`docs/CHANGELOG.md`](https://github.com/gearsngenes/Atomic-Agentic/blob/main/docs/CHANGELOG.md)
for the release history of notable changes.
