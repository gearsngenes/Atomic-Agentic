"""
The run-time sandbox of one CodeAct script: its namespace, its attribute and
class-creation gates, and the executor. Default-deny: a way out is a bug.

The script holds only what ``build_namespace`` puts there, and reaches every
attribute through the ``ATTR_ALIAS`` gate (``gate_script``). A script can
build classes that lie about equality, ``__mro__`` and ``__class__``, so the
gates compare classes by identity, read an MRO through ``type``'s own
descriptor, and take an object's class from ``type(obj)``. A class namespace is
filled only by a ``class`` statement (vetted statically for its dunders) or by the
``type()`` form here, so these two are the places its dunders are checked.
"""

from __future__ import annotations

import builtins
import inspect
import io
import sys
import time
import traceback
from collections.abc import Callable, Container, Iterator, Mapping
from types import ClassMethodDescriptorType, CodeType, GenericAlias, MethodType
from typing import TYPE_CHECKING, Any

from ..constants.agents import ATTR_ALIAS, DUNDER_ATTRIBUTE_PATTERN
from ..constants.prompts import SANDBOX_REFUSAL
from ..constants.sandbox import CLASS_DUNDERS
from ..exceptions import ScriptTimeoutError
from ..models.agents.sandbox import ImportClause, TypeAccess
from ..models.agents.script_models import Step
from .codeact import _FILENAME, banned_builtin, builtin_defined, member_allowed
from .core import _SCALAR_TYPES, run_coro_sync

if TYPE_CHECKING:
    from ..invokables.atomic_invokable import AtomicInvokable
    from ..agents.sandbox import Sandbox

__all__ = ["ImportedModule", "bind_import", "build_namespace", "execute_script", "find_script_instances", "scrub_error"]

_mro = type.__dict__["__mro__"].__get__
_class_name = type.__dict__["__name__"].__get__
_super_class = super.__dict__["__thisclass__"].__get__
_super_self_class = super.__dict__["__self_class__"].__get__
_method_receiver = MethodType.__dict__["__self__"].__get__
_AUTOMATIC_DUNDERS = frozenset({"__dict__", "__weakref__"})  # on every class, never the script's own


def _refuse(what: str) -> None:
    raise ValueError(f"{what} is {SANDBOX_REFUSAL}")


def _make_type(check_bases: Callable[[str, tuple[type, ...]], None]) -> type:
    """
    The script's ``type``. It never hands out a metaclass (``type(int)`` is this
    object again, as is the origin of ``type[int]``), and its three-argument
    form takes the bases a ``class`` statement may.
    """

    class _Meta(type):
        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            if len(args) == 1 and not kwargs:
                found = type(args[0])
                return cls if issubclass(found, type) else found
            if len(args) == 3:
                # exactly a tuple: a subclass could show the check other bases than type() reads
                if type(args[1]) is not tuple:
                    _refuse("bases that are not a plain tuple")
                check_bases(args[0], args[1])
                namespace = dict(args[2])  # one copy: type() receives what is checked
                for key in namespace:
                    if type(key) is not str:  # a str subclass could compare as one name and hold another
                        _refuse("a class attribute key that is not a plain str")
                    if DUNDER_ATTRIBUTE_PATTERN.fullmatch(key) and key not in CLASS_DUNDERS:
                        _refuse(f"defining {key!r} in a class")
                return type(args[0], args[1], namespace, **kwargs)
            return type(*args, **kwargs)

        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, type)

        def __subclasscheck__(cls, subclass: type) -> bool:
            return issubclass(subclass, type)

        def __getitem__(cls, item: Any) -> Any:
            return GenericAlias(cls, item)

        def __repr__(cls) -> str:
            return "<class 'type'>"

    return _Meta("type", (), {})


class ImportedModule:
    """
    The facade a module import binds in a script's namespace: only the module's bucket (its public
    functions, classes and constants, see ``resolve_import``), read through the attribute gate. The
    real module is never reachable from it. Its slots are read through their descriptors, so a
    script cannot reach them by name.
    """

    __slots__ = ("_name", "_members")

    def __init__(self, name: str, members: Mapping[str, object]) -> None:
        self._name = name
        self._members = dict(members)

    def __repr__(self) -> str:
        return f"<imported module {_facade_name(self)!r}>"


_facade_members = ImportedModule.__dict__["_members"].__get__
_facade_name = ImportedModule.__dict__["_name"].__get__


def bind_import(clause: ImportClause, builtin_level: str = "standard") -> dict[str, object]:
    """
    What the clause puts in the namespace. Module form: ``{module_alias: ImportedModule(...)}``
    over ``clause.values``. From-form: ``dict(clause.values)`` (bound name -> object). Nothing
    is wrapped or traced.
    """
    values = {name: value for name, value in clause.values.items() if banned_builtin(value, builtin_level) is None}
    if clause.names:
        return values
    return {clause.module_alias: ImportedModule(clause.module, values)}


def _make_gates(
    sandbox: Sandbox, script: dict[int, type],
) -> tuple[Callable[..., Any], Callable[..., type], type]:
    """
    The attribute gate, the class-creation hook and the ``type`` of one namespace.
    They share its script-class registry ``script`` (the classes built this run); an object of one
    is "own".
    """
    levels = {cls: rule for cls, rule in sandbox.attr_rules.items() if not isinstance(rule, TypeAccess)}
    access = {cls: rule for cls, rule in sandbox.attr_rules.items() if isinstance(rule, TypeAccess)}
    table = {id(cls): names for cls, names in levels.items()}
    # type and super may be called but never subclassed: a super subclass is the script's own
    # object to the gate and reads another class's attributes
    base_types = [
        value for name in sandbox.builtins
        if isinstance(value := getattr(builtins, name), type) and value not in (type, super)
    ]

    base_type_ids = {id(t) for t in base_types} | {id(object)}
    trusted = {id(cls) for clause in sandbox.imports for cls in clause.classes}  # what the imports vouch for

    def is_script(cls: type) -> bool:
        return script.get(id(cls)) is cls

    def is_own(cls: type) -> bool:
        return is_script(cls)

    def listed(cls: type, name: str) -> type | None:
        """The first class along ``cls``'s MRO whose level entry holds ``name``, else ``None``."""
        return next((c for c in _mro(cls) if name in table.get(id(c), ())), None)

    def is_trusted(cls: type) -> bool:
        """Whether some class along ``cls``'s MRO is one an import vouches for."""
        return any(id(c) in trusted for c in _mro(cls))

    def declared(cls: type) -> bool:
        """Whether a declaration on a host class applies to ``cls``."""
        return any(owner is c for c in _mro(cls) for owner in access)

    def bind(obj: Any, name: str, is_class: bool) -> Any:
        """
        The value Python binds for ``name``, from the first class along the MRO that has it in
        ``vars`` (a class reads nothing else; an instance may hold it itself).
        """
        for cls in _mro(obj if is_class else type(obj)):
            if name in vars(cls):
                raw = vars(cls)[name]
                if hasattr(type(raw), "__get__"):
                    return raw.__get__(None if is_class else obj, obj if is_class else type(obj))
                return raw
        if is_class:
            _refuse(f"attribute {name!r} on {_class_name(obj)!r}")
        return getattr(obj, name)

    def unbound(cls: type, name: str, value: Any) -> Any:
        """
        ``value``, read as ``Cls.name``. An instance method comes back guarded: what lands in
        its first parameter must let the script read ``.name`` when it is a ``Cls``, or when
        its class has a declaration and a ``name``. Anything else passes through, so a plain
        function a class only groups is called as in Python.
        """
        raw = next((vars(c)[name] for c in _mro(cls) if name in vars(c)), None)
        if (
            not callable(value) or not hasattr(type(raw), "__get__")
            or isinstance(raw, (type, staticmethod, classmethod, ClassMethodDescriptorType))
        ):
            return value

        code = getattr(raw, "__code__", None)
        first = code.co_varnames[0] if code is not None and code.co_argcount else None

        def method(*args: Any, **kwargs: Any) -> Any:
            # the first parameter, which an instance method calls self, by position or by name
            given = args[:1] if args else tuple(kwargs[key] for key in (first,) if key in kwargs)
            for obj in given:
                owner = type(obj)
                if issubclass(owner, cls) or (declared(owner) and definer(_mro(owner), name)):
                    attr(obj, name)  # raises when the object's rules refuse the name
            return value(*args, **kwargs)

        return method

    def definer(chain: tuple[type, ...], name: str) -> type | None:
        """The first class along ``chain`` with ``name``: the one Python takes it from."""
        return next((cls for cls in chain if name in vars(cls)), None)

    def hidden(chain: tuple[type, ...], name: str) -> bool:
        """Whether a script object's ``name`` comes from a builtin base that does not list it."""
        cls = definer(chain, name)
        if cls is None or is_own(cls):  # on no class: an instance attribute, or AttributeError
            return False
        return listed(cls, name) is None

    def via_super(proxy: Any, name: str) -> Any:
        """
        ``super().name``: resolved along the MRO after the class the ``super`` was made in,
        by the rules of an ordinary read. The proxy's two classes are read through the type's own
        descriptors, so no hook runs.

        1. The object's class must be the script's own, else refuse.
        2. ``found``: the first class after the current one with ``name`` (none: refuse).
        3. A dunder: ``__init__`` on an own class, ``object`` or an approved builtin class; any
           other only if listed in ``CLASS_DUNDERS`` and defined by an own class.
        4. Any other name: an own class's, or one a builtin base's entry lists.
        """
        selfclass = _super_self_class(proxy)
        if not is_own(selfclass):
            _refuse(f"attribute {name!r} through super on {_class_name(selfclass)!r}")
        chain = _mro(selfclass)
        found = definer(chain[chain.index(_super_class(proxy)) + 1:], name)
        if found is None:
            _refuse(f"attribute {name!r} through super on {_class_name(selfclass)!r}")
        if DUNDER_ATTRIBUTE_PATTERN.fullmatch(name):
            ok = (name == "__init__" and (is_own(found) or id(found) in base_type_ids)) or (
                name in CLASS_DUNDERS and is_own(found)
            )
        else:
            ok = is_own(found) or listed(found, name) is not None
        if not ok:
            _refuse(f"attribute {name!r} through super on {_class_name(selfclass)!r}")
        return getattr(proxy, name)

    def attr(obj: Any, name: str, write: bool = False) -> Any:
        """
        The gate of every ``obj.name``: the value for a read, ``obj`` itself for
        a write or delete (the script's statement then acts on it). Writes: only
        the script's own classes and instances, never a dunder or a name it may
        not read (``x.name += y`` reads it past this gate). Reads: by what
        ``obj`` is, in the numbered order below; anything else is refused.
        """
        if not write and type(obj) is super:
            return via_super(obj, name)
        is_class = issubclass(type(obj), type)
        owner = obj if is_class else type(obj)
        own = is_own(owner)
        dunder = DUNDER_ATTRIBUTE_PATTERN.fullmatch(name) is not None
        what = f"attribute {name!r} on {_class_name(owner)!r}"
        chain = (*_mro(obj), *_mro(type(obj))) if is_class else _mro(owner)

        if write:
            if not own or dunder or hidden(chain, name):
                _refuse(f"assigning {what}")
            return obj

        # 1. A dunder: a class's name, a class's __init__, or one Python takes from a script class
        if dunder:
            if name == "__name__" and is_class:
                return _class_name(obj)
            if name == "__init__" and is_class and (own or id(obj) in base_type_ids):
                return getattr(obj, name)  # Base.__init__(self, ...): what calling the class would run
            source = definer(chain, name)
            if not own or name in _AUTOMATIC_DUNDERS or source is None or not is_script(source):
                _refuse(what)
            return getattr(obj, name)

        # 2. The script's own object: its own names; an inherited builtin's by the table
        if own:
            if hidden(chain, name):
                _refuse(what)
            return getattr(obj, name)

        # 3. An imported module's facade: the names of its bucket
        if type(obj) is ImportedModule:
            members = _facade_members(obj)
            if name not in members:
                _refuse(f"attribute {name!r} on the imported module {_facade_name(obj)!r}")
            return members[name]

        # 4. A class itself (str.upper, Cart.from_list) or any other object. A host class with a
        #    declaration: by the declarations and, for a builtin's methods, the level tables
        cls = obj if is_class else type(obj)
        foreign = cls.__module__ != "builtins"
        if foreign and declared(cls) and not name.startswith("_"):
            if member_allowed(_mro(cls), name, access, levels):
                value = bind(obj, name, is_class)
                return unbound(cls, name, value) if is_class else value
            _refuse(what)

        # 5. A listed name, bound from the listed class; else an imported class by its public names
        base = listed(cls, name)
        if base is not None:
            if is_class:
                return unbound(cls, name, getattr(base, name))
            for entry in _mro(base):  # bind from the listed class, never an instance override
                if name in vars(entry):
                    raw = vars(entry)[name]
                    if hasattr(type(raw), "__get__"):
                        return raw.__get__(obj, type(obj))
                    return raw
            return getattr(obj, name)
        if foreign and is_trusted(cls) and not name.startswith("_") and not builtin_defined(_mro(cls), name):
            value = bind(obj, name, is_class)
            return unbound(cls, name, value) if is_class else value
        if foreign and not declared(cls) and not any(id(c) in table for c in _mro(cls)):
            sandbox._warn_foreign(cls)
        _refuse(what)

    def check_bases(name: str, bases: tuple[type, ...]) -> None:
        for base in bases:
            if isinstance(base, type) and issubclass(base, BaseException):
                _refuse(f"an exception class as a base of class {name!r}")
            # a base with a metaclass would bring that metaclass in implicitly
            if not (any(base is t for t in base_types) or (is_own(base) and type(base) is type)):
                _refuse(f"a base of class {name!r}")

    def build_class(func: Callable[..., Any], name: str, /, *bases: Any, **kwargs: Any) -> type:
        """``__build_class__``: no metaclass, approved bases only, and the new class is the script's own."""
        # A metaclass decides what comes back, possibly a class the script did not create
        if "metaclass" in kwargs:
            _refuse(f"a metaclass on class {name!r}")
        check_bases(name, bases)
        cls = builtins.__build_class__(func, name, *bases, **kwargs)
        script[id(cls)] = cls
        return cls

    return attr, build_class, _make_type(check_bases)


def _traced_tool_function(
    tool_name: str, tool: AtomicInvokable, calls: list[Step],
) -> Callable[..., Any]:
    """
    ``tool`` as a function that records each call, failed ones included, in
    ``calls``. Once the run is over ``calls`` holds only ``None`` and a call
    (from a returned function, say) records nothing.
    """

    def call(*args: Any, **kwargs: Any) -> Any:
        envelope = error = None
        try:
            envelope = tool.invoke(tool._args_kwargs_to_dict(*args, **kwargs))
        except Exception as e:
            error = e
        if not (calls and calls[0] is None):  # the run is over once it holds only None
            calls.append(Step(
                tool=tool_name, args=args, kwargs=kwargs,
                output=envelope, error=error, status="failed" if error else "ran",
            ))
        if error is not None:
            raise error
        return envelope.result

    return call


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    """CPython's C code imports with an empty *list* as ``fromlist``; an import statement passes ``None`` or a tuple."""
    if type(fromlist) is not list or fromlist:
        raise ImportError(f"importing {name!r} is {SANDBOX_REFUSAL}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def build_namespace(
    sandbox: Sandbox,
    *,
    tools: Mapping[str, AtomicInvokable],
    context: Mapping[str, Any],
    stdout: io.StringIO,
    stdout_limit: int | None,
    calls: list[Step] | None,
    script_classes: dict[int, type] | None = None,
) -> dict[str, Any]:
    """
    The globals one script runs in: approved builtins and the gates under
    ``__builtins__``, each context value as given (shared, not copied: a script that
    changes one in place changes the caller's object) and each tool, callable as it is. ``print`` writes to
    ``stdout``, up to ``stdout_limit`` characters (``None``: no limit);
    ``calls`` collects tool calls, ``None`` for no tracing. ``script_classes``,
    when given, is the registry the run fills with the classes the script
    writes (``Sandbox.run`` reads it afterwards); a fresh one otherwise.
    """

    def script_print(*args: Any, **kwargs: Any) -> None:
        kwargs.pop("file", None)
        text = io.StringIO()
        print(*args, file=text, **kwargs)
        room = None if stdout_limit is None else max(stdout_limit - stdout.tell(), 0)
        stdout.write(text.getvalue()[:room])

    # 1. The builtins a script can see, plus what its compiled code calls
    allowed = {name: getattr(builtins, name) for name in sandbox.builtins}
    if "print" in allowed:
        allowed["print"] = script_print
    attr, build_class, script_type = _make_gates(sandbox, {} if script_classes is None else script_classes)
    if "type" in allowed:
        allowed["type"] = script_type
    allowed.update({ATTR_ALIAS: attr, "__build_class__": build_class, "__import__": _guarded_import})
    namespace: dict[str, Any] = {"__builtins__": allowed, "__name__": "__main__"}

    # 2. Context values, then tools
    for name, value in context.items():
        namespace[name] = value
    for name, tool in tools.items():
        # an invokable is already callable; wrap it only to trace it
        namespace[name] = tool if calls is None else _traced_tool_function(name, tool, calls)
    for clause in sandbox.imports:  # a registered import is not traced either
        namespace.update(bind_import(clause, sandbox.builtin_level))
    return namespace


class _Deadline:
    """
    Raises ``ScriptTimeoutError`` in script frames once ``seconds`` have passed
    (``None``: no limit and no tracing). Only script lines are interrupted; a
    tool call finishes first. ``tripped`` stays set if the script swallows it.
    """

    def __init__(self, seconds: float | None) -> None:
        self.seconds = seconds
        self.tripped = False

    def __enter__(self) -> None:
        if self.seconds is not None:
            self._end = time.monotonic() + self.seconds
            self._previous = sys.gettrace()
            sys.settrace(self._trace)

    def __exit__(self, *exc: Any) -> None:
        if self.seconds is not None:
            sys.settrace(self._previous)

    def _trace(self, frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != _FILENAME:
            return None
        if time.monotonic() > self._end:
            self.tripped = True
            raise ScriptTimeoutError
        return self._trace


def execute_script(
    code: CodeType, namespace: dict[str, Any], timeout: float | None,
) -> tuple[BaseException | None, int | None]:
    """
    Run a compiled script in the calling thread; return what stopped it
    (``None``: it ran to the end) and the script line, if known. Errors that are
    neither an ``Exception`` nor the timeout propagate.
    """
    deadline = _Deadline(timeout)
    error: BaseException | None = None
    try:
        if code.co_flags & inspect.CO_COROUTINE:  # the script uses top-level await
            async def run() -> None:
                with deadline:  # installed in the thread that runs the script
                    await eval(code, namespace)

            run_coro_sync(run())
        else:
            with deadline:
                eval(code, namespace)
    except (Exception, ScriptTimeoutError) as e:
        error = e

    if deadline.tripped:
        trace = error.__traceback__ if error is not None else None
        error = ScriptTimeoutError(f"the script ran past its {timeout} second limit").with_traceback(trace)
    line = None
    if error is not None:
        for frame, number in traceback.walk_tb(error.__traceback__):
            if frame.f_code.co_filename == _FILENAME:
                line = number
    return error, line


_CONTAINERS = (dict, list, tuple, set, frozenset)


def find_script_instances(value: Any, script: Mapping[int, type], trusted_ids: Container[int]) -> Iterator[Any]:
    """
    Yield each instance, found in ``value``, of a class the script wrote
    (``script[id(cls)] is cls``). Never runs script code.

    1. A stack walk with a visited set of ids; a scalar is skipped at once.
    2. An item of a script class is yielded and not looked into.
    3. A dict, list, tuple, set or frozenset is read through its base type's own
       iterators (an override never runs): its items, a dict's keys and values.
    4. A builtin exception is read through its ``args``, ``__cause__`` and
       ``__context__``.
    4b. A bound method is read through its receiver (``MethodType``'s descriptor).
    5. An instance of an imported class (one along its MRO, read through ``type``'s
       descriptor) is read through its raw instance dictionary,
       ``object.__getattribute__(item, "__dict__")``, so no attribute hook runs.
       Nothing else is read: not ``__slots__``, properties or C-level state.
    """
    stack: list[Any] = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        cls = type(item)
        if cls in _SCALAR_TYPES or id(item) in seen:
            continue
        seen.add(id(item))
        if script.get(id(cls)) is cls:
            yield item
            continue
        if cls is MethodType:  # a bound method holds its receiver
            stack.append(_method_receiver(item))
            continue
        if isinstance(item, BaseException):  # a script cannot subclass one: a builtin error holds what it was given
            stack.extend(BaseException.__getattribute__(item, "args"))
            stack.extend(
                linked for linked in (item.__cause__, item.__context__) if linked is not None
            )
            continue
        for base in _CONTAINERS:
            if isinstance(item, base):
                if base is dict:
                    for pair in dict.items(item):
                        stack.extend(pair)
                else:
                    stack.extend(base.__iter__(item))
                break
        else:
            if any(id(c) in trusted_ids for c in _mro(cls)):
                try:
                    fields = object.__getattribute__(item, "__dict__")
                except AttributeError:
                    continue
                if type(fields) is dict:
                    stack.extend(dict.values(fields))


def scrub_error(error: BaseException, script: Mapping[int, type], trusted_ids: Container[int]) -> None:
    """
    Make ``error`` safe to print or log: rewrite, in place, every ``args`` entry
    that is or holds an instance of a script-written class, in ``error``, its
    ``__cause__`` / ``__context__`` chain and an ``ExceptionGroup``'s members
    (a visited set ends cycles). No script code runs.

    1. An entry that is itself such an instance: ``<instance of Name>``.
    2. An entry that holds one: ``<list holding an instance of Name>``.
    3. Any entry changed: ``error.args`` is set to the new tuple.
    """
    stack: list[BaseException] = [error]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        args = BaseException.__getattribute__(current, "args")
        replaced = []
        for entry in args:
            found = next(find_script_instances(entry, script, trusted_ids), None)
            if found is None:
                replaced.append(entry)
                continue
            name = _class_name(type(found))
            if found is entry:
                replaced.append(f"<instance of {name}>")
            else:
                replaced.append(f"<{type(entry).__name__} holding an instance of {name}>")
        if any(new is not old for new, old in zip(replaced, args)):
            current.args = tuple(replaced)
        stack.extend(
            linked for linked in (current.__cause__, current.__context__) if linked is not None
        )
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
