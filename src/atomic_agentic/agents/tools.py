from __future__ import annotations

import builtins
from typing import TYPE_CHECKING, Any, Optional

from ..constants.agents import ATTR_ALIAS, PY_BUILTIN_ALIAS
from ..constants.prompts import SANDBOX_REFUSAL
from ..tools import Tool

if TYPE_CHECKING:
    from ..models.agents.sandbox import SandboxProfile

__all__ = [
    "make_builtin_gate",
    "make_attr_gate",
]


def make_builtin_gate(profile: SandboxProfile) -> Tool:
    """
    The dispatcher for approved-Python-builtin calls under ``profile``, a
    snapshot: the profile is immutable, so a changed sandbox needs a new gate.
    ``ToolBox`` owns the gate and rebuilds it whenever it swaps in a changed
    profile; it is never registered as a tool, and appears in the toolbox's
    dispatch map under the ``PY_BUILTIN_ALIAS`` sentinel, which a
    builtin-call step names as its tool.
    """
    builtin_names = profile.builtins

    def call_python_builtin(name: str, args: tuple, kwargs: dict) -> Any:
        """
        Dispatch body for approved-Python-builtin calls.

        ``args``/``kwargs`` are the real target call's own positional/keyword
        arguments, passed as opaque packed values (a tuple and a dict) rather
        than splatted into this function's own parameter list -- a real call's
        keyword argument named ``name`` would otherwise collide with this
        dispatcher's own ``name`` parameter during ``Tool``-level binding.
        Unpacked only internally, right at the real invocation.

        1. A name outside the profile's builtins raises ``ValueError``:
           the authoritative runtime gate (the parser already refuses what it
           cannot dispatch, but this check doesn't trust that guarantee).
        2. ``type`` takes exactly one positional argument, and not a class: the
           class of a class is ``type`` itself, which builds new subclasses.
        3. The builtin is called.
        """
        if name not in builtin_names:
            raise ValueError(f"python builtin {name!r} is {SANDBOX_REFUSAL}")
        if name == "type":
            if len(args) != 1 or kwargs:
                raise ValueError("type() takes exactly one positional argument here")
            if issubclass(type(args[0]), type):
                raise ValueError(f"type() of a class is {SANDBOX_REFUSAL}")
        fn = getattr(builtins, name)
        return fn(*args, **kwargs)

    return Tool(
        function=call_python_builtin,
        name=PY_BUILTIN_ALIAS,
        description=(
            "Internal dispatcher for approved Python builtin calls (PlanActAgent "
            "and ReActAgent). Never registered into any agent's toolbox -- "
            "ToolBox builds one per profile and adds it to its dispatch map "
            "under the PY_BUILTIN_ALIAS sentinel."
        ),
    )


def make_attr_gate(profile: SandboxProfile) -> Tool:
    """
    The dispatcher for attribute steps (``obj.y`` reads and ``obj.method(...)``
    calls) under ``profile``, a snapshot like ``make_builtin_gate``'s: the
    effective table is merged once here, not on every call. ``ToolBox`` owns
    the gate and appears in its dispatch map under the ``ATTR_ALIAS`` sentinel.
    """
    table = profile.attr_table
    unknown_names = profile.unknown_attrs

    def attr(
        obj: Any,
        attr_name: str,
        args: Optional[tuple] = None,
        kwargs: Optional[dict] = None,
    ) -> Any:
        """
        Dispatch body for attribute steps.

        ``args``/``kwargs`` are the real target method's own positional/keyword
        arguments, passed as opaque packed values (a tuple and a dict) rather
        than splatted into this function's own parameter list -- a real call's
        keyword argument named ``obj``/``attr_name`` would otherwise collide
        with this dispatcher's own same-named parameters during ``Tool``-level
        binding. Both ``None`` marks a read (no call), both set marks a call.

        1. Walk ``type(obj).__mro__`` over the profile's attribute table and
           take the first class with an entry. A class with its own entry does
           not inherit its parent's (explicit per type). Entry found:
           ``attr_name`` must be in it, else ``ValueError``. No entry:
           ``attr_name`` must be in the profile's unknown-type names, else
           ``ValueError``.
        2. A read (``args`` and ``kwargs`` both ``None``) returns
           ``getattr(obj, attr_name)`` (a data attribute lives on the
           instance); a callable value is allowed.
           Otherwise it is a call, and a ``None`` side is simply not passed.
        3. A call calls the method off the table class (off ``type(obj)`` in the unknown-type case), never the
           instance, so a subclass override or instance attribute can't change
           what runs.

        It doesn't trust that parse time (``utils/script.py``) already
        rejected unknown or dunder names.
        """
        for cls in type(obj).__mro__:
            allowed = table.get(cls)
            if allowed is not None:
                if attr_name not in allowed:
                    raise ValueError(f"attribute {cls.__name__}.{attr_name} is {SANDBOX_REFUSAL}")
                break
        else:
            if attr_name not in unknown_names:
                raise ValueError(
                    f"attribute access on {type(obj).__name__!r} values is {SANDBOX_REFUSAL}"
                )
            cls = type(obj)
        if args is None and kwargs is None:
            return getattr(obj, attr_name)
        return getattr(cls, attr_name)(obj, *(args or ()), **(kwargs or {}))

    return Tool(
        function=attr,
        name=ATTR_ALIAS,
        description=(
            "Internal dispatcher for attribute reads and method calls on a "
            "value the statement already holds (PlanActAgent and ReActAgent). "
            "Never registered into any agent's toolbox -- ToolBox builds one "
            "per profile and adds it to its dispatch map under the ATTR_ALIAS sentinel."
        ),
    )
