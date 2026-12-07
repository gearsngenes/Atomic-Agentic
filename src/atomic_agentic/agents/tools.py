from __future__ import annotations

import builtins
from typing import TYPE_CHECKING, Any

from ..constants.agents import ATTR_CALL_ALIAS, PY_BUILTIN_ALIAS
from ..constants.prompts import SANDBOX_REFUSAL
from ..tools import Tool

if TYPE_CHECKING:
    from ..models.agents.sandbox import SandboxProfile

__all__ = [
    "make_builtin_gate",
    "make_attr_gate",
]


def _reject_callable_arguments(args: tuple, kwargs: dict) -> None:
    """
    Reject a callable argument at a dispatcher. A bound method read off a
    value (``s.format``) is a plain attribute read, so it can reach a
    callable-taking builtin or method (``map``, ``sorted(key=...)``) and be
    invoked there, bypassing the per-class method table. Nothing legitimate
    passes a callable: the argument eval has no builtins, so ``str``/``int``
    can't even be named.
    """
    for value in (*args, *kwargs.values()):
        if callable(value):
            raise ValueError(f"callable arguments are {SANDBOX_REFUSAL}")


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
        2. ``type`` takes exactly one positional argument.
        3. A callable argument is rejected.
        4. The builtin is called.
        """
        if name not in builtin_names:
            raise ValueError(f"python builtin {name!r} is {SANDBOX_REFUSAL}")
        if name == "type" and (len(args) != 1 or kwargs):
            raise ValueError("type() takes exactly one positional argument here")
        _reject_callable_arguments(args, kwargs)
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
    The dispatcher for attribute/method-call steps (``obj.method(...)``)
    under ``profile``, a snapshot like ``make_builtin_gate``'s: the effective
    table is merged once here, not on every call. ``ToolBox`` owns the gate
    and appears in its dispatch map under the ``ATTR_CALL_ALIAS`` sentinel.
    """
    table = profile.attr_table
    unknown_names = profile.unknown_attrs

    def call_attr_method(obj: Any, method_name: str, args: tuple, kwargs: dict) -> Any:
        """
        Dispatch body for the attribute/method-call steps.

        ``args``/``kwargs`` are the real target method's own positional/keyword
        arguments, passed as opaque packed values (a tuple and a dict) rather
        than splatted into this function's own parameter list -- a real call's
        keyword argument named ``obj``/``method_name`` would otherwise collide
        with this dispatcher's own same-named parameters during ``Tool``-level
        binding. Unpacked only internally, right at the real invocation.

        1. Walk ``type(obj).__mro__`` over the profile's attribute table and
           take the first class with an entry. A class with its own entry does
           not inherit its parent's (explicit per type).
        2. Entry found: ``method_name`` must be in it, else ``ValueError``; the
           method is called off that table class, never the instance, so a
           subclass override or instance attribute can't change what runs.
        3. No entry: ``method_name`` must be in the profile's unknown-type
           names, else ``ValueError``; the method is called off
           ``type(obj)``, never the instance.
        4. A callable argument is rejected before the call.

        It doesn't trust that parse time (``utils/script.py``) already
        rejected unknown or dunder names.
        """
        for cls in type(obj).__mro__:
            allowed = table.get(cls)
            if allowed is not None:
                if method_name not in allowed:
                    raise ValueError(f"method {cls.__name__}.{method_name} is {SANDBOX_REFUSAL}")
                break
        else:
            if method_name not in unknown_names:
                raise ValueError(
                    f"method calls on {type(obj).__name__!r} values are {SANDBOX_REFUSAL}"
                )
            cls = type(obj)
        _reject_callable_arguments(args, kwargs)
        return getattr(cls, method_name)(obj, *args, **kwargs)

    return Tool(
        function=call_attr_method,
        name=ATTR_CALL_ALIAS,
        description=(
            "Internal dispatcher for attribute/method calls on a value the "
            "statement already holds (PlanActAgent and ReActAgent). Never "
            "registered into any agent's toolbox -- ToolBox builds one per "
            "profile and adds it to its dispatch map under the ATTR_CALL_ALIAS sentinel."
        ),
    )
