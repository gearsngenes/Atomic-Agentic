from __future__ import annotations

import asyncio
import inspect
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Mapping,
    Optional,
)

from .atomic_invokable import AtomicInvokable
from ..models.parameters import Param
from ..utils.core import find_callable, run_coro_sync
from ..utils.parameters import extract_io
from ..models.results.tools import ToolResult

__all__ = ["Tool"]


# ───────────────────────────────────────────────────────────────────────────────
# Tool Invokable
# ───────────────────────────────────────────────────────────────────────────────
class Tool(AtomicInvokable):
    """Concrete base Tool primitive.

    ``Tool`` provides a dict-first invocation interface around a plain
    Python callable. It implements the template method::

        ``invoke(inputs)`` (inherited template) -> ``_invoke_impl`` -> ``to_arg_kwarg`` -> ``execute`` -> ``ToolResult``

    The schema is introspected from the callable through ``extract_io(...)``,
    and the name and description default to its ``__name__`` and ``__doc__``.
    An ``AtomicInvokable`` is refused: it is already invokable.

    Subclasses may override ``_build_tool_signature()`` to customize how
    parameter and return type schemas are built, and ``to_arg_kwarg()``,
    ``execute()``, or ``async_execute()`` to customize invocation semantics.
    The public ``invoke()`` method should not be overridden.

    Schema
    ------
    The parameter schema is exposed via :attr:`parameters` as an ordered list of
    :class:`Param` objects.

    Each :class:`Param` is self-sufficient, containing:

    - ``name``: parameter name
    - ``index``: parameter position
    - ``kind``: one of ``POSITIONAL_ONLY``, ``POSITIONAL_OR_KEYWORD``,
      ``KEYWORD_ONLY``, ``VAR_POSITIONAL``, or ``VAR_KEYWORD``
    - ``type``: human-readable type name, such as ``"int"``
    - ``default``: the default value, present only on an ``OptionalParam``
      (``has_default``)

    Execution
    ---------
    Filtered dict-first inputs are bound into ordinary Python call-style
    ``(*args, **kwargs)`` before calling the stored callable.

    ``execute(...)`` and ``async_execute(...)`` return the result payload dict
    (``{"result": <value>}``).
    Public ``invoke(...)`` and ``async_invoke(...)`` wrap that payload in a
    ``ToolResult`` whose ``.result`` field contains the caller-facing value.

    Subclasses select their result class with ``result_cls`` and put any extra
    fields it needs in the dict their ``execute`` returns.
    """

    result_cls: ClassVar[type[ToolResult]] = ToolResult

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        function: Callable[..., Any],
        name: Optional[str] = None,
        description: Optional[str] = None,
        *,
        hide_defaults: bool = False,
    ) -> None:
        """Initialize a Tool from a plain callable.

        Parameters
        ----------
        function:
            Plain callable to expose as a Tool, introspected with
            ``extract_io(...)``. An ``AtomicInvokable`` raises ``TypeError``.

        name:
            Optional Tool name override. If omitted, the callable's
            ``__name__``; if it has none, ``ValueError`` is raised.

        description:
            Optional Tool description override. If omitted, the callable's
            docstring, falling back to ``"No description available."``.

        hide_defaults:
            Apply the parameters' defaults without showing them (a non-bool
            raises ``TypeError``).
        """
        if isinstance(function, AtomicInvokable):
            raise TypeError(
                f"Tool wraps plain callables; {type(function).__name__} is already invokable."
            )
        if not callable(function):
            raise TypeError(f"Tool function must be callable, got {type(function)!r}")

        # Underlying callable.
        self._function: Callable[..., Any] = function

        inferred_name = name if isinstance(name, str) and name.strip() else None
        inferred_description = (
            description.strip()
            if isinstance(description, str) and description.strip()
            else None
        )

        # Prepare name and description. AtomicInvokable parent validation
        # requires both to resolve to non-empty strings.
        source_name = getattr(function, "__name__", None)
        source_doc = getattr(function, "__doc__", None)

        inferred_name = inferred_name or (
            source_name if isinstance(source_name, str) and source_name.strip() else None
        )
        if inferred_name is None:
            raise ValueError(
                f"Tool: cannot infer a name for {type(function).__name__}; pass name=..."
            )

        inferred_description = inferred_description or (
            source_doc.strip()
            if isinstance(source_doc, str) and source_doc.strip()
            else "No description available."
        )

        # Build tool signature (template method)
        parameters, return_type = self._build_tool_signature()

        # Delegate name/description validation and schema setup to parent
        super().__init__(
            hide_defaults=hide_defaults,
            name=inferred_name,
            description=inferred_description,
            parameters=parameters,
            return_type=return_type,
        )

    # ------------------------------------------------------------------ #
    # Tool Properties
    # ------------------------------------------------------------------ #
    @property
    def function(self) -> Callable[..., Any]:
        """Underlying plain callable."""
        return self._function

    # ------------------------------------------------------------------ #
    # Signature Building (Template Method)
    # ------------------------------------------------------------------ #
    def _build_tool_signature(self) -> tuple[list[Param], tuple[str, ...]]:
        """Build this Tool's parameter and return schema.

        The callable is introspected through ``extract_io(...)``.

        Subclasses can override this template hook to build signatures from
        another metadata source.

        Returns
        -------
        tuple[list[Param], tuple[str, ...]]
            Ordered parameter specs and the return type tuple.
        """
        return extract_io(self._function)

    # ------------------------------------------------------------------ #
    # Tool Helpers
    # ------------------------------------------------------------------ #
    def to_arg_kwarg(self, inputs: Mapping[str, Any]) -> tuple[tuple[Any, ...], Dict[str, Any]]:
        """Map filtered dict-first inputs into execution arguments.

        Binds inputs into normal Python call-style ``(*args, **kwargs)``
        using ``AtomicInvokable._dict_to_args_kwargs()``.

        Subclasses may override this method when their execution needs a
        different binding shape.

        Raises
        ------
        TypeError
            If the input mapping cannot be bound to this tool's declared
            parameter contract.
        """
        args, kwargs = self._dict_to_args_kwargs(inputs)
        return args, kwargs

    def execute(self, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronously execute the underlying target; returns ``{"result": value}``.

        Calls the stored callable directly with ``(*args, **kwargs)``.

        Subclasses may override this to change *how* a tool is executed.

        If the target returns an awaitable, the sync path runs it to completion
        using the shared sync-over-async bridge. The target's own exception
        propagates unchanged.
        """
        result = self._function(*args, **kwargs)
        if inspect.isawaitable(result):
            result = run_coro_sync(result)

        return {"result": result}

    async def async_execute(
        self,
        args: tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Asynchronously execute the underlying target; returns ``{"result": value}``.

        Execution dispatch:

        - Native async callables are awaited directly.
        - Sync callables are offloaded to a worker thread.
        - Awaitable results are awaited before returning.
        """
        if inspect.iscoroutinefunction(self._function):
            result = await self._function(*args, **kwargs)
        else:
            result = await asyncio.to_thread(self._function, *args, **kwargs)

        if inspect.isawaitable(result):
            result = await result

        return {"result": result}

    # ------------------------------------------------------------------ #
    # Invoke hooks
    # ------------------------------------------------------------------ #
    def _invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """to_arg_kwarg -> execute; ``execute`` returns the result payload."""
        args, kwargs = self.to_arg_kwarg(inputs)
        return self.execute(args, kwargs)

    async def _async_invoke_impl(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Async twin: awaits ``async_execute``."""
        args, kwargs = self.to_arg_kwarg(inputs)
        return await self.async_execute(args, kwargs)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def _to_entry(self, ref: Callable[[Any], dict[str, str]]) -> Dict[str, Any]:
        """The base settings plus ``function``, a ``"module:qualname"`` path
        that leads back to this function (or to a ``Tool`` of it).

        A function with no such path raises ``ValueError``: a lambda, a nested
        function, an instance method, a ``partial``, or anything defined in a
        notebook or a script run directly. The schema comes from the function,
        so a ``set_defaults`` or ``remove_defaults`` made after construction is
        not written.
        """
        d = super()._to_entry(ref)

        found = find_callable(self._function)
        if found is not None:
            path, target = found
            if isinstance(target, Tool):
                target = target.function
            if target == self._function:
                d["function"] = path
                return d
        raise ValueError(
            f"{type(self).__name__}.{self.name}: cannot be serialized, its function has no "
            "import path. Define it with 'def' at the top level of an importable module."
        )
