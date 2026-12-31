"""Put a test module's own class into a sandbox the way a user would: by importing it."""

from __future__ import annotations

from typing import Any

from atomic_agentic.agents.sandbox import Sandbox


def import_class(box: Sandbox, cls: type) -> None:
    box.add_import(f"from {cls.__module__} import {cls.__name__}")


def declare(box: Sandbox, cls: type, **lists: Any) -> None:
    """``set_member_access`` on ``cls``, importing it first unless it is a builtin."""
    if cls.__module__ != "builtins":
        import_class(box, cls)
    box.set_member_access(cls.__name__, **lists)
