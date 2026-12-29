"""shared_helpers.py

Small helpers the runnable examples share: asking for a value with a default,
and running the cases of a module by name. Import it the same way as
``shared_engine`` (see that module's docstring).
"""
import sys
from collections.abc import Callable
from typing import Any

__all__ = ["ask", "run_cases"]


def ask(prompt: str, default: Any, cast: Callable[[str], Any] = str) -> Any:
    """Ask on the terminal; Enter, a value ``cast`` rejects, or no input at all
    (a piped or scheduled run) gives ``default``."""
    shown = str(default)
    if len(shown) > 30:
        shown = shown[:30] + "..."
    try:
        raw = input(f"{prompt} [{shown}]: ").strip()
    except EOFError:
        return default
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        print(f"  not understood, using {default!r}")
        return default


def run_cases(cases: dict[str, Callable[[], None]], default: str) -> None:
    """Run the cases named on the command line, or ``default``. An unknown name
    exits with the list of names."""
    names = sys.argv[1:] or [default]
    for name in names:
        if name not in cases:
            sys.exit(f"unknown case {name!r}; choose from {', '.join(cases)}")
    for name in names:
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        cases[name]()
