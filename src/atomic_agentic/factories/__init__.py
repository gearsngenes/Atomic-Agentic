"""The layer above ``agents/`` and ``composites/``: builds objects back from their configs."""
from .construction import build_from

__all__ = ["build_from"]
