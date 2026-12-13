from __future__ import annotations

import logging
from typing import TypeAlias, TypeVar


# =============================================================================
# Invocation logging
# =============================================================================
# Used by: invokables/atomic_invokable.py (default for AtomicInvokable.log_level)

DEFAULT_LOG_LEVEL: int = logging.DEBUG


# =============================================================================
# Shared utility typing
# =============================================================================
# Used by:
# - utils/core.py: generic sync/async bridge and header normalization
#
# Keep this section intentionally small. These names support narrow shared
# utilities and should not become a dumping ground for module-specific type aliases.


T = TypeVar("T")

HeaderValue: TypeAlias = str | int | float | bool | bytes | bytearray


# =============================================================================
# Explicit public export list
# =============================================================================
# Keep this explicit so adding local helper names or imports cannot accidentally
# widen the module's public surface.


__all__ = [
    "DEFAULT_LOG_LEVEL",
    "T",
    "HeaderValue",
]