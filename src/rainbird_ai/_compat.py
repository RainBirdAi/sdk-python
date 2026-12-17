"""Backwards compatibility for renamed and deprecated public names (no I/O).

RBLang was renamed Raelog, so the SDK's Python names followed (``validate_raelog()``,
``create_map(name, raelog)``, ``KnowledgeMapSource.raelog``). The API itself still sends and
receives ``rblang``. The old names keep working through the helpers here and emit a
:class:`DeprecationWarning` that points at the caller's line.
"""

from __future__ import annotations

import warnings
from typing import TypeVar

from .errors import RainbirdConfigurationError

T = TypeVar("T")


def warn_renamed(old: str, new: str, *, stacklevel: int = 3) -> None:
    """Warn that ``old`` was renamed ``new``.

    The default ``stacklevel`` suits a call made directly from the deprecated function, method
    or property, so the warning names the line that used the old name.
    """
    warnings.warn(
        f"{old} is deprecated; use {new} instead (RBLang is now called Raelog). "
        "It still works and will be removed in a future major release.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


V1_EVIDENCE_WARNING = (
    "studio_url= is deprecated: it links to the Evidence Tree v1 viewer in Studio, which is being "
    "retired. Leave it out to link to the v2 viewer (https://evidence.raelog.ai), or pass "
    "viewer_url= to use another one. It still works and will be removed in a future major release."
)


def warn_deprecated(message: str, *, stacklevel: int = 3) -> None:
    """Emit a :class:`DeprecationWarning`; ``stacklevel`` works as in :func:`warn_renamed`."""
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


def renamed_argument(new_value: T | None, old_value: T | None, *, new: str, old: str) -> T | None:
    """The value of a renamed keyword argument, accepting the deprecated spelling.

    Call it directly from the function that takes both arguments. Passing only ``old`` warns
    and returns its value; passing both raises :class:`RainbirdConfigurationError`.
    """
    if old_value is None:
        return new_value
    if new_value is not None:
        raise RainbirdConfigurationError(f"pass {new} or the deprecated {old}, not both")
    # 1 = warn_renamed, 2 = here, 3 = the function taking both arguments, 4 = its caller.
    warn_renamed(f"the {old}= argument", f"{new}=", stacklevel=4)
    return old_value
