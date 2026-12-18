"""Decide whether progress bars and per-iteration output are shown.

The default is quiet unless both stdout and stderr are a terminal, so logs
piped through ``tee`` or shown in a notebook stay short. ``set_verbose`` or the
``MLSS_VERBOSE`` environment variable (``1`` or ``0``) override the default.
"""

from __future__ import annotations

import os
import sys

_verbose: bool | None = None


def set_verbose(value: bool | None) -> None:
    """Force verbose output on or off. ``None`` goes back to terminal detection.

    The choice is also stored in ``MLSS_VERBOSE`` so child processes follow it.
    """
    global _verbose
    _verbose = value
    if value is None:
        os.environ.pop("MLSS_VERBOSE", None)
    else:
        os.environ["MLSS_VERBOSE"] = "1" if value else "0"


def is_verbose() -> bool:
    """Return True if progress bars should be shown."""
    if _verbose is not None:
        return _verbose
    env = os.environ.get("MLSS_VERBOSE")
    if env in ("0", "1"):
        return env == "1"
    return sys.stdout.isatty() and sys.stderr.isatty()


def bar_disabled() -> bool:
    """Check whether tqdm progress bars should be disabled.

    Returns:
        True unless verbose output is on, or both streams are a terminal.
    """
    return not is_verbose()
