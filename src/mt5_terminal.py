"""Read-only MetaTrader 5 terminal pinning helper.

When multiple MT5 terminals are installed on the same machine (for example,
a broker with Europe/Berlin server labels alongside a broker with EET/Sofia
labels), a bare ``mt5.initialize()`` attaches to whichever terminal Windows
reports first and triggers ClockMismatch failures in the forward loggers.

This module centralises terminal selection so every read-only reader attaches
to the pinned Berlin-clock terminal (``EURUSD_MT5_TERMINAL_PATH`` or the
configured default when present on disk) while remaining 100% compatible with
zero-argument test doubles and non-Windows environments.
"""

from __future__ import annotations

import os

DEFAULT_TERMINAL_PATH = r'C:\Users\test\Desktop\mt5app\terminal64.exe'
ENV_VAR = 'EURUSD_MT5_TERMINAL_PATH'


def resolve_terminal_path(configured: str | None = None) -> str | None:
    """Return the MT5 terminal executable path to pin, or None to use default."""
    candidate = configured or os.environ.get(ENV_VAR)
    if candidate:
        norm = os.path.normpath(candidate.strip())
        if norm:
            return norm
    if os.path.isfile(DEFAULT_TERMINAL_PATH):
        return DEFAULT_TERMINAL_PATH
    return None


def initialize_mt5(mt5, path: str | None = None, timeout: int = 30000) -> bool:
    """Initialize MetaTrader 5, pinning ``path`` when available.

    Falls back to a bare ``mt5.initialize()`` if no terminal path is resolved
    or if ``mt5`` is a zero-argument test stub.
    """
    resolved = resolve_terminal_path(path)
    if resolved:
        try:
            return bool(mt5.initialize(path=resolved, timeout=timeout))
        except TypeError:
            # Zero-argument test doubles (e.g. lambda: True) do not accept kwargs.
            pass
    return bool(mt5.initialize())
