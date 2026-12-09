"""Tests for src/mt5_terminal.py."""
from src import mt5_terminal as MT


class _KwargsMT5:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = []

    def initialize(self, path=None, timeout=None):
        self.calls.append((path, timeout))
        return self.ok


class _ZeroArgMT5:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = 0

    def initialize(self):
        self.calls += 1
        return self.ok


def test_resolve_uses_explicit_path_over_env(monkeypatch):
    monkeypatch.setenv(MT.ENV_VAR, r'C:\env\terminal64.exe')
    assert MT.resolve_terminal_path(r'C:\explicit\terminal64.exe') == r'C:\explicit\terminal64.exe'


def test_resolve_uses_env_var(monkeypatch):
    monkeypatch.setenv(MT.ENV_VAR, r'C:\env\terminal64.exe')
    assert MT.resolve_terminal_path() == r'C:\env\terminal64.exe'


def test_initialize_passes_pinned_path_when_available(monkeypatch):
    monkeypatch.setenv(MT.ENV_VAR, r'C:\pinned\terminal64.exe')
    fake = _KwargsMT5(ok=True)
    assert MT.initialize_mt5(fake, timeout=12345) is True
    assert fake.calls == [(r'C:\pinned\terminal64.exe', 12345)]


def test_initialize_falls_back_cleanly_for_zero_arg_test_doubles(monkeypatch):
    monkeypatch.setenv(MT.ENV_VAR, r'C:\pinned\terminal64.exe')
    fake = _ZeroArgMT5(ok=True)
    assert MT.initialize_mt5(fake) is True
    assert fake.calls == 1


def test_initialize_falls_back_when_no_path_resolved(monkeypatch):
    monkeypatch.delenv(MT.ENV_VAR, raising=False)
    monkeypatch.setattr(MT.os.path, 'isfile', lambda p: False)
    fake = _KwargsMT5(ok=True)
    assert MT.initialize_mt5(fake) is True
    assert fake.calls == [(None, None)]
