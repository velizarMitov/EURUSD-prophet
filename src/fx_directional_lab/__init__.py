"""Isolated directional-alpha research lab (Family A: Selective H1/FracDiff/Range Bars;
Family B: Macro Double ML, US CPI Drift, FOMC Tone).

Read-only with respect to production artifacts: NEVER writes under production
model directories, NEVER modifies SHA-256-protected files, and NEVER references
broker order-execution functions.
"""

from __future__ import annotations

import hashlib
import json
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(PKG_DIR))
CONFIG_PATH = os.path.join(PKG_DIR, 'config.json')

DISCLOSURE = (
    'Simulated historical research only (net of empirical hour-of-day spread + slippage '
    'for intraday cells; gross of swap/carry for monthly macro cells) — not a trading recommendation.'
)


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def config_digest(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def repo_path(rel: str, repo: str = REPO) -> str:
    return rel if os.path.isabs(rel) else os.path.join(repo, rel)


def results_dir(cfg: dict, repo: str = REPO) -> str:
    return repo_path(cfg['paths']['results'], repo)
