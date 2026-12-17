"""FX Regime-Adaptive & Modern Challengers family (openspec change fx-regime-adaptive-range).

Six standard major FX pairs: EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD.
Size forecast only (NY session log range, 15:00-21:00 Berlin, gross of cost on
bid prices) — never directional, never order execution.

Heavy third-party libraries (hmmlearn, shap, catboost, tabpfn) run exclusively
inside the isolated ``.venv-fx-lab`` environment via ``worker.py``; ``api.py``
imports ONLY the lightweight read-only ``view.py``.
"""

from __future__ import annotations

import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
GROSS_HEADER = 'Size forecast only (NY session bid range, gross of cost) — not a trading signal.'


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def config_digest(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def repo_path(rel: str, repo: str = REPO) -> str:
    return rel if os.path.isabs(rel) else os.path.join(repo, rel)


def results_dir(cfg: dict, repo: str = REPO) -> str:
    return repo_path(cfg['paths']['results'], repo)


def artifacts_dir(cfg: dict, repo: str = REPO) -> str:
    return repo_path(cfg['paths']['artifacts'], repo)
