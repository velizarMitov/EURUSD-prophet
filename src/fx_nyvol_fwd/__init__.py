"""Forward evaluation of the cleared FX NY session range models (fx_nyvol_fwd).

Historical arbiter results (results/fx_nyvol/fx_nyvol_hypothesis_log.csv,
3,475 walk-forward days 2013-2026):
  * EURUSD MLP vs LightGBM: KEEP (-2.95% MSE vs LightGBM, -12.2% vs HAR)
  * GBPUSD LightGBM vs HAR: KEEP (-6.20% MSE vs HAR)

This family freezes those two winning architectures on history prior to the
pre-registration commit and evaluates them forward against per-pair HAR(1,5,20)
baselines on mid-price NY session range (15:00-21:00 Berlin / 16:00-22:00+ Sofia).

Invariants:
  * Gross of cost, size only (no direction, no orders, no trade words).
  * Separate family: never writes under ``models/``, never touches ``config.json``
    or any other family's registries or caches.
"""

from __future__ import annotations

import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fx_nyvol_fwd_config.json')
CELLS = {
    'EURUSD': 'eurusd_mlp_vs_har_forward',
    'GBPUSD': 'gbpusd_lightgbm_vs_har_forward',
}
GROSS_HEADER = 'Size forecast only (NY session mid range, gross of cost) — not a trading signal.'


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def config_digest(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def results_dir(cfg: dict) -> str:
    p = cfg['paths']['results']
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def artifacts_dir(cfg: dict) -> str:
    p = cfg['paths']['artifacts']
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(':')
    return int(h) * 60 + int(m)
