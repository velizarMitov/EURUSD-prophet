"""Read-only view aggregator for the dedicated /fx-lab panel and GET /api/fx-lab.

STRICT ISOLATION:
- Imports ONLY stdlib + json/csv/os (never hmmlearn, shap, catboost, tabpfn, torch).
- Never executes any model, never opens MT5/network, never writes any file.
- Reads pre-computed JSON/CSV artifacts produced by the isolated .venv-fx-lab worker.
"""

from __future__ import annotations

import csv
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STANDARD_PAIRS = ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD']


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path) or not os.path.getsize(path):
        return None
    try:
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _load_csv_rows(path: str) -> list[dict]:
    if not os.path.exists(path) or not os.path.getsize(path):
        return []
    try:
        with open(path, encoding='utf-8', newline='') as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def build_fx_lab_view(base_dir: str = BASE_DIR) -> dict:
    """Assemble the read-only JSON payload consumed by static/fx_lab.html."""
    res_dir = os.path.join(base_dir, 'results', 'fx_regime_adaptive')
    summary = _load_json(os.path.join(res_dir, 'summary.json'))
    snapshot = _load_json(os.path.join(res_dir, 'latest_snapshot.json'))
    prereg = _load_json(os.path.join(res_dir, 'PRE_REGISTRATION.json'))
    log_rows = _load_csv_rows(os.path.join(res_dir, 'fx_regime_adaptive_hypothesis_log.csv'))

    dir_summary = _load_json(os.path.join(base_dir, 'results', 'fx_directional_lab', 'summary.json'))
    directional_lab = (
        {'available': True, **dir_summary}
        if dir_summary is not None
        else {'available': False, 'reason': 'awaiting_directional_lab_run'}
    )
    risk_summary = _load_json(os.path.join(base_dir, 'results', 'fx_risk_engine', 'summary.json'))
    risk_engine = (
        {'available': True, **risk_summary}
        if risk_summary is not None
        else {'available': False, 'reason': 'awaiting_risk_engine_run'}
    )

    if summary is None and snapshot is None:
        return {
            'available': False,
            'preregistered': prereg is not None,
            'pairs': list(STANDARD_PAIRS),
            'reason': 'awaiting_worker_run',
            'notice_bg': 'Само размер на движението (NY сесия, без посока и без разходи). Не е търговски сигнал.',
            'notice_en': 'Move size only (NY session, no direction, gross of cost). Not a trading signal.',
            'challengers': [],
            'per_pair_scoreboard': {},
            'latest_pairs': {},
            'drift': {'available': False, 'level': 'ok', 'max_psi': 0.0, 'pairs': {}},
            'hypothesis_log': log_rows,
            'directional_lab': directional_lab,
            'risk_engine': risk_engine,
        }

    drift = (snapshot or {}).get('drift') or (summary or {}).get('drift') or {
        'available': False, 'level': 'ok', 'max_psi': 0.0, 'pairs': {},
    }
    return {
        'available': True,
        'preregistered': prereg is not None,
        'generated_at': (summary or {}).get('generated_at') or (snapshot or {}).get('generated_at'),
        'dry_run': bool((summary or {}).get('dry_run', False)),
        'pairs': (summary or {}).get('pairs', list(STANDARD_PAIRS)),
        'alpha': (summary or {}).get('alpha', 0.05 / 6.0),
        'family_size': (summary or {}).get('family_size', 6),
        'n_folds': (summary or {}).get('n_folds', 0),
        'n_oos_days': (summary or {}).get('n_oos_days', 0),
        'date_range': (summary or {}).get('date_range'),
        'environment': (summary or {}).get('environment', {}),
        'notice_bg': 'Само размер на движението (NY сесия, без посока и без разходи). Не е търговски сигнал.',
        'notice_en': 'Move size only (NY session, no direction, gross of cost). Not a trading signal.',
        'challengers': (summary or {}).get('challengers', []),
        'per_pair_scoreboard': (summary or {}).get('per_pair_scoreboard', {}),
        'latest_pairs': (snapshot or {}).get('pairs', {}),
        'drift': drift,
        'hypothesis_log': log_rows,
        'directional_lab': directional_lab,
        'risk_engine': risk_engine,
    }
