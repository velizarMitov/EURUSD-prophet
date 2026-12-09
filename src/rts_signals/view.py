"""Read-only web view payload for RTS Signals behind /rts and GET /api/rts.

Displays:
  * Gmail / inbox sync health (immediately flags RefreshError without exposing
    any token or secret content).
  * Forward evaluation count (N / 300, blinded before scoring).
  * Latest spot recommendations and Morning positions from committed CSVs.

Strictly read-only: never writes files, never connects to Gmail or MT5, and
never emits trading advice.
"""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER_TZ = 'Europe/Sofia'


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path) or not os.path.getsize(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, keep_default_na=False)
    except Exception:
        return pd.DataFrame()


def _gmail_status(base_dir: str) -> dict:
    log_path = os.path.join(base_dir, 'research_models', 'rts_signals', 'EURUSDProphet-RTSInbox.log')
    if not os.path.exists(log_path) or not os.path.getsize(log_path):
        return {'state': 'unknown', 'detail': 'no inbox log found in this workspace'}
    try:
        with open(log_path, encoding='utf-8', errors='replace') as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        last = lines[-1] if lines else ''
    except OSError:
        return {'state': 'unknown', 'detail': 'inbox log unreadable'}
    if 'gmail not authorised' in last or 'RefreshError' in last:
        return {'state': 'error', 'detail': 'gmail not authorised (RefreshError) — re-authorise Gmail'}
    if "'gmail':" in last:
        return {'state': 'ok', 'detail': 'last pass succeeded'}
    return {'state': 'unknown', 'detail': 'unrecognised log tail'}


def _forward_count(base_dir: str) -> tuple[int, int]:
    """Read forward count from results/rts_signals/report.md if present."""
    rep_md = os.path.join(base_dir, 'results', 'rts_signals', 'report.md')
    if os.path.exists(rep_md):
        try:
            txt = open(rep_md, encoding='utf-8').read()
            import re
            m = re.search(r'Forward trades:\s*(\d+)\s*/\s*(\d+)', txt)
            if m:
                return int(m.group(1)), int(m.group(2))
        except Exception:
            pass
    return 0, 300


def build_rts_view(base_dir: str = BASE_DIR) -> dict:
    rdir = os.path.join(base_dir, 'results', 'rts_signals')
    recs = _read_csv(os.path.join(rdir, 'recommendations.csv'))
    morn = _read_csv(os.path.join(rdir, 'morning_positions.csv'))
    reps = _read_csv(os.path.join(rdir, 'reports.csv'))

    latest_spot_date = None
    latest_recs = []
    if len(recs) and 'report_date' in recs.columns:
        latest_spot_date = str(recs['report_date'].max())
        sub = recs[recs['report_date'] == latest_spot_date]
        for _, r in sub.iterrows():
            latest_recs.append({
                'symbol': str(r.get('symbol', '')),
                'direction': str(r.get('direction', '')),
                'entry_type': str(r.get('entry_type', '')),
                'close': str(r.get('close', '')),
                'entry': str(r.get('entry', '')),
                'stop': str(r.get('stop', '')),
                'target': str(r.get('target', '')),
                'npr': str(r.get('npr', '')).lower() == 'true',
            })

    latest_morn_date = None
    latest_morn = []
    if len(morn) and 'report_date' in morn.columns:
        latest_morn_date = str(morn['report_date'].max())
        sub = morn[morn['report_date'] == latest_morn_date]
        for _, r in sub.iterrows():
            latest_morn.append({
                'pair': str(r.get('pair', '')),
                'position': str(r.get('position', '')),
                'signal_date': str(r.get('signal_date', '')),
                'signal_rate': str(r.get('signal_rate', '')),
                'gain_pct': str(r.get('gain_pct', '')),
            })

    fwd_n, fwd_min = _forward_count(base_dir)
    return {
        'generated_at': datetime.now(ZoneInfo(OWNER_TZ)).strftime('%Y-%m-%d %H:%M'),
        'gmail': _gmail_status(base_dir),
        'forward_trades': fwd_n,
        'min_trades': fwd_min,
        'verdict': 'not_scored_yet',
        'reports_ingested': int(len(reps)),
        'latest_spot_date': latest_spot_date,
        'recommendations': latest_recs,
        'latest_morning_date': latest_morn_date,
        'morning_positions': latest_morn,
    }
