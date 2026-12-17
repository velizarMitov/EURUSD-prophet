"""Read-only unified System Health aggregator behind /health and GET /api/health.

Inspects existing logs, manifests, and provenance state without running any
model, writing any file, or opening any broker/network connection.

Levels per check: ``ok`` | ``warn`` | ``error``.
Overall level: ``green`` | ``yellow`` | ``red``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from src.artifact_provenance import ProvenanceMonitor
from src.daily_predict_logger import last_closed_weekday, latest_logged_as_of

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER_TZ = 'Europe/Sofia'


def _tail_line(path: str) -> str | None:
    if not os.path.exists(path) or not os.path.getsize(path):
        return None
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        return lines[-1] if lines else None
    except OSError:
        return None


def _last_csv_row(path: str) -> dict | None:
    if not os.path.exists(path) or not os.path.getsize(path):
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return {k: (None if pd.isna(v) else v) for k, v in df.iloc[-1].to_dict().items()}
    except Exception:
        return None


def _check_provenance(base_dir: str) -> dict:
    try:
        s = ProvenanceMonitor(base_dir).status()
        if not s.get('available'):
            return {'id': 'provenance', 'level': 'warn', 'detail': s.get('reason', 'unavailable')}
        if s.get('undeclared'):
            return {'id': 'provenance', 'level': 'warn', 'detail': str(s.get('summary', 'undeclared artifacts'))}
        return {'id': 'provenance', 'level': 'ok', 'detail': f"{s.get('n_pinned', 0)} pinned artifacts verified"}
    except Exception as e:
        return {'id': 'provenance', 'level': 'warn', 'detail': f'{type(e).__name__}: {e}'}


def _check_daily_log(base_dir: str, now=None) -> dict:
    log_path = os.path.join(base_dir, 'results', 'prediction_log.csv')
    latest = latest_logged_as_of(log_path)
    target = last_closed_weekday(now)
    if latest is None:
        return {'id': 'daily_log', 'level': 'warn', 'detail': 'no rows in prediction_log.csv'}
    if latest < target:
        return {
            'id': 'daily_log',
            'level': 'warn',
            'detail': f'latest as_of_date {latest} < last closed weekday {target}',
        }
    return {'id': 'daily_log', 'level': 'ok', 'detail': f'current (as_of {latest})'}


def _check_refit(base_dir: str) -> dict:
    fail_path = os.path.join(base_dir, 'results', 'forward_eval', 'refit_failures.csv')
    man_path = os.path.join(base_dir, 'results', 'horizon_study', 'artifact_manifest.csv')
    last_fail = _last_csv_row(fail_path)
    if last_fail is None:
        return {'id': 'monthly_refit', 'level': 'ok', 'detail': 'no refit failures recorded'}

    fail_ts = pd.to_datetime(last_fail.get('logged_at'), utc=True, errors='coerce')
    # Check if a newer refit succeeded in manifest after the last failure
    if os.path.exists(man_path) and os.path.getsize(man_path):
        try:
            man = pd.read_csv(man_path)
            refits = man[man['version_id'].astype(str).str.contains('refit', na=False)]
            if len(refits) and 'created_at' in refits.columns:
                ok_ts = pd.to_datetime(refits['created_at'], utc=True, errors='coerce').max()
                if pd.notna(ok_ts) and pd.notna(fail_ts) and ok_ts > fail_ts:
                    return {'id': 'monthly_refit', 'level': 'ok', 'detail': f'recovered after {str(fail_ts)[:10]}'}
        except Exception:
            pass
    err = str(last_fail.get('error', 'unknown'))[:120]
    when = str(last_fail.get('logged_at', ''))[:16]
    return {'id': 'monthly_refit', 'level': 'error', 'detail': f'{last_fail.get("model")} ({when}): {err}'}


def _check_csv_health(check_id: str, health_path: str, ok_col: str = 'status') -> dict:
    row = _last_csv_row(health_path)
    if row is None:
        return {'id': check_id, 'level': 'warn', 'detail': 'no health log rows yet'}
    st = str(row.get(ok_col, '')).strip().lower()
    ts = str(row.get('run_utc') or row.get('started_utc') or row.get('logged_at') or '')[:16]
    if st == 'ok':
        return {'id': check_id, 'level': 'ok', 'detail': f'ok ({ts})'}
    return {'id': check_id, 'level': 'warn', 'detail': f'{st or "unknown"} ({ts})'}


def _check_rts(base_dir: str) -> dict:
    log_path = os.path.join(base_dir, 'research_models', 'rts_signals', 'EURUSDProphet-RTSInbox.log')
    last_line = _tail_line(log_path)
    if last_line and ('gmail not authorised' in last_line or 'RefreshError' in last_line):
        return {
            'id': 'rts_gmail',
            'level': 'error',
            'detail': 'Gmail token expired/revoked (RefreshError) — re-run scripts/rts_signals/authorize_gmail.ps1',
        }
    rep_path = os.path.join(base_dir, 'results', 'rts_signals', 'reports.csv')
    last_rep = _last_csv_row(rep_path)
    if last_rep is None:
        return {'id': 'rts_gmail', 'level': 'warn', 'detail': 'no RTS reports ingested yet'}
    return {'id': 'rts_gmail', 'level': 'ok', 'detail': f"latest report {last_rep.get('report_date')}"}


def _check_ny_range(base_dir: str) -> dict:
    g_fc = _last_csv_row(os.path.join(base_dir, 'results', 'gold_nyfwd', 'forward', 'forecasts.csv'))
    f_fc = _last_csv_row(os.path.join(base_dir, 'results', 'fx_nyvol_fwd', 'forward', 'forecasts.csv'))
    parts = []
    if g_fc:
        parts.append(f"gold_nyfwd {str(g_fc.get('date', ''))[:10]}")
    if f_fc:
        parts.append(f"fx_nyvol_fwd {str(f_fc.get('date', ''))[:10]}")
    if not parts:
        return {'id': 'ny_range_forward', 'level': 'warn', 'detail': 'no gold_nyfwd or fx_nyvol_fwd live passes logged yet'}
    return {'id': 'ny_range_forward', 'level': 'ok', 'detail': ', '.join(parts)}


def _check_fx_lab_drift(base_dir: str) -> dict:
    snap_path = os.path.join(base_dir, 'results', 'fx_regime_adaptive', 'latest_snapshot.json')
    if not os.path.exists(snap_path) or not os.path.getsize(snap_path):
        return {'id': 'fx_lab_drift', 'level': 'ok', 'detail': 'awaiting fx-lab worker snapshot'}
    try:
        with open(snap_path, encoding='utf-8') as fh:
            snap = json.load(fh)
        drift = snap.get('drift') or {}
        if not drift.get('available'):
            return {'id': 'fx_lab_drift', 'level': 'ok', 'detail': drift.get('reason', 'insufficient history')}
        lvl = str(drift.get('level', 'ok')).lower()
        if lvl not in ('ok', 'warn', 'error'):
            lvl = 'warn'
        max_psi = float(drift.get('max_psi', 0.0))
        wp = drift.get('worst_pair') or '-'
        wf = drift.get('worst_feature') or '-'
        return {'id': 'fx_lab_drift', 'level': lvl, 'detail': f'max PSI {max_psi:.3f} ({wp} / {wf})'}
    except Exception as e:
        return {'id': 'fx_lab_drift', 'level': 'warn', 'detail': f'{type(e).__name__}: {e}'}


def build_health(base_dir: str = BASE_DIR, now=None) -> dict:
    checks = [
        _check_daily_log(base_dir, now),
        _check_refit(base_dir),
        _check_rts(base_dir),
        _check_csv_health('gold_logger', os.path.join(base_dir, 'results', 'gold', 'forward', 'health.csv')),
        _check_csv_health('external_tsfm', os.path.join(base_dir, 'results', 'external_tsfm', 'forward', 'health.csv')),
        _check_ny_range(base_dir),
        _check_fx_lab_drift(base_dir),
        _check_provenance(base_dir),
    ]
    n_errors = sum(1 for c in checks if c['level'] == 'error')
    n_warnings = sum(1 for c in checks if c['level'] == 'warn')
    level = 'red' if n_errors else ('yellow' if n_warnings else 'green')
    gen = (
        datetime.now(ZoneInfo(OWNER_TZ))
        if now is None
        else pd.Timestamp(now).tz_convert(OWNER_TZ).to_pydatetime()
        if pd.Timestamp(now).tzinfo is not None
        else pd.Timestamp(now, tz='UTC').tz_convert(OWNER_TZ).to_pydatetime()
    ).strftime('%Y-%m-%d %H:%M')
    return {
        'generated_at': gen,
        'level': level,
        'n_errors': n_errors,
        'n_warnings': n_warnings,
        'n_ok': len(checks) - n_errors - n_warnings,
        'checks': checks,
    }


def compact_health(base_dir: str = BASE_DIR, now=None) -> dict:
    h = build_health(base_dir, now)
    alerts = [c for c in h['checks'] if c['level'] != 'ok']
    return {
        'available': True,
        'level': h['level'],
        'n_errors': h['n_errors'],
        'n_warnings': h['n_warnings'],
        'top_alert': alerts[0]['detail'] if alerts else None,
    }
