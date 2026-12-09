"""Idempotent daily EUR/USD prediction logger for forward paper-trading continuity.

Without a scheduled daily pass, ``results/prediction_log.csv`` only receives a
row when the owner manually clicks Refresh on ``/``. Running this module once
per trading weekday (after the daily bar closes) keeps the forward ledgers
accumulating 5x faster and prevents the home page from showing stale forecasts.

Safety:
  * Read-only market access; never places or inspects broker orders.
  * Never touches ``models/`` or any SHA-256-pinned file.
  * Idempotent per trading session: if a row already exists for today's
    ``forecasting_date`` (or ``as_of_date`` is already fresh for the last
    closed weekday), skips unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER_TZ = 'Europe/Sofia'


def last_closed_weekday(now=None) -> str:
    """Most recent completed weekday date (YYYY-MM-DD) in Sofia time."""
    if now is None:
        t = datetime.now(ZoneInfo(OWNER_TZ))
    else:
        ts = pd.Timestamp(now)
        if ts.tzinfo is None:
            ts = ts.tz_localize('UTC')
        t = ts.tz_convert(OWNER_TZ).to_pydatetime()
    # After 00:15 Sofia the previous calendar day's D1 bar has closed.
    d = t.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def latest_logged_as_of(log_path: str) -> str | None:
    if not os.path.exists(log_path) or not os.path.getsize(log_path):
        return None
    df = pd.read_csv(log_path, usecols=['as_of_date'])
    if df.empty:
        return None
    return str(df['as_of_date'].dropna().astype(str).max())


def run_daily_pass(
    base_dir: str = BASE_DIR,
    *,
    force: bool = False,
    dry_run: bool = False,
    now=None,
    service=None,
) -> dict:
    """Run one idempotent daily prediction pass and return a JSON-serialisable summary."""
    cfg_path = os.path.join(base_dir, 'config.json')
    with open(cfg_path, encoding='utf-8') as fh:
        cfg = json.load(fh)

    log_rel = cfg.get('tracking', {}).get('log_path', 'results/prediction_log.csv')
    log_path = os.path.join(base_dir, log_rel)
    target_as_of = last_closed_weekday(now)
    latest = latest_logged_as_of(log_path)

    if not force and latest is not None and latest >= target_as_of:
        return {
            'status': 'already_current',
            'latest_as_of': latest,
            'target_as_of': target_as_of,
            'logged': False,
        }

    if dry_run:
        return {
            'status': 'dry_run_due',
            'latest_as_of': latest,
            'target_as_of': target_as_of,
            'logged': False,
        }

    if service is None:
        from src.inference import PredictionService
        service = PredictionService(base_dir, cfg)

    if not getattr(service, 'models_ready', False):
        return {
            'status': 'models_not_ready',
            'errors': getattr(service, 'load_errors', []),
            'logged': False,
        }

    result = service.predict()
    return {
        'status': 'ok',
        'as_of_date': result.get('as_of_date'),
        'forecasting_date': result.get('forecasting_date'),
        'data_source': result.get('data_source'),
        'baseline_direction': (result.get('baseline') or {}).get('consensus', {}).get('direction'),
        'logged': True,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Idempotent daily EUR/USD prediction logger.')
    ap.add_argument('--force', action='store_true', help='Predict even if today is already logged.')
    ap.add_argument('--dry-run', action='store_true', help='Check freshness without running models.')
    args = ap.parse_args(argv)
    out = run_daily_pass(force=args.force, dry_run=args.dry_run)
    print(json.dumps(out, default=str))
    return 0 if out.get('status') in ('ok', 'already_current', 'dry_run_due') else 1


if __name__ == '__main__':
    raise SystemExit(main())
