"""Empirical hour-of-day EUR/USD spread + slippage cost model (Berlin broker clock)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import REPO, load_config, repo_path


def load_hourly_cost_bps(cfg: dict | None = None, repo: str = REPO) -> dict:
    """Return empirical round-trip cost in bps per Berlin hour-of-day (0..23).

    Uses the configured quantile (75th pct) of MT5 recorded bar spreads from
    ``results/fx_ny_orb/live/EURUSD_h1.csv`` converted to bps plus slippage.
    """
    cfg = cfg or load_config()
    cc = cfg['costs']
    slip = float(cc['slippage_bps'])
    default_sp = float(cc['default_spread_bps'])
    q = float(cc['spread_quantile'])
    pt = float(cc['point_size_eurusd'])
    rollover = set(int(h) for h in cc['rollover_hours_berlin'])

    sp_path = repo_path(cfg['paths']['spread_h1'], repo)
    spread_by_hour: dict[int, float] = {h: default_sp for h in range(24)}
    source = 'default_fallback'

    if os.path.exists(sp_path) and os.path.getsize(sp_path):
        df = pd.read_csv(sp_path)
        if {'time', 'close', 'spread'} <= set(df.columns) and len(df):
            ts = pd.to_datetime(df['time'], utc=True, errors='coerce')
            sp_bps = (df['spread'].astype(float) * pt / df['close'].astype(float)) * 1e4
            tmp = pd.DataFrame({'hour': ts.dt.hour, 'sp_bps': sp_bps}).dropna()
            if len(tmp):
                g = tmp.groupby('hour')['sp_bps'].quantile(q)
                med_all = float(tmp['sp_bps'].quantile(q))
                for h in range(24):
                    spread_by_hour[h] = round(float(g.get(h, med_all)), 4)
                source = os.path.relpath(sp_path, repo).replace('\\', '/')

    total_by_hour = {h: round(spread_by_hour[h] + slip, 4) for h in range(24)}
    return {
        'source': source,
        'slippage_bps': slip,
        'spread_quantile': q,
        'rollover_hours_berlin': sorted(rollover),
        'spread_bps_by_hour': spread_by_hour,
        'total_cost_bps_by_hour': total_by_hour,
    }


def bar_cost_bps(hours: np.ndarray, cost_table: dict) -> np.ndarray:
    """Vectorised lookup of round-trip cost in bps for an array of Berlin hours."""
    tot = cost_table['total_cost_bps_by_hour']
    hrs = np.asarray(hours, dtype=int)
    return np.array([tot[int(h) % 24] for h in hrs], dtype=float)


def is_rollover_hour(hours: np.ndarray, cost_table: dict) -> np.ndarray:
    """True where Berlin bar hour is inside the blocked rollover window."""
    blocked = set(cost_table['rollover_hours_berlin'])
    hrs = np.asarray(hours, dtype=int)
    return np.array([(int(h) % 24) in blocked for h in hrs], dtype=bool)
