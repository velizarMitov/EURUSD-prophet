"""Intraday US CPI Post-Announcement Drift on EUR/USD M15 (H_macro.2, net of spread).

Uses ALFRED first-print US CPI release dates (``CPIAUCSL__firstprint.csv``):
  1. Compute strictly causal MoM surprise = actual_mom_pct - rolling_12m_median(past).
  2. Wait 15 minutes after the 14:30 Berlin (08:30 NY) release and enter at the
     14:45 Berlin M15 bar close (after the initial spike & release spread).
  3. Direction: positive US inflation surprise -> stronger USD -> short EUR/USD;
     negative surprise -> long EUR/USD. Hold to 21:00 Berlin, net of empirical spread + slippage.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from . import REPO, load_config, repo_path
from .costs import bar_cost_bps, load_hourly_cost_bps


def build_causal_cpi_surprises(cpi_fp_df: pd.DataFrame, rolling_months: int = 12) -> pd.DataFrame:
    df = cpi_fp_df.copy()
    df['ref_date'] = pd.to_datetime(df['ref_date'])
    df['publication_date'] = pd.to_datetime(df['publication_date'])
    df = df.sort_values('publication_date').drop_duplicates('publication_date', keep='last').reset_index(drop=True)
    df['value'] = df['value'].astype(float)
    df['mom_pct'] = 100.0 * (df['value'] / df['value'].shift(1) - 1.0)
    # Strictly causal rolling median of past releases only
    df['expected_mom_pct'] = df['mom_pct'].shift(1).rolling(int(rolling_months), min_periods=6).median()
    df['surprise_pct'] = df['mom_pct'] - df['expected_mom_pct']
    return df.dropna(subset=['surprise_pct']).reset_index(drop=True)


def evaluate_cpi_drift(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    cpi_df: pd.DataFrame | None = None,
    m15_df: pd.DataFrame | None = None,
    cost_table: dict | None = None,
) -> dict:
    """Evaluate H_macro.2: US CPI post-announcement EUR/USD drift net of spread."""
    cfg = cfg or load_config()
    fb = cfg['family_b']
    cc = fb['cpi_drift']
    alpha = float(fb['alpha'])
    block_ev = int(fb['block_events'])
    resamples = int(fb['resamples'])
    seed = int(fb['seed'])
    cost_tbl = cost_table or load_hourly_cost_bps(cfg, repo=repo)

    if cpi_df is None:
        cpi_path = os.path.join(repo_path(cfg['paths']['macro_dir'], repo), 'CPIAUCSL__firstprint.csv')
        cpi_df = pd.read_csv(cpi_path)
    if m15_df is None:
        m15_df = pd.read_csv(repo_path(cfg['paths']['eurusd_m15'], repo))

    surprises = build_causal_cpi_surprises(cpi_df, rolling_months=int(cc['rolling_median_months']))
    m15 = m15_df.copy()
    m15['time'] = pd.to_datetime(m15['time'], utc=True)
    m15['date_str'] = m15['time'].dt.strftime('%Y-%m-%d')
    m15['hour'] = m15['time'].dt.hour
    m15['minute'] = m15['time'].dt.minute

    entry_h = int(cc['entry_hour_berlin'])
    entry_m = int(cc['entry_minute_berlin'])
    exit_h = int(cc['exit_hour_berlin'])
    min_abs = float(cc['min_abs_surprise_pct'])
    cost_bps = float(bar_cost_bps(np.array([entry_h]), cost_tbl)[0])

    # Index M15 by date for fast lookup
    by_day = {d: g for d, g in m15.groupby('date_str')}

    events = []
    for _, row in surprises.iterrows():
        surp = float(row['surprise_pct'])
        if abs(surp) < min_abs:
            continue
        dstr = row['publication_date'].strftime('%Y-%m-%d')
        day_bars = by_day.get(dstr)
        if day_bars is None or day_bars.empty:
            continue

        # Entry at 14:45 bar close (or first bar strictly >= 14:45 and <= 15:15)
        ent_candidates = day_bars[
            ((day_bars['hour'] == entry_h) & (day_bars['minute'] >= entry_m))
            | ((day_bars['hour'] == entry_h + 1) & (day_bars['minute'] <= 15))
        ]
        ex_candidates = day_bars[(day_bars['hour'] == exit_h) & (day_bars['minute'] == 0)]
        if ent_candidates.empty or ex_candidates.empty:
            continue

        p_entry = float(ent_candidates.iloc[0]['close'])
        p_exit = float(ex_candidates.iloc[0]['close'])
        # Positive US CPI surprise -> hawkish Fed -> stronger USD -> short EUR/USD (-1)
        sgn = -1.0 if surp > 0.0 else 1.0
        gross_bps = sgn * math.log(p_exit / p_entry) * 1e4
        net_bps = gross_bps - cost_bps
        events.append({
            'publication_date': dstr,
            'surprise_pct': round(surp, 4),
            'direction': 'SHORT' if sgn < 0 else 'LONG',
            'entry_time': str(ent_candidates.iloc[0]['time']),
            'gross_bps': round(gross_bps, 2),
            'net_bps': round(net_bps, 2),
        })

    net_arr = np.array([e['net_bps'] for e in events], dtype=float)
    gross_arr = np.array([e['gross_bps'] for e in events], dtype=float)
    n_ev = len(net_arr)
    point = float(np.mean(net_arr)) if n_ev else None
    ci_lo = ci_hi = None
    if n_ev >= max(block_ev, 10):
        rng = np.random.default_rng(seed + 22)
        b = max(1, min(block_ev, n_ev))
        nb = int(math.ceil(n_ev / b))
        starts = rng.integers(0, n_ev - b + 1, size=(resamples, nb))
        idx = (starts[:, :, None] + np.arange(b, dtype=int)[None, None, :]).reshape(resamples, nb * b)[:, :n_ev]
        boots = net_arr[idx].mean(axis=1)
        ci_lo = float(np.quantile(boots, alpha / 2.0))
        ci_hi = float(np.quantile(boots, 1.0 - alpha / 2.0))

    return {
        'cell_id': 'H_macro.2',
        'family': fb['name'],
        'title': 'US CPI Post-Announcement Drift (14:45 -> 21:00 Berlin, net of spread)',
        'metric': 'mean_net_bps_per_event',
        'n_trades': int(n_ev),
        'win_rate_net': round(float(np.mean(net_arr > 0.0)), 4) if n_ev else None,
        'gross_mean_bps': round(float(np.mean(gross_arr)), 3) if n_ev else None,
        'cost_bps_per_trade': round(cost_bps, 3),
        'value': round(point, 3) if point is not None else None,
        'ci_lower': round(ci_lo, 3) if ci_lo is not None else None,
        'ci_upper': round(ci_hi, 3) if ci_hi is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (ci_lo is not None and ci_lo > 0.0) else 'DROP',
        'recent_events': events[-8:],
    }
