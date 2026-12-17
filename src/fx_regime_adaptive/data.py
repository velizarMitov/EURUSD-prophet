"""Aligned six-major FX H1 loader with reciprocal-quote conversion and causal NY features.

Standard market symbols exposed everywhere:
  EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD.

Historical H1 caches stored in reciprocal convention (JPYUSD, CHFUSD, CADUSD)
are automatically converted to standard broker quotes:
  open  = 1 / raw_open
  high  = 1 / raw_low
  low   = 1 / raw_high
  close = 1 / raw_close
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..fx_nyvol.features import har_lags
from . import REPO, load_config, repo_path


@dataclass(frozen=True)
class Fold:
    k: int
    train_idx: np.ndarray
    fit_idx: np.ndarray
    val_idx: np.ndarray
    eval_idx: np.ndarray
    eval_start: str
    eval_end: str


def invert_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Convert reciprocal quote OHLC (e.g. JPYUSD) to standard quote (USDJPY)."""
    out = pd.DataFrame(index=df.index)
    out['open'] = 1.0 / df['open'].to_numpy(dtype=float)
    out['high'] = 1.0 / df['low'].to_numpy(dtype=float)
    out['low'] = 1.0 / df['high'].to_numpy(dtype=float)
    out['close'] = 1.0 / df['close'].to_numpy(dtype=float)
    return out


def load_standard_h1(pair: str, cfg: dict | None = None, repo: str = REPO) -> pd.DataFrame:
    """Load H1 OHLC for a standard market symbol, inverting reciprocal caches if needed."""
    cfg = cfg or load_config()
    spec = cfg['cache_map'][pair]
    path = os.path.join(repo_path(cfg['paths']['raw_h1_dir'], repo), spec['file'])
    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df = df.set_index('time')[['open', 'high', 'low', 'close']].sort_index().astype(float)
    df = df[~df.index.duplicated(keep='last')]
    return invert_ohlc(df) if spec.get('invert', False) else df


def _hour_grid(h1: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    idx = pd.DatetimeIndex(h1.index)
    pos = pd.Index(dates).get_indexer(idx.normalize())
    keep = pos >= 0
    out = {}
    for col in ('open', 'high', 'low', 'close'):
        arr = np.full((len(dates), 24), np.nan, dtype=float)
        arr[pos[keep], idx.hour[keep]] = h1[col].to_numpy(dtype=float)[keep]
        out[col] = arr
    return out


def _window(g: dict[str, np.ndarray], h0: int, h1: int) -> dict[str, np.ndarray]:
    sl = slice(h0, h1 + 1)
    miss = np.isnan(g['close'][:, sl]).any(axis=1)
    with np.errstate(all='ignore'):
        hi = np.where(miss, np.nan, np.nanmax(g['high'][:, sl], axis=1))
        lo = np.where(miss, np.nan, np.nanmin(g['low'][:, sl], axis=1))
    op = np.where(miss, np.nan, g['open'][:, h0])
    cl = np.where(miss, np.nan, g['close'][:, h1])
    return {'open': op, 'high': hi, 'low': lo, 'close': cl}


def _ratio_to_mean(arr: np.ndarray, dates: pd.DatetimeIndex, window: int = 20) -> np.ndarray:
    s = pd.Series(arr, index=dates)
    m = s.shift(1).rolling(window, min_periods=max(5, window // 2)).mean()
    with np.errstate(all='ignore'):
        return (s / m).to_numpy(dtype=float)


def build_aligned_datasets(
    cfg: dict | None = None,
    *,
    frames: dict[str, pd.DataFrame] | None = None,
    repo: str = REPO,
) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """Build strictly aligned daily feature + target frames across all 6 standard pairs.

    Returns ``(common_dates, {pair: DataFrame})`` where every pair shares the exact
    same DatetimeIndex (strict inner intersection of complete days across all 6 pairs).
    """
    cfg = cfg or load_config()
    pairs = list(cfg['pairs'])
    if frames is None:
        frames = {p: load_standard_h1(p, cfg, repo=repo) for p in pairs}

    all_days = sorted(set.intersection(*[set(f.index.normalize()) for f in frames.values()]))
    dates = pd.DatetimeIndex([d for d in all_days if d.weekday() < 5])
    gr = {p: _hour_grid(frames[p], dates) for p in pairs}

    s_cfg = cfg['session']
    w_days = int(s_cfg['range_window_days'])
    cross_cols = []
    for p in pairs:
        pre = _window(gr[p], *s_cfg['pre_hours'])
        cross_cols.append(_ratio_to_mean(pre['high'] - pre['low'], dates, w_days))
    cross_mat = np.column_stack(cross_cols)
    with np.errstate(all='ignore'):
        cross_ratio = np.where(np.isnan(cross_mat).any(axis=1), np.nan, np.nanmean(cross_mat, axis=1))

    fomc_path = repo_path(cfg['paths']['fomc_dates'], repo)
    fomc_set: set[str] = set()
    if os.path.exists(fomc_path):
        fc = pd.read_csv(fomc_path)
        col = 'date' if 'date' in fc.columns else fc.columns[0]
        fomc_set = set(pd.to_datetime(fc[col], errors='coerce').dropna().dt.strftime('%Y-%m-%d'))
    date_str = dates.strftime('%Y-%m-%d')
    is_fomc = np.array([1.0 if s in fomc_set else 0.0 for s in date_str], dtype=float)
    is_nfp = ((dates.dayofweek == 4) & (dates.day <= 7)).astype(float)
    dow = dates.dayofweek.to_numpy(dtype=float)

    raw_dfs: dict[str, pd.DataFrame] = {}
    for p in pairs:
        g = gr[p]
        asia = _window(g, *s_cfg['asia_hours'])
        london = _window(g, *s_cfg['london_hours'])
        dh = _window(g, int(s_cfg['data_hour']), int(s_cfg['data_hour']))
        ny = _window(g, *s_cfg['target_hours'])

        c14 = dh['close']
        ny_rng = ny['high'] - ny['low']
        with np.errstate(all='ignore'):
            y = pd.Series(np.where(ny_rng > 0, np.log(ny_rng / c14), np.nan), index=dates)
        har = har_lags(y, dates, tuple(s_cfg['har_windows']))
        lr = london['high'] - london['low']
        dr = np.maximum(dh['high'] - dh['low'], 1e-6 * c14)
        ar = np.maximum(asia['high'] - asia['low'], 1e-6 * c14)

        with np.errstate(all='ignore'):
            df = pd.DataFrame({
                'log_ny_range_lag1': har[s_cfg['har_windows'][0]].to_numpy(),
                'log_ny_range_ma5': har[s_cfg['har_windows'][1]].to_numpy(),
                'log_ny_range_ma20': har[s_cfg['har_windows'][2]].to_numpy(),
                'log_asia_range': np.log(ar / c14),
                'log_london_range': np.log(lr / c14),
                'log_data_hour_range': np.log(dr / c14),
                'abs_data_hour_return': np.abs(c14 - dh['open']) / c14,
                'london_range_ratio': _ratio_to_mean(lr, dates, w_days),
                'data_hour_range_ratio': _ratio_to_mean(dr, dates, w_days),
                'cross_pre_range_ratio': cross_ratio,
                'day_of_week': dow,
                'is_nfp_day': is_nfp,
                'is_fomc_day': is_fomc,
                'close14': c14,
                'y': y.to_numpy(),
            }, index=dates)
        raw_dfs[p] = df.dropna()

    common = sorted(set.intersection(*[set(df.index) for df in raw_dfs.values()]))
    common_idx = pd.DatetimeIndex(common)
    aligned = {p: raw_dfs[p].loc[common_idx].copy() for p in pairs}
    return common_idx, aligned


def make_expanding_folds(dates: pd.DatetimeIndex, cfg: dict | None = None) -> list[Fold]:
    """Expanding 6-month walk-forward folds with 1-day embargo and inner val tail."""
    cfg = cfg or load_config()
    fcfg = cfg['folds']
    first = pd.Timestamp(fcfg['first_eval_start'], tz='UTC')
    months = int(fcfg['fold_months'])
    embargo = int(fcfg['embargo_days'])
    val_frac = float(fcfg['val_fraction'])

    end = dates.max()
    cur = first
    folds: list[Fold] = []
    k = 0
    while cur <= end:
        nxt = cur + pd.DateOffset(months=months)
        ev = np.flatnonzero((dates >= cur) & (dates < nxt))
        tr = np.flatnonzero(dates < (cur - pd.Timedelta(days=embargo)))
        if len(ev) >= 10 and len(tr) >= 100:
            n_val = max(20, int(len(tr) * val_frac))
            fit_end = max(50, len(tr) - n_val - embargo)
            fit_idx = tr[:fit_end]
            val_idx = tr[fit_end + embargo:]
            if len(val_idx) < 10:
                fit_idx = tr[:int(len(tr) * 0.85)]
                val_idx = tr[int(len(tr) * 0.85):]
            folds.append(Fold(
                k=k,
                train_idx=tr,
                fit_idx=fit_idx,
                val_idx=val_idx,
                eval_idx=ev,
                eval_start=str(dates[ev[0]].date()),
                eval_end=str(dates[ev[-1]].date()),
            ))
            k += 1
        cur = nxt
    return folds
