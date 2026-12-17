"""Causal Information-Driven Range Bars built from M15 OHLC + tick_volume bars.

Inspired by Stefan Jansen (ML4T Ch. 3 & Ch. 8) and Lopez de Prado: instead of
sampling on fixed clock hours where quiet Asian hours and active NY releases
carry equal weight, a new bar closes only when cumulative price range reaches
a training-calibrated threshold ``H``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .fracdiff import fracdiff_series


def calibrate_range_threshold(
    m15_train: pd.DataFrame,
    *,
    calib_hours: int = 2,
    min_threshold: float = 0.0012,
    max_threshold: float = 0.0035,
) -> float:
    """Calibrate Range Bar threshold on the training slice only (median N-hour range)."""
    step = max(1, int(calib_hours) * 4)  # 4 M15 bars per hour
    hi = m15_train['high'].rolling(step).max()
    lo = m15_train['low'].rolling(step).min()
    med = float((hi - lo).dropna().median())
    return float(np.clip(med, float(min_threshold), float(max_threshold)))


def build_range_bars(m15_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Stream M15 bars chronologically and emit causal Range Bars.

    A bar closes on the first M15 bar where ``running_high - running_low >= threshold``.
    No future bar beyond ``end_time`` is ever inspected.
    """
    thr = float(threshold)
    if thr <= 0:
        raise ValueError('threshold must be strictly positive')

    times = pd.to_datetime(m15_df['time'], utc=True).to_numpy()
    opens = m15_df['open'].to_numpy(dtype=float)
    highs = m15_df['high'].to_numpy(dtype=float)
    lows = m15_df['low'].to_numpy(dtype=float)
    closes = m15_df['close'].to_numpy(dtype=float)
    vols = m15_df['tick_volume'].to_numpy(dtype=float) if 'tick_volume' in m15_df.columns else np.ones(len(m15_df))

    rows = []
    n = len(opens)
    in_bar = False
    b_start = None
    b_open = 0.0
    b_high = -1e18
    b_low = 1e18
    b_vol = 0.0
    b_cnt = 0

    for i in range(n):
        if not in_bar:
            in_bar = True
            b_start = times[i]
            b_open = opens[i]
            b_high = highs[i]
            b_low = lows[i]
            b_vol = vols[i]
            b_cnt = 1
        else:
            if highs[i] > b_high:
                b_high = highs[i]
            if lows[i] < b_low:
                b_low = lows[i]
            b_vol += vols[i]
            b_cnt += 1

        if (b_high - b_low) >= thr:
            rows.append((b_start, times[i], b_open, b_high, b_low, closes[i], b_vol, b_cnt))
            in_bar = False

    out = pd.DataFrame(
        rows,
        columns=['start_time', 'end_time', 'open', 'high', 'low', 'close', 'tick_volume', 'n_m15'],
    )
    out['start_time'] = pd.to_datetime(out['start_time'], utc=True)
    out['end_time'] = pd.to_datetime(out['end_time'], utc=True)
    return out


def compute_range_bar_features(bars: pd.DataFrame, fracdiff_d: float = 0.4) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal features on completed Range Bars and next-bar return/direction."""
    df = bars.copy()
    close = df['close'].to_numpy(dtype=float)
    op = df['open'].to_numpy(dtype=float)
    hi = df['high'].to_numpy(dtype=float)
    lo = df['low'].to_numpy(dtype=float)
    log_c = np.log(np.maximum(close, 1e-12))

    ret1 = pd.Series(np.diff(log_c, prepend=np.nan))
    rng = np.maximum(hi - lo, 1e-12)
    body_ratio = (close - op) / rng
    close_loc = (close - lo) / rng - 0.5
    log_dur = np.log1p(df['n_m15'].to_numpy(dtype=float))
    vol_rate = np.log1p(df['tick_volume'].to_numpy(dtype=float) / np.maximum(df['n_m15'].to_numpy(dtype=float), 1.0))

    fd = pd.Series(fracdiff_series(log_c, fracdiff_d, thresh=1e-4, max_len=80))
    fd_z = (fd - fd.rolling(50).mean()) / fd.rolling(50).std().replace(0.0, np.nan)

    end_hr = df['end_time'].dt.hour.to_numpy(dtype=int)
    feat = pd.DataFrame({
        'ret1': ret1.to_numpy(),
        'ret2': ret1.shift(1).to_numpy(),
        'ret3': ret1.shift(2).to_numpy(),
        'mom5': ret1.rolling(5).sum().to_numpy(),
        'mom10': ret1.rolling(10).sum().to_numpy(),
        'body_ratio': body_ratio,
        'body_ma3': pd.Series(body_ratio).rolling(3).mean().to_numpy(),
        'close_loc': close_loc,
        'log_dur': log_dur,
        'dur_rel': log_dur - pd.Series(log_dur).rolling(20).mean().to_numpy(),
        'vol_rate': vol_rate,
        'vol_rel': vol_rate - pd.Series(vol_rate).rolling(20).mean().to_numpy(),
        'fd_z': fd_z.to_numpy(),
        'hour_sin': np.sin(2.0 * np.pi * end_hr / 24.0),
        'hour_cos': np.cos(2.0 * np.pi * end_hr / 24.0),
    })
    feat_cols = list(feat.columns)
    feat['end_time'] = df['end_time'].to_numpy()
    feat['end_hour'] = end_hr
    feat['next_ret_bps'] = (pd.Series(log_c).shift(-1) - pd.Series(log_c)).to_numpy() * 1e4
    feat['y_up'] = (feat['next_ret_bps'] > 0.0).astype(float)
    feat = feat.dropna().reset_index(drop=True)
    return feat, feat_cols
