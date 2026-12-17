"""VaR / CVaR (Expected Shortfall), Volatility-Targeted Sizing & RTS USD Concentration.

Implements Stefan Jansen ML4T Ch. 19 & 20 tail-risk controls:
  * Historical + Student-t 95% and 99% 1-day VaR and CVaR (mathematically CVaR >= VaR >= 0).
  * Volatility-targeted risk multiplier in [0.25, 1.50] with HMM high-vol damping.
  * Hidden USD exposure analyzer for simultaneous RTS signals across standard FX quotes.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from . import PIP_SIZE, USD_SIGN_ON_BUY


def compute_var_cvar(returns: np.ndarray, alpha: float = 0.95) -> dict:
    """Compute historical & Student-t 1-day loss VaR and CVaR (positive loss magnitudes)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        raise ValueError(f'need at least 30 return observations, got {len(r)}')

    losses = -r  # positive = loss
    q = float(alpha)
    hist_var = max(0.0, float(np.quantile(losses, q)))
    tail = losses[losses >= hist_var]
    hist_cvar = max(hist_var, float(np.mean(tail)) if len(tail) else hist_var)

    # Parametric Student-t fit (clamped df for numerical stability in tails)
    try:
        df_fit, loc, scale = stats.t.fit(losses)
        nu = float(np.clip(df_fit, 3.5, 30.0))
        sc = max(float(scale), 1e-8)
        t_q = float(stats.t.ppf(q, df=nu))
        pdf_q = float(stats.t.pdf(t_q, df=nu))
        # Exact analytical CVaR (Expected Shortfall) for Student-t
        es_factor = (pdf_q / (1.0 - q)) * ((nu + t_q * t_q) / (nu - 1.0))
        t_var = max(0.0, float(loc + sc * t_q))
        t_cvar = max(t_var, float(loc + sc * es_factor))
    except Exception:
        nu = 8.0
        t_var, t_cvar = hist_var, hist_cvar

    return {
        'alpha': q,
        'hist_var_pct': round(hist_var * 100.0, 4),
        'hist_cvar_pct': round(hist_cvar * 100.0, 4),
        'student_t_df': round(nu, 2),
        't_var_pct': round(t_var * 100.0, 4),
        't_cvar_pct': round(t_cvar * 100.0, 4),
    }


def compute_instrument_risk(
    symbol: str,
    returns: np.ndarray,
    last_price: float,
    *,
    target_ann_vol: float = 0.08,
    hmm_regime: str | None = None,
    expected_ny_pips: float | None = None,
) -> dict:
    """Compute tail risk, vol-targeted multiplier, and recent 5-day 99% VaR breach check."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    v95 = compute_var_cvar(r, alpha=0.95)
    v99 = compute_var_cvar(r, alpha=0.99)

    vol_20d_ann = float(np.std(r[-20:], ddof=1) * math.sqrt(252.0)) if len(r) >= 20 else float(np.std(r) * math.sqrt(252.0))
    vol_126d_ann = float(np.std(r[-126:], ddof=1) * math.sqrt(252.0)) if len(r) >= 40 else vol_20d_ann
    cur_vol = max(vol_20d_ann, 1e-4)

    raw_mult = float(target_ann_vol) / cur_vol
    if hmm_regime == 'high_vol':
        raw_mult *= 0.75
    vol_mult = float(np.clip(raw_mult, 0.25, 1.50))

    pip = PIP_SIZE.get(symbol, 0.0001)
    unit = 'USD' if symbol == 'XAUUSD' else 'pips'
    var95_units = round((v95['t_var_pct'] / 100.0) * float(last_price) / pip, 1)
    cvar95_units = round((v95['t_cvar_pct'] / 100.0) * float(last_price) / pip, 1)
    var99_units = round((v99['t_var_pct'] / 100.0) * float(last_price) / pip, 1)
    cvar99_units = round((v99['t_cvar_pct'] / 100.0) * float(last_price) / pip, 1)

    # Check if any of the last 5 trading days breached 99% VaR (in absolute move)
    recent_5d = np.abs(r[-5:]) * 100.0
    breach_99 = bool(np.any(recent_5d >= v99['t_var_pct']))
    max_5d_pct = round(float(np.max(recent_5d)), 3) if len(recent_5d) else 0.0

    # Analytical stop buffer hint (1.5x expected NY range if available, else 1.0x 95% VaR)
    stop_hint = round(1.5 * float(expected_ny_pips), 1) if expected_ny_pips is not None else var95_units

    return {
        'symbol': symbol,
        'last_price': round(float(last_price), 5),
        'unit': unit,
        'ann_vol_20d_pct': round(vol_20d_ann * 100.0, 2),
        'ann_vol_126d_pct': round(vol_126d_ann * 100.0, 2),
        'hmm_regime': hmm_regime or 'n/a',
        'vol_target_multiplier': round(vol_mult, 2),
        'var95_pct': v95['t_var_pct'],
        'cvar95_pct': v95['t_cvar_pct'],
        'var99_pct': v99['t_var_pct'],
        'cvar99_pct': v99['t_cvar_pct'],
        'var95_units': var95_units,
        'cvar95_units': cvar95_units,
        'var99_units': var99_units,
        'cvar99_units': cvar99_units,
        'expected_ny_units': expected_ny_pips,
        'stop_buffer_hint_units': stop_hint,
        'tail_breach_5d': breach_99,
        'max_abs_5d_pct': max_5d_pct,
    }


def analyze_rts_usd_concentration(recs_df: pd.DataFrame | None) -> dict:
    """Measure net USD directional concentration across the latest RTS report's signals."""
    if recs_df is None or recs_df.empty or not {'report_date', 'symbol', 'direction'} <= set(recs_df.columns):
        return {'available': False, 'n_signals': 0, 'net_usd_alignment': 0.0, 'bias': 'NONE', 'signals': []}

    df = recs_df.copy()
    latest_date = str(df['report_date'].astype(str).max())
    sub = df[df['report_date'].astype(str) == latest_date].copy()

    mapped = []
    usd_votes = []
    for _, row in sub.iterrows():
        sym = str(row['symbol']).strip().upper()
        d = str(row['direction']).strip().upper()
        if sym not in USD_SIGN_ON_BUY or d not in ('BUY', 'SELL'):
            continue
        trade_sign = 1.0 if d == 'BUY' else -1.0
        usd_sign = trade_sign * USD_SIGN_ON_BUY[sym]  # +1 = Long USD, -1 = Short USD
        usd_votes.append(usd_sign)
        mapped.append({
            'symbol': sym,
            'direction': d,
            'usd_exposure': 'LONG_USD' if usd_sign > 0 else 'SHORT_USD',
        })

    if not usd_votes:
        return {'available': False, 'report_date': latest_date, 'n_signals': 0, 'net_usd_alignment': 0.0, 'bias': 'NONE', 'signals': []}

    net_sum = float(sum(usd_votes))
    n = len(usd_votes)
    align = abs(net_sum) / float(n)
    bias = 'LONG_USD' if net_sum > 0 else ('SHORT_USD' if net_sum < 0 else 'BALANCED')
    return {
        'available': True,
        'report_date': latest_date,
        'n_signals': int(n),
        'long_usd_count': int(sum(1 for v in usd_votes if v > 0)),
        'short_usd_count': int(sum(1 for v in usd_votes if v < 0)),
        'net_usd_alignment': round(align, 3),
        'bias': bias,
        'signals': mapped,
    }
