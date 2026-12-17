"""Unit tests for HRP allocation, Student-t VaR/CVaR, and RTS USD concentration."""
import numpy as np
import pandas as pd

from src.fx_risk_engine.hrp import compute_hrp
from src.fx_risk_engine.tail_risk import analyze_rts_usd_concentration, compute_instrument_risk, compute_var_cvar


def test_hrp_weights_valid_and_reduce_volatility_vs_equal_weight():
    rng = np.random.default_rng(13)
    n = 200
    usd_factor = rng.normal(0.0, 0.006, size=n)
    # 3 tightly correlated low-vol FX pairs + 1 noisy high-vol Gold asset
    df = pd.DataFrame({
        'EURUSD': usd_factor + rng.normal(0.0, 0.001, size=n),
        'GBPUSD': 0.9 * usd_factor + rng.normal(0.0, 0.002, size=n),
        'USDCHF': -0.95 * usd_factor + rng.normal(0.0, 0.001, size=n),
        'USDJPY': rng.normal(0.0, 0.008, size=n),
        'XAUUSD': rng.normal(0.0, 0.015, size=n),
    })
    out = compute_hrp(df)
    w = list(out['weights'].values())
    assert all(x >= 0.0 for x in w)
    assert abs(sum(w) - 1.0) < 1e-5
    assert out['hrp_ann_vol_pct'] <= out['equal_weight_ann_vol_pct'] + 0.05
    assert out['diversification_ratio'] >= 1.0
    assert 1.0 <= out['effective_bets'] <= len(w)


def test_var_cvar_monotonicity_and_vol_target_bounds():
    rng = np.random.default_rng(99)
    r = rng.standard_t(df=5, size=400) * 0.005
    v95 = compute_var_cvar(r, alpha=0.95)
    v99 = compute_var_cvar(r, alpha=0.99)
    assert v95['hist_cvar_pct'] >= v95['hist_var_pct'] >= 0.0
    assert v95['t_cvar_pct'] >= v95['t_var_pct'] >= 0.0
    assert v99['t_var_pct'] >= v95['t_var_pct']
    assert v99['t_cvar_pct'] >= v99['t_var_pct']

    ir = compute_instrument_risk('EURUSD', r, 1.10, hmm_regime='high_vol', expected_ny_pips=42.0)
    assert 0.25 <= ir['vol_target_multiplier'] <= 1.50
    assert ir['stop_buffer_hint_units'] == 63.0


def test_rts_usd_concentration_detects_aligned_usd_bets():
    df = pd.DataFrame([
        {'report_date': '2026-12-10', 'symbol': 'EURUSD', 'direction': 'SELL'},
        {'report_date': '2026-12-10', 'symbol': 'GBPUSD', 'direction': 'SELL'},
        {'report_date': '2026-12-10', 'symbol': 'AUDUSD', 'direction': 'SELL'},
        {'report_date': '2026-12-10', 'symbol': 'USDJPY', 'direction': 'BUY'},
    ])
    c = analyze_rts_usd_concentration(df)
    assert c['available'] is True
    assert c['n_signals'] == 4
    assert c['bias'] == 'LONG_USD'
    assert c['net_usd_alignment'] == 1.0
