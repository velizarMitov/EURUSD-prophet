"""Tests for causal Fractional Differentiation and Information-Driven Range Bars."""
import numpy as np
import pandas as pd

from src.fx_directional_lab import fracdiff as FD
from src.fx_directional_lab import range_bars as RB


def test_fracdiff_is_strictly_causal_and_selects_stationary_d():
    rng = np.random.default_rng(17)
    log_p = np.cumsum(rng.normal(0.0, 0.002, size=500)) + np.log(1.10)

    fd1 = FD.fracdiff_series(log_p, d=0.4)
    log_p_pert = log_p.copy()
    log_p_pert[301:] += 0.25  # massive future shock after t=300
    fd2 = FD.fracdiff_series(log_p_pert, d=0.4)

    mask = np.isfinite(fd1[:301])
    assert mask.sum() > 150
    assert np.array_equal(fd1[:301][mask], fd2[:301][mask])

    d_star, tstat = FD.select_min_d(log_p[:400])
    assert 0.1 <= d_star <= 0.9
    assert tstat < -2.86


def test_range_bars_close_strictly_at_threshold_and_never_leak_future():
    times = pd.date_range('2024-01-02 08:00', periods=40, freq='15min', tz='UTC')
    base = 1.1000
    rows = []
    p = base
    for i, ts in enumerate(times):
        step = 0.0006 if i % 2 == 0 else -0.0001
        o = p
        c = p + step
        hi = max(o, c) + 0.0002
        lo = min(o, c) - 0.0002
        rows.append((ts, o, hi, lo, c, 100 + i))
        p = c
    m15 = pd.DataFrame(rows, columns=['time', 'open', 'high', 'low', 'close', 'tick_volume'])

    bars = RB.build_range_bars(m15, threshold=0.0020)
    assert len(bars) >= 3
    assert np.all((bars['high'] - bars['low']).to_numpy() >= 0.0020 - 1e-12)

    # Perturb M15 rows strictly after bar 0 closes -> bar 0 MUST be bit-identical
    cut_time = bars['end_time'].iloc[0]
    m15_pert = m15.copy()
    m15_pert.loc[m15_pert['time'] > cut_time, ['open', 'high', 'low', 'close']] *= 1.5
    bars_pert = RB.build_range_bars(m15_pert, threshold=0.0020)
    for col in ('open', 'high', 'low', 'close', 'n_m15'):
        assert bars[col].iloc[0] == bars_pert[col].iloc[0]
