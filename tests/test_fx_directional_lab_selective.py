"""Tests for Family A (Selective H1, FracDiff, Range Bars, 4H Hold)."""
import copy

import numpy as np
import pandas as pd

from src.fx_directional_lab import load_config
from src.fx_directional_lab.selective_h1 import evaluate_family_a


def _synth_h1_m15(n_h1: int = 2200):
    rng = np.random.default_rng(42)
    t_h1 = pd.date_range('2023-01-02', periods=n_h1, freq='1h', tz='UTC')
    log_p = np.cumsum(rng.normal(0.0, 0.0008, size=n_h1)) + np.log(1.10)
    c = np.exp(log_p)
    o = np.r_[c[0], c[:-1]]
    sp = np.abs(rng.normal(0.0, 0.0005, size=n_h1)) + 0.0002
    h1 = pd.DataFrame({
        'time': t_h1, 'open': o, 'high': np.maximum(o, c) + sp,
        'low': np.minimum(o, c) - sp, 'close': c, 'tick_volume': rng.integers(500, 3000, size=n_h1),
    })

    n_m15 = n_h1 * 4
    t_m15 = pd.date_range('2023-01-02', periods=n_m15, freq='15min', tz='UTC')
    lp2 = np.cumsum(rng.normal(0.0, 0.0004, size=n_m15)) + np.log(1.10)
    c2 = np.exp(lp2)
    o2 = np.r_[c2[0], c2[:-1]]
    sp2 = np.abs(rng.normal(0.0, 0.0003, size=n_m15)) + 0.0001
    m15 = pd.DataFrame({
        'time': t_m15, 'open': o2, 'high': np.maximum(o2, c2) + sp2,
        'low': np.minimum(o2, c2) - sp2, 'close': c2, 'tick_volume': rng.integers(100, 900, size=n_m15),
    })
    return h1, m15


def test_family_a_runs_all_four_cells_cleanly_on_synthetic_data():
    cfg = copy.deepcopy(load_config())
    cfg['family_a']['n_folds'] = 3
    cfg['family_a']['resamples'] = 200
    h1, m15 = _synth_h1_m15(1800)

    res = evaluate_family_a(cfg, h1_df=h1, m15_df=m15)
    assert res['family'] == 'selective_h1_and_bars'
    ids = [c['cell_id'] for c in res['cells']]
    assert ids == ['H_dir_net.1', 'H_dir_net.2', 'H_dir_net.3', 'H_dir_net.4']
    for c in res['cells']:
        assert c['verdict'] in ('KEEP', 'DROP')
