"""Tests for src/fx_regime_adaptive/itransformer_model.py."""
import numpy as np
import pandas as pd

from src.fx_regime_adaptive import itransformer_model as IT


def test_itransformer_cross_pair_causality_and_determinism():
    rng = np.random.default_rng(19)
    pairs = ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD']
    cols = ['f0', 'f1', 'f2', 'f3']
    idx = pd.bdate_range('2025-01-01', periods=130, tz='UTC')
    aligned = {
        p: pd.DataFrame({**{c: rng.normal(0, 1, len(idx)) for c in cols}, 'y': rng.normal(-5.0, 0.4, len(idx))}, index=idx)
        for p in pairs
    }

    X1, Y1, _ = IT.build_cross_pair_tensors(aligned, pairs, cols, lookback_days=5)
    # Perturbing pair GBPUSD's day-d target must NOT affect X[d] for any pair
    aligned2 = {p: df.copy() for p, df in aligned.items()}
    aligned2['GBPUSD'].iloc[-1, aligned2['GBPUSD'].columns.get_loc('y')] = 999.0
    X2, _, _ = IT.build_cross_pair_tensors(aligned2, pairs, cols, lookback_days=5)
    assert np.array_equal(X1, X2)

    params = {'d_model': 16, 'nhead': 4, 'num_layers': 1, 'dim_feedforward': 32, 'dropout': 0.1,
              'max_epochs': 10, 'patience': 5, 'batch_size': 32, 'seed': 42, 'allow_cpu': True}
    p1, _ = IT.fit_and_predict_itransformer(X1[:80], Y1[:80], X1[80:100], Y1[80:100], X1[100:], params)
    p2, _ = IT.fit_and_predict_itransformer(X1[:80], Y1[:80], X1[80:100], Y1[80:100], X1[100:], params)
    assert p1.shape == (len(X1) - 100, 6)
    assert np.allclose(p1, p2, atol=1e-5)
