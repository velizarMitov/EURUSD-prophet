"""Tests for src/fx_regime_adaptive/data.py."""
import numpy as np
import pandas as pd

from src.fx_regime_adaptive import load_config
from src.fx_regime_adaptive import data as D


def test_invert_ohlc_swaps_high_and_low_and_preserves_ordering():
    idx = pd.date_range('2026-01-05 00:00', periods=3, freq='h', tz='UTC')
    jpyusd = pd.DataFrame({
        'open': [0.00640, 0.00645, 0.00642],
        'high': [0.00650, 0.00655, 0.00648],
        'low': [0.00635, 0.00640, 0.00638],
        'close': [0.00645, 0.00642, 0.00644],
    }, index=idx)
    usdjpy = D.invert_ohlc(jpyusd)
    assert np.allclose(usdjpy['close'], 1.0 / jpyusd['close'])
    assert np.allclose(usdjpy['high'], 1.0 / jpyusd['low'])
    assert np.allclose(usdjpy['low'], 1.0 / jpyusd['high'])
    assert (usdjpy['low'] <= usdjpy['open']).all() and (usdjpy['open'] <= usdjpy['high']).all()
    assert (usdjpy['low'] <= usdjpy['close']).all() and (usdjpy['close'] <= usdjpy['high']).all()


def test_aligned_datasets_use_standard_quotes_and_are_strictly_causal():
    cfg = load_config()
    dates, dfs = D.build_aligned_datasets(cfg)
    assert list(dfs.keys()) == ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD']
    assert len(dates) >= 900
    # Verify realistic standard quote levels (USDJPY > 100, USDCHF ~ 0.8-1.0, USDCAD > 1.2)
    assert dfs['USDJPY']['close14'].median() > 100.0
    assert 0.70 < dfs['USDCHF']['close14'].median() < 1.15
    assert 1.20 < dfs['USDCAD']['close14'].median() < 1.55
    for p, df in dfs.items():
        assert list(df.index) == list(dates)
        assert not df[cfg['features']['columns']].isna().any().any()

    folds = D.make_expanding_folds(dates, cfg)
    assert len(folds) >= 5
    for f in folds:
        # Strict embargo: last train date < first eval date
        assert dates[f.train_idx[-1]] < dates[f.eval_idx[0]]
        assert dates[f.fit_idx[-1]] < dates[f.val_idx[0]]
