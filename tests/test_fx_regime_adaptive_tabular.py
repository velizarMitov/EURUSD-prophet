"""Tests for src/fx_regime_adaptive/tabular_challengers.py."""
import numpy as np
import pytest

from src.fx_regime_adaptive import tabular_challengers as TC


def test_tabm_is_deterministic_and_refuses_partial_heads():
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(180, 6))
    y = 0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.2, size=180)
    params = {'k_heads': 8, 'hidden': [16, 8], 'dropout': 0.1, 'max_epochs': 15, 'patience': 5, 'seed': 42, 'allow_cpu': True}

    p1, m1 = TC.fit_and_predict_tabm(X[:110], y[:110], X[110:140], y[110:140], X[140:], params)
    p2, _ = TC.fit_and_predict_tabm(X[:110], y[:110], X[110:140], y[110:140], X[140:], params)
    assert p1.shape == (40,)
    assert np.allclose(p1, p2, atol=1e-5)
    assert m1['k_heads'] == 8

    with pytest.raises(ValueError, match='partial TabM'):
        TC.aggregate_tabm_heads(np.ones((10, 7)), expected_heads=8)


def test_tabpfn_graceful_fallback_when_unavailable(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def _block(name, *a, **k):
        if name == 'tabpfn':
            raise ImportError('not installed in main env')
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, '__import__', _block)
    preds, info = TC.fit_and_predict_tabpfn(np.ones((20, 3)), np.ones(20), np.ones((5, 3)))
    assert preds is None and info['status'] == 'unavailable'


def test_catboost_challenger_fits_in_lab_env():
    pytest.importorskip('catboost')
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(160, 5))
    y = 0.5 * X[:, 0] - 0.2 * X[:, 2] + rng.normal(0.0, 0.15, size=160)
    preds, model = TC.fit_and_predict_catboost(
        X[:100], y[:100], X[100:130], y[100:130], X[130:],
        {'iterations': 80, 'depth': 3, 'learning_rate': 0.08, 'early_stopping_rounds': 15, 'random_seed': 42},
    )
    assert preds.shape == (30,)
    assert np.all(np.isfinite(preds))
    assert model is not None
