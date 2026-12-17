"""Tests for PSI drift monitoring and exact additive attribution (SHAP / linear)."""
import numpy as np
import pandas as pd
import pytest

from src.fx_regime_adaptive import attribution as AT
from src.fx_regime_adaptive import drift as DR


def test_psi_detects_shift_and_degrades_on_short_history():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({
        'f1': rng.normal(0.0, 1.0, size=200),
        'f2': rng.normal(0.0, 1.0, size=200),
    })
    same = pd.DataFrame({
        'f1': rng.normal(0.0, 1.0, size=40),
        'f2': rng.normal(0.0, 1.0, size=40),
    })
    shifted = pd.DataFrame({
        'f1': rng.normal(2.5, 1.0, size=40),
        'f2': rng.normal(0.0, 1.0, size=40),
    })

    r_ok = DR.assess_feature_drift(ref, same, ['f1', 'f2'])
    assert r_ok['available'] is True
    assert r_ok['max_psi'] < 0.50

    r_err = DR.assess_feature_drift(ref, shifted, ['f1', 'f2'], warn_psi=0.10, error_psi=0.25)
    assert r_err['available'] is True
    assert r_err['level'] == 'error'
    assert r_err['worst_feature'] == 'f1'
    assert r_err['max_psi'] > 0.25

    r_short = DR.assess_feature_drift(ref, shifted.iloc[:5], ['f1', 'f2'], min_recent=10)
    assert r_short['available'] is False
    assert r_short['level'] == 'ok'
    assert r_short['reason'] == 'insufficient_history'


def test_linear_and_kalman_attribution_exact_additivity():
    names = ['a', 'b', 'c', 'd']
    x_mean = np.array([1.0, -0.5, 0.2, 0.0])
    x_row = np.array([1.8, -0.2, -0.4, 0.7])
    w = np.array([0.35, -0.20, 0.50, 0.10])
    intercept = -5.1

    lin = AT.linear_attribution(x_row, w, intercept, x_mean, names)
    assert lin['additivity_error'] < 1e-12
    assert abs(lin['baseline'] + sum(lin['contributions'].values()) - lin['prediction']) < 1e-5
    assert len(lin['top_positive']) >= 1 and len(lin['top_negative']) >= 1

    theta = np.concatenate([[intercept], w])
    kal = AT.kalman_attribution(x_row, theta, x_mean, names)
    assert kal['method'] == 'kalman_exact'
    assert kal['additivity_error'] < 1e-12


def test_catboost_shap_attribution_in_lab_env():
    pytest.importorskip('catboost')
    pytest.importorskip('shap')
    from src.fx_regime_adaptive.tabular_challengers import fit_and_predict_catboost

    rng = np.random.default_rng(23)
    X = rng.normal(0.0, 1.0, size=(150, 4))
    y = 0.6 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(0.0, 0.1, size=150)
    _, model = fit_and_predict_catboost(
        X[:100], y[:100], X[100:130], y[100:130], X[130:],
        {'iterations': 60, 'depth': 3, 'learning_rate': 0.08, 'early_stopping_rounds': 15, 'random_seed': 42},
    )
    out = AT.catboost_shap_attribution(model, X[135], ['f0', 'f1', 'f2', 'f3'])
    assert out['additivity_error'] < 1e-5
    assert out['method'] in ('shap_tree_explainer', 'catboost_native_shap')
