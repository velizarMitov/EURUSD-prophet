"""Tests for src/fx_regime_adaptive/kalman_harx.py."""
import numpy as np

from src.fx_regime_adaptive import kalman_harx as K


def test_kalman_is_causal_deterministic_and_tracks_drifting_weights():
    rng = np.random.default_rng(7)
    n_fit, n_val, n_eval = 200, 60, 120
    n = n_fit + n_val + n_eval
    X = rng.normal(0.0, 1.0, size=(n, 4))
    # True weight on feature 0 drifts smoothly from +0.5 to +1.8 during eval
    w0 = np.concatenate([np.full(n_fit + n_val, 0.5), np.linspace(0.5, 1.8, n_eval)])
    y = 0.2 + w0 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.15, size=n)

    Xf, yf = X[:n_fit], y[:n_fit]
    Xv, yv = X[n_fit:n_fit + n_val], y[n_fit:n_fit + n_val]
    Xe, ye = X[n_fit + n_val:], y[n_fit + n_val:]

    p1, st1, th1 = K.fit_and_predict_kalman_harx(Xf, yf, Xv, yv, Xe, ye)
    p2, st2, _ = K.fit_and_predict_kalman_harx(Xf, yf, Xv, yv, Xe, ye)
    assert np.array_equal(p1, p2)
    assert np.array_equal(st1.theta, st2.theta)

    # Causality check: modifying ye[50:] MUST NOT change predictions p[:51]
    ye_mod = ye.copy()
    ye_mod[50:] = 999.0
    p_mod, _, _ = K.fit_and_predict_kalman_harx(Xf, yf, Xv, yv, Xe, ye_mod)
    assert np.allclose(p1[:51], p_mod[:51], atol=1e-12)

    # Kalman should beat static OLS on the drifting segment
    A_tr = np.column_stack([np.ones(n_fit + n_val), X[:n_fit + n_val]])
    coef_ols, *_ = np.linalg.lstsq(A_tr, y[:n_fit + n_val], rcond=None)
    p_ols = coef_ols[0] + Xe @ coef_ols[1:]
    assert np.mean((ye - p1) ** 2) < np.mean((ye - p_ols) ** 2)
