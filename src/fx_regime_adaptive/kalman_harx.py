"""Causal recursive Kalman state-space HAR-X regression.

State-space model for standardised feature vector x_t = [1, z_1, ..., z_p]:
    theta_t = theta_{t-1} + w_t,   w_t ~ N(0, q * I)
    y_t     = x_t^T theta_t + e_t, e_t ~ N(0, R)

Strictly causal per day:
  1. Predict y_hat_t = x_t^T theta_{t|t-1} BEFORE observing y_t.
  2. Update theta_{t|t} and Joseph-form P_{t|t} ONLY AFTER y_t settles.
Process noise ``q`` is selected on each fold's internal training validation tail
only, never on out-of-sample evaluation rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanState:
    theta: np.ndarray   # (p,)
    P: np.ndarray       # (p, p)
    q: float
    R: float
    x_mean: np.ndarray  # (p-1,)
    x_sd: np.ndarray    # (p-1,)


def _design(X: np.ndarray, x_mean: np.ndarray, x_sd: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=float) - x_mean) / x_sd
    return np.column_stack([np.ones(len(Z), dtype=float), Z])


def _ridge_init(A: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> tuple[np.ndarray, float]:
    p = A.shape[1]
    reg = np.eye(p, dtype=float) * float(ridge)
    reg[0, 0] = 0.0  # never penalise intercept
    theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    resid = y - A @ theta
    R = max(float(np.var(resid)), 1e-4)
    return theta, R


def _run_filter(
    A_seq: np.ndarray,
    y_seq: np.ndarray,
    theta0: np.ndarray,
    P0: np.ndarray,
    q: float,
    R: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal predict-then-update loop. Returns (preds, thetas_prior, final_theta, final_P)."""
    n, p = A_seq.shape
    preds = np.empty(n, dtype=float)
    thetas = np.empty((n, p), dtype=float)
    theta = theta0.copy()
    P = P0.copy()
    Q = np.eye(p, dtype=float) * float(q)
    I = np.eye(p, dtype=float)

    for t in range(n):
        x = A_seq[t]
        # 1. Prior state & forecast BEFORE observing y_seq[t]
        P_pred = P + Q
        thetas[t] = theta
        y_hat = float(x @ theta)
        preds[t] = y_hat

        # 2. Posterior update ONLY after y_seq[t] is observed
        yt = float(y_seq[t])
        if np.isfinite(yt):
            S = float(x @ P_pred @ x) + R
            K = (P_pred @ x) / max(S, 1e-12)
            theta = theta + K * (yt - y_hat)
            IK = I - np.outer(K, x)
            # Joseph form guarantees symmetric positive semi-definite covariance
            P = IK @ P_pred @ IK.T + R * np.outer(K, K)
        else:
            P = P_pred

    return preds, thetas, theta, P


def fit_and_predict_kalman_harx(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    q_grid: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 5e-4, 2e-3),
    ridge_init: float = 1.0,
) -> tuple[np.ndarray, KalmanState, np.ndarray]:
    """Select ``q`` on internal validation slice, then filter causally across eval rows.

    Returns ``(eval_preds, final_state, eval_prior_thetas)`` where ``eval_prior_thetas[t]``
    are the exact standardised weights used to produce ``eval_preds[t]`` (for attribution).
    """
    X_fit = np.asarray(X_fit, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)
    y_fit = np.asarray(y_fit, dtype=float)
    y_val = np.asarray(y_val, dtype=float)
    y_eval = np.asarray(y_eval, dtype=float)

    x_mean = np.mean(X_fit, axis=0)
    x_sd = np.std(X_fit, axis=0)
    x_sd = np.where(x_sd > 1e-8, x_sd, 1.0)

    A_fit = _design(X_fit, x_mean, x_sd)
    A_val = _design(X_val, x_mean, x_sd)
    A_eval = _design(X_eval, x_mean, x_sd)

    theta_fit, R_fit = _ridge_init(A_fit, y_fit, ridge=ridge_init)
    P_fit = np.eye(A_fit.shape[1], dtype=float) * (R_fit / max(len(y_fit), 1))

    best_q = float(q_grid[0])
    best_mse = float('inf')
    for q in q_grid:
        val_preds, _, _, _ = _run_filter(A_val, y_val, theta_fit, P_fit, float(q), R_fit)
        mse = float(np.mean((y_val - val_preds) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_q = float(q)

    # Re-initialise on full training slice (fit + val) with selected q, then filter eval causally
    X_tr = np.vstack([X_fit, X_val])
    y_tr = np.concatenate([y_fit, y_val])
    x_mean_tr = np.mean(X_tr, axis=0)
    x_sd_tr = np.std(X_tr, axis=0)
    x_sd_tr = np.where(x_sd_tr > 1e-8, x_sd_tr, 1.0)

    A_tr = _design(X_tr, x_mean_tr, x_sd_tr)
    A_ev = _design(X_eval, x_mean_tr, x_sd_tr)
    theta0, R0 = _ridge_init(A_tr, y_tr, ridge=ridge_init)
    P0 = np.eye(A_tr.shape[1], dtype=float) * (R0 / max(len(y_tr), 1))

    ev_preds, ev_thetas, th_end, P_end = _run_filter(A_ev, y_eval, theta0, P0, best_q, R0)
    state = KalmanState(theta=th_end, P=P_end, q=best_q, R=R0, x_mean=x_mean_tr, x_sd=x_sd_tr)
    return ev_preds, state, ev_thetas
