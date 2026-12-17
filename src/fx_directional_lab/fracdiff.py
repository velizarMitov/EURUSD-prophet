"""Strictly causal Fixed-Width Window Fractional Differentiation (FracDiff).

Implements the Lopez de Prado / Stefan Jansen (ML4T Ch. 8) fixed-width
fractional differentiation operator that achieves stationarity while preserving
long-range price-level memory, with train-only minimum-d selection via OLS ADF.
"""

from __future__ import annotations

import numpy as np


def fracdiff_weights(d: float, thresh: float = 1e-4, max_len: int = 120) -> np.ndarray:
    """Compute fixed-width FracDiff weights ``w_0 = 1, w_k = -w_{k-1}*(d-k+1)/k``."""
    w = [1.0]
    for k in range(1, int(max_len)):
        wk = -w[-1] * (float(d) - k + 1.0) / float(k)
        if abs(wk) < float(thresh):
            break
        w.append(wk)
    return np.asarray(w, dtype=float)


def fracdiff_series(
    values: np.ndarray,
    d: float,
    *,
    thresh: float = 1e-4,
    max_len: int = 120,
) -> np.ndarray:
    """Apply causal fixed-width FracDiff of order ``d`` to a 1D array.

    ``out[t] = sum_{k=0}^{L-1} w[k] * values[t - k]``; indices ``< L-1`` are NaN.
    Strictly causal: perturbing ``values[s]`` for any ``s > t`` cannot alter ``out[t]``.
    """
    x = np.asarray(values, dtype=float)
    w = fracdiff_weights(d, thresh=thresh, max_len=max_len)
    L = len(w)
    out = np.full(len(x), np.nan, dtype=float)
    if len(x) < L:
        return out
    # np.convolve(x, w, mode='valid')[i] = sum_{k=0}^{L-1} x[i + L - 1 - k] * w[k]
    out[L - 1:] = np.convolve(x, w, mode='valid')
    return out


def adf_tstat(series: np.ndarray, lags: int = 4) -> float:
    """Pure-numpy Augmented Dickey-Fuller t-statistic (constant, no trend)."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    k = max(0, int(lags))
    if n < k + 25:
        return 0.0
    dx = np.diff(x)
    y = dx[k:]
    cols = [np.ones(len(y), dtype=float), x[k:-1]]
    for lag in range(1, k + 1):
        cols.append(dx[k - lag: len(dx) - lag])
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(np.dot(resid, resid)) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_gamma = float(np.sqrt(max(cov[1, 1], 1e-18)))
    return float(beta[1] / se_gamma)


def select_min_d(
    train_log_prices: np.ndarray,
    *,
    d_grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    thresh: float = 1e-4,
    max_len: int = 120,
    adf_crit: float = -2.86,
) -> tuple[float, float]:
    """Select the smallest stationary order ``d*`` strictly on the training slice."""
    x = np.asarray(train_log_prices, dtype=float)
    last_t = 0.0
    for d in d_grid:
        fd = fracdiff_series(x, d, thresh=thresh, max_len=max_len)
        tstat = adf_tstat(fd)
        last_t = tstat
        if tstat < float(adf_crit):
            return float(d), float(tstat)
    return float(d_grid[-1]), float(last_t)
