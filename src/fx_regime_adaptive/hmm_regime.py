"""Strictly causal 2-state Gaussian HMM volatility regime filter.

Uses ``hmmlearn.hmm.GaussianHMM`` inside ``.venv-fx-lab`` (falling back to a
deterministic pure-numpy 2-state Gaussian EM fit when ``hmmlearn`` is absent in
the main environment).

CRITICAL CAUSALITY INVARIANT:
  * Parameters (startprob, transmat, means, vars) are fitted ONLY on the
    historical training slice (strictly prior to the evaluation fold).
  * Inference NEVER calls ``hmmlearn.predict_proba()`` (which runs
    forward-backward smoothing and leaks future observations). Instead,
    ``forward_filter()`` computes alpha_t(s) = P(S_t = s | o_{1:t}) strictly
    forward in time.
  * States are canonically ordered so mean_0 < mean_1; ``p_high_vol`` is always
    alpha_t(1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianHMMParams:
    startprob: np.ndarray  # (2,)
    transmat: np.ndarray   # (2, 2)
    means: np.ndarray      # (2,) ordered means[0] <= means[1]
    variances: np.ndarray  # (2,) strictly positive
    backend: str           # 'hmmlearn' or 'numpy_em'


def _log_gauss_pdf(x: float, mean: float, var: float) -> float:
    v = max(float(var), 1e-8)
    return -0.5 * (math.log(2.0 * math.pi * v) + ((x - mean) ** 2) / v)


def _fit_numpy_em(obs: np.ndarray, n_iter: int = 80) -> GaussianHMMParams:
    """Deterministic 1D 2-state Gaussian HMM Baum-Welch EM (fallback when hmmlearn absent)."""
    x = np.asarray(obs, dtype=float)
    q25, q75 = float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))
    if abs(q75 - q25) < 1e-6:
        q75 = q25 + float(np.std(x) or 0.1)
    means = np.array([q25, q75], dtype=float)
    var0 = max(float(np.var(x)) * 0.5, 1e-4)
    variances = np.array([var0, var0 * 1.5], dtype=float)
    pi = np.array([0.5, 0.5], dtype=float)
    A = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=float)
    n = len(x)

    for _ in range(n_iter):
        # Emission likelihoods (scaled per step for numerical stability)
        B = np.empty((n, 2), dtype=float)
        for s in (0, 1):
            v = max(variances[s], 1e-6)
            B[:, s] = np.exp(-0.5 * ((x - means[s]) ** 2) / v) / math.sqrt(2.0 * math.pi * v)
        B = np.maximum(B, 1e-300)

        alpha = np.zeros((n, 2), dtype=float)
        scale = np.zeros(n, dtype=float)
        alpha[0] = pi * B[0]
        scale[0] = max(float(alpha[0].sum()), 1e-300)
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            scale[t] = max(float(alpha[t].sum()), 1e-300)
            alpha[t] /= scale[t]

        beta = np.ones((n, 2), dtype=float)
        for t in range(n - 2, -1, -1):
            beta[t] = A @ (B[t + 1] * beta[t + 1])
            beta[t] /= scale[t + 1]

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

        xi_sum = np.zeros((2, 2), dtype=float)
        for t in range(n - 1):
            m = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A
            s_m = float(m.sum())
            if s_m > 0:
                xi_sum += m / s_m

        pi = np.clip(gamma[0], 1e-4, 1.0)
        pi /= pi.sum()
        A = np.clip(xi_sum + 1e-4, 1e-6, None)
        A /= A.sum(axis=1, keepdims=True)
        for s in (0, 1):
            w = gamma[:, s]
            ws = max(float(w.sum()), 1e-6)
            means[s] = float((w * x).sum() / ws)
            variances[s] = max(float((w * (x - means[s]) ** 2).sum() / ws), 1e-4)

    order = np.argsort(means)
    return GaussianHMMParams(
        startprob=pi[order],
        transmat=A[np.ix_(order, order)],
        means=means[order],
        variances=variances[order],
        backend='numpy_em',
    )


def fit_hmm_2state(
    train_obs: np.ndarray,
    *,
    n_iter: int = 100,
    random_state: int = 42,
    prefer_hmmlearn: bool = True,
) -> GaussianHMMParams:
    """Fit a 2-state 1D Gaussian HMM strictly on ``train_obs`` and canonically order states."""
    x = np.asarray(train_obs, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        raise ValueError(f'need at least 30 observations to fit HMM, got {len(x)}')

    if prefer_hmmlearn:
        try:
            from hmmlearn.hmm import GaussianHMM
            model = GaussianHMM(
                n_components=2,
                covariance_type='diag',
                n_iter=int(n_iter),
                random_state=int(random_state),
            )
            model.fit(x.reshape(-1, 1))
            means = model.means_.ravel().astype(float)
            variances = model.covars_.ravel().astype(float)
            order = np.argsort(means)
            return GaussianHMMParams(
                startprob=model.startprob_.astype(float)[order],
                transmat=model.transmat_.astype(float)[np.ix_(order, order)],
                means=means[order],
                variances=np.maximum(variances[order], 1e-6),
                backend='hmmlearn',
            )
        except ImportError:
            pass
    return _fit_numpy_em(x, n_iter=min(n_iter, 80))


def forward_filter(obs: np.ndarray, params: GaussianHMMParams) -> np.ndarray:
    """Strictly causal forward filter returning P(S_t = 1 | o_{1:t}) for each t."""
    x = np.asarray(obs, dtype=float)
    n = len(x)
    p_high = np.empty(n, dtype=float)
    alpha = params.startprob.copy()

    for t in range(n):
        prior = params.startprob if t == 0 else (alpha @ params.transmat)
        if not math.isfinite(x[t]):
            alpha = prior
        else:
            l0 = _log_gauss_pdf(float(x[t]), float(params.means[0]), float(params.variances[0]))
            l1 = _log_gauss_pdf(float(x[t]), float(params.means[1]), float(params.variances[1]))
            m = max(l0, l1)
            lik = np.array([math.exp(l0 - m), math.exp(l1 - m)], dtype=float)
            post = prior * lik
            s = float(post.sum())
            alpha = post / s if s > 0 else np.array([0.5, 0.5], dtype=float)
        p_high[t] = float(alpha[1])
    return p_high


def regime_label(p_high_vol: float) -> str:
    if p_high_vol >= 0.65:
        return 'high_vol'
    if p_high_vol <= 0.35:
        return 'low_vol'
    return 'transition'
