"""Lopez de Prado Hierarchical Risk Parity (HRP) — Stefan Jansen ML4T Ch. 17.

Steps:
  1. Metric correlation distance d_ij = sqrt(0.5 * (1 - rho_ij)) + single-linkage tree.
  2. Quasi-diagonalization (leaf ordering of the linkage matrix).
  3. Recursive bisection using inverse-variance cluster risk allocation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    diag = np.maximum(np.diag(sub), 1e-12)
    ivp = (1.0 / diag)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def compute_hrp(returns_df: pd.DataFrame) -> dict:
    """Compute HRP weights, correlation matrix, diversification ratio, and vol comparison."""
    df = returns_df.dropna().copy()
    names = list(df.columns)
    n_assets = len(names)
    if n_assets < 2 or len(df) < 20:
        raise ValueError(f'need at least 2 assets and 20 aligned rows, got {n_assets}x{len(df)}')

    cov_df = df.cov()
    corr_df = df.corr().clip(-1.0, 1.0)
    cov = cov_df.to_numpy(dtype=float)
    corr = corr_df.to_numpy(dtype=float)

    # 1. Tree clustering on metric correlation distance
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method='single')

    # 2. Quasi-diagonalization (ordered leaf indices)
    order = [int(i) for i in leaves_list(link)]

    # 3. Recursive bisection
    weights = np.ones(n_assets, dtype=float)
    clusters = [order]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left = cl[:mid]
            right = cl[mid:]
            v_l = _cluster_var(cov, left)
            v_r = _cluster_var(cov, right)
            alpha = 1.0 - v_l / max(v_l + v_r, 1e-12)
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = np.maximum(weights, 0.0)
    weights /= float(weights.sum())

    # Portfolio diagnostics (annualised vol, Diversification Ratio, Effective Bets)
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    hrp_port_vol = math.sqrt(max(float(weights @ cov @ weights), 1e-12))
    ew = np.full(n_assets, 1.0 / n_assets, dtype=float)
    ew_port_vol = math.sqrt(max(float(ew @ cov @ ew), 1e-12))

    div_ratio = float((weights @ vols) / hrp_port_vol)
    n_eff = float(1.0 / max(float(np.sum(weights ** 2)), 1e-12))
    vol_reduction_pct = 100.0 * (hrp_port_vol - ew_port_vol) / max(ew_port_vol, 1e-12)

    return {
        'n_days': int(len(df)),
        'ordered_assets': [names[i] for i in order],
        'weights': {names[i]: round(float(weights[i]), 6) for i in range(n_assets)},
        'equal_weight': round(1.0 / n_assets, 6),
        'hrp_ann_vol_pct': round(hrp_port_vol * math.sqrt(252.0) * 100.0, 2),
        'equal_weight_ann_vol_pct': round(ew_port_vol * math.sqrt(252.0) * 100.0, 2),
        'vol_reduction_vs_ew_pct': round(vol_reduction_pct, 2),
        'diversification_ratio': round(div_ratio, 3),
        'effective_bets': round(n_eff, 2),
        'correlation_matrix': {
            names[i]: {names[j]: round(float(corr[i, j]), 3) for j in range(n_assets)}
            for i in range(n_assets)
        },
    }
