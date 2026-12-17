"""Read-only Population Stability Index (PSI) feature and prediction drift monitor.

Pure numpy/pandas implementation — safe to import from both the main server
environment and the isolated ``.venv-fx-lab`` worker. Never mutates files or
executes any model.
"""

from __future__ import annotations

import numpy as np


def compute_psi(
    reference: np.ndarray,
    recent: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index using reference-quantile bin edges.

    Handles both continuous features (quantile bins with ``-inf/+inf`` outer
    guards) and low-cardinality discrete indicators (e.g. ``is_fomc_day``).
    """
    ref = np.asarray(reference, dtype=float)
    rec = np.asarray(recent, dtype=float)
    ref = ref[np.isfinite(ref)]
    rec = rec[np.isfinite(rec)]
    if len(ref) == 0 or len(rec) == 0:
        return 0.0

    uniq_ref = np.unique(ref)
    if len(uniq_ref) <= 2:
        # Binary / constant feature: compare discrete categories directly
        cats = np.unique(np.concatenate([uniq_ref, np.unique(rec)]))
        ref_counts = np.array([(ref == c).sum() for c in cats], dtype=float)
        rec_counts = np.array([(rec == c).sum() for c in cats], dtype=float)
    else:
        qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
        edges = np.unique(np.quantile(ref, qs))
        if len(edges) < 3:
            cats = np.unique(np.concatenate([uniq_ref, np.unique(rec)]))
            ref_counts = np.array([(ref == c).sum() for c in cats], dtype=float)
            rec_counts = np.array([(rec == c).sum() for c in cats], dtype=float)
        else:
            inner = edges[1:-1]
            bins = np.concatenate(([-np.inf], inner, [np.inf]))
            ref_counts, _ = np.histogram(ref, bins=bins)
            rec_counts, _ = np.histogram(rec, bins=bins)
            ref_counts = ref_counts.astype(float)
            rec_counts = rec_counts.astype(float)

    # Jeffreys smoothing (+0.5 per bin) prevents single-empty-bin PSI blowups on 30-day windows
    smooth = 0.5
    k = len(ref_counts)
    ref_p = (ref_counts + smooth) / (float(len(ref)) + smooth * k)
    rec_p = (rec_counts + smooth) / (float(len(rec)) + smooth * k)
    ref_p = np.clip(ref_p, eps, None)
    rec_p = np.clip(rec_p, eps, None)
    psi = float(np.sum((rec_p - ref_p) * np.log(rec_p / ref_p)))
    return max(0.0, psi)


def assess_feature_drift(
    ref_df,
    recent_df,
    feature_cols: list[str],
    *,
    n_bins: int = 10,
    warn_psi: float = 0.10,
    error_psi: float = 0.25,
    min_recent: int = 10,
) -> dict:
    """Assess PSI across ``feature_cols`` between reference and recent windows."""
    n_ref = len(ref_df)
    n_rec = len(recent_df)
    if n_rec < int(min_recent) or n_ref < max(int(n_bins), 20):
        return {
            'available': False,
            'level': 'ok',
            'reason': 'insufficient_history',
            'n_reference': int(n_ref),
            'n_recent': int(n_rec),
            'max_psi': 0.0,
            'worst_feature': None,
            'per_feature': {},
        }

    per_feature: dict[str, float] = {}
    for col in feature_cols:
        if col in ref_df.columns and col in recent_df.columns:
            val = compute_psi(ref_df[col].to_numpy(dtype=float), recent_df[col].to_numpy(dtype=float), n_bins=n_bins)
            per_feature[col] = round(val, 5)

    if not per_feature:
        return {
            'available': False,
            'level': 'ok',
            'reason': 'no_matching_features',
            'n_reference': int(n_ref),
            'n_recent': int(n_rec),
            'max_psi': 0.0,
            'worst_feature': None,
            'per_feature': {},
        }

    worst_feature = max(per_feature, key=per_feature.get)
    max_psi = float(per_feature[worst_feature])
    if max_psi >= float(error_psi):
        level = 'error'
    elif max_psi >= float(warn_psi):
        level = 'warn'
    else:
        level = 'ok'

    return {
        'available': True,
        'level': level,
        'n_reference': int(n_ref),
        'n_recent': int(n_rec),
        'max_psi': round(max_psi, 5),
        'worst_feature': worst_feature,
        'warn_psi': float(warn_psi),
        'error_psi': float(error_psi),
        'per_feature': per_feature,
    }


def assess_multi_pair_drift(
    aligned_dfs: dict,
    feature_cols: list[str],
    *,
    recent_days: int = 30,
    n_bins: int = 10,
    warn_psi: float = 0.10,
    error_psi: float = 0.25,
    min_recent: int = 10,
    pred_series: dict[str, np.ndarray] | None = None,
) -> dict:
    """Compute per-pair feature (and optional prediction) PSI across all 6 majors."""
    pair_reports: dict[str, dict] = {}
    worst_psi = -1.0
    worst_pair = None
    worst_feature = None
    overall_level = 'ok'
    rank = {'ok': 0, 'warn': 1, 'error': 2}

    for pair, df in aligned_dfs.items():
        if len(df) <= recent_days:
            rep = assess_feature_drift(
                df.iloc[:0], df, feature_cols,
                n_bins=n_bins, warn_psi=warn_psi, error_psi=error_psi, min_recent=min_recent,
            )
        else:
            ref = df.iloc[:-recent_days]
            rec = df.iloc[-recent_days:]
            rep = assess_feature_drift(
                ref, rec, feature_cols,
                n_bins=n_bins, warn_psi=warn_psi, error_psi=error_psi, min_recent=min_recent,
            )
        if pred_series and pair in pred_series:
            arr = np.asarray(pred_series[pair], dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr) > recent_days and recent_days >= min_recent:
                p_psi = round(compute_psi(arr[:-recent_days], arr[-recent_days:], n_bins=n_bins), 5)
                rep['prediction_psi'] = p_psi
                if p_psi > rep['max_psi']:
                    rep['max_psi'] = p_psi
                    rep['worst_feature'] = 'prediction'
                    if p_psi >= error_psi:
                        rep['level'] = 'error'
                    elif p_psi >= warn_psi and rep['level'] == 'ok':
                        rep['level'] = 'warn'

        pair_reports[pair] = rep
        if rank[rep['level']] > rank[overall_level]:
            overall_level = rep['level']
        if rep.get('available') and rep['max_psi'] > worst_psi:
            worst_psi = float(rep['max_psi'])
            worst_pair = pair
            worst_feature = rep['worst_feature']

    any_avail = any(r.get('available') for r in pair_reports.values())
    return {
        'available': any_avail,
        'level': overall_level,
        'max_psi': round(max(0.0, worst_psi), 5) if any_avail else 0.0,
        'worst_pair': worst_pair,
        'worst_feature': worst_feature,
        'warn_psi': float(warn_psi),
        'error_psi': float(error_psi),
        'recent_days': int(recent_days),
        'pairs': pair_reports,
    }
