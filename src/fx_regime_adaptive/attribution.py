"""Exact additive feature attribution (linear/Kalman decomposition + CatBoost SHAP).

Linear and Kalman attributions are pure numpy and satisfy
``baseline + sum(contributions.values()) == prediction`` to machine precision.
TreeSHAP attribution for CatBoost uses ``shap.TreeExplainer`` inside
``.venv-fx-lab`` with a fallback to CatBoost's native ``ShapValues``.
"""

from __future__ import annotations

import numpy as np


def summarize_drivers(contributions: dict[str, float], top_k: int = 3) -> tuple[list[dict], list[dict]]:
    """Return top positive and top negative contributors sorted by magnitude."""
    pos = sorted(
        [(k, float(v)) for k, v in contributions.items() if v > 0],
        key=lambda kv: kv[1],
        reverse=True,
    )[:top_k]
    neg = sorted(
        [(k, float(v)) for k, v in contributions.items() if v < 0],
        key=lambda kv: kv[1],
    )[:top_k]
    return (
        [{'feature': k, 'value': round(v, 6)} for k, v in pos],
        [{'feature': k, 'value': round(v, 6)} for k, v in neg],
    )


def linear_attribution(
    x_row: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    x_mean: np.ndarray,
    feature_names: list[str],
    *,
    method: str = 'linear_exact',
    top_k: int = 3,
) -> dict:
    """Exact additive decomposition for a linear model ``y_hat = intercept + coef @ x``."""
    x = np.asarray(x_row, dtype=float).ravel()
    w = np.asarray(coef, dtype=float).ravel()
    mu = np.asarray(x_mean, dtype=float).ravel()
    if not (len(x) == len(w) == len(mu) == len(feature_names)):
        raise ValueError('dimension mismatch in linear_attribution')

    baseline = float(intercept + float(np.dot(w, mu)))
    prediction = float(intercept + float(np.dot(w, x)))
    raw_contrib = w * (x - mu)
    contributions = {name: float(val) for name, val in zip(feature_names, raw_contrib)}
    additivity_err = abs((baseline + sum(contributions.values())) - prediction)
    top_pos, top_neg = summarize_drivers(contributions, top_k=top_k)
    return {
        'method': method,
        'baseline': baseline,
        'prediction': prediction,
        'additivity_error': float(additivity_err),
        'contributions': {k: round(v, 6) for k, v in contributions.items()},
        'top_positive': top_pos,
        'top_negative': top_neg,
    }


def kalman_attribution(
    x_row: np.ndarray,
    theta_prior: np.ndarray,
    x_mean: np.ndarray,
    feature_names: list[str],
    *,
    top_k: int = 3,
) -> dict:
    """Exact additive decomposition for Kalman HAR-X where ``theta_prior = [intercept, w...]``."""
    th = np.asarray(theta_prior, dtype=float).ravel()
    return linear_attribution(
        x_row=x_row,
        coef=th[1:],
        intercept=float(th[0]),
        x_mean=x_mean,
        feature_names=feature_names,
        method='kalman_exact',
        top_k=top_k,
    )


def catboost_shap_attribution(
    model,
    x_row: np.ndarray,
    feature_names: list[str],
    *,
    top_k: int = 3,
) -> dict:
    """Exact TreeSHAP attribution for a fitted CatBoostRegressor."""
    x2d = np.asarray(x_row, dtype=float).reshape(1, -1)
    pred = float(np.asarray(model.predict(x2d), dtype=float).ravel()[0])

    baseline = None
    vals = None
    method = None
    try:
        import shap  # noqa: PLC0415 -- isolated to .venv-fx-lab worker calls

        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(x2d), dtype=float).ravel()
        ev = explainer.expected_value
        baseline = float(np.asarray(ev, dtype=float).ravel()[0])
        vals = sv
        method = 'shap_tree_explainer'
    except Exception:
        from catboost import Pool  # noqa: PLC0415

        sv_all = np.asarray(model.get_feature_importance(Pool(x2d), type='ShapValues'), dtype=float)[0]
        vals = sv_all[:-1]
        baseline = float(sv_all[-1])
        method = 'catboost_native_shap'

    contributions = {name: float(v) for name, v in zip(feature_names, vals)}
    additivity_err = abs((baseline + sum(contributions.values())) - pred)
    top_pos, top_neg = summarize_drivers(contributions, top_k=top_k)
    return {
        'method': method,
        'baseline': baseline,
        'prediction': pred,
        'additivity_error': float(additivity_err),
        'contributions': {k: round(v, 6) for k, v in contributions.items()},
        'top_positive': top_pos,
        'top_negative': top_neg,
    }
