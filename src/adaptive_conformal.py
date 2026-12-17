"""Adaptive Conformal Inference (ACI; Gibbs & Candes 2021) for daily EUR/USD intervals.

Independent research family (``aci_intervals``) benchmarking strictly causal
online Adaptive Conformal Inference against the project's static Student-t
champion ``Student-t(nu, 0, c_t * sigma_calendar)`` on the identical euro-era
dataset and split (train [0:70%], validation arbiter [70%:80%], one-shot test
[80%:100%]).

Method (zero look-ahead):
  * Conformity score on settled day t: s_t = |r_{t+1}| / sigma_cal[t].
  * At step t, compute quantile q_t = Quantile_{1 - alpha_t}(s_{t-W : t}) over
    strictly PAST scores, and emit symmetric interval [-q_t*sigma_t, +q_t*sigma_t].
  * After observing y_t = |r_{t+1}|:
        err_t = 1{y_t > q_t * sigma_t}
        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.50)
  * Default hyperparameters fixed in advance (never tuned on validation):
    window W = 250 trading days (~1 year), step size gamma = 0.01.

Primary strictly proper scoring rule: Winkler interval score (lower is better):
    W_alpha(h_t; y_t) = 2 * h_t + (2 / alpha) * max(0, y_t - h_t)

Registered hypotheses (family_size = 2, alpha_bonf = 0.025, 97.5% block CI):
  1. H_aci.1: ACI 80% interval beats static Student-t 80% on validation Winkler score.
  2. H_aci.2: ACI 95% interval beats static Student-t 95% on validation Winkler score.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
from scipy.stats import t as student_t

from src.calendar_volatility import (
    CalendarVolatilityModel,
    build_daily_dataset,
    chronological_masks,
)
from src.density_model import fit_student_t_link

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, 'results', 'aci_intervals')
DEFAULT_WINDOW = 250
DEFAULT_GAMMA = 0.01
FAMILY_SIZE = 2
ALPHA_BONF = 0.05 / FAMILY_SIZE  # 0.025


def winkler_score(y_abs: np.ndarray, half_width: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly proper Winkler score for symmetric interval [-h, +h] around 0."""
    y = np.asarray(y_abs, dtype=float)
    h = np.asarray(half_width, dtype=float)
    return 2.0 * h + (2.0 / alpha) * np.maximum(0.0, y - h)


def run_aci_path(
    y_abs: np.ndarray,
    sigma: np.ndarray,
    *,
    alpha: float,
    window: int = DEFAULT_WINDOW,
    gamma: float = DEFAULT_GAMMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal online ACI half-widths h_t and adaptive alpha_t path.

    Entry t uses ONLY conformity scores from indices < t (never t itself).
    Returns (half_widths, alpha_path), plus the final state for t = len(y_abs)
    can be obtained via ``aci_next_multiplier``.
    """
    y = np.asarray(y_abs, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-8)
    n = len(y)
    scores = y / s

    h = np.full(n, np.nan, dtype=float)
    a_path = np.full(n, alpha, dtype=float)
    alpha_t = float(alpha)

    for t in range(n):
        a_path[t] = alpha_t
        if t >= 30:
            lo = max(0, t - window)
            past = scores[lo:t]
            past = past[np.isfinite(past)]
            if len(past) >= 20:
                q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
                q_mult = float(np.quantile(past, q_level))
                h[t] = q_mult * s[t]
                if np.isfinite(y[t]):
                    err = 1.0 if y[t] > h[t] else 0.0
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.005, 0.50))
    return h, a_path


def aci_next_multiplier(
    past_y_abs: np.ndarray,
    past_sigma: np.ndarray,
    *,
    alpha: float,
    window: int = DEFAULT_WINDOW,
    gamma: float = DEFAULT_GAMMA,
) -> dict:
    """Compute the causal ACI multiplier for the NEXT unseen session (t = N)."""
    y = np.asarray(past_y_abs, dtype=float)
    s = np.maximum(np.asarray(past_sigma, dtype=float), 1e-8)
    scores = y / s
    alpha_t = float(alpha)

    for t in range(len(y)):
        if t >= 30:
            lo = max(0, t - window)
            past = scores[lo:t]
            past = past[np.isfinite(past)]
            if len(past) >= 20:
                q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
                ht = float(np.quantile(past, q_level)) * s[t]
                if np.isfinite(y[t]):
                    err = 1.0 if y[t] > ht else 0.0
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.005, 0.50))

    tail = scores[max(0, len(scores) - window):]
    tail = tail[np.isfinite(tail)]
    q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
    mult = float(np.quantile(tail, q_level)) if len(tail) >= 20 else float('nan')
    return {
        'nominal_coverage': round(1.0 - alpha, 3),
        'alpha_t': round(alpha_t, 4),
        'multiplier': round(mult, 4) if np.isfinite(mult) else None,
    }


def _bootstrap_winkler_diff(
    w_base: np.ndarray,
    w_chal: np.ndarray,
    *,
    block_len: int = 5,
    n_boot: int = 5000,
    alpha: float = ALPHA_BONF,
    seed: int = 20261220,
) -> dict:
    """Moving-block bootstrap on mean(W_base - W_chal); positive favours challenger."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(w_base, dtype=float) - np.asarray(w_chal, dtype=float)
    ok = np.isfinite(diff)
    diff = diff[ok]
    n = len(diff)
    n_blocks = max(1, n // block_len)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, max(1, n - block_len), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])
        idx = idx[idx < n]
        draws[i] = diff[idx].mean()
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        'delta_winkler': float(diff.mean()),
        'ci_low': float(lo),
        'ci_high': float(hi),
        'excludes_zero': bool(lo > 0 or hi < 0),
    }


def run_study(features_csv: str = 'results/eurusd_features.csv', out_dir: str = OUT_DIR) -> dict:
    df = build_daily_dataset(features_csv)
    tr, va, te = chronological_masks(len(df))
    r_pct = df['log_return_pct'].to_numpy(dtype=float)
    y_abs = df['target_volatility_pct'].to_numpy(dtype=float)
    y_signed = np.concatenate([r_pct[1:], [np.nan]])
    dow = df['dow'].to_numpy(dtype=int)

    cal = CalendarVolatilityModel(use_dow=True).fit(r_pct, y_abs, dow, tr)
    sigma_cal = cal.predict(r_pct, dow)

    ok_tr = tr & np.isfinite(y_signed)
    nu, c_t = fit_student_t_link(y_signed[ok_tr], sigma_cal[ok_tr])

    results = {'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'nu': round(float(nu), 4), 'c_t': round(float(c_t), 4),
               'window': DEFAULT_WINDOW, 'gamma': DEFAULT_GAMMA, 'alpha_bonf': ALPHA_BONF,
               'levels': {}}
    rows = []
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')

    for idx_h, (label, alpha) in enumerate((('80pct', 0.20), ('95pct', 0.05)), start=1):
        h_static = float(student_t.ppf(1.0 - alpha / 2.0, nu)) * c_t * sigma_cal
        h_aci, a_path = run_aci_path(y_abs, sigma_cal, alpha=alpha)

        w_static = winkler_score(y_abs, h_static, alpha)
        w_aci = winkler_score(y_abs, h_aci, alpha)

        b_val = _bootstrap_winkler_diff(w_static[va], w_aci[va], seed=20261220 + idx_h)
        b_test = _bootstrap_winkler_diff(w_static[te], w_aci[te], seed=20261230 + idx_h)
        verdict = 'KEEP' if b_val['ci_low'] > 0 else 'DROP'

        def _blk(mask):
            return {
                'n': int(mask.sum()),
                'static_winkler': round(float(np.nanmean(w_static[mask])), 5),
                'aci_winkler': round(float(np.nanmean(w_aci[mask])), 5),
                'static_coverage': round(float(np.nanmean(y_abs[mask] <= h_static[mask])), 4),
                'aci_coverage': round(float(np.nanmean(y_abs[mask] <= h_aci[mask])), 4),
                'static_mean_width': round(float(np.nanmean(2.0 * h_static[mask])), 4),
                'aci_mean_width': round(float(np.nanmean(2.0 * h_aci[mask])), 4),
            }

        results['levels'][label] = {
            'nominal_coverage': round(1.0 - alpha, 2),
            'validation': {**_blk(va), **b_val, 'verdict': verdict},
            'test_oneshot': {**_blk(te), **b_test},
            'final_alpha_t': round(float(a_path[-1]), 4),
        }
        rows.append({
            'n': idx_h, 'date': today, 'hypothesis': f'H_aci.{idx_h}_aci_{label}_vs_static_student_t',
            'arbiter': 'validation[70:80]', 'n_rows': int(va.sum()),
            'delta_winkler': f"{b_val['delta_winkler']:.6f}",
            'ci_low': f"{b_val['ci_low']:.6f}", 'ci_high': f"{b_val['ci_high']:.6f}",
            'alpha': ALPHA_BONF, 'verdict': verdict,
            'val_cov_static': results['levels'][label]['validation']['static_coverage'],
            'val_cov_aci': results['levels'][label]['validation']['aci_coverage'],
            'test_delta_winkler': f"{b_test['delta_winkler']:.6f}",
            'test_cov_static': results['levels'][label]['test_oneshot']['static_coverage'],
            'test_cov_aci': results['levels'][label]['test_oneshot']['aci_coverage'],
        })

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(results, fh, indent=2)
        fh.write('\n')
    with open(os.path.join(out_dir, 'aci_intervals_hypothesis_log.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return results


if __name__ == '__main__':
    print(json.dumps(run_study(), indent=2))
