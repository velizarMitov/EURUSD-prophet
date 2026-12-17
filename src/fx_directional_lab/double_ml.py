"""Cross-fitted Double Machine Learning (Double ML) on ALFRED first-print G10 macro surprises.

Inspired by Stefan Jansen (ML4T Ch. 15, Causal Machine Learning / Chernozhukov et al.):
  1. Construct strictly causal macro surprises T_{i,t} from ALFRED first-print series
     (never revised future vintages).
  2. Chronologically cross-fit Ridge nuisance models m(W) for outcome Y and e(W) for
     treatment T given market confounders W (VIX, US equity return, carry, FX momentum).
  3. Estimate the causal effect vector theta = (T_tilde' T_tilde)^-1 T_tilde' Y_tilde
     with month-clustered moving-block bootstrap CIs.
  4. Evaluate out-of-sample walk-forward directional return of the causal score
     (H_macro.1) at Bonferroni alpha = 0.05 / 3.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import REPO, load_config, repo_path

TREATMENT_COLS = [
    'cpi_diff_surprise',
    'unemp_diff_surprise',
    'rate3m_diff_surprise',
    'yield10y_diff_surprise',
]

CONFOUNDER_COLS = [
    'vix_level',
    'us_equity_1m_return',
    'own_return_1m',
    'own_return_3m',
    'own_return_12m',
    'carry_3m_level',
    'slope_diff',
]


def _causal_ar1_surprise(series: pd.Series, min_obs: int = 12) -> pd.Series:
    """Strictly causal 1-step AR(1) innovation on a monthly series (expanding OLS)."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    for t in range(min_obs + 1, len(arr)):
        if not (np.isfinite(arr[t]) and np.isfinite(arr[t - 1])):
            continue
        hist_y = arr[1:t]
        hist_x = arr[:t - 1]
        ok = np.isfinite(hist_y) & np.isfinite(hist_x)
        if ok.sum() < min_obs:
            continue
        X = np.column_stack([np.ones(int(ok.sum())), hist_x[ok]])
        y = hist_y[ok]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = float(beta[0] + beta[1] * arr[t - 1])
        out[t] = float(arr[t] - pred)
    return pd.Series(out, index=series.index)


def filter_firstprint_by_publication(fp_df: pd.DataFrame, as_of_date: pd.Timestamp) -> pd.DataFrame:
    """Return only first-print rows whose publication_date <= as_of_date (no vintage leakage)."""
    df = fp_df.copy()
    pub = pd.to_datetime(df['publication_date'], errors='coerce')
    return df.loc[pub <= pd.Timestamp(as_of_date)].copy()


def build_macro_surprise_panel(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal G10 macro surprise treatments and confounders from panel_monthly."""
    df = panel_df.copy()
    df['month_end'] = pd.to_datetime(df['month_end'])
    df = df.sort_values(['pair', 'month_end']).reset_index(drop=True)

    # Note: panel_monthly uses Foreign-per-USD-inverted (XXXUSD) returns, where
    # positive fwd_logret_1m means Foreign currency appreciates vs USD.
    df['cpi_diff'] = df['for_cpi_yoy_pct'] - df['us_cpi_yoy_pct']
    df['unemp_diff'] = df['for_unemployment_rate'] - df['us_unemployment_rate']
    df['rate3m_diff'] = df['for_rate_3m'] - df['us_rate_3m']
    df['yield10y_diff'] = df['for_yield_10y'] - df['us_yield_10y']
    df['carry_3m_level'] = df['rate3m_diff']
    df['slope_diff'] = df['for_curve_slope'] - df['us_curve_slope']
    df['fwd_ret_1m_bps'] = df['fwd_logret_1m'].astype(float) * 1e4

    parts = []
    for pair, g in df.groupby('pair', sort=True):
        g = g.sort_values('month_end').copy()
        g['cpi_diff_surprise'] = _causal_ar1_surprise(g['cpi_diff'].diff())
        g['unemp_diff_surprise'] = _causal_ar1_surprise(g['unemp_diff'].diff())
        g['rate3m_diff_surprise'] = _causal_ar1_surprise(g['rate3m_diff'].diff())
        g['yield10y_diff_surprise'] = _causal_ar1_surprise(g['yield10y_diff'].diff())
        parts.append(g)

    out = pd.concat(parts, ignore_index=True)
    req = TREATMENT_COLS + CONFOUNDER_COLS + ['fwd_ret_1m_bps']
    out = out.dropna(subset=req).sort_values(['month_end', 'pair']).reset_index(drop=True)
    return out


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (X - mu) / sd
    A = np.column_stack([np.ones(len(Z)), Z])
    reg = np.eye(A.shape[1]) * float(alpha)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return beta, mu, sd


def _pred_ridge(X: np.ndarray, beta: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Z = (X - mu) / sd
    A = np.column_stack([np.ones(len(Z)), Z])
    return A @ beta


def fit_crossfit_dml(
    df: pd.DataFrame,
    treatment_cols: list[str] = TREATMENT_COLS,
    confounder_cols: list[str] = CONFOUNDER_COLS,
    outcome_col: str = 'fwd_ret_1m_bps',
    *,
    n_splits: int = 5,
    ridge_alpha: float = 10.0,
    block_months: int = 6,
    resamples: int = 4000,
    alpha: float = 0.05 / 3.0,
    seed: int = 20261219,
) -> dict:
    """Chronological cross-fitted Double ML partialling-out estimator."""
    months = np.sort(df['month_end'].unique())
    n_m = len(months)
    if n_m < max(n_splits * 4, 24):
        raise ValueError(f'need at least 24 months for DML cross-fitting, got {n_m}')

    month_to_fold = {}
    fold_edges = np.array_split(np.arange(n_m), int(n_splits))
    for fk, idxs in enumerate(fold_edges):
        for mi in idxs:
            month_to_fold[months[mi]] = fk
    folds = df['month_end'].map(month_to_fold).to_numpy(dtype=int)

    W = df[confounder_cols].to_numpy(dtype=float)
    T = df[treatment_cols].to_numpy(dtype=float)
    Y = df[outcome_col].to_numpy(dtype=float)

    # Standardise T globally on each training fold so theta is in bps per 1-SD surprise
    T_tilde = np.full_like(T, np.nan, dtype=float)
    Y_tilde = np.full_like(Y, np.nan, dtype=float)

    for fk in range(int(n_splits)):
        tr = folds != fk
        ev = folds == fk
        by, muy, sdy = _fit_ridge(W[tr], Y[tr], alpha=ridge_alpha)
        Y_tilde[ev] = Y[ev] - _pred_ridge(W[ev], by, muy, sdy)
        for j in range(T.shape[1]):
            t_sd = max(float(np.std(T[tr, j])), 1e-8)
            t_tr = T[tr, j] / t_sd
            t_ev = T[ev, j] / t_sd
            bt, mut, sdt = _fit_ridge(W[tr], t_tr, alpha=ridge_alpha)
            T_tilde[ev, j] = t_ev - _pred_ridge(W[ev], bt, mut, sdt)

    # Orthogonalised OLS estimate theta
    theta, *_ = np.linalg.lstsq(T_tilde, Y_tilde, rcond=None)

    # Month-clustered moving-block bootstrap CI for each causal theta_j
    df_res = pd.DataFrame({'m': df['month_end'].to_numpy(), 'y': Y_tilde})
    for j, col in enumerate(treatment_cols):
        df_res[f't{j}'] = T_tilde[:, j]
    m_groups = [g for _, g in df_res.groupby('m', sort=True)]
    rng = np.random.default_rng(int(seed))
    b = max(1, min(int(block_months), len(m_groups)))
    n_blocks = int(math.ceil(len(m_groups) / b))
    starts = rng.integers(0, len(m_groups) - b + 1, size=(int(resamples), n_blocks))
    idx_mat = (starts[:, :, None] + np.arange(b, dtype=int)[None, None, :]).reshape(int(resamples), n_blocks * b)[:, :len(m_groups)]

    # Pre-aggregate per-month Gram matrices (T'T and T'Y) for ultra-fast block bootstrap!
    p = len(treatment_cols)
    G_m = np.empty((len(m_groups), p, p), dtype=float)
    v_m = np.empty((len(m_groups), p), dtype=float)
    for mi, g in enumerate(m_groups):
        tm = g[[f't{j}' for j in range(p)]].to_numpy(dtype=float)
        ym = g['y'].to_numpy(dtype=float)
        G_m[mi] = tm.T @ tm
        v_m[mi] = tm.T @ ym

    boot_thetas = np.empty((int(resamples), p), dtype=float)
    reg_tiny = np.eye(p) * 1e-8
    for r in range(int(resamples)):
        sel = idx_mat[r]
        G_sum = G_m[sel].sum(axis=0) + reg_tiny
        v_sum = v_m[sel].sum(axis=0)
        boot_thetas[r] = np.linalg.solve(G_sum, v_sum)

    effects = {}
    for j, col in enumerate(treatment_cols):
        lo = float(np.quantile(boot_thetas[:, j], alpha / 2.0))
        hi = float(np.quantile(boot_thetas[:, j], 1.0 - alpha / 2.0))
        effects[col] = {
            'theta_bps_per_sd': round(float(theta[j]), 3),
            'ci_lower': round(lo, 3),
            'ci_upper': round(hi, 3),
            'significant': bool((lo > 0.0) or (hi < 0.0)),
        }
    return {
        'n_rows': int(len(df)),
        'n_months': int(n_m),
        'theta': theta,
        'effects': effects,
        'T_tilde': T_tilde,
        'Y_tilde': Y_tilde,
    }


def evaluate_macro_dml(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    panel_df: pd.DataFrame | None = None,
) -> dict:
    """Run causal Double ML estimation and strictly expanding OOS walk-forward H_macro.1."""
    cfg = cfg or load_config()
    fb = cfg['family_b']
    dcfg = fb['dml']
    alpha = float(fb['alpha'])
    block_m = int(fb['block_months'])
    resamples = int(fb['resamples'])
    seed = int(fb['seed'])
    ridge_a = float(dcfg['ridge_alpha'])
    min_tr_m = int(dcfg['min_train_months'])

    if panel_df is None:
        panel_df = pd.read_csv(repo_path(cfg['paths']['macro_panel'], repo))

    data = build_macro_surprise_panel(panel_df)
    dml_full = fit_crossfit_dml(
        data,
        n_splits=int(dcfg['n_splits']),
        ridge_alpha=ridge_a,
        block_months=block_m,
        resamples=resamples,
        alpha=alpha,
        seed=seed,
    )

    # Strictly causal expanding walk-forward OOS test (H_macro.1):
    # At each month t >= min_tr_m, fit nuisance & theta ONLY on months < t (with 1-month purge),
    # predict causal directional score for month t across all available G10 pairs.
    months = np.sort(data['month_end'].unique())
    W_all = data[CONFOUNDER_COLS].to_numpy(dtype=float)
    T_all = data[TREATMENT_COLS].to_numpy(dtype=float)
    Y_all = data['fwd_ret_1m_bps'].to_numpy(dtype=float)
    m_all = data['month_end'].to_numpy()

    oos_month_rets = []
    oos_hits = []
    n_trades = 0
    for mi in range(min_tr_m + 1, len(months)):
        cur_m = months[mi]
        # 1-month purge so train targets (month_t -> month_{t+1}) never overlap cur_m
        tr_mask = m_all < months[mi - 1]
        ev_mask = m_all == cur_m
        if tr_mask.sum() < 120 or ev_mask.sum() == 0:
            continue

        by, muy, sdy = _fit_ridge(W_all[tr_mask], Y_all[tr_mask], alpha=ridge_a)
        y_res_tr = Y_all[tr_mask] - _pred_ridge(W_all[tr_mask], by, muy, sdy)
        t_res_tr = np.empty_like(T_all[tr_mask])
        t_res_ev = np.empty_like(T_all[ev_mask])
        for j in range(T_all.shape[1]):
            t_sd = max(float(np.std(T_all[tr_mask, j])), 1e-8)
            bt, mut, sdt = _fit_ridge(W_all[tr_mask], T_all[tr_mask, j] / t_sd, alpha=ridge_a)
            t_res_tr[:, j] = T_all[tr_mask, j] / t_sd - _pred_ridge(W_all[tr_mask], bt, mut, sdt)
            t_res_ev[:, j] = T_all[ev_mask, j] / t_sd - _pred_ridge(W_all[ev_mask], bt, mut, sdt)

        theta_t = np.linalg.solve(t_res_tr.T @ t_res_tr + np.eye(t_res_tr.shape[1]) * 1e-4, t_res_tr.T @ y_res_tr)
        scores = t_res_ev @ theta_t
        sgn = np.where(scores >= 0.0, 1.0, -1.0)
        rets = sgn * Y_all[ev_mask]
        oos_month_rets.append(float(np.mean(rets)))
        oos_hits.extend((rets > 0.0).astype(float).tolist())
        n_trades += int(len(rets))

    m_arr = np.asarray(oos_month_rets, dtype=float)
    n_oos_m = len(m_arr)
    point = float(np.mean(m_arr)) if n_oos_m else None
    ci_lo = ci_hi = None
    if n_oos_m >= max(block_m, 12):
        rng = np.random.default_rng(seed + 11)
        b = max(1, min(block_m, n_oos_m))
        nb = int(math.ceil(n_oos_m / b))
        starts = rng.integers(0, n_oos_m - b + 1, size=(resamples, nb))
        idx = (starts[:, :, None] + np.arange(b, dtype=int)[None, None, :]).reshape(resamples, nb * b)[:, :n_oos_m]
        boots = m_arr[idx].mean(axis=1)
        ci_lo = float(np.quantile(boots, alpha / 2.0))
        ci_hi = float(np.quantile(boots, 1.0 - alpha / 2.0))

    return {
        'cell_id': 'H_macro.1',
        'family': fb['name'],
        'title': 'Cross-Fitted Double ML on ALFRED First-Print G10 Macro Surprises (1M)',
        'metric': 'mean_oos_bps_per_month',
        'n_trades': int(n_trades),
        'n_months': int(n_oos_m),
        'win_rate': round(float(np.mean(oos_hits)), 4) if oos_hits else None,
        'value': round(point, 3) if point is not None else None,
        'ci_lower': round(ci_lo, 3) if ci_lo is not None else None,
        'ci_upper': round(ci_hi, 3) if ci_hi is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (ci_lo is not None and ci_lo > 0.0) else 'DROP',
        'causal_effects': dml_full['effects'],
    }
