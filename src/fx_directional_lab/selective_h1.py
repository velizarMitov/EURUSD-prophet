"""Family A evaluator: Selective H1 + Volatility Gate, FracDiff, Range Bars, and 4H Hold.

Every intraday trading cell is scored strictly NET of the empirical 75th-percentile
hour-of-day EUR/USD spread plus configured slippage, excluding Berlin rollover hours
(22:00, 23:00, 00:00). Statistical inference uses 5-day moving-block bootstrap over
calendar trading days at Bonferroni alpha = 0.05 / 4 = 0.0125.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from . import REPO, load_config, repo_path
from .costs import bar_cost_bps, is_rollover_hour, load_hourly_cost_bps
from .fracdiff import fracdiff_series, select_min_d
from .range_bars import build_range_bars, calibrate_range_threshold, compute_range_bar_features


def day_block_bootstrap_mean(
    dates: np.ndarray,
    values: np.ndarray,
    *,
    block_days: int = 5,
    resamples: int = 4000,
    alpha: float = 0.0125,
    seed: int = 20261218,
    weights: np.ndarray | None = None,
) -> dict:
    """Two-sided (1 - alpha) moving-block bootstrap over calendar trading days.

    Aggregates per-trade (or per-bar) values by day so overlapping/clustered
    intraday bars cannot inflate effective sample size.
    """
    vals = np.asarray(values, dtype=float)
    w = np.ones(len(vals), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    vals = vals[ok]
    w = w[ok]
    dts = pd.to_datetime(dates)[ok].normalize()

    n_obs = int(len(vals))
    if n_obs < 15:
        return {'n_obs': n_obs, 'n_days': 0, 'mean': None, 'ci_lower': None, 'ci_upper': None}

    df = pd.DataFrame({'d': dts, 'vw': vals * w, 'w': w}).groupby('d', sort=True).sum()
    day_vw = df['vw'].to_numpy(dtype=float)
    day_w = df['w'].to_numpy(dtype=float)
    n_days = len(day_vw)
    point = float(day_vw.sum() / max(day_w.sum(), 1e-12))
    if n_days < max(block_days, 10):
        return {'n_obs': n_obs, 'n_days': n_days, 'mean': point, 'ci_lower': None, 'ci_upper': None}

    rng = np.random.default_rng(int(seed))
    b = max(1, min(int(block_days), n_days))
    n_blocks = int(math.ceil(n_days / b))
    starts = rng.integers(0, n_days - b + 1, size=(int(resamples), n_blocks))
    idx = (starts[:, :, None] + np.arange(b, dtype=int)[None, None, :]).reshape(int(resamples), n_blocks * b)[:, :n_days]
    num = day_vw[idx].sum(axis=1)
    den = np.maximum(day_w[idx].sum(axis=1), 1e-12)
    boots = num / den
    return {
        'n_obs': n_obs,
        'n_days': int(n_days),
        'mean': point,
        'ci_lower': float(np.quantile(boots, alpha / 2.0)),
        'ci_upper': float(np.quantile(boots, 1.0 - alpha / 2.0)),
    }


def _make_lgbm(seed: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=60,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=int(seed),
        n_jobs=1,
        verbose=-1,
    )


def _expanding_splits(
    n: int,
    *,
    n_folds: int = 5,
    min_train_frac: float = 0.45,
    purge: int = 4,
    embargo: int = 24,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return list of (fit_idx, val_idx, eval_idx) with purge + embargo boundaries."""
    first_eval = int(n * float(min_train_frac))
    rem = n - first_eval
    step = max(1, rem // int(n_folds))
    splits = []
    for k in range(int(n_folds)):
        ev_start = first_eval + k * step
        ev_end = n if k == int(n_folds) - 1 else min(n, ev_start + step)
        tr_end = ev_start - int(purge) - int(embargo)
        if tr_end < 300 or (ev_end - ev_start) < 40:
            continue
        val_len = max(80, int(tr_end * 0.15))
        fit_end = tr_end - val_len - int(purge)
        if fit_end < 200:
            continue
        splits.append((
            np.arange(0, fit_end, dtype=int),
            np.arange(fit_end + int(purge), tr_end, dtype=int),
            np.arange(ev_start, ev_end, dtype=int),
        ))
    return splits


def _build_h1_base_frame(h1_df: pd.DataFrame, hold_hours: int = 4) -> tuple[pd.DataFrame, list[str]]:
    df = h1_df.copy()
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df = df.sort_values('time').drop_duplicates('time', keep='last').reset_index(drop=True)

    o = df['open'].to_numpy(dtype=float)
    h = df['high'].to_numpy(dtype=float)
    l = df['low'].to_numpy(dtype=float)
    c = df['close'].to_numpy(dtype=float)
    v = df['tick_volume'].to_numpy(dtype=float) if 'tick_volume' in df.columns else np.ones(len(df))
    log_c = np.log(np.maximum(c, 1e-12))

    ret1 = pd.Series(np.diff(log_c, prepend=np.nan))
    hl = np.log(np.maximum(h, 1e-12) / np.maximum(l, 1e-12))
    park = pd.Series(hl / math.sqrt(4.0 * math.log(2.0)))
    rng = np.maximum(h - l, 1e-12)
    hr = df['time'].dt.hour.to_numpy(dtype=int)
    dow = df['time'].dt.dayofweek.to_numpy(dtype=float)

    base = pd.DataFrame({
        'ret1': ret1.to_numpy(),
        'ret2': ret1.shift(1).to_numpy(),
        'ret3': ret1.shift(2).to_numpy(),
        'ret6': ret1.rolling(6).sum().to_numpy(),
        'ret12': ret1.rolling(12).sum().to_numpy(),
        'ret24': ret1.rolling(24).sum().to_numpy(),
        'vol6': ret1.rolling(6).std().to_numpy(),
        'vol24': ret1.rolling(24).std().to_numpy(),
        'park6': park.rolling(6).mean().to_numpy(),
        'park24': park.rolling(24).mean().to_numpy(),
        'body_ratio': (c - o) / rng,
        'close_loc': (c - l) / rng - 0.5,
        'vol_rel': np.log1p(v) - pd.Series(np.log1p(v)).rolling(24).mean().to_numpy(),
        'hour_sin': np.sin(2.0 * np.pi * hr / 24.0),
        'hour_cos': np.cos(2.0 * np.pi * hr / 24.0),
        'dow': dow,
    })
    feat_cols = list(base.columns)
    base['time'] = df['time'].to_numpy()
    base['hour'] = hr
    base['log_close'] = log_c
    base['next_1h_bps'] = (pd.Series(log_c).shift(-1) - pd.Series(log_c)).to_numpy() * 1e4
    base['next_nh_bps'] = (pd.Series(log_c).shift(-int(hold_hours)) - pd.Series(log_c)).to_numpy() * 1e4
    base['y_1h'] = (base['next_1h_bps'] > 0.0).astype(float)
    base['y_nh'] = (base['next_nh_bps'] > 0.0).astype(float)
    base = base.dropna().reset_index(drop=True)
    return base, feat_cols


def _fit_vol_gate_ridge(df: pd.DataFrame, train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
    """Predict expected |next 1H return| in bps using causal Ridge + hour-of-day dummies."""
    def _design(sub: pd.DataFrame) -> np.ndarray:
        hrs = sub['hour'].to_numpy(dtype=int)
        oh = np.eye(24, dtype=float)[hrs % 24]
        core = np.column_stack([
            np.log(np.maximum(sub['park6'].to_numpy(dtype=float), 1e-6)),
            np.log(np.maximum(sub['park24'].to_numpy(dtype=float), 1e-6)),
            np.log(np.maximum(sub['vol6'].to_numpy(dtype=float), 1e-6)),
            np.log(np.maximum(sub['vol24'].to_numpy(dtype=float), 1e-6)),
        ])
        return np.column_stack([np.ones(len(sub), dtype=float), core, oh])

    A_tr = _design(df.iloc[train_idx])
    y_tr = np.log(np.abs(df['next_1h_bps'].to_numpy(dtype=float)[train_idx]) + 0.5)
    reg = np.eye(A_tr.shape[1], dtype=float) * 5.0
    reg[0, 0] = 0.0
    theta = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    resid_var = float(np.var(y_tr - A_tr @ theta))
    pred_log = _design(df.iloc[eval_idx]) @ theta
    return np.maximum(np.exp(pred_log + 0.5 * resid_var) - 0.5, 0.0)


def _log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y, dtype=float)
    return -(yt * np.log(pc) + (1.0 - yt) * np.log(1.0 - pc))


def evaluate_family_a(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    h1_df: pd.DataFrame | None = None,
    m15_df: pd.DataFrame | None = None,
    cost_table: dict | None = None,
) -> dict:
    """Run all 4 pre-registered Family A net-of-cost directional tests."""
    cfg = cfg or load_config()
    fa = cfg['family_a']
    alpha = float(fa['alpha'])
    block_days = int(fa['block_days'])
    resamples = int(fa['resamples'])
    seed = int(fa['seed'])
    hold_h = int(fa['hold_hours_multi'])
    cost_tbl = cost_table or load_hourly_cost_bps(cfg, repo=repo)

    if h1_df is None:
        h1_df = pd.read_csv(repo_path(cfg['paths']['eurusd_h1'], repo))
    if m15_df is None:
        m15_df = pd.read_csv(repo_path(cfg['paths']['eurusd_m15'], repo))

    base, base_cols = _build_h1_base_frame(h1_df, hold_hours=hold_h)
    splits = _expanding_splits(
        len(base),
        n_folds=int(fa['n_folds']),
        min_train_frac=float(fa['min_train_frac']),
        purge=int(fa['purge_bars']),
        embargo=int(fa['embargo_bars']),
    )

    fd_cfg = fa['fracdiff']
    d_grid = tuple(float(d) for d in fd_cfg['d_grid'])
    conf_q = float(fa['conf_top_quantile'])
    vol_mult = float(fa['vol_cost_multiple'])
    active_hrs = set(int(h) for h in fa['active_hours_berlin'])

    # Accumulators across OOS folds
    oos_dates_all, oos_ll_base, oos_ll_fd = [], [], []
    sel_dates, sel_net_bps, sel_gross_bps, sel_win = [], [], [], []
    h4_dates, h4_net_bps, h4_gross_bps, h4_win = [], [], [], []
    fold_d_stars = []

    log_close_all = base['log_close'].to_numpy(dtype=float)
    X_base_all = base[base_cols].to_numpy(dtype=float)
    y_1h_all = base['y_1h'].to_numpy(dtype=float)
    y_nh_all = base['y_nh'].to_numpy(dtype=float)
    ret_1h_all = base['next_1h_bps'].to_numpy(dtype=float)
    ret_nh_all = base['next_nh_bps'].to_numpy(dtype=float)
    hours_all = base['hour'].to_numpy(dtype=int)
    times_all = base['time'].to_numpy()
    costs_all = bar_cost_bps(hours_all, cost_tbl)
    rollover_all = is_rollover_hour(hours_all, cost_tbl)

    for fi, (fit_idx, val_idx, ev_idx) in enumerate(splits):
        tr_idx = np.concatenate([fit_idx, val_idx])
        # 1. Base H1 direction model (H_dir_net.1 + baseline for H_dir_net.2)
        m_base = _make_lgbm(seed=seed + fi)
        m_base.fit(X_base_all[fit_idx], y_1h_all[fit_idx])
        p_val_base = m_base.predict_proba(X_base_all[val_idx])[:, 1]
        tau_conf = float(np.quantile(np.abs(p_val_base - 0.5), conf_q))

        m_base_full = _make_lgbm(seed=seed + fi)
        m_base_full.fit(X_base_all[tr_idx], y_1h_all[tr_idx])
        p_ev_base = m_base_full.predict_proba(X_base_all[ev_idx])[:, 1]

        # Volatility gate (predicted expected |1H move| in bps)
        exp_abs_bps = _fit_vol_gate_ridge(base, tr_idx, ev_idx)

        # H_dir_net.1 selective entries (non-rollover + top confidence + vol >= k * cost)
        conf_ev = np.abs(p_ev_base - 0.5)
        take_1h = (~rollover_all[ev_idx]) & (conf_ev >= tau_conf) & (exp_abs_bps >= vol_mult * costs_all[ev_idx])
        if np.any(take_1h):
            sgn = np.where(p_ev_base[take_1h] >= 0.5, 1.0, -1.0)
            gross = sgn * ret_1h_all[ev_idx[take_1h]]
            net = gross - costs_all[ev_idx[take_1h]]
            sel_dates.append(times_all[ev_idx[take_1h]])
            sel_gross_bps.append(gross)
            sel_net_bps.append(net)
            sel_win.append((net > 0.0).astype(float))

        # 2. Causal FracDiff features (d* selected strictly on tr_idx!)
        d_star, _ = select_min_d(
            log_close_all[tr_idx],
            d_grid=d_grid,
            thresh=float(fd_cfg['thresh']),
            max_len=int(fd_cfg['max_len']),
            adf_crit=float(fd_cfg['adf_crit']),
        )
        fold_d_stars.append(d_star)
        fd_s = pd.Series(fracdiff_series(
            log_close_all[: int(ev_idx[-1]) + 1],
            d_star,
            thresh=float(fd_cfg['thresh']),
            max_len=int(fd_cfg['max_len']),
        ))
        fd_z24 = (fd_s - fd_s.rolling(24).mean()) / fd_s.rolling(24).std().replace(0.0, np.nan)
        fd_z120 = (fd_s - fd_s.rolling(120).mean()) / fd_s.rolling(120).std().replace(0.0, np.nan)
        fd_slope6 = fd_s - fd_s.shift(6)
        fd_mat = np.column_stack([fd_s.to_numpy(), fd_z24.to_numpy(), fd_z120.to_numpy(), fd_slope6.to_numpy()])

        # Valid rows with finite FracDiff
        tr_ok = tr_idx[np.all(np.isfinite(fd_mat[tr_idx]), axis=1)]
        fit_ok = fit_idx[np.all(np.isfinite(fd_mat[fit_idx]), axis=1)]
        val_ok = val_idx[np.all(np.isfinite(fd_mat[val_idx]), axis=1)]
        ev_ok = ev_idx[np.all(np.isfinite(fd_mat[ev_idx]), axis=1)]

        X_tr_fd = np.column_stack([X_base_all[tr_ok], fd_mat[tr_ok]])
        X_ev_fd = np.column_stack([X_base_all[ev_ok], fd_mat[ev_ok]])

        m_fd = _make_lgbm(seed=seed + 100 + fi)
        m_fd.fit(X_tr_fd, y_1h_all[tr_ok])
        p_ev_fd = m_fd.predict_proba(X_ev_fd)[:, 1]

        # Align base log-loss on exact same ev_ok rows
        ev_pos_map = {int(i): pos for pos, i in enumerate(ev_idx)}
        p_ev_base_ok = np.array([p_ev_base[ev_pos_map[int(i)]] for i in ev_ok], dtype=float)
        oos_dates_all.append(times_all[ev_ok])
        oos_ll_base.append(_log_loss_vec(y_1h_all[ev_ok], p_ev_base_ok))
        oos_ll_fd.append(_log_loss_vec(y_1h_all[ev_ok], p_ev_fd))

        # 4. H_dir_net.4 — Selective H1 + FracDiff 4H London/NY Hold (non-overlapping entries)
        X_fit_fd = np.column_stack([X_base_all[fit_ok], fd_mat[fit_ok]])
        X_val_fd = np.column_stack([X_base_all[val_ok], fd_mat[val_ok]])
        m_h4_cal = _make_lgbm(seed=seed + 200 + fi)
        m_h4_cal.fit(X_fit_fd, y_nh_all[fit_ok])
        tau_h4 = float(np.quantile(np.abs(m_h4_cal.predict_proba(X_val_fd)[:, 1] - 0.5), conf_q))

        m_h4 = _make_lgbm(seed=seed + 200 + fi)
        m_h4.fit(X_tr_fd, y_nh_all[tr_ok])
        p_ev_h4 = m_h4.predict_proba(X_ev_fd)[:, 1]

        next_allowed = -1
        for pos, row_i in enumerate(ev_ok):
            if row_i < next_allowed:
                continue
            hr = int(hours_all[row_i])
            if hr not in active_hrs or rollover_all[row_i]:
                continue
            if abs(p_ev_h4[pos] - 0.5) < tau_h4:
                continue
            sgn = 1.0 if p_ev_h4[pos] >= 0.5 else -1.0
            gross = sgn * float(ret_nh_all[row_i])
            net = gross - float(costs_all[row_i])
            h4_dates.append(times_all[row_i])
            h4_gross_bps.append(gross)
            h4_net_bps.append(net)
            h4_win.append(1.0 if net > 0.0 else 0.0)
            next_allowed = int(row_i) + hold_h

    # 3. H_dir_net.3 — Information-Driven M15 Range Bars Direction (net of spread + slippage)
    m15_sorted = m15_df.copy()
    m15_sorted['time'] = pd.to_datetime(m15_sorted['time'], utc=True)
    m15_sorted = m15_sorted.sort_values('time').drop_duplicates('time', keep='last').reset_index(drop=True)
    cut = int(len(m15_sorted) * float(fa['min_train_frac']))
    rb_cfg = fa['range_bars']
    rb_thr = calibrate_range_threshold(
        m15_sorted.iloc[:cut],
        calib_hours=int(rb_cfg['calib_hours']),
        min_threshold=float(rb_cfg['min_threshold']),
        max_threshold=float(rb_cfg['max_threshold']),
    )
    rb_raw = build_range_bars(m15_sorted, threshold=rb_thr)
    rb_feat, rb_cols = compute_range_bar_features(rb_raw, fracdiff_d=float(np.median(fold_d_stars)) if fold_d_stars else 0.4)
    rb_splits = _expanding_splits(len(rb_feat), n_folds=int(fa['n_folds']), min_train_frac=float(fa['min_train_frac']), purge=2, embargo=8)

    X_rb = rb_feat[rb_cols].to_numpy(dtype=float)
    y_rb = rb_feat['y_up'].to_numpy(dtype=float)
    ret_rb = rb_feat['next_ret_bps'].to_numpy(dtype=float)
    hr_rb = rb_feat['end_hour'].to_numpy(dtype=int)
    t_rb = rb_feat['end_time'].to_numpy()
    cost_rb = bar_cost_bps(hr_rb, cost_tbl)
    roll_rb = is_rollover_hour(hr_rb, cost_tbl)

    rb_dates, rb_net_bps, rb_gross_bps, rb_win = [], [], [], []
    for fi, (fit_i, val_i, ev_i) in enumerate(rb_splits):
        tr_i = np.concatenate([fit_i, val_i])
        mc = _make_lgbm(seed=seed + 300 + fi)
        mc.fit(X_rb[fit_i], y_rb[fit_i])
        tau_rb = float(np.quantile(np.abs(mc.predict_proba(X_rb[val_i])[:, 1] - 0.5), 0.75))

        mf = _make_lgbm(seed=seed + 300 + fi)
        mf.fit(X_rb[tr_i], y_rb[tr_i])
        pe = mf.predict_proba(X_rb[ev_i])[:, 1]
        take = (~roll_rb[ev_i]) & (np.abs(pe - 0.5) >= tau_rb)
        if np.any(take):
            sgn = np.where(pe[take] >= 0.5, 1.0, -1.0)
            gross = sgn * ret_rb[ev_i[take]]
            net = gross - cost_rb[ev_i[take]]
            rb_dates.append(t_rb[ev_i[take]])
            rb_gross_bps.append(gross)
            rb_net_bps.append(net)
            rb_win.append((net > 0.0).astype(float))

    # Score all 4 cells
    cells = []

    # Cell 1: Selective H1 + Vol Gate
    c1_d = np.concatenate(sel_dates) if sel_dates else np.array([], dtype='datetime64[ns]')
    c1_net = np.concatenate(sel_net_bps) if sel_net_bps else np.array([], dtype=float)
    c1_gross = np.concatenate(sel_gross_bps) if sel_gross_bps else np.array([], dtype=float)
    c1_win = np.concatenate(sel_win) if sel_win else np.array([], dtype=float)
    b1 = day_block_bootstrap_mean(c1_d, c1_net, block_days=block_days, resamples=resamples, alpha=alpha, seed=seed + 1)
    cells.append({
        'cell_id': 'H_dir_net.1',
        'family': fa['name'],
        'title': 'Selective H1 Direction + Volatility Gate (1H hold, net of spread)',
        'metric': 'mean_net_bps',
        'n_trades': b1['n_obs'],
        'n_days': b1['n_days'],
        'win_rate_net': round(float(np.mean(c1_win)), 4) if len(c1_win) else None,
        'gross_mean_bps': round(float(np.mean(c1_gross)), 3) if len(c1_gross) else None,
        'value': round(float(b1['mean']), 3) if b1['mean'] is not None else None,
        'ci_lower': round(float(b1['ci_lower']), 3) if b1['ci_lower'] is not None else None,
        'ci_upper': round(float(b1['ci_upper']), 3) if b1['ci_upper'] is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (b1['ci_lower'] is not None and b1['ci_lower'] > 0.0) else 'DROP',
    })

    # Cell 2: FracDiff vs Base Log-Loss
    c2_d = np.concatenate(oos_dates_all)
    ll_b = np.concatenate(oos_ll_base)
    ll_f = np.concatenate(oos_ll_fd)
    b2 = day_block_bootstrap_mean(c2_d, ll_f - ll_b, block_days=block_days, resamples=resamples, alpha=alpha, seed=seed + 2)
    cells.append({
        'cell_id': 'H_dir_net.2',
        'family': fa['name'],
        'title': 'Causal FracDiff vs Standard Log-Returns (H1 OOS log-loss diff)',
        'metric': 'log_loss_diff',
        'n_trades': b2['n_obs'],
        'n_days': b2['n_days'],
        'median_d_star': round(float(np.median(fold_d_stars)), 2) if fold_d_stars else None,
        'base_log_loss': round(float(np.mean(ll_b)), 6),
        'fracdiff_log_loss': round(float(np.mean(ll_f)), 6),
        'value': round(float(b2['mean']), 6) if b2['mean'] is not None else None,
        'ci_lower': round(float(b2['ci_lower']), 6) if b2['ci_lower'] is not None else None,
        'ci_upper': round(float(b2['ci_upper']), 6) if b2['ci_upper'] is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (b2['ci_upper'] is not None and b2['ci_upper'] < 0.0) else 'DROP',
    })

    # Cell 3: M15 Range Bars Direction (net of spread)
    c3_d = np.concatenate(rb_dates) if rb_dates else np.array([], dtype='datetime64[ns]')
    c3_net = np.concatenate(rb_net_bps) if rb_net_bps else np.array([], dtype=float)
    c3_gross = np.concatenate(rb_gross_bps) if rb_gross_bps else np.array([], dtype=float)
    c3_win = np.concatenate(rb_win) if rb_win else np.array([], dtype=float)
    b3 = day_block_bootstrap_mean(c3_d, c3_net, block_days=block_days, resamples=resamples, alpha=alpha, seed=seed + 3)
    cells.append({
        'cell_id': 'H_dir_net.3',
        'family': fa['name'],
        'title': f'Information-Driven Range Bars (thr={rb_thr*1e4:.1f} pips, net of spread)',
        'metric': 'mean_net_bps',
        'n_trades': b3['n_obs'],
        'n_days': b3['n_days'],
        'n_total_range_bars': int(len(rb_raw)),
        'range_threshold_pips': round(rb_thr * 1e4, 1),
        'win_rate_net': round(float(np.mean(c3_win)), 4) if len(c3_win) else None,
        'gross_mean_bps': round(float(np.mean(c3_gross)), 3) if len(c3_gross) else None,
        'value': round(float(b3['mean']), 3) if b3['mean'] is not None else None,
        'ci_lower': round(float(b3['ci_lower']), 3) if b3['ci_lower'] is not None else None,
        'ci_upper': round(float(b3['ci_upper']), 3) if b3['ci_upper'] is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (b3['ci_lower'] is not None and b3['ci_lower'] > 0.0) else 'DROP',
    })

    # Cell 4: 4H London/NY Hold (Selective H1 + FracDiff, net of spread)
    c4_d = np.array(h4_dates) if h4_dates else np.array([], dtype='datetime64[ns]')
    c4_net = np.array(h4_net_bps, dtype=float)
    c4_gross = np.array(h4_gross_bps, dtype=float)
    c4_win = np.array(h4_win, dtype=float)
    b4 = day_block_bootstrap_mean(c4_d, c4_net, block_days=block_days, resamples=resamples, alpha=alpha, seed=seed + 4)
    cells.append({
        'cell_id': 'H_dir_net.4',
        'family': fa['name'],
        'title': f'Selective H1 + FracDiff {hold_h}H London/NY Hold (net of spread)',
        'metric': 'mean_net_bps',
        'n_trades': b4['n_obs'],
        'n_days': b4['n_days'],
        'win_rate_net': round(float(np.mean(c4_win)), 4) if len(c4_win) else None,
        'gross_mean_bps': round(float(np.mean(c4_gross)), 3) if len(c4_gross) else None,
        'value': round(float(b4['mean']), 3) if b4['mean'] is not None else None,
        'ci_lower': round(float(b4['ci_lower']), 3) if b4['ci_lower'] is not None else None,
        'ci_upper': round(float(b4['ci_upper']), 3) if b4['ci_upper'] is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (b4['ci_lower'] is not None and b4['ci_lower'] > 0.0) else 'DROP',
    })

    return {
        'family': fa['name'],
        'alpha': alpha,
        'family_size': int(fa['family_size']),
        'cost_model': {
            'source': cost_tbl['source'],
            'slippage_bps': cost_tbl['slippage_bps'],
            'london_ny_median_cost_bps': round(float(np.median([cost_tbl['total_cost_bps_by_hour'][h] for h in range(8, 20)])), 3),
            'rollover_hours_berlin': cost_tbl['rollover_hours_berlin'],
        },
        'cells': cells,
    }
