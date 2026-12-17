"""Extend fx_nyvol (NY session range forecasting) to 4 additional FX majors.

Pairs evaluated: AUDUSD, JPYUSD (USDJPY), CHFUSD (USDCHF), CADUSD (USDCAD),
using the committed 25,000-bar H1 caches in results/external_kronos/rankic/raw/
(2022-07-27 .. 2026-08-03, gross of cost on bid prices).

Architecture & methodology (mirroring src/fx_nyvol/):
  * Strictly causal pre-session features at close of 14:00 Berlin bar:
    HAR lags (1, 5, 20), Asia/London/14:00 log ranges, abs 14:00 return,
    20-day range ratios, 6-major cross-pre-range ratio, day_of_week, NFP, FOMC.
  * Expanding 6-month walk-forward folds with 1-day embargo (OOS 2023-07..2026-08).
  * Registered family ``fx_nyvol_majors``: 4 pairs x 2 challengers (HAR-X vs HAR,
    LightGBM vs HAR) = 8 cells, Bonferroni alpha = 0.05 / 8 = 0.00625,
    5-day moving-block bootstrap (n=5000).

Never writes under ``models/`` or touches any existing registry.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.fx_nyvol.features import har_lags
from src.fx_nyvol.models import ols_fit, ols_predict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO, 'results', 'external_kronos', 'rankic', 'raw')
FOMC_CSV = os.path.join(REPO, 'results', 'fomc_dates.csv')
OUT_DIR = os.path.join(REPO, 'results', 'fx_nyvol_majors')

TARGET_PAIRS = ('AUDUSD', 'JPYUSD', 'CHFUSD', 'CADUSD')
FACTOR_PAIRS = ('EURUSD', 'GBPUSD', 'AUDUSD', 'JPYUSD', 'CHFUSD', 'CADUSD')
HAR_COLS = ['log_ny_range_lag1', 'log_ny_range_ma5', 'log_ny_range_ma20']
ALL_COLS = HAR_COLS + [
    'log_asia_range', 'log_london_range', 'log_data_hour_range', 'abs_data_hour_return',
    'london_range_ratio', 'data_hour_range_ratio', 'cross_pre_range_ratio',
    'day_of_week', 'is_nfp_day', 'is_fomc_day',
]
FAMILY_SIZE = len(TARGET_PAIRS) * 2  # 8 cells
ALPHA = 0.05 / FAMILY_SIZE  # 0.00625


def _load_h1(pair: str, raw_dir: str = RAW_DIR) -> pd.DataFrame:
    p = os.path.join(raw_dir, f'{pair}_h1.csv')
    df = pd.read_csv(p)
    df['time'] = pd.to_datetime(df['time'], utc=True)
    return df.set_index('time')[['open', 'high', 'low', 'close']].sort_index().astype(float)


def _hour_grid(h1: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    idx = pd.DatetimeIndex(h1.index)
    pos = pd.Index(dates).get_indexer(idx.normalize())
    keep = pos >= 0
    out = {}
    for col in ('open', 'high', 'low', 'close'):
        arr = np.full((len(dates), 24), np.nan, dtype=float)
        arr[pos[keep], idx.hour[keep]] = h1[col].to_numpy(dtype=float)[keep]
        out[col] = arr
    return out


def _win(g: dict, h0: int, h1: int) -> dict[str, np.ndarray]:
    sl = slice(h0, h1 + 1)
    miss = np.isnan(g['close'][:, sl]).any(axis=1)
    hi = np.where(miss, np.nan, np.nanmax(g['high'][:, sl], axis=1))
    lo = np.where(miss, np.nan, np.nanmin(g['low'][:, sl], axis=1))
    op = np.where(miss, np.nan, g['open'][:, h0])
    cl = np.where(miss, np.nan, g['close'][:, h1])
    return {'open': op, 'high': hi, 'low': lo, 'close': cl}


def _ratio_to_mean(arr: np.ndarray, dates: pd.DatetimeIndex, window: int = 20) -> np.ndarray:
    s = pd.Series(arr, index=dates)
    m = s.shift(1).rolling(window, min_periods=max(5, window // 2)).mean()
    with np.errstate(all='ignore'):
        return (s / m).to_numpy(dtype=float)


def build_pair_datasets(raw_dir: str = RAW_DIR, fomc_csv: str = FOMC_CSV) -> dict[str, pd.DataFrame]:
    frames = {p: _load_h1(p, raw_dir) for p in FACTOR_PAIRS}
    all_days = sorted(set.intersection(*[set(f.index.normalize()) for f in frames.values()]))
    dates = pd.DatetimeIndex([d for d in all_days if d.weekday() < 5])
    gr = {p: _hour_grid(frames[p], dates) for p in FACTOR_PAIRS}

    # 6-major cross pre-session range ratio (00:00..14:00)
    cross_cols = []
    for p in FACTOR_PAIRS:
        pre = _win(gr[p], 0, 14)
        cross_cols.append(_ratio_to_mean(pre['high'] - pre['low'], dates, 20))
    cross_mat = np.column_stack(cross_cols)
    cross_ratio = np.where(np.isnan(cross_mat).any(axis=1), np.nan, np.nanmean(cross_mat, axis=1))

    fomc_set: set[str] = set()
    if os.path.exists(fomc_csv):
        fc = pd.read_csv(fomc_csv)
        col = 'date' if 'date' in fc.columns else fc.columns[0]
        fomc_set = set(pd.to_datetime(fc[col], errors='coerce').dropna().dt.strftime('%Y-%m-%d'))
    date_str = dates.strftime('%Y-%m-%d')
    is_fomc = np.array([1.0 if s in fomc_set else 0.0 for s in date_str], dtype=float)
    is_nfp = ((dates.dayofweek == 4) & (dates.day <= 7)).astype(float)
    dow = dates.dayofweek.to_numpy(dtype=float)

    out = {}
    for p in TARGET_PAIRS:
        g = gr[p]
        asia = _win(g, 0, 8)
        london = _win(g, 9, 13)
        dh = _win(g, 14, 14)
        ny = _win(g, 15, 21)

        c14 = dh['close']
        ny_rng = ny['high'] - ny['low']
        with np.errstate(all='ignore'):
            y = pd.Series(np.where(ny_rng > 0, np.log(ny_rng / c14), np.nan), index=dates)
        har = har_lags(y, dates, (1, 5, 20))
        lr = london['high'] - london['low']
        dr = np.maximum(dh['high'] - dh['low'], 1e-6 * c14)
        ar = np.maximum(asia['high'] - asia['low'], 1e-6 * c14)

        with np.errstate(all='ignore'):
            df = pd.DataFrame({
                'log_ny_range_lag1': har[1].to_numpy(),
                'log_ny_range_ma5': har[5].to_numpy(),
                'log_ny_range_ma20': har[20].to_numpy(),
                'log_asia_range': np.log(ar / c14),
                'log_london_range': np.log(lr / c14),
                'log_data_hour_range': np.log(dr / c14),
                'abs_data_hour_return': np.abs(c14 - dh['open']) / c14,
                'london_range_ratio': _ratio_to_mean(lr, dates, 20),
                'data_hour_range_ratio': _ratio_to_mean(dr, dates, 20),
                'cross_pre_range_ratio': cross_ratio,
                'day_of_week': dow,
                'is_nfp_day': is_nfp,
                'is_fomc_day': is_fomc,
                'y': y.to_numpy(),
            }, index=dates)
        out[p] = df.dropna()
    return out


def _bootstrap_mse_diff(se_chal: np.ndarray, se_ref: np.ndarray, *, alpha: float = ALPHA, seed: int = 20261240) -> dict:
    """One-sided test on mean(se_chal - se_ref) < 0 (negative favours challenger)."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(se_chal, dtype=float) - np.asarray(se_ref, dtype=float)
    n = len(diff)
    block = 5
    nb = max(1, n // block)
    draws = np.empty(5000)
    for i in range(5000):
        starts = rng.integers(0, max(1, n - block), size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        draws[i] = diff[idx].mean()
    ci_upper = float(np.quantile(draws, 1.0 - alpha))
    mse_c, mse_r = float(np.mean(se_chal)), float(np.mean(se_ref))
    rel_red = (mse_r - mse_c) / mse_r if mse_r > 0 else 0.0
    return {
        'n_days': n,
        'mse_model': round(mse_c, 6),
        'mse_ref': round(mse_r, 6),
        'rel_mse_reduction': round(rel_red, 5),
        'mean_diff': round(float(diff.mean()), 6),
        'ci_upper': round(ci_upper, 6),
        'verdict': 'KEEP' if ci_upper < 0 else 'DROP',
    }


def _walk_forward_pair(df: pd.DataFrame, first_eval: str = '2023-07-01') -> pd.DataFrame:
    dates = df.index
    start = pd.Timestamp(first_eval, tz='UTC')
    end = dates.max()
    cur = start
    preds = []
    lgb_params = {
        'objective': 'l2', 'num_leaves': 7, 'min_data_in_leaf': 30,
        'learning_rate': 0.02, 'feature_fraction': 0.8, 'bagging_fraction': 0.8,
        'bagging_freq': 1, 'lambda_l2': 1.0, 'n_estimators': 1500,
        'seed': 42, 'deterministic': True, 'force_col_wise': True, 'verbose': -1,
    }
    while cur <= end:
        nxt = cur + pd.DateOffset(months=6)
        ev_mask = (dates >= cur) & (dates < nxt)
        tr_mask = dates < (cur - pd.Timedelta(days=1))  # 1-day embargo
        if ev_mask.sum() >= 10 and tr_mask.sum() >= 100:
            tr_df = df.loc[tr_mask]
            ev_df = df.loc[ev_mask]
            X_tr_all = tr_df[ALL_COLS].to_numpy(dtype=float)
            X_tr_har = tr_df[HAR_COLS].to_numpy(dtype=float)
            y_tr = tr_df['y'].to_numpy(dtype=float)
            X_ev_all = ev_df[ALL_COLS].to_numpy(dtype=float)
            X_ev_har = ev_df[HAR_COLS].to_numpy(dtype=float)

            c_har = ols_fit(X_tr_har, y_tr)
            c_harx = ols_fit(X_tr_all, y_tr)
            p_har = ols_predict(c_har, X_ev_har)
            p_harx = ols_predict(c_harx, X_ev_all)

            sp = max(60, int(len(y_tr) * 0.85))
            m_lgb = lgb.LGBMRegressor(**lgb_params)
            m_lgb.fit(
                X_tr_all[:sp], y_tr[:sp],
                eval_set=[(X_tr_all[sp:], y_tr[sp:])],
                eval_metric='l2',
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            p_lgb = m_lgb.predict(X_ev_all)
            preds.append(pd.DataFrame({
                'y': ev_df['y'].to_numpy(),
                'p_har': p_har,
                'p_harx': p_harx,
                'p_lgb': p_lgb,
            }, index=ev_df.index))
        cur = nxt
    return pd.concat(preds).sort_index()


def run_study(raw_dir: str = RAW_DIR, out_dir: str = OUT_DIR) -> dict:
    datasets = build_pair_datasets(raw_dir)
    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'family': 'fx_nyvol_majors',
        'gross_note': 'Gross of cost on bid H1 prices (rankic/raw); size only, not a trading result.',
        'family_size': FAMILY_SIZE,
        'alpha': ALPHA,
        'pairs': {},
    }
    rows = []
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    cell_n = 0
    for idx_p, pair in enumerate(TARGET_PAIRS):
        oos = _walk_forward_pair(datasets[pair])
        se_har = (oos['y'] - oos['p_har']) ** 2
        se_harx = (oos['y'] - oos['p_harx']) ** 2
        se_lgb = (oos['y'] - oos['p_lgb']) ** 2

        r_harx = _bootstrap_mse_diff(se_harx.to_numpy(), se_har.to_numpy(), seed=20261240 + idx_p * 2)
        r_lgb = _bootstrap_mse_diff(se_lgb.to_numpy(), se_har.to_numpy(), seed=20261241 + idx_p * 2)
        summary['pairs'][pair] = {
            'eval_start': str(oos.index.min().date()),
            'eval_end': str(oos.index.max().date()),
            'harx_vs_har': r_harx,
            'lightgbm_vs_har': r_lgb,
        }
        for model_name, r in (('harx', r_harx), ('lightgbm', r_lgb)):
            cell_n += 1
            rows.append({
                'n': cell_n, 'date': today, 'hypothesis': f'{pair}_{model_name}_vs_har',
                'pair': pair, 'model': model_name, 'reference': 'har',
                'n_days': r['n_days'], 'mse_model': r['mse_model'], 'mse_ref': r['mse_ref'],
                'rel_mse_reduction': r['rel_mse_reduction'], 'mean_diff': r['mean_diff'],
                'ci_upper': r['ci_upper'], 'alpha': ALPHA, 'verdict': r['verdict'],
            })

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(summary, fh, indent=2)
        fh.write('\n')
    with open(os.path.join(out_dir, 'fx_nyvol_majors_hypothesis_log.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return summary


if __name__ == '__main__':
    print(json.dumps(run_study(), indent=2))
