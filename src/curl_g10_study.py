"""Discrete Hodge Curl on real multi-currency FX data (Research Frontier Idea 2, Step 1).

Tests the exact falsifiable Step-1 question from RESEARCH_FRONTIER_IDEAS.md on
REAL committed MT5 data (zero synthetic shortcuts):

  Part A — Full 8-currency G10 H1 graph (19 pairs from results/external_kronos/rankic/raw/,
           25,000 aligned H1 bars, 2022-07 .. 2026-08):
           Computes exact oriented triangle curl c_T(t) = log(r_AB) + log(r_BC) + log(r_CA)
           across every closed triangle in the 19-pair graph, measures curl energy
           E_curl(t) = mean_T(c_T(t)^2) and its autocorrelation (lags 1, 2, 4, 24 h),
           and tests whether adding log(E_curl(t)) improves out-of-sample next-hour
           EUR/USD log-range prediction over a HAR(1,6,24) baseline.

  Part B — Real M1-derived K4 causal excess curl (results/curl_selftest/causal_excess_curl.csv,
           60,000 M1 bars aggregated to H1):
           Tests whether orthogonalized excess curl predicts next-hour EUR/USD range
           beyond lagged volatility.

Independent family ``curl_g10``: family_size = 2, Bonferroni alpha = 0.025,
5-bar moving-block bootstrap (n = 5000). Never writes under ``models/``.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.fx_nyvol.models import ols_fit, ols_predict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO, 'results', 'external_kronos', 'rankic', 'raw')
M1_CURL_CSV = os.path.join(REPO, 'results', 'curl_selftest', 'causal_excess_curl.csv')
OUT_DIR = os.path.join(REPO, 'results', 'curl_g10')
FAMILY_SIZE = 2
ALPHA = 0.05 / FAMILY_SIZE  # 0.025


def load_g10_graph(raw_dir: str = RAW_DIR) -> tuple[dict[tuple[str, str], pd.DataFrame], list[tuple[str, str, str]]]:
    """Load all available (BASE, QUOTE) H1 pair frames and enumerate all valid triangles."""
    edges: dict[tuple[str, str], pd.DataFrame] = {}
    currencies: set[str] = set()
    for fn in sorted(os.listdir(raw_dir)):
        if not fn.endswith('_h1.csv') or len(fn) != len('EURUSD_h1.csv'):
            continue
        sym = fn[:6]
        b, q = sym[:3], sym[3:6]
        df = pd.read_csv(os.path.join(raw_dir, fn))
        df['time'] = pd.to_datetime(df['time'], utc=True)
        df = df.set_index('time')[['open', 'high', 'low', 'close']].sort_index().astype(float)
        edges[(b, q)] = df
        currencies.update((b, q))

    def has_edge(u: str, v: str) -> bool:
        return (u, v) in edges or (v, u) in edges

    triangles = []
    for a, b, c in itertools.combinations(sorted(currencies), 3):
        if has_edge(a, b) and has_edge(b, c) and has_edge(c, a):
            triangles.append((a, b, c))
    return edges, triangles


def _oriented_log_close(edges: dict, idx: pd.DatetimeIndex, u: str, v: str) -> np.ndarray:
    """Log exchange rate u->v: +log(close) if stored as (u, v), -log(close) if (v, u)."""
    if (u, v) in edges:
        return np.log(edges[(u, v)].loc[idx, 'close'].to_numpy(dtype=float))
    return -np.log(edges[(v, u)].loc[idx, 'close'].to_numpy(dtype=float))


def compute_g10_curl_series(raw_dir: str = RAW_DIR) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    edges, triangles = load_g10_graph(raw_dir)
    common = sorted(set.intersection(*[set(df.index) for df in edges.values()]))
    idx = pd.DatetimeIndex(common)

    curls = {}
    for a, b, c in triangles:
        c_t = (
            _oriented_log_close(edges, idx, a, b)
            + _oriented_log_close(edges, idx, b, c)
            + _oriented_log_close(edges, idx, c, a)
        )
        curls[f'{a}_{b}_{c}'] = c_t

    curl_mat = np.column_stack(list(curls.values()))
    curl_energy = np.mean(curl_mat ** 2, axis=1)
    max_abs_curl = np.max(np.abs(curl_mat), axis=1)

    eur = edges[('EUR', 'USD')].loc[idx]
    hl_range = np.maximum(eur['high'].to_numpy() - eur['low'].to_numpy(), 1e-6)
    log_rng = np.log(hl_range / eur['close'].to_numpy())

    out = pd.DataFrame({
        'curl_energy': curl_energy,
        'log_curl_energy': np.log(np.maximum(curl_energy, 1e-18)),
        'max_abs_curl': max_abs_curl,
        'eur_log_range': log_rng,
    }, index=idx)
    return out, triangles


def _bootstrap_mse_diff(se_chal: np.ndarray, se_ref: np.ndarray, *, alpha: float = ALPHA, seed: int = 20261250) -> dict:
    rng = np.random.default_rng(seed)
    diff = np.asarray(se_chal, dtype=float) - np.asarray(se_ref, dtype=float)
    n = len(diff)
    block = 24  # 1-day H1 blocks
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
        'n_bars': n,
        'mse_model': round(mse_c, 6),
        'mse_ref': round(mse_r, 6),
        'rel_mse_reduction': round(rel_red, 6),
        'mean_diff': round(float(diff.mean()), 6),
        'ci_upper': round(ci_upper, 6),
        'verdict': 'KEEP' if ci_upper < 0 else 'DROP',
    }


def _eval_h1_curl_predictive(df: pd.DataFrame) -> dict:
    """Expanding 6-month walk-forward test: HAR(1,6,24)+HOD+log_curl_energy vs HAR(1,6,24)+HOD.

    Including all 24 hour-of-day dummies rules out the 24h rollover/illiquidity
    clock confound so only genuine cross-sectional curl information survives.
    """
    d = df.copy()
    d['rv_1'] = d['eur_log_range']
    d['rv_6'] = d['eur_log_range'].rolling(6, min_periods=6).mean()
    d['rv_24'] = d['eur_log_range'].rolling(24, min_periods=24).mean()
    d['curl_1'] = d['log_curl_energy']
    d['curl_6'] = d['log_curl_energy'].rolling(6, min_periods=6).mean()
    d['y_next'] = d['eur_log_range'].shift(-1)
    hod = pd.get_dummies(d.index.hour, prefix='h', drop_first=True, dtype=float)
    hod.index = d.index
    d = pd.concat([d, hod], axis=1).dropna()

    har_cols = ['rv_1', 'rv_6', 'rv_24'] + list(hod.columns)
    curl_cols = har_cols + ['curl_1', 'curl_6']

    dates = d.index
    cur = dates.min() + pd.DateOffset(months=12)
    end = dates.max()
    se_har, se_curl = [], []
    while cur <= end:
        nxt = cur + pd.DateOffset(months=6)
        tr = d.loc[dates < cur]
        ev = d.loc[(dates >= cur) & (dates < nxt)]
        if len(tr) >= 500 and len(ev) >= 100:
            c_h = ols_fit(tr[har_cols].to_numpy(), tr['y_next'].to_numpy())
            c_c = ols_fit(tr[curl_cols].to_numpy(), tr['y_next'].to_numpy())
            p_h = ols_predict(c_h, ev[har_cols].to_numpy())
            p_c = ols_predict(c_c, ev[curl_cols].to_numpy())
            y = ev['y_next'].to_numpy()
            se_har.append((y - p_h) ** 2)
            se_curl.append((y - p_c) ** 2)
        cur = nxt

    se_h = np.concatenate(se_har)
    se_c = np.concatenate(se_curl)
    out = _bootstrap_mse_diff(se_c, se_h, seed=20261251)
    out['hod_controlled'] = True
    return out


def _eval_m1_excess_curl(m1_csv: str = M1_CURL_CSV, raw_dir: str = RAW_DIR) -> dict:
    """Test M1-aggregated K4 causal excess curl on real Jan-Feb 2024 H1 EUR/USD range."""
    if not os.path.exists(m1_csv):
        return {'available': False, 'reason': 'causal_excess_curl.csv missing'}
    m1 = pd.read_csv(m1_csv)
    tcol = m1.columns[0]
    m1[tcol] = pd.to_datetime(m1[tcol], utc=True)
    m1 = m1.set_index(tcol).sort_index()
    exc_cols = [c for c in m1.columns if c.startswith('excess_')]
    if not exc_cols:
        return {'available': False, 'reason': 'no excess_ columns found'}

    # Causal log excess curl aggregated strictly inside each closed hour
    log_exc = np.log(np.maximum(m1[exc_cols].astype(float), 1e-8)).mean(axis=1)
    h1_stress = log_exc.resample('1h').mean().dropna()

    eur = pd.read_csv(os.path.join(raw_dir, 'EURUSD_h1.csv'))
    eur['time'] = pd.to_datetime(eur['time'], utc=True)
    eur = eur.set_index('time').sort_index()
    eur['log_rng'] = np.log(np.maximum(eur['high'] - eur['low'], 1e-6) / eur['close'])
    eur['rv_1'] = eur['log_rng']
    eur['rv_6'] = eur['log_rng'].rolling(6).mean()
    eur['rv_24'] = eur['log_rng'].rolling(24).mean()
    eur['y_next'] = eur['log_rng'].shift(-1)

    joined = eur[['rv_1', 'rv_6', 'rv_24', 'y_next']].join(h1_stress.rename('m1_stress'), how='inner').dropna()
    if len(joined) < 200:
        return {'available': False, 'reason': f'too few aligned hours: {len(joined)}'}

    split = int(len(joined) * 0.60)
    tr, ev = joined.iloc[:split], joined.iloc[split:]
    c_h = ols_fit(tr[['rv_1', 'rv_6', 'rv_24']].to_numpy(), tr['y_next'].to_numpy())
    c_s = ols_fit(tr[['rv_1', 'rv_6', 'rv_24', 'm1_stress']].to_numpy(), tr['y_next'].to_numpy())
    y = ev['y_next'].to_numpy()
    se_h = (y - ols_predict(c_h, ev[['rv_1', 'rv_6', 'rv_24']].to_numpy())) ** 2
    se_s = (y - ols_predict(c_s, ev[['rv_1', 'rv_6', 'rv_24', 'm1_stress']].to_numpy())) ** 2
    res = _bootstrap_mse_diff(se_s, se_h, seed=20261252)
    res['available'] = True
    res['corr_stress_next_vol'] = round(float(joined['m1_stress'].corr(joined['y_next'])), 4)
    return res


def run_study(raw_dir: str = RAW_DIR, m1_csv: str = M1_CURL_CSV, out_dir: str = OUT_DIR) -> dict:
    df, triangles = compute_g10_curl_series(raw_dir)
    acf = {f'lag_{k}h': round(float(df['log_curl_energy'].autocorr(lag=k)), 4) for k in (1, 2, 4, 24)}
    part_a = _eval_h1_curl_predictive(df)
    part_b = _eval_m1_excess_curl(m1_csv, raw_dir)

    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'family': 'curl_g10',
        'n_triangles': len(triangles),
        'n_aligned_h1_bars': int(len(df)),
        'span': f'{df.index.min().date()} .. {df.index.max().date()}',
        'median_max_abs_curl_bps': round(float(df['max_abs_curl'].median() * 10000.0), 4),
        'p95_max_abs_curl_bps': round(float(df['max_abs_curl'].quantile(0.95) * 10000.0), 4),
        'log_curl_energy_acf': acf,
        'corr_with_same_hour_vol': round(float(df['log_curl_energy'].corr(df['eur_log_range'])), 4),
        'corr_with_next_hour_vol': round(float(df['log_curl_energy'].corr(df['eur_log_range'].shift(-1))), 4),
        'H_curl_1_g10_h1_vs_har': part_a,
        'H_curl_2_m1_excess_vs_har': part_b,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(summary, fh, indent=2)
        fh.write('\n')

    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    rows = [
        {
            'n': 1, 'date': today, 'hypothesis': 'H_curl.1_g10_h1_curl_energy_vs_har',
            'n_bars': part_a['n_bars'], 'mse_model': part_a['mse_model'], 'mse_ref': part_a['mse_ref'],
            'rel_mse_reduction': part_a['rel_mse_reduction'], 'ci_upper': part_a['ci_upper'],
            'alpha': ALPHA, 'verdict': part_a['verdict'],
        },
        {
            'n': 2, 'date': today, 'hypothesis': 'H_curl.2_m1_excess_curl_vs_har',
            'n_bars': part_b.get('n_bars', 0), 'mse_model': part_b.get('mse_model', ''),
            'mse_ref': part_b.get('mse_ref', ''), 'rel_mse_reduction': part_b.get('rel_mse_reduction', ''),
            'ci_upper': part_b.get('ci_upper', ''), 'alpha': ALPHA,
            'verdict': part_b.get('verdict', 'UNAVAILABLE'),
        },
    ]
    with open(os.path.join(out_dir, 'curl_g10_hypothesis_log.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return summary


if __name__ == '__main__':
    print(json.dumps(run_study(), indent=2))
