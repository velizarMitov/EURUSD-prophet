"""Walk-forward evaluation harness for fx-regime-adaptive-range.

Benchmarks six pre-registered challengers (hmm_harx, kalman_harx, catboost,
tabm, tabpfn, itransformer) against static expanding-window HAR-X across the
six standard-quote FX majors (EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD).

Enforces the committed PRE_REGISTRATION gate before writing official verdicts
to ``results/fx_regime_adaptive/fx_regime_adaptive_hypothesis_log.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

from . import GROSS_HEADER, REPO, config_digest, load_config, results_dir
from .attribution import catboost_shap_attribution, kalman_attribution, linear_attribution
from .data import Fold, build_aligned_datasets, make_expanding_folds
from .drift import assess_multi_pair_drift
from .hmm_regime import fit_hmm_2state, forward_filter, regime_label
from .kalman_harx import fit_and_predict_kalman_harx
from .prereg import check_preregistration

PIP_SIZE = {
    'EURUSD': 0.0001,
    'GBPUSD': 0.0001,
    'AUDUSD': 0.0001,
    'USDJPY': 0.01,
    'USDCHF': 0.0001,
    'USDCAD': 0.0001,
}


def _fit_ridge_harx(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    ridge: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Expanding-window Ridge HAR-X in standardised feature space."""
    X_tr = np.asarray(X_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float)
    X_ev = np.asarray(X_eval, dtype=float)
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_ev = (X_ev - mu) / sd
    A_tr = np.column_stack([np.ones(len(Z_tr), dtype=float), Z_tr])
    A_ev = np.column_stack([np.ones(len(Z_ev), dtype=float), Z_ev])
    p = A_tr.shape[1]
    reg = np.eye(p, dtype=float) * float(ridge)
    reg[0, 0] = 0.0
    theta = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    preds = A_ev @ theta
    resid_var = float(np.var(y_tr - A_tr @ theta))
    # Convert standardised weights back to raw feature units for exact linear attribution
    raw_coef = theta[1:] / sd
    raw_intercept = float(theta[0] - float(np.dot(raw_coef, mu)))
    return preds, {
        'theta_std': theta,
        'x_mean': mu,
        'x_sd': sd,
        'raw_coef': raw_coef,
        'raw_intercept': raw_intercept,
        'resid_var': resid_var,
    }


def _moving_block_bootstrap(
    diffs: np.ndarray,
    *,
    block_days: int = 5,
    resamples: int = 5000,
    alpha: float = 0.05 / 6.0,
    seed: int = 20261217,
) -> dict:
    """Two-sided (1 - alpha) moving-block bootstrap CI for mean daily MSE diff."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < max(block_days, 10):
        return {'n_days': n, 'mean': float(np.mean(d)) if n else None, 'ci_lower': None, 'ci_upper': None, 'verdict': 'DROP'}
    rng = np.random.default_rng(int(seed))
    b = max(1, min(int(block_days), n))
    n_blocks = int(math.ceil(n / b))
    max_start = n - b + 1
    starts = rng.integers(0, max_start, size=(int(resamples), n_blocks))
    offsets = np.arange(b, dtype=int)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(int(resamples), n_blocks * b)[:, :n]
    means = d[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        'n_days': int(n),
        'mean': float(np.mean(d)),
        'ci_lower': lo,
        'ci_upper': hi,
        'verdict': 'KEEP' if hi < 0.0 else 'DROP',
    }


def _expected_pips(pred_log: float, close14: float, pair: str, resid_var: float = 0.0) -> float:
    pip = PIP_SIZE.get(pair, 0.0001)
    rng_price = math.exp(float(pred_log) + 0.5 * max(0.0, float(resid_var))) * float(close14)
    return round(rng_price / pip, 1)


def _run_challengers(
    dates,
    aligned: dict,
    folds: list[Fold],
    cfg: dict,
    *,
    challengers_filter: list[str] | None = None,
) -> dict:
    """Execute static HAR-X reference and all requested challengers across identical folds."""
    pairs = list(cfg['pairs'])
    feat_cols = list(cfg['features']['columns'])
    selected = list(challengers_filter or cfg['scoring']['challengers'])

    oos_idx = np.concatenate([f.eval_idx for f in folds])
    n_oos = len(oos_idx)
    n_total = len(dates)

    y_true = {p: aligned[p]['y'].to_numpy(dtype=float)[oos_idx] for p in pairs}
    ref_preds = {p: np.full(n_oos, np.nan, dtype=float) for p in pairs}
    ch_preds = {ch: {p: np.full(n_oos, np.nan, dtype=float) for p in pairs} for ch in selected}
    ch_status: dict[str, dict] = {ch: {'status': 'ok'} for ch in selected}

    # Latest-fold state for live /fx-lab snapshot
    latest_state: dict[str, dict] = {p: {} for p in pairs}

    # 1. Per-pair models (static HAR-X, HMM HAR-X, Kalman HAR-X, CatBoost, TabM, TabPFN)
    need_tabular = any(c in selected for c in ('catboost', 'tabm', 'tabpfn'))
    TC = None
    if need_tabular:
        from . import tabular_challengers as TC  # noqa: PLC0415

    hmm_cfg = cfg['hmm']
    kal_cfg = cfg['kalman']
    cb_cfg = cfg['catboost']
    tabm_cfg = cfg['tabm']

    for p in pairs:
        df = aligned[p]
        X_all = df[feat_cols].to_numpy(dtype=float)
        y_all = df['y'].to_numpy(dtype=float)
        obs_hmm = df['log_ny_range_lag1'].to_numpy(dtype=float)
        close14_all = df['close14'].to_numpy(dtype=float)

        offset = 0
        for fi, f in enumerate(folds):
            ev = f.eval_idx
            m = len(ev)
            sl = slice(offset, offset + m)
            is_last = (fi == len(folds) - 1)

            # Static HAR-X reference
            p_ref, ref_meta = _fit_ridge_harx(X_all[f.train_idx], y_all[f.train_idx], X_all[ev], ridge=1.0)
            ref_preds[p][sl] = p_ref

            if is_last:
                last_row = X_all[ev[-1]]
                latest_state[p]['as_of_date'] = str(dates[ev[-1]].date())
                latest_state[p]['close14'] = round(float(close14_all[ev[-1]]), 5)
                latest_state[p]['harx_expected_log'] = round(float(p_ref[-1]), 5)
                latest_state[p]['harx_expected_pips'] = _expected_pips(
                    p_ref[-1], close14_all[ev[-1]], p, ref_meta['resid_var']
                )
                latest_state[p]['harx_attribution'] = linear_attribution(
                    last_row, ref_meta['raw_coef'], ref_meta['raw_intercept'], ref_meta['x_mean'], feat_cols
                )

            # Challenger 1: Forward-only HMM-augmented HAR-X
            if 'hmm_harx' in selected:
                hmm_params = fit_hmm_2state(
                    obs_hmm[f.train_idx],
                    n_iter=int(hmm_cfg['n_iter']),
                    random_state=int(hmm_cfg['random_state']),
                )
                p_high_upto = forward_filter(obs_hmm[: int(ev[-1]) + 1], hmm_params)
                tr_p = p_high_upto[f.train_idx]
                ev_p = p_high_upto[ev]
                lon_idx = feat_cols.index('log_london_range')
                X_tr_hmm = np.column_stack([X_all[f.train_idx], tr_p, tr_p * X_all[f.train_idx, lon_idx]])
                X_ev_hmm = np.column_stack([X_all[ev], ev_p, ev_p * X_all[ev, lon_idx]])
                p_hmm, _ = _fit_ridge_harx(X_tr_hmm, y_all[f.train_idx], X_ev_hmm, ridge=1.0)
                ch_preds['hmm_harx'][p][sl] = p_hmm
                ch_status['hmm_harx']['backend'] = hmm_params.backend
                if is_last:
                    latest_state[p]['p_high_vol'] = round(float(ev_p[-1]), 4)
                    latest_state[p]['regime'] = regime_label(float(ev_p[-1]))
                    latest_state[p]['hmm_backend'] = hmm_params.backend

            # Challenger 2: Kalman State-Space HAR-X
            if 'kalman_harx' in selected:
                p_kal, kal_state, kal_thetas = fit_and_predict_kalman_harx(
                    X_all[f.fit_idx], y_all[f.fit_idx],
                    X_all[f.val_idx], y_all[f.val_idx],
                    X_all[ev], y_all[ev],
                    q_grid=tuple(float(q) for q in kal_cfg['q_grid']),
                    ridge_init=float(kal_cfg['ridge_init']),
                )
                ch_preds['kalman_harx'][p][sl] = p_kal
                if is_last:
                    latest_state[p]['kalman_expected_log'] = round(float(p_kal[-1]), 5)
                    latest_state[p]['kalman_expected_pips'] = _expected_pips(
                        p_kal[-1], close14_all[ev[-1]], p, kal_state.R
                    )
                    latest_state[p]['kalman_q'] = float(kal_state.q)
                    z_last = (X_all[ev[-1]] - kal_state.x_mean) / kal_state.x_sd
                    latest_state[p]['kalman_attribution'] = kalman_attribution(
                        z_last, kal_thetas[-1], np.zeros_like(z_last), feat_cols
                    )

            # Challenger 3: CatBoost
            if 'catboost' in selected and ch_status['catboost']['status'] == 'ok':
                try:
                    p_cb, cb_model = TC.fit_and_predict_catboost(
                        X_all[f.fit_idx], y_all[f.fit_idx],
                        X_all[f.val_idx], y_all[f.val_idx],
                        X_all[ev], cb_cfg,
                    )
                    ch_preds['catboost'][p][sl] = p_cb
                    if is_last:
                        latest_state[p]['catboost_shap'] = catboost_shap_attribution(cb_model, X_all[ev[-1]], feat_cols)
                except ImportError as e:
                    ch_status['catboost'] = {'status': 'unavailable', 'reason': f'catboost not installed: {e}'}

            # Challenger 4: TabM (PyTorch k-head BatchEnsemble MLP)
            if 'tabm' in selected:
                p_tm, tm_meta = TC.fit_and_predict_tabm(
                    X_all[f.fit_idx], y_all[f.fit_idx],
                    X_all[f.val_idx], y_all[f.val_idx],
                    X_all[ev], tabm_cfg,
                )
                ch_preds['tabm'][p][sl] = p_tm
                ch_status['tabm']['device'] = tm_meta.get('device')

            # Challenger 5: TabPFN (graceful offline/gated fallback)
            if 'tabpfn' in selected and ch_status['tabpfn']['status'] == 'ok':
                p_pf, pf_info = TC.fit_and_predict_tabpfn(
                    X_all[f.train_idx], y_all[f.train_idx], X_all[ev], allow_cpu=True
                )
                if p_pf is None:
                    ch_status['tabpfn'] = pf_info
                else:
                    ch_preds['tabpfn'][p][sl] = p_pf
                    ch_status['tabpfn']['device'] = pf_info.get('device')

            offset += m

    # 2. Joint 6-pair Challenger 6: Cross-pair iTransformer
    if 'itransformer' in selected:
        from .itransformer_model import build_cross_pair_tensors, fit_and_predict_itransformer  # noqa: PLC0415

        it_cfg = cfg['itransformer']
        X_cube, Y_mat, valid_idx = build_cross_pair_tensors(
            aligned, pairs, feat_cols, lookback_days=int(it_cfg['lookback_days'])
        )
        day_to_pos = {int(day_i): pos for pos, day_i in enumerate(valid_idx)}
        offset = 0
        for f in folds:
            fit_pos = np.array([day_to_pos[int(i)] for i in f.fit_idx if int(i) in day_to_pos], dtype=int)
            val_pos = np.array([day_to_pos[int(i)] for i in f.val_idx if int(i) in day_to_pos], dtype=int)
            ev_pos = np.array([day_to_pos[int(i)] for i in f.eval_idx], dtype=int)
            preds_cube, it_meta = fit_and_predict_itransformer(
                X_cube[fit_pos], Y_mat[fit_pos],
                X_cube[val_pos], Y_mat[val_pos],
                X_cube[ev_pos], it_cfg,
            )
            m = len(f.eval_idx)
            sl = slice(offset, offset + m)
            for pi, p in enumerate(pairs):
                ch_preds['itransformer'][p][sl] = preds_cube[:, pi]
            ch_status['itransformer']['device'] = it_meta.get('device')
            offset += m

    return {
        'oos_idx': oos_idx,
        'n_total': n_total,
        'y_true': y_true,
        'ref_preds': ref_preds,
        'ch_preds': ch_preds,
        'ch_status': ch_status,
        'latest_state': latest_state,
    }


def run_evaluation(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    frames: dict | None = None,
    dry_run: bool = False,
    challengers_filter: list[str] | None = None,
    write_outputs: bool = True,
) -> dict:
    """Run full walk-forward evaluation, score with Bonferroni bootstrap, and write outputs."""
    cfg = cfg or load_config()
    if not dry_run:
        gate = check_preregistration(cfg, repo=repo)
        if not gate['ready']:
            raise RuntimeError(f"Pre-registration gate refused scoring: {gate['reason']}")

    dates, aligned = build_aligned_datasets(cfg, frames=frames, repo=repo)
    folds = make_expanding_folds(dates, cfg)
    if not folds:
        raise RuntimeError('No valid expanding walk-forward folds produced')

    raw = _run_challengers(dates, aligned, folds, cfg, challengers_filter=challengers_filter)
    pairs = list(cfg['pairs'])
    sc = cfg['scoring']
    alpha = float(sc['alpha'])
    block_days = int(sc['block_days'])
    resamples = int(sc['resamples'])
    seed = int(sc['seed'])
    selected = list(challengers_filter or sc['challengers'])

    # Pooled daily MSE for static HAR-X reference
    se_ref_mat = np.column_stack([(raw['y_true'][p] - raw['ref_preds'][p]) ** 2 for p in pairs])
    se_ref_day = np.mean(se_ref_mat, axis=1)
    ref_mse = float(np.mean(se_ref_day))

    challengers_out: list[dict] = [{
        'name': 'static_harx',
        'role': 'reference',
        'status': 'ok',
        'mse': round(ref_mse, 6),
        'diff': 0.0,
        'pct_change': 0.0,
        'ci_lower': None,
        'ci_upper': None,
        'verdict': 'REFERENCE',
    }]
    per_pair_board: dict[str, dict] = {
        p: {'static_harx_mse': round(float(np.mean(se_ref_mat[:, i])), 6)}
        for i, p in enumerate(pairs)
    }

    hyp_rows: list[dict] = []
    for idx_ch, name in enumerate(selected, start=1):
        st = raw['ch_status'][name]
        if st.get('status') != 'ok':
            entry = {
                'name': name,
                'role': 'challenger',
                'status': 'unavailable',
                'reason': st.get('reason', 'unavailable'),
                'mse': None,
                'diff': None,
                'pct_change': None,
                'ci_lower': None,
                'ci_upper': None,
                'verdict': 'UNAVAILABLE',
            }
            challengers_out.append(entry)
            hyp_rows.append({
                'cell_id': f'H_adapt.{idx_ch}_{name}_vs_harx',
                'challenger': name,
                'reference': 'static_harx',
                'n_oos_days': len(se_ref_day),
                'n_pairs': len(pairs),
                'mse_ref': round(ref_mse, 6),
                'mse_challenger': '',
                'mse_diff': '',
                'pct_change': '',
                'ci_lower': '',
                'ci_upper': '',
                'alpha': round(alpha, 6),
                'verdict': 'UNAVAILABLE',
                'note': st.get('reason', 'unavailable'),
            })
            continue

        se_ch_mat = np.column_stack([(raw['y_true'][p] - raw['ch_preds'][name][p]) ** 2 for p in pairs])
        se_ch_day = np.mean(se_ch_mat, axis=1)
        ch_mse = float(np.mean(se_ch_day))
        boot = _moving_block_bootstrap(
            se_ch_day - se_ref_day,
            block_days=block_days,
            resamples=resamples,
            alpha=alpha,
            seed=seed + idx_ch * 101,
        )
        pct = 100.0 * (ch_mse - ref_mse) / max(ref_mse, 1e-12)
        entry = {
            'name': name,
            'role': 'challenger',
            'status': 'ok',
            'meta': {k: v for k, v in st.items() if k != 'status'},
            'mse': round(ch_mse, 6),
            'diff': round(float(boot['mean']), 6),
            'pct_change': round(pct, 3),
            'ci_lower': round(float(boot['ci_lower']), 6) if boot['ci_lower'] is not None else None,
            'ci_upper': round(float(boot['ci_upper']), 6) if boot['ci_upper'] is not None else None,
            'verdict': boot['verdict'],
        }
        challengers_out.append(entry)
        for i, p in enumerate(pairs):
            pm = float(np.mean(se_ch_mat[:, i]))
            rm = float(np.mean(se_ref_mat[:, i]))
            per_pair_board[p][name] = {
                'mse': round(pm, 6),
                'pct_change': round(100.0 * (pm - rm) / max(rm, 1e-12), 2),
            }
        hyp_rows.append({
            'cell_id': f'H_adapt.{idx_ch}_{name}_vs_harx',
            'challenger': name,
            'reference': 'static_harx',
            'n_oos_days': int(boot['n_days']),
            'n_pairs': len(pairs),
            'mse_ref': round(ref_mse, 6),
            'mse_challenger': round(ch_mse, 6),
            'mse_diff': round(float(boot['mean']), 6),
            'pct_change': round(pct, 3),
            'ci_lower': round(float(boot['ci_lower']), 6),
            'ci_upper': round(float(boot['ci_upper']), 6),
            'alpha': round(alpha, 6),
            'verdict': boot['verdict'],
            'note': 'gross of cost, bid prices, size only',
        })

    dcfg = cfg['drift']
    drift_report = assess_multi_pair_drift(
        aligned,
        list(cfg['features']['columns']),
        recent_days=int(dcfg['recent_days']),
        n_bins=int(dcfg['n_bins']),
        warn_psi=float(dcfg['warn_psi']),
        error_psi=float(dcfg['error_psi']),
        pred_series=raw['ref_preds'],
    )

    gen_utc = datetime.now(timezone.utc).isoformat(timespec='seconds')
    summary = {
        'family': cfg['family'],
        'generated_at': gen_utc,
        'dry_run': bool(dry_run),
        'config_digest': config_digest(cfg),
        'disclosure': GROSS_HEADER,
        'pairs': pairs,
        'n_folds': len(folds),
        'n_oos_days': int(len(se_ref_day)),
        'date_range': f"{dates[raw['oos_idx'][0]].date()} .. {dates[raw['oos_idx'][-1]].date()}",
        'alpha': alpha,
        'family_size': int(sc['family_size']),
        'environment': {'python': sys.executable},
        'challengers': challengers_out,
        'per_pair_scoreboard': per_pair_board,
        'drift': drift_report,
    }
    snapshot = {
        'generated_at': gen_utc,
        'dry_run': bool(dry_run),
        'disclosure': GROSS_HEADER,
        'pairs': raw['latest_state'],
        'drift': drift_report,
    }

    if write_outputs:
        rdir = results_dir(cfg, repo)
        os.makedirs(rdir, exist_ok=True)
        with open(os.path.join(rdir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(summary, fh, indent=2)
            fh.write('\n')
        with open(os.path.join(rdir, 'latest_snapshot.json'), 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(snapshot, fh, indent=2)
            fh.write('\n')
        _write_results_md(os.path.join(rdir, 'RESULTS.md'), summary)
        if not dry_run:
            _write_hypothesis_log(os.path.join(rdir, 'fx_regime_adaptive_hypothesis_log.csv'), hyp_rows)

    return {'summary': summary, 'snapshot': snapshot, 'hypothesis_rows': hyp_rows}


def _write_hypothesis_log(path: str, rows: list[dict]) -> None:
    cols = [
        'cell_id', 'challenger', 'reference', 'n_oos_days', 'n_pairs',
        'mse_ref', 'mse_challenger', 'mse_diff', 'pct_change',
        'ci_lower', 'ci_upper', 'alpha', 'verdict', 'note',
    ]
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_results_md(path: str, summary: dict) -> None:
    lines = [
        '# fx-regime-adaptive-range — Out-of-Sample Evaluation Results',
        '',
        f"> **{summary['disclosure']}**",
        '',
        f"- Generated UTC: `{summary['generated_at']}`",
        f"- OOS period: `{summary['date_range']}` (`{summary['n_folds']}` expanding 6-month folds, `{summary['n_oos_days']}` OOS days × `{len(summary['pairs'])}` standard pairs)",
        f"- Pairs: `{', '.join(summary['pairs'])}`",
        f"- Bonferroni bar: `alpha = {summary['alpha']:.6f}` (`0.05 / {summary['family_size']}`), 5-day moving-block bootstrap",
        '',
        '## Pooled Cross-Pair Scoreboard vs Static HAR-X',
        '',
        '| Model | Pooled MSE | ΔMSE | ΔMSE % | 99.17% Block-Bootstrap CI | Verdict |',
        '|---|---:|---:|---:|---|---|',
    ]
    for c in summary['challengers']:
        mse = f"{c['mse']:.6f}" if c['mse'] is not None else '—'
        diff = f"{c['diff']:+.6f}" if c['diff'] is not None else '—'
        pct = f"{c['pct_change']:+.2f}%" if c['pct_change'] is not None else '—'
        ci = f"[{c['ci_lower']:+.6f}, {c['ci_upper']:+.6f}]" if c['ci_lower'] is not None else (c.get('reason') or '—')
        lines.append(f"| `{c['name']}` | {mse} | {diff} | {pct} | `{ci}` | **{c['verdict']}** |")

    lines += ['', '## Per-Pair ΔMSE % vs Static HAR-X (Descriptive)', '']
    ch_names = [c['name'] for c in summary['challengers'] if c['role'] == 'challenger' and c['status'] == 'ok']
    header = '| Pair | Static HAR-X MSE | ' + ' | '.join(f'`{n}`' for n in ch_names) + ' |'
    sep = '|---|---:|' + '|'.join(['---:'] * len(ch_names)) + '|'
    lines.extend([header, sep])
    for p, row in summary['per_pair_scoreboard'].items():
        vals = [f"{row[n]['pct_change']:+.2f}%" if n in row else '—' for n in ch_names]
        lines.append(f"| `{p}` | {row['static_harx_mse']:.6f} | " + ' | '.join(vals) + ' |')

    dr = summary['drift']
    lines += [
        '',
        '## Operational PSI Feature Drift (Latest 30 Trading Days)',
        '',
        f"- Overall level: **{dr['level'].upper()}** · max PSI = `{dr['max_psi']:.4f}` (`{dr.get('worst_pair')}` / `{dr.get('worst_feature')}`)",
        '',
    ]
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Evaluate fx-regime-adaptive-range challengers.')
    ap.add_argument('--dry-run', action='store_true', help='Skip pre-registration commit gate and do not write registry CSV.')
    ap.add_argument('--only', nargs='*', default=None, help='Optional subset of challengers to run (dry-run debugging).')
    args = ap.parse_args(argv)
    out = run_evaluation(dry_run=args.dry_run, challengers_filter=args.only)
    print(json.dumps({
        'date_range': out['summary']['date_range'],
        'n_oos_days': out['summary']['n_oos_days'],
        'challengers': [{k: c[k] for k in ('name', 'mse', 'pct_change', 'verdict')} for c in out['summary']['challengers']],
        'drift': {'level': out['summary']['drift']['level'], 'max_psi': out['summary']['drift']['max_psi']},
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
