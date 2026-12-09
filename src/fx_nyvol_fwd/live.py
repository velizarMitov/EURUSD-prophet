"""Live forecast, settlement, frozen fitting, and MT5 TSV export for fx_nyvol_fwd.

    python -m src.fx_nyvol_fwd.live --fit-frozen     fit & freeze EURUSD MLP + GBPUSD LGBM + HAR
    python -m src.fx_nyvol_fwd.live --pass forecast  run after 14:00 Berlin (16:06 Sofia)
    python -m src.fx_nyvol_fwd.live --pass settle    run after 21:00 Berlin (23:06 Sofia)
    python -m src.fx_nyvol_fwd.live --pass export    rebuild Common\\Files\\EURUSDProphet\\fx_ny_range.tsv

Safety & scientific invariants:
  * Read-only MT5 access pinned via ``src.mt5_terminal.initialize_mt5``; never
    places, modifies, or inspects broker orders.
  * Never touches ``models/``, ``config.json``, or other families' caches.
  * Strict no-look-ahead: ``forecast`` truncates every pair's H1 bars to
    ``label <= 14:00`` on the forecast date before building ``fx_nyvol`` features.
  * Append-only logs under ``results/fx_nyvol_fwd/forward/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch

from ..fx_nyvol import load_config as load_nyvol_config
from ..fx_nyvol.features import build_features
from ..fx_nyvol.models import ensemble_predict, ols_fit, ols_predict, train_lightgbm, train_mlp
from ..fx_nyvol.target import calendar as ny_calendar
from ..fx_nyvol.target import eligibility as ny_eligibility
from ..fx_nyvol.target import grids as ny_grids
from ..fx_nyvol.target import load_frames as load_nyvol_frames
from ..fx_nyvol.target import targets as ny_targets
from ..fx_nyvol.splits import Standardiser
from ..fx_session.model_mlp import build_mlp
from . import GROSS_HEADER, artifacts_dir, load_config, minutes, results_dir
from .prereg import check_preregistration, load_manifest, manifest_path, sha256_file

LOGS = {
    'forecasts': [
        'date', 'pair', 'model', 'status', 'phase', 'close14',
        'p_model', 'p_har', 'expected_pips', 'har_pips', 'logged_at',
    ],
    'settlements': [
        'date', 'pair', 'model', 'status', 'phase', 'y', 'p_model', 'p_har',
        'se_model', 'se_har', 'realised_pips', 'realised_high', 'realised_low', 'settled_at',
    ],
}


def log_path(cfg: dict, name: str) -> str:
    return os.path.join(results_dir(cfg), 'forward', f'{name}.csv')


def read_log(cfg: dict, name: str) -> pd.DataFrame:
    p = log_path(cfg, name)
    if not os.path.exists(p) or not os.path.getsize(p):
        return pd.DataFrame(columns=LOGS[name])
    d = pd.read_csv(p, keep_default_na=False, na_values=[''])
    if 'date' in d.columns and len(d):
        d['date'] = pd.to_datetime(d['date'], utc=True)
    return d


def append_row(cfg: dict, name: str, row: dict) -> None:
    p = log_path(cfg, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    new = not os.path.exists(p) or not os.path.getsize(p)
    with open(p, 'a', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=LOGS[name], lineterminator='\n')
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in LOGS[name]})


def _frozen_dir(cfg: dict) -> str:
    return os.path.join(artifacts_dir(cfg), 'frozen')


def _cache_dir(cfg: dict) -> str:
    return os.path.join(artifacts_dir(cfg), 'cache')


def _label_now(now_utc=None) -> pd.Timestamp:
    from ..forecast_eval.m15_data import label_now
    return label_now(now_utc)


# ── Frozen model fitting & inference ─────────────────────────────────────────

def fit_frozen_models(
    cfg: dict | None = None,
    ny_cfg: dict | None = None,
    frames: dict | None = None,
    points: dict | None = None,
) -> dict:
    """Fit and freeze the cleared models (EURUSD MLP, GBPUSD LGBM, per-pair HAR)
    under research_models/fx_nyvol_fwd/frozen/ and write manifest.json."""
    cfg = cfg or load_config()
    ny_cfg = ny_cfg or load_nyvol_config()
    if frames is None or points is None:
        frames, points = load_nyvol_frames(ny_cfg)

    cal = ny_calendar(frames, ny_cfg)
    dates = cal.index
    gr = {p: ny_grids(frames[p], dates) for p in ny_cfg['factor_pairs']}
    reason = ny_eligibility(frames, points, ny_cfg, cal=cal, gr=gr)
    tgs = ny_targets(frames, points, ny_cfg, dates, gr=gr)
    y_avail = {p: tgs[p]['y'].where(reason == '') for p in ny_cfg['pairs']}
    feats = build_features(frames, points, ny_cfg, dates, y_avail, gr=gr)

    fdir = _frozen_dir(cfg)
    os.makedirs(fdir, exist_ok=True)
    har_cols = list(ny_cfg['features']['har_columns'])
    all_cols = list(ny_cfg['features']['columns'])
    val_frac = float(ny_cfg['folds']['val_fraction'])

    files: dict[str, str] = {}
    summary: dict[str, dict] = {}

    for pair in cfg['pairs']:
        Xdf = feats[pair][all_cols]
        y_ser = y_avail[pair]
        ok = Xdf.notna().all(axis=1) & y_ser.notna()
        X_all = Xdf.loc[ok].to_numpy(dtype=float)
        X_har = Xdf.loc[ok, har_cols].to_numpy(dtype=float)
        y_all = y_ser.loc[ok].to_numpy(dtype=float)
        if len(y_all) < 60:
            raise RuntimeError(f'not enough training days for {pair}: {len(y_all)}')

        # Fit HAR on all eligible history
        har_coef = ols_fit(X_har, y_all)
        har_file = f'{pair}_har.json'
        har_path = os.path.join(fdir, har_file)
        with open(har_path, 'w', encoding='utf-8', newline='\n') as fh:
            json.dump({'coef': [float(c) for c in har_coef], 'columns': har_cols}, fh, indent=2)
        files[har_file] = sha256_file(har_path)

        split = max(30, int(len(y_all) * (1.0 - val_frac)))
        X_fit, y_fit = X_all[:split], y_all[:split]
        X_val, y_val = X_all[split:], y_all[split:]
        kind = cfg['pair_models'][pair]

        if kind == 'lightgbm':
            lgb_model = train_lightgbm(X_fit, y_fit, X_val, y_val, ny_cfg['lightgbm'])
            lgb_file = f'{pair}_lightgbm.pkl'
            lgb_path = os.path.join(fdir, lgb_file)
            joblib.dump(lgb_model, lgb_path)
            files[lgb_file] = sha256_file(lgb_path)
        elif kind == 'mlp':
            x_sc = Standardiser(X_fit)
            y_sc = Standardiser(y_fit)
            mlp_params = dict(ny_cfg['mlp'])
            mlp_params['allow_cpu'] = bool(cfg.get('mlp_allow_cpu', True))
            seeds = list(mlp_params['seeds'])
            states = []
            for s in seeds:
                m, _meta = train_mlp(
                    x_sc.transform(X_fit).astype(np.float32),
                    y_sc.transform(y_fit).astype(np.float32),
                    x_sc.transform(X_val).astype(np.float32),
                    y_sc.transform(y_val).astype(np.float32),
                    mlp_params,
                    int(s),
                )
                states.append(m.state_dict())
            bundle = {
                'n_features': X_fit.shape[1],
                'hidden': list(mlp_params['hidden']),
                'dropout': list(mlp_params['dropout']),
                'seeds': seeds,
                'x_mean': np.asarray(x_sc.mean, dtype=float).tolist(),
                'x_sd': np.asarray(x_sc.sd, dtype=float).tolist(),
                'y_mean': float(y_sc.mean),
                'y_sd': float(y_sc.sd),
                'states': states,
            }
            mlp_file = f'{pair}_mlp.pt'
            mlp_path = os.path.join(fdir, mlp_file)
            torch.save(bundle, mlp_path)
            files[mlp_file] = sha256_file(mlp_path)
        else:
            raise ValueError(f'unsupported model kind for {pair}: {kind}')

        summary[pair] = {
            'model': kind,
            'n_days': int(len(y_all)),
            'train_end': str(Xdf.loc[ok].index[-1].date()),
        }

    man = {
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'pairs': summary,
        'files_sha256': files,
    }
    mp = manifest_path(cfg)
    with open(mp, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(man, fh, indent=2, sort_keys=True)
        fh.write('\n')
    return man


def predict_from_frozen(cfg: dict, pair: str, x_row: np.ndarray, x_har: np.ndarray) -> tuple[float, float]:
    """Run the frozen challenger and HAR baseline for one feature row."""
    fdir = _frozen_dir(cfg)
    with open(os.path.join(fdir, f'{pair}_har.json'), encoding='utf-8') as fh:
        har_coef = np.asarray(json.load(fh)['coef'], dtype=float)
    p_har = float(ols_predict(har_coef, x_har.reshape(1, -1))[0])

    kind = cfg['pair_models'][pair]
    if kind == 'lightgbm':
        m = joblib.load(os.path.join(fdir, f'{pair}_lightgbm.pkl'))
        p_mod = float(m.predict(x_row.reshape(1, -1))[0])
    elif kind == 'mlp':
        bundle = torch.load(os.path.join(fdir, f'{pair}_mlp.pt'), map_location='cpu', weights_only=False)
        x_sc = Standardiser.__new__(Standardiser)
        x_sc.mean = np.asarray(bundle['x_mean'], dtype=float)
        x_sc.sd = np.asarray(bundle['x_sd'], dtype=float)
        y_sc = Standardiser.__new__(Standardiser)
        y_sc.mean = float(bundle['y_mean'])
        y_sc.sd = float(bundle['y_sd'])
        members = []
        for st in bundle['states']:
            net = build_mlp(int(bundle['n_features']), bundle['hidden'], bundle['dropout'])
            net.load_state_dict(st)
            net.eval()
            members.append(net)
        p_mod = float(ensemble_predict(members, x_sc.transform(x_row.reshape(1, -1)).astype(np.float32), len(members), y_sc)[0])
    else:
        raise ValueError(f'unsupported model kind: {kind}')
    return p_mod, p_har


# ── Read-only MT5 live cache top-up ──────────────────────────────────────────

def fetch_live_h1(cfg: dict, mt5=None) -> tuple[dict, dict]:
    """Top up per-pair append-only H1 caches from the pinned MT5 terminal."""
    from src.mt5_terminal import initialize_mt5
    if mt5 is None:
        import MetaTrader5 as mt5
    ny_cfg = load_nyvol_config()
    base_frames, points = load_nyvol_frames(ny_cfg)
    cdir = _cache_dir(cfg)
    os.makedirs(cdir, exist_ok=True)
    now_lbl = _label_now()
    n_bars = int(cfg['mt5']['h1_bars'])

    if not initialize_mt5(mt5, path=cfg['mt5'].get('terminal_path')):
        raise ConnectionError('MT5 terminal unreachable')
    try:
        out_frames = {}
        for pair in cfg['factor_pairs']:
            mt5.symbol_select(pair, True)
            rates = mt5.copy_rates_from_pos(pair, mt5.TIMEFRAME_H1, 1, n_bars)
            info = mt5.symbol_info(pair)
            if info is not None and getattr(info, 'point', 0):
                points[pair] = float(info.point)
            merged = base_frames[pair]
            cpath = os.path.join(cdir, f'{pair}_h1.csv')
            if os.path.exists(cpath):
                cached = pd.read_csv(cpath, index_col='time', parse_dates=['time'])
                cached.index = pd.to_datetime(cached.index, utc=True)
                merged = pd.concat([merged, cached[cached.index > merged.index[-1]]])
            if rates is not None and len(rates):
                fresh = pd.DataFrame(rates)
                fresh['time'] = pd.to_datetime(fresh['time'], unit='s', utc=True)
                fresh = fresh.set_index('time')[['open', 'high', 'low', 'close', 'spread']].astype(float)
                fresh = fresh[fresh.index + pd.Timedelta(hours=1) <= now_lbl]
                merged = pd.concat([merged, fresh[fresh.index > merged.index[-1]]])
                merged = merged[~merged.index.duplicated(keep='last')].sort_index()
                merged.tail(5000).to_csv(cpath)
            out_frames[pair] = merged
        return out_frames, points
    finally:
        mt5.shutdown()


# ── Daily passes: forecast & settle ──────────────────────────────────────────

def run_forecast_pass(
    cfg: dict | None = None,
    *,
    frames: dict | None = None,
    points: dict | None = None,
    now_utc=None,
    export_chart: bool = True,
) -> dict:
    """Compute today's NY range forecasts from bars labelled <= 14:00 Berlin."""
    cfg = cfg or load_config()
    ny_cfg = load_nyvol_config()
    if load_manifest(cfg) is None:
        return {'status': 'not_fitted', 'logged': 0}

    lbl = _label_now(now_utc)
    if lbl.weekday() >= 5:
        return {'status': 'weekend', 'logged': 0}
    if lbl.hour * 60 + lbl.minute < minutes(cfg['forward']['forecast_after']):
        return {'status': 'before_window', 'label_now': str(lbl), 'logged': 0}

    if frames is None or points is None:
        frames, points = fetch_live_h1(cfg)

    day = lbl.normalize()
    cutoff = day + pd.Timedelta(hours=int(cfg['forward']['pre_session_last_hour']))
    # Strict no-look-ahead: truncate every pair to bars labelled <= 14:00 today
    trunc = {p: f[f.index <= cutoff] for p, f in frames.items()}

    existing = read_log(cfg, 'forecasts')
    done_keys = {
        (pd.Timestamp(r['date']).date().isoformat(), str(r['pair']))
        for _, r in existing.iterrows()
    } if len(existing) else set()

    prereg = check_preregistration(cfg)
    phase = 'forward' if prereg['ready'] else 'dry_run'
    logged_at = datetime.now(timezone.utc).isoformat(timespec='seconds')

    cal = ny_calendar(trunc, ny_cfg)
    dates = cal.index
    if day not in dates:
        dates = dates.union(pd.DatetimeIndex([day])).sort_values()
    gr = {p: ny_grids(trunc[p], dates) for p in ny_cfg['factor_pairs']}
    reason = ny_eligibility(trunc, points, ny_cfg, cal=cal.reindex(dates).fillna({'reason': ''}), gr=gr)
    tgs = ny_targets(trunc, points, ny_cfg, dates, gr=gr)
    y_avail = {p: tgs[p]['y'].where(reason == '') for p in ny_cfg['pairs']}
    feats = build_features(trunc, points, ny_cfg, dates, y_avail, gr=gr)

    all_cols = list(ny_cfg['features']['columns'])
    har_cols = list(ny_cfg['features']['har_columns'])
    logged = 0
    for pair in cfg['pairs']:
        key = (day.date().isoformat(), pair)
        if key in done_keys:
            continue
        row_df = feats[pair].loc[[day]]
        c14 = float(tgs[pair].loc[day, 'close14']) if day in tgs[pair].index else float('nan')
        if row_df[all_cols].isna().any().any() or not math.isfinite(c14):
            append_row(cfg, 'forecasts', {
                'date': day.date().isoformat(),
                'pair': pair,
                'model': cfg['pair_models'][pair],
                'status': 'missing_features',
                'phase': phase,
                'logged_at': logged_at,
            })
            logged += 1
            continue

        x_row = row_df[all_cols].to_numpy(dtype=float)[0]
        x_har = row_df[har_cols].to_numpy(dtype=float)[0]
        p_mod, p_har = predict_from_frozen(cfg, pair, x_row, x_har)
        pip = float(ny_cfg['data']['pip'][pair])
        exp_pips = math.exp(p_mod) * c14 / pip
        har_pips = math.exp(p_har) * c14 / pip
        append_row(cfg, 'forecasts', {
            'date': day.date().isoformat(),
            'pair': pair,
            'model': cfg['pair_models'][pair],
            'status': 'ok',
            'phase': phase,
            'close14': f'{c14:.5f}',
            'p_model': f'{p_mod:.6f}',
            'p_har': f'{p_har:.6f}',
            'expected_pips': f'{exp_pips:.1f}',
            'har_pips': f'{har_pips:.1f}',
            'logged_at': logged_at,
        })
        logged += 1

    if export_chart:
        export_mt5_tsv(cfg)
    return {'status': 'ok', 'date': day.date().isoformat(), 'phase': phase, 'logged': logged}


def run_settle_pass(
    cfg: dict | None = None,
    *,
    frames: dict | None = None,
    points: dict | None = None,
    now_utc=None,
    export_chart: bool = True,
) -> dict:
    """Settle any ok forecast whose 21:00 Berlin bar has closed."""
    cfg = cfg or load_config()
    ny_cfg = load_nyvol_config()
    fc = read_log(cfg, 'forecasts')
    if fc.empty:
        return {'status': 'no_forecasts', 'settled': 0}

    st = read_log(cfg, 'settlements')
    settled_keys = {
        (pd.Timestamp(r['date']).date().isoformat(), str(r['pair']))
        for _, r in st.iterrows()
    } if len(st) else set()

    ok_fc = fc[fc['status'] == 'ok']
    pending = [
        r for _, r in ok_fc.iterrows()
        if (pd.Timestamp(r['date']).date().isoformat(), str(r['pair'])) not in settled_keys
    ]
    if not pending:
        return {'status': 'up_to_date', 'settled': 0}

    if frames is None or points is None:
        frames, points = fetch_live_h1(cfg)

    lbl = _label_now(now_utc)
    settled_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    dates = pd.DatetimeIndex(sorted({pd.Timestamp(r['date']).normalize() for r in pending}))
    gr = {p: ny_grids(frames[p], dates) for p in ny_cfg['pairs']}
    tgs = ny_targets(frames, points, ny_cfg, dates, gr=gr)

    settled = 0
    for r in pending:
        day = pd.Timestamp(r['date']).normalize()
        bar21 = day + pd.Timedelta(hours=int(cfg['forward']['settle_last_hour']))
        if bar21 + pd.Timedelta(hours=1) > lbl:
            continue
        pair = str(r['pair'])
        y = float(tgs[pair].loc[day, 'y']) if day in tgs[pair].index else float('nan')
        if not math.isfinite(y):
            append_row(cfg, 'settlements', {
                'date': day.date().isoformat(),
                'pair': pair,
                'model': r['model'],
                'status': 'incomplete_session',
                'phase': r['phase'],
                'settled_at': settled_at,
            })
            settled += 1
            continue

        p_mod, p_har = float(r['p_model']), float(r['p_har'])
        c14 = float(r['close14'])
        pip = float(ny_cfg['data']['pip'][pair])
        a, b = ny_cfg['session']['target_hours']
        pos = dates.get_loc(day)
        half = gr[pair]['spread'][pos, a:b + 1] * points[pair] / 2.0
        hi = float(np.nanmax(gr[pair]['high'][pos, a:b + 1] + half))
        lo = float(np.nanmin(gr[pair]['low'][pos, a:b + 1] + half))
        real_pips = (hi - lo) / pip

        append_row(cfg, 'settlements', {
            'date': day.date().isoformat(),
            'pair': pair,
            'model': r['model'],
            'status': 'ok',
            'phase': r['phase'],
            'y': f'{y:.6f}',
            'p_model': f'{p_mod:.6f}',
            'p_har': f'{p_har:.6f}',
            'se_model': f'{(y - p_mod) ** 2:.8f}',
            'se_har': f'{(y - p_har) ** 2:.8f}',
            'realised_pips': f'{real_pips:.1f}',
            'realised_high': f'{hi:.5f}',
            'realised_low': f'{lo:.5f}',
            'settled_at': settled_at,
        })
        settled += 1

    if export_chart and settled:
        export_mt5_tsv(cfg)
    return {'status': 'ok', 'settled': settled}


# ── MT5 chart TSV export (size only) ─────────────────────────────────────────

def mt5_tsv_path(cfg: dict, common_root: str | None = None) -> str:
    root = common_root or os.path.join(
        os.environ.get('APPDATA', ''), 'MetaQuotes', 'Terminal', 'Common', 'Files'
    )
    return os.path.join(root, cfg['export']['subdir'], cfg['export']['file'])


def export_mt5_tsv(cfg: dict | None = None, common_root: str | None = None) -> str | None:
    """Write Common\\Files\\EURUSDProphet\\fx_ny_range.tsv (size only, no direction)."""
    cfg = cfg or load_config()
    dest = mt5_tsv_path(cfg, common_root)
    if not os.path.dirname(dest):
        return None
    fc = read_log(cfg, 'forecasts')
    st = read_log(cfg, 'settlements')
    st_map = {}
    if len(st):
        for _, r in st[st['status'] == 'ok'].iterrows():
            st_map[(pd.Timestamp(r['date']).date().isoformat(), str(r['pair']))] = r

    n_fwd = int(len(st[(st['status'] == 'ok') & (st['phase'] == 'forward')])) if len(st) else 0
    min_days = int(cfg['forward']['min_days'])
    gen = datetime.now(timezone.utc).strftime('%Y.%m.%d %H:%M')
    lines = [
        f'#meta\tversion=1\tgenerated_utc={gen}\tforward_settled={n_fwd}\tmin_days={min_days}',
        f'#note\t{GROSS_HEADER}',
        'date\tpair\tmodel\tclose14\texpected_pips\trealised_pips\trealised_high\trealised_low\tlabel_bg\tlabel_en',
    ]
    if len(fc):
        ok = fc[fc['status'] == 'ok'].tail(int(cfg['export']['display_days']) * len(cfg['pairs']))
        for _, r in ok.iterrows():
            dstr = pd.Timestamp(r['date']).date().isoformat()
            pair = str(r['pair'])
            ep = float(r['expected_pips'])
            sr = st_map.get((dstr, pair))
            rp = f"{float(sr['realised_pips']):.1f}" if sr is not None else ''
            rh = str(sr['realised_high']) if sr is not None else ''
            rl = str(sr['realised_low']) if sr is not None else ''
            bg = f'NY диапазон ({r["model"]}): ~{ep:.0f} пипса (само размер)'
            en = f'NY range ({r["model"]}): ~{ep:.0f} pips (size only)'
            lines.append(
                f"{dstr.replace('-', '.')}\t{pair}\t{r['model']}\t{r['close14']}\t{ep:.1f}\t{rp}\t{rh}\t{rl}\t{bg}\t{en}"
            )
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')
        return dest
    except OSError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='FX NY range forward runner.')
    ap.add_argument('--fit-frozen', action='store_true')
    ap.add_argument('--pass', dest='mode', choices=['forecast', 'settle', 'export'])
    args = ap.parse_args(argv)
    if args.fit_frozen:
        out = fit_frozen_models()
    elif args.mode == 'forecast':
        out = run_forecast_pass()
    elif args.mode == 'settle':
        out = run_settle_pass()
    elif args.mode == 'export':
        out = {'exported': export_mt5_tsv()}
    else:
        ap.print_help()
        return 0
    print(json.dumps(out, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
