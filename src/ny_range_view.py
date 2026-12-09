"""Read-only view payload behind /ny-range and GET /api/ny-range.

Surfaces the three NY-session range systems (size only, gross of cost):
  1. Gold NY Range HAR-X (``results/gold_nyfwd/``) — historical KEEP (-15.3% MSE vs HAR).
  2. FX NY Range HAR-X (``results/fx_ny_orb/forward/``) — live EURUSD & GBPUSD HAR-X range.
  3. FX NY Range Non-Linear (``results/fx_nyvol_fwd/``) — historical KEEP: EURUSD 5-seed MLP
     (-12.2% MSE vs HAR) and GBPUSD LightGBM (-6.2% MSE vs HAR).

Invariants:
  * Strictly read-only: writes nothing, fits nothing, calls no broker API.
  * Pre-scoring blinding: before a forward family is scored in its registry,
    no squared error or MSE comparison is ever returned — only forecasts,
    realised session ranges, and forward day counts.
"""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER_TZ = 'Europe/Sofia'


def _safe_float(v):
    try:
        f = float(v)
        return f if pd.notna(f) else None
    except (TypeError, ValueError):
        return None


def _gold_ny_section(base_dir: str = BASE_DIR) -> dict:
    from src.gold_nyfwd import CELL, load_config
    from src.gold_nyfwd.live import read_log
    from src.gold_nyfwd.registry import read_rows

    cfg = load_config()
    cfg = {**cfg, 'paths': {**cfg['paths'], 'results': os.path.join(base_dir, cfg['paths']['results'])}}
    fc = read_log(cfg, 'forecasts')
    st = read_log(cfg, 'settlements')
    scored = next((r for r in read_rows(cfg) if r.get('hypothesis') == CELL), None)
    ok_fc = fc[fc['status'] == 'ok'] if len(fc) else fc
    ok_st = st[st['status'] == 'ok'] if len(st) else st

    latest = None
    if len(ok_fc):
        r = ok_fc.sort_values('date').iloc[-1]
        latest = {
            'date': str(pd.Timestamp(r['date']).date()),
            'close14': _safe_float(r.get('close14')),
            'expected_usd': _safe_float(r.get('F')),
            'contract': str(r.get('contract', '')),
            'logged_at': str(r.get('logged_at', '')),
        }

    recent = []
    if len(ok_fc):
        st_by_date = {
            str(pd.Timestamp(r['date']).date()): r
            for _, r in ok_st.iterrows()
        } if len(ok_st) else {}
        for _, r in ok_fc.sort_values('date').tail(10).iloc[::-1].iterrows():
            dstr = str(pd.Timestamp(r['date']).date())
            sr = st_by_date.get(dstr)
            real_usd = None
            if sr is not None:
                hi, lo = _safe_float(sr.get('realised_high')), _safe_float(sr.get('realised_low'))
                if hi is not None and lo is not None:
                    real_usd = round(hi - lo, 2)
            recent.append({
                'date': dstr,
                'contract': str(r.get('contract', '')),
                'expected_usd': round(_safe_float(r.get('F')), 2) if _safe_float(r.get('F')) is not None else None,
                'realised_usd': real_usd,
            })

    return {
        'available': True,
        'model': 'HAR-X (USD index + Gold H1)',
        'historical_edge': '-15.3% MSE vs HAR (KEEP)',
        'settled_ok': int(len(ok_st)),
        'min_days': int(cfg['forward']['min_days']),
        'deadline': cfg['forward']['deadline'],
        'scored': scored is not None,
        'verdict': scored['verdict'] if scored else 'not_scored_yet',
        'latest': latest,
        'recent': recent,
    }


def _fx_harx_section(base_dir: str = BASE_DIR) -> dict:
    p_fc = os.path.join(base_dir, 'results', 'fx_ny_orb', 'forward', 'forecasts.csv')
    p_st = os.path.join(base_dir, 'results', 'fx_ny_orb', 'forward', 'settlements.csv')
    if not os.path.exists(p_fc) or not os.path.getsize(p_fc):
        return {'available': False, 'reason': 'no_forecasts_yet', 'pairs': {}}

    fc = pd.read_csv(p_fc)
    st = pd.read_csv(p_st) if os.path.exists(p_st) and os.path.getsize(p_st) else pd.DataFrame()
    pairs = {}
    for pair in ('EURUSD', 'GBPUSD'):
        sub = fc[(fc['pair'] == pair) & (fc['status'] == 'ok')] if len(fc) else pd.DataFrame()
        st_sub = st[(st['pair'] == pair) & (st['status'] == 'ok')] if len(st) and 'pair' in st.columns else pd.DataFrame()
        latest = None
        if len(sub):
            r = sub.sort_values('date').iloc[-1]
            c14 = _safe_float(r.get('close14'))
            f_val = _safe_float(r.get('F'))
            latest = {
                'date': str(r['date'])[:10],
                'close14': c14,
                'expected_pips': round(f_val * 10000.0, 1) if f_val is not None else None,
                'hot': str(r.get('hot', '')).strip().lower() == 'true',
            }
        pairs[pair] = {
            'settled_ok': int(len(st_sub)),
            'latest': latest,
        }
    return {'available': True, 'model': 'HAR-X (live fx_ny_orb range)', 'pairs': pairs}


def _fx_nonlinear_section(base_dir: str = BASE_DIR) -> dict:
    from src.fx_nyvol_fwd import load_config
    from src.fx_nyvol_fwd.live import read_log
    from src.fx_nyvol_fwd.prereg import check_preregistration, load_manifest

    cfg = load_config()
    cfg = {
        **cfg,
        'paths': {
            **cfg['paths'],
            'results': os.path.join(base_dir, cfg['paths']['results']),
            'artifacts': os.path.join(base_dir, cfg['paths']['artifacts']),
        },
    }
    fc = read_log(cfg, 'forecasts')
    st = read_log(cfg, 'settlements')
    prereg = check_preregistration(cfg, repo=base_dir)
    man = load_manifest(cfg)

    pairs = {}
    for pair in cfg['pairs']:
        sub = fc[(fc['pair'] == pair) & (fc['status'] == 'ok')] if len(fc) else pd.DataFrame()
        st_sub = st[(st['pair'] == pair) & (st['status'] == 'ok')] if len(st) else pd.DataFrame()
        fwd_st = st_sub[st_sub['phase'] == 'forward'] if len(st_sub) else pd.DataFrame()
        latest = None
        if len(sub):
            r = sub.sort_values('date').iloc[-1]
            latest = {
                'date': str(pd.Timestamp(r['date']).date()),
                'close14': _safe_float(r.get('close14')),
                'expected_pips': _safe_float(r.get('expected_pips')),
                'har_pips': _safe_float(r.get('har_pips')),
                'phase': str(r.get('phase', 'dry_run')),
            }
        pairs[pair] = {
            'model': cfg['pair_models'][pair],
            'historical_edge': '-12.2% MSE vs HAR (MLP KEEP)' if pair == 'EURUSD' else '-6.2% MSE vs HAR (LGBM KEEP)',
            'settled_forward': int(len(fwd_st)),
            'settled_total': int(len(st_sub)),
            'min_days': int(cfg['forward']['min_days']),
            'latest': latest,
        }

    return {
        'available': True,
        'fitted': man is not None,
        'preregistered': bool(prereg.get('ready')),
        'prereg_reason': prereg.get('reason'),
        'deadline': cfg['forward']['deadline'],
        'verdict': 'not_scored_yet',
        'pairs': pairs,
    }


def build_ny_range(base_dir: str = BASE_DIR) -> dict:
    generated = datetime.now(ZoneInfo(OWNER_TZ)).strftime('%Y-%m-%d %H:%M')
    return {
        'generated_at': generated,
        'gold_nyfwd': _gold_ny_section(base_dir),
        'fx_harx': _fx_harx_section(base_dir),
        'fx_nonlinear': _fx_nonlinear_section(base_dir),
    }
