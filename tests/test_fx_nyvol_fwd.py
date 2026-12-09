"""Tests for src/fx_nyvol_fwd/ and src/ny_range_view.py."""
import ast
import glob
import os

import numpy as np
import pandas as pd

from src.fx_nyvol_fwd import load_config
from src.fx_nyvol_fwd import live as L
from src.fx_nyvol_fwd import prereg as P
from src import ny_range_view as NV

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO, 'src', 'fx_nyvol_fwd')


def _synthetic_frames(n_days: int = 120):
    """Build deterministic H1 frames on Berlin wall clock for EURUSD, GBPUSD, AUDUSD."""
    rng = np.random.default_rng(123)
    days = pd.bdate_range('2026-06-01', periods=n_days, tz='UTC')
    times = []
    for d in days:
        # Include Sunday 23:00 weekly open before each Monday so verify_clock passes 100%
        if d.weekday() == 0:
            times.append(d - pd.Timedelta(hours=1))
        for h in range(24):
            times.append(d + pd.Timedelta(hours=h))
    idx = pd.DatetimeIndex(sorted(set(times)))
    frames = {}
    for pair, base in (('EURUSD', 1.10), ('GBPUSD', 1.30), ('AUDUSD', 0.66)):
        ret = rng.normal(0.0, 0.0008, len(idx))
        close = base * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[base], close[:-1]])
        high = np.maximum(open_, close) + rng.uniform(0.0002, 0.0010, len(idx))
        low = np.minimum(open_, close) - rng.uniform(0.0002, 0.0010, len(idx))
        spread = np.full(len(idx), 8.0)
        frames[pair] = pd.DataFrame(
            {'open': open_, 'high': high, 'low': low, 'close': close, 'spread': spread},
            index=idx,
        )
    points = {'EURUSD': 0.00001, 'GBPUSD': 0.00001, 'AUDUSD': 0.00001}
    return frames, points, days


def test_fx_nyvol_fwd_ast_guards_no_trades_and_no_models_writes():
    banned = {'order_send', 'order_check', 'order_calc_margin', 'order_calc_profit'}
    prefixes = ('positions_', 'orders_', 'history_orders_', 'history_deals_')
    for p in sorted(glob.glob(os.path.join(PKG_DIR, '*.py'))):
        tree = ast.parse(open(p, encoding='utf-8').read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned and not node.attr.startswith(prefixes), p
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                assert not (s == 'models' or s.startswith('models/') or s.startswith('models\\')), (p, s)


def test_fit_forecast_settle_export_end_to_end(tmp_path):
    cfg = load_config()
    cfg['paths']['results'] = str(tmp_path / 'results')
    cfg['paths']['artifacts'] = str(tmp_path / 'artifacts')
    # Use lightgbm for both in fast unit test so CPU test finishes in <2s
    cfg['pair_models'] = {'EURUSD': 'lightgbm', 'GBPUSD': 'lightgbm'}

    frames, points, days = _synthetic_frames(110)
    train_cut = days[-2] + pd.Timedelta(hours=23)
    train_frames = {p: f[f.index <= train_cut] for p, f in frames.items()}
    man = L.fit_frozen_models(cfg, frames=train_frames, points=points)
    assert set(man['pairs']) == {'EURUSD', 'GBPUSD'}
    assert len(man['files_sha256']) == 4

    jp, mp = P.write_preregistration(cfg)
    assert os.path.isfile(jp) and os.path.isfile(mp)

    # Forecast pass at 15:15 Berlin (14:15 UTC in winter) on the last synthetic day
    last_day = days[-1]
    fc_now = last_day + pd.Timedelta(hours=14, minutes=15)  # 15:15 Berlin (CET = UTC+1)
    res_fc = L.run_forecast_pass(cfg, frames=frames, points=points, now_utc=fc_now, export_chart=False)
    assert res_fc['status'] == 'ok' and res_fc['logged'] == 2

    # Idempotent second pass logs 0 new rows
    res_fc2 = L.run_forecast_pass(cfg, frames=frames, points=points, now_utc=fc_now, export_chart=False)
    assert res_fc2['logged'] == 0

    # Settle pass after 22:00 Berlin (21:15 UTC in winter)
    st_now = last_day + pd.Timedelta(hours=21, minutes=15)
    res_st = L.run_settle_pass(cfg, frames=frames, points=points, now_utc=st_now, export_chart=False)
    assert res_st['status'] == 'ok' and res_st['settled'] == 2

    # Export TSV to tmp Common\Files
    tsv = L.export_mt5_tsv(cfg, common_root=str(tmp_path / 'common'))
    assert tsv is not None and os.path.isfile(tsv)
    body = open(tsv, encoding='utf-8').read()
    assert 'EURUSD' in body and 'GBPUSD' in body
    assert 'BUY' not in body and 'SELL' not in body


def test_ny_range_view_respects_pre_scoring_blinding():
    payload = NV.build_ny_range()
    assert {'generated_at', 'gold_nyfwd', 'fx_harx', 'fx_nonlinear'} == set(payload)
    # Neither gold_nyfwd nor fx_nonlinear leaks squared error before scoring
    assert 'mse_harx' not in str(payload['gold_nyfwd'])
    assert 'se_model' not in str(payload['fx_nonlinear'])
