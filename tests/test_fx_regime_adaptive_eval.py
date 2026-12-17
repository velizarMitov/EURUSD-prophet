"""Tests for src/fx_regime_adaptive/evaluate.py pre-registration gate and dry-run."""
import copy
import os

import numpy as np
import pandas as pd
import pytest

from src.fx_regime_adaptive import load_config
from src.fx_regime_adaptive.evaluate import run_evaluation
from src.fx_regime_adaptive.prereg import write_preregistration


def _synth_frames(n_days: int = 380) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(101)
    pairs = ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD']
    bases = {'EURUSD': 1.09, 'GBPUSD': 1.27, 'AUDUSD': 0.66, 'USDJPY': 152.0, 'USDCHF': 0.88, 'USDCAD': 1.37}
    days = pd.bdate_range('2023-01-02', periods=n_days, tz='UTC')
    frames = {}
    for p in pairs:
        rows = []
        price = bases[p]
        for d in days:
            vol = 0.0007 * (1.0 + 0.3 * np.sin(d.dayofyear / 18.0))
            for h in range(24):
                ret = rng.normal(0.0, vol)
                o = price
                c = price * (1.0 + ret)
                spread = abs(rng.normal(0.0, vol * 0.9)) + vol * 0.4
                hi = max(o, c) * (1.0 + spread)
                lo = min(o, c) * (1.0 - spread)
                rows.append((d + pd.Timedelta(hours=h), o, hi, lo, c))
                price = c
        frames[p] = pd.DataFrame(rows, columns=['time', 'open', 'high', 'low', 'close']).set_index('time')
    return frames


def test_scoring_refuses_when_preregistration_missing_or_altered(tmp_path):
    cfg = copy.deepcopy(load_config())
    # 1. Missing pre-registration refuses and writes zero registry rows
    with pytest.raises(RuntimeError, match='Pre-registration gate refused'):
        run_evaluation(cfg, repo=str(tmp_path), frames=_synth_frames(260), dry_run=False)
    reg = tmp_path / 'results' / 'fx_regime_adaptive' / 'fx_regime_adaptive_hypothesis_log.csv'
    assert not reg.exists()

    # 2. Written but mutated config refuses with ConfigChanged
    write_preregistration(cfg, repo=str(tmp_path))
    cfg_alt = copy.deepcopy(cfg)
    cfg_alt['kalman']['ridge_init'] = 9.99
    with pytest.raises(RuntimeError, match='ConfigChanged'):
        run_evaluation(cfg_alt, repo=str(tmp_path), frames=_synth_frames(260), dry_run=False)
    assert not reg.exists()


def test_dry_run_end_to_end_on_synthetic_six_majors(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg['folds']['first_eval_start'] = '2023-10-01'
    cfg['scoring']['resamples'] = 200
    cfg['hmm']['n_iter'] = 20
    cfg['tabm']['max_epochs'] = 5
    cfg['itransformer']['max_epochs'] = 5

    out = run_evaluation(
        cfg,
        repo=str(tmp_path),
        frames=_synth_frames(340),
        dry_run=True,
        challengers_filter=['hmm_harx', 'kalman_harx', 'tabm', 'itransformer'],
        write_outputs=True,
    )
    summary = out['summary']
    assert summary['dry_run'] is True
    assert summary['n_folds'] >= 1
    assert 'gross of cost' in summary['disclosure'].lower()
    names = [c['name'] for c in summary['challengers']]
    assert names == ['static_harx', 'hmm_harx', 'kalman_harx', 'tabm', 'itransformer']
    assert set(out['snapshot']['pairs'].keys()) == set(cfg['pairs'])
    assert os.path.exists(tmp_path / 'results' / 'fx_regime_adaptive' / 'summary.json')
    assert os.path.exists(tmp_path / 'results' / 'fx_regime_adaptive' / 'latest_snapshot.json')
    # Dry-run MUST NOT write the official hypothesis registry CSV
    assert not os.path.exists(tmp_path / 'results' / 'fx_regime_adaptive' / 'fx_regime_adaptive_hypothesis_log.csv')
