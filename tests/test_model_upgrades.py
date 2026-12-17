"""Unit tests for the four new model research & calibration modules:
  1. src/vol_har_events.py (Parkinson HAR + FOMC/NFP)
  2. src/adaptive_conformal.py (Adaptive Conformal Inference)
  3. src/fx_nyvol_majors.py (4 additional major FX pairs)
  4. src/curl_g10_study.py (Discrete Hodge Curl exactness & HOD control)
"""
import numpy as np
import pandas as pd

from src import adaptive_conformal as ACI
from src import calendar_serving as CS
from src import curl_g10_study as CG
from src import vol_har_events as VHE


def test_parkinson_and_event_flags_are_causal():
    idx = pd.bdate_range('2026-07-01', '2026-07-15', tz='UTC')
    df = pd.DataFrame({'high': np.full(len(idx), 1.11), 'low': np.full(len(idx), 1.10)}, index=idx)
    har = VHE.build_har_parkinson_features(df)
    assert list(har.columns) == ['pk_1', 'pk_5', 'pk_22']
    assert np.all(har['pk_1'] > 0)

    ev = VHE.scheduled_event_flags_for_next_session(idx)
    # 2026-07-03 is the first Friday of July 2026 -> row for 2026-07-02 has target_is_nfp == 1
    assert int(ev.loc[pd.Timestamp('2026-07-02', tz='UTC'), 'target_is_nfp']) == 1
    assert int(ev.loc[pd.Timestamp('2026-07-06', tz='UTC'), 'target_is_nfp']) == 0


def test_aci_is_strictly_causal_and_hits_nominal_coverage():
    rng = np.random.default_rng(7)
    n = 600
    sigma = np.full(n, 0.5)
    y = np.abs(rng.standard_t(df=5, size=n)) * sigma

    h1, a1 = ACI.run_aci_path(y, sigma, alpha=0.20, window=150, gamma=0.02)
    # Perturbing the final observation must NOT change any earlier half-width
    y2 = y.copy()
    y2[-1] = 999.0
    h2, _ = ACI.run_aci_path(y2, sigma, alpha=0.20, window=150, gamma=0.02)
    assert np.allclose(h1[30:], h2[30:], equal_nan=True)

    # Empirical coverage after warm-up stays close to nominal 80%
    cov = float(np.mean(y[150:] <= h1[150:]))
    assert 0.74 <= cov <= 0.86


def test_calendar_serving_includes_aci_bands():
    res = CS.predict_latest()
    assert res['available'] is True
    assert res['aci_band_80_pct'] is not None and res['aci_band_95_pct'] is not None
    assert res['aci_band_80_pct'] < res['aci_band_95_pct']


def test_discrete_hodge_curl_is_machine_zero_on_exact_potentials():
    """Exact 1-cochain w = d(phi) must yield zero curl on every triangle."""
    idx = pd.date_range('2026-01-01', periods=10, freq='h', tz='UTC')
    rng = np.random.default_rng(99)
    phi = {c: rng.normal(0.0, 0.05, len(idx)) for c in ('EUR', 'USD', 'GBP', 'JPY')}
    edges = {}
    for u, v in (('EUR', 'USD'), ('GBP', 'USD'), ('EUR', 'GBP'), ('EUR', 'JPY'), ('USD', 'JPY'), ('GBP', 'JPY')):
        rate = np.exp(phi[u] - phi[v])
        edges[(u, v)] = pd.DataFrame({'close': rate}, index=idx)
    for a, b, c in (('EUR', 'USD', 'GBP'), ('EUR', 'USD', 'JPY'), ('EUR', 'GBP', 'JPY')):
        curl = (
            CG._oriented_log_close(edges, idx, a, b)
            + CG._oriented_log_close(edges, idx, b, c)
            + CG._oriented_log_close(edges, idx, c, a)
        )
        assert float(np.max(np.abs(curl))) < 1e-14
