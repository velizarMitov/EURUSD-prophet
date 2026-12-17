"""Tests for Family B: Double ML, US CPI Post-Announcement Drift, and FOMC Tone."""
import numpy as np
import pandas as pd

from src.fx_directional_lab import cpi_drift as CD
from src.fx_directional_lab import double_ml as DML
from src.fx_directional_lab import fomc_tone as FT


def test_firstprint_publication_guard_and_dml_recovers_causal_effect():
    fp = pd.DataFrame({
        'ref_date': ['2024-01-01', '2024-02-01', '2024-03-01'],
        'value': [308.0, 310.0, 312.0],
        'publication_date': ['2024-02-13', '2024-03-12', '2024-04-10'],
    })
    vis = DML.filter_firstprint_by_publication(fp, pd.Timestamp('2024-03-31'))
    assert len(vis) == 2 and vis['publication_date'].max() == '2024-03-12'

    # Synthetic confounded data: W drives both T and Y; true causal effect theta_0 = +80 bps/SD
    rng = np.random.default_rng(77)
    months = pd.date_range('2010-01-31', periods=96, freq='ME')
    rows = []
    for m in months:
        w1 = rng.normal(0.0, 1.0)
        for p in ('EURUSD', 'GBPUSD', 'AUDUSD', 'JPYUSD'):
            w2 = rng.normal(0.0, 1.0)
            t0 = 0.7 * w1 + rng.normal(0.0, 1.0)
            t1 = rng.normal(0.0, 1.0)
            t2 = rng.normal(0.0, 1.0)
            t3 = rng.normal(0.0, 1.0)
            y = 80.0 * t0 - 60.0 * w1 + 20.0 * w2 + rng.normal(0.0, 15.0)
            rows.append({
                'month_end': m, 'pair': p,
                'cpi_diff_surprise': t0, 'unemp_diff_surprise': t1,
                'rate3m_diff_surprise': t2, 'yield10y_diff_surprise': t3,
                'vix_level': w1, 'us_equity_1m_return': w2,
                'own_return_1m': 0.0, 'own_return_3m': 0.0, 'own_return_12m': 0.0,
                'carry_3m_level': 0.0, 'slope_diff': 0.0, 'fwd_ret_1m_bps': y,
            })
    df = pd.DataFrame(rows)
    res = DML.fit_crossfit_dml(df, n_splits=4, resamples=300, alpha=0.05)
    eff0 = res['effects']['cpi_diff_surprise']
    assert eff0['theta_bps_per_sd'] > 55.0
    assert eff0['ci_lower'] > 0.0 and eff0['significant'] is True


def test_cpi_drift_enters_15m_after_release_and_deducts_cost():
    cpi = pd.DataFrame({
        'ref_date': pd.date_range('2023-01-01', periods=16, freq='MS'),
        'publication_date': pd.date_range('2023-02-14', periods=16, freq='MS'),
        'value': [100 + 0.2 * i + (0.6 if i >= 12 else 0.0) for i in range(16)],
    })
    surp = CD.build_causal_cpi_surprises(cpi, rolling_months=12)
    assert len(surp) >= 3

    # Build M15 day on the release date with the largest surprise (sharp drop AFTER 14:45)
    best_row = surp.loc[surp['surprise_pct'].abs().idxmax()]
    d0 = best_row['publication_date'].strftime('%Y-%m-%d')
    times = pd.date_range(f'{d0} 14:15', f'{d0} 21:00', freq='15min', tz='UTC')
    prices = [1.1000 if (t.hour == 14 and t.minute <= 45) else 1.0950 for t in times]
    m15 = pd.DataFrame({'time': times, 'open': prices, 'high': prices, 'low': prices, 'close': prices})
    out = CD.evaluate_cpi_drift(cpi_df=cpi, m15_df=m15)
    assert out['n_trades'] == 1
    assert out['recent_events'][0]['entry_time'].startswith(f'{d0} 14:45')
    assert out['recent_events'][0]['net_bps'] < out['recent_events'][0]['gross_bps']


def test_fomc_tone_scorer_is_deterministic_and_distinguishes_hawk_vs_dove():
    hawk_txt = 'Inflation remains elevated with upside risks to inflation; the Committee decided to raise the target range and maintain a sufficiently restrictive stance.'
    dove_txt = 'Inflation has eased and downside risks have increased; the Committee decided to lower the target range and remain patient with an accommodative stance.'
    s1 = FT.score_statement_text(hawk_txt)
    s2 = FT.score_statement_text(hawk_txt)
    sd = FT.score_statement_text(dove_txt)
    assert s1 == s2
    assert s1['tone_score'] > 0.5
    assert sd['tone_score'] < -0.5
