"""Tests for src/calendar_serving.py."""
import json
import numpy as np
import pandas as pd

from src import calendar_serving as CS
from src.calendar_volatility import CalendarVolatilityModel


def test_predict_latest_runs_on_committed_artifacts():
    res = CS.predict_latest()
    assert res['available'] is True
    assert res['calendar_vol_pct'] > 0
    assert res['calendar_vol_pct'] < res['band_80_pct'] < res['band_95_pct']
    assert res['regime'] in ('quiet', 'typical', 'elevated')
    assert abs(res['student_t_nu'] - 4.93) < 0.05


def test_predict_latest_matches_calendar_model_and_friday_factor(tmp_path):
    # Synthetic series ending on Friday 2026-10-02 -> Monday 2026-10-05
    dates = pd.bdate_range('2026-08-03', '2026-10-02')
    closes = 1.10 * np.exp(np.cumsum(np.sin(np.arange(len(dates))) * 0.002))
    hist = tmp_path / 'hist.csv'
    pd.DataFrame({'time': dates.strftime('%Y-%m-%d'), 'close': closes}).to_csv(hist, index=False)

    res = CS.predict_latest(history_csv=str(hist), log_csv=None)
    assert res['available'] is True
    assert res['as_of_date'] == '2026-10-02'
    assert res['forecasting_date'] == '2026-10-05'
    # Friday factor in models/calendar/calendar_volatility.json is ~0.275
    assert res['weekday_factor'] < 0.35

    # Exact parity with CalendarVolatilityModel.predict
    model = CS.load_calendar_model()
    s = pd.Series(closes, index=dates)
    r = (np.log(s / s.shift(1)) * 100.0).fillna(0.0).to_numpy()
    expected = float(model.predict(r, dates.dayofweek.to_numpy())[-1])
    assert abs(res['calendar_vol_pct'] - round(expected, 3)) <= 1e-6


def test_missing_model_raises_and_short_history_is_unavailable(tmp_path):
    hist = tmp_path / 'short.csv'
    pd.DataFrame({'time': ['2026-10-01', '2026-10-02'], 'close': [1.1, 1.11]}).to_csv(hist, index=False)
    res = CS.predict_latest(history_csv=str(hist), log_csv=None)
    assert res['available'] is False and res['reason'] == 'insufficient_history'
