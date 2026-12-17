"""Read-only serving wrapper for the proven Calendar Volatility + Student-t model.

Why this exists:
  * ``models/calendar/calendar_volatility.json`` (10 parameters: GARCH(1,1) x
    global scale x six weekday multipliers) beats the production 5-seed LSTM
    volatility ensemble on BOTH validation (MAE 0.16213 vs 0.18919) and test
    (MAE 0.19152 vs 0.21777; paired delta +0.02624, 95% CI [+0.02232, +0.02998]).
  * Wrapping that same calendar scale in a train-only Student-t distribution
    (``results/density/scores.csv``, nu = 4.9296, c_t = 1.3478) also won the
    pre-registered density comparison (CRPS 0.19154 val / 0.21884 test).

Invariants:
  * Strictly read-only: never writes files, never modifies ``models/``, and
    never imports TensorFlow/Keras (deterministic numpy + scipy only).
  * Forecasts SIZE (expected |next-day log return| in % and central 80%/95%
    Student-t return intervals), never direction and never trading advice.
"""

from __future__ import annotations

import json
import math
import os
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.calendar_volatility import CalendarVolatilityModel, CalendarVolatilityParams

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'calendar', 'calendar_volatility.json')
DEFAULT_DENSITY_SCORES = os.path.join(BASE_DIR, 'results', 'density', 'scores.csv')
DEFAULT_HISTORY_CSV = os.path.join(BASE_DIR, 'results', 'eurusd_features.csv')
DEFAULT_LOG_CSV = os.path.join(BASE_DIR, 'results', 'prediction_log.csv')

# Recorded train-only MLE link constants from results/density/scores.csv
DEFAULT_STUDENT_T_NU = 4.929647351254029
DEFAULT_STUDENT_T_C = 1.3478441662138168


def _next_trading_day(d: pd.Timestamp) -> str:
    nxt = d.date() + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.isoformat()


def load_calendar_model(model_path: str = DEFAULT_MODEL_PATH) -> CalendarVolatilityModel:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'calendar model not found: {model_path}')
    with open(model_path, encoding='utf-8') as fh:
        raw = json.load(fh)
    model = CalendarVolatilityModel(use_dow=True)
    model.params = CalendarVolatilityParams(
        omega=float(raw['omega']),
        alpha=float(raw['alpha']),
        beta=float(raw['beta']),
        uncond_var=float(raw['uncond_var']),
        scale=float(raw['scale']),
        dow_factors={str(k): float(v) for k, v in raw.get('dow_factors', {}).items()},
    )
    return model


def load_student_t_link(scores_path: str = DEFAULT_DENSITY_SCORES) -> tuple[float, float]:
    """Read (nu, c_t) for student_t_calendar from results/density/scores.csv."""
    if os.path.exists(scores_path):
        try:
            df = pd.read_csv(scores_path)
            sub = df[df['model'] == 'student_t_calendar']
            if not sub.empty and 'params' in sub.columns:
                p = json.loads(str(sub.iloc[0]['params']))
                nu, c_t = float(p['nu']), float(p['c_t'])
                if math.isfinite(nu) and nu > 1.0 and math.isfinite(c_t) and c_t > 0.0:
                    return nu, c_t
        except Exception:
            pass
    return DEFAULT_STUDENT_T_NU, DEFAULT_STUDENT_T_C


def load_daily_closes(
    history_csv: str = DEFAULT_HISTORY_CSV,
    log_csv: str | None = DEFAULT_LOG_CSV,
) -> pd.Series:
    """Load ascending daily close series from history CSV, optionally topped up
    with newer as_of_close rows from prediction_log.csv (strictly read-only)."""
    if not os.path.exists(history_csv):
        raise FileNotFoundError(f'daily history CSV not found: {history_csv}')
    df = pd.read_csv(history_csv, usecols=['time', 'close'])
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['time', 'close']).sort_values('time')
    s = pd.Series(df['close'].to_numpy(dtype=float), index=pd.DatetimeIndex(df['time']).normalize())
    s = s[~s.index.duplicated(keep='last')]

    if log_csv and os.path.exists(log_csv) and os.path.getsize(log_csv):
        try:
            lg = pd.read_csv(log_csv, usecols=['as_of_date', 'as_of_close'])
            lg['as_of_date'] = pd.to_datetime(lg['as_of_date'], errors='coerce')
            lg['as_of_close'] = pd.to_numeric(lg['as_of_close'], errors='coerce')
            lg = lg.dropna(subset=['as_of_date', 'as_of_close']).sort_values('as_of_date')
            if not lg.empty:
                extra = pd.Series(
                    lg['as_of_close'].to_numpy(dtype=float),
                    index=pd.DatetimeIndex(lg['as_of_date']).normalize(),
                )
                extra = extra[~extra.index.duplicated(keep='last')]
                newer = extra[extra.index > s.index[-1]]
                if not newer.empty:
                    s = pd.concat([s, newer]).sort_index()
        except Exception:
            pass
    return s


def predict_latest(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    scores_path: str = DEFAULT_DENSITY_SCORES,
    history_csv: str = DEFAULT_HISTORY_CSV,
    log_csv: str | None = DEFAULT_LOG_CSV,
) -> dict:
    """Compute the latest one-step-ahead calendar volatility & Student-t bands."""
    model = load_calendar_model(model_path)
    nu, c_t = load_student_t_link(scores_path)
    closes = load_daily_closes(history_csv, log_csv)
    if len(closes) < 5:
        return {'available': False, 'reason': 'insufficient_history'}

    # Percentage log returns matching src/calendar_volatility.py::build_daily_dataset
    log_ret_pct = (np.log(closes / closes.shift(1)) * 100.0).fillna(0.0).to_numpy(dtype=float)
    dows = closes.index.dayofweek.to_numpy(dtype=int)
    preds = model.predict(log_ret_pct, dows)

    last_ts = closes.index[-1]
    last_dow = int(dows[-1])
    cal_vol = float(preds[-1])
    if not math.isfinite(cal_vol) or cal_vol <= 0.0:
        return {'available': False, 'reason': 'non_finite_forecast'}

    scale_t = c_t * cal_vol
    band_80 = float(student_t.ppf(0.90, nu) * scale_t)
    band_95 = float(student_t.ppf(0.975, nu) * scale_t)

    # Strictly causal online Adaptive Conformal Inference (ACI) bands for exact 80%/95% coverage
    aci_80, aci_95 = None, None
    if len(preds) >= 60:
        from src.adaptive_conformal import aci_next_multiplier
        past_y = np.abs(log_ret_pct[1:])
        past_s = preds[:-1]
        m80 = aci_next_multiplier(past_y, past_s, alpha=0.20)
        m95 = aci_next_multiplier(past_y, past_s, alpha=0.05)
        if m80['multiplier'] is not None:
            aci_80 = round(float(m80['multiplier']) * cal_vol, 3)
        if m95['multiplier'] is not None:
            aci_95 = round(float(m95['multiplier']) * cal_vol, 3)

    # Descriptive regime compared to same-weekday historical distribution
    same_dow = preds[dows == last_dow]
    ref = same_dow if len(same_dow) >= 30 else preds
    q25, q75 = float(np.percentile(ref, 25)), float(np.percentile(ref, 75))
    if cal_vol < q25:
        regime = 'quiet'
    elif cal_vol > q75:
        regime = 'elevated'
    else:
        regime = 'typical'

    return {
        'available': True,
        'model': 'calendar_garch_dow_v1',
        'as_of_date': last_ts.date().isoformat(),
        'forecasting_date': _next_trading_day(last_ts),
        'as_of_close': round(float(closes.iloc[-1]), 5),
        'calendar_vol_pct': round(cal_vol, 3),
        'band_80_pct': round(band_80, 3),
        'band_95_pct': round(band_95, 3),
        'aci_band_80_pct': aci_80,
        'aci_band_95_pct': aci_95,
        'weekday_factor': round(float(model.params.dow_factors.get(str(last_dow), 1.0)), 3),
        'regime': regime,
        'student_t_nu': round(nu, 3),
        'student_t_c': round(c_t, 4),
    }
