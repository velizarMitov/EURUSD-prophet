"""HAR-Parkinson intraday range + Scheduled Macro Events (FOMC / NFP) × Calendar Volatility.

Independent research family (``vol_har_events``) benchmarked directly against the
project's incumbent daily volatility champion ``GARCH(1,1) × DoW``
(``src/calendar_volatility.py``) on the identical euro-era dataset and split:
  * Train:      [0:70%]   — all parameters fitted here ONLY
  * Validation: [70%:80%] — sole arbiter (Bonferroni alpha = 0.05 / 2 = 0.025)
  * Test:       [80%:100%] — one-shot confirmatory report after validation verdict

Registered hypotheses (family_size = 2, alpha = 0.025, 97.5% moving-block CI):
  1. H_har_cal.1: HAR-Parkinson(1,5,22) + GARCH(1,1) × DoW beats GARCH(1,1) × DoW
     on validation MAE (delta_mae = MAE_base - MAE_challenger, CI lower > 0).
  2. H_har_cal.2: Adding scheduled ex-ante event multipliers (FOMC statement day,
     US NFP first-Friday) for target day t+1 beats HAR-Parkinson × DoW on validation MAE.

Invariants:
  * Strictly causal: Parkinson volatility uses day t's own (high, low); HAR rolling
    means use past bars <= t only; FOMC & NFP flags for t+1 are public ex-ante
    calendar schedules known years in advance.
  * Never writes under ``models/``, never touches ``config.json`` or any other
    family's registry.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import optimize

from src.calendar_volatility import (
    CalendarVolatilityModel,
    bootstrap_delta_mae,
    build_daily_dataset,
    chronological_masks,
    fit_garch11,
    garch_sigma_path,
    metrics,
    weighted_median,
)
from src.density_model import crps_student_t, fit_student_t_link

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, 'results', 'vol_har_events')
HYPOTHESIS_LOG = os.path.join(OUT_DIR, 'vol_har_events_hypothesis_log.csv')
FOMC_CSV = os.path.join(REPO, 'results', 'fomc_dates.csv')
FAMILY_SIZE = 2
ALPHA = 0.05 / FAMILY_SIZE  # 0.025 -> 97.5% CI
PARKINSON_DENOM = math.sqrt(4.0 * math.log(2.0))


def parkinson_vol_pct(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Daily Parkinson volatility estimator in percent: log(H/L) / sqrt(4 ln 2) * 100."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    ratio = np.where((h > 0) & (l > 0) & (h >= l), h / l, 1.0)
    return (np.log(np.maximum(ratio, 1.0)) / PARKINSON_DENOM) * 100.0


def build_har_parkinson_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal HAR-Parkinson features at day t (uses bars <= t only)."""
    pk = pd.Series(parkinson_vol_pct(df['high'].to_numpy(), df['low'].to_numpy()), index=df.index)
    # Guard zero-range holiday/synthetic bars by backfilling only within past rolling window
    pk_clean = pk.where(pk > 1e-6)
    out = pd.DataFrame(index=df.index)
    out['pk_1'] = pk_clean.ffill().fillna(pk.median())
    out['pk_5'] = out['pk_1'].rolling(5, min_periods=1).mean()
    out['pk_22'] = out['pk_1'].rolling(22, min_periods=1).mean()
    return out


def scheduled_event_flags_for_next_session(index: pd.DatetimeIndex, fomc_csv: str = FOMC_CSV) -> pd.DataFrame:
    """Ex-ante scheduled FOMC and NFP indicators for the TARGET session (date[t+1]).

    Because target_volatility_pct[t] = |log(close[t+1] / close[t])| * 100, the
    volatility of that move depends on whether the NEXT trading day t+1 is an
    FOMC statement day or a US NFP release day (first Friday of the month).
    Both schedules are known months/years in advance -> zero look-ahead bias.
    """
    fomc_set: set[str] = set()
    if os.path.exists(fomc_csv):
        f = pd.read_csv(fomc_csv)
        col = 'date' if 'date' in f.columns else f.columns[0]
        fomc_set = set(pd.to_datetime(f[col], errors='coerce').dropna().dt.strftime('%Y-%m-%d'))

    dates = pd.DatetimeIndex(index)
    # Next trading session date for row t is dates[t+1] (last row rolls to next weekday)
    next_dates = list(dates[1:]) + [dates[-1] + pd.Timedelta(days=1 if dates[-1].weekday() < 4 else (7 - dates[-1].weekday()))]
    next_idx = pd.DatetimeIndex(next_dates)
    next_str = next_idx.strftime('%Y-%m-%d')

    is_fomc = np.array([1 if s in fomc_set else 0 for s in next_str], dtype=int)
    # US NFP: first Friday of the calendar month (weekday == 4 and 1 <= day <= 7)
    is_nfp = ((next_idx.dayofweek == 4) & (next_idx.day <= 7)).astype(int)
    return pd.DataFrame({'target_is_fomc': is_fomc, 'target_is_nfp': is_nfp}, index=index)


@dataclass
class HarEventsParams:
    garch_omega: float
    garch_alpha: float
    garch_beta: float
    garch_uncond_var: float
    weights: list[float]  # [w_garch, w_pk1, w_pk5, w_pk22], non-negative, sum = 1
    scale: float
    dow_factors: dict[str, float]
    fomc_factor: float
    nfp_factor: float


class HarEventsVolatilityModel:
    """Convex GARCH(1,1) + HAR-Parkinson(1,5,22) × DoW (× optional FOMC/NFP)."""

    def __init__(self, *, use_events: bool = False) -> None:
        self.use_events = use_events
        self.params: HarEventsParams | None = None

    def fit(
        self,
        returns_pct: np.ndarray,
        har_df: pd.DataFrame,
        y: np.ndarray,
        dow: np.ndarray,
        events_df: pd.DataFrame,
        train_mask: np.ndarray,
    ) -> 'HarEventsVolatilityModel':
        par = fit_garch11(returns_pct, train_mask)
        sigma = garch_sigma_path(returns_pct, par)

        # Stack 4 strictly positive volatility components: [garch, pk_1, pk_5, pk_22]
        X = np.column_stack([
            sigma,
            har_df['pk_1'].to_numpy(dtype=float),
            har_df['pk_5'].to_numpy(dtype=float),
            har_df['pk_22'].to_numpy(dtype=float),
        ])
        tr = np.asarray(train_mask, dtype=bool) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X_tr, y_tr = X[tr], np.asarray(y, dtype=float)[tr]
        d_tr = np.asarray(dow, dtype=int)[tr]

        # Fit non-negative simplex weights (softmax parameterisation) + DoW-aware L1 objective on train ONLY
        def _softmax(z):
            e = np.exp(z - np.max(z))
            return e / e.sum()

        def _loss(z):
            w = _softmax(z)
            raw = np.maximum(X_tr @ w, 1e-6)
            sc = weighted_median(y_tr / raw, raw)
            pred = raw * sc
            return float(np.abs(y_tr - pred).mean())

        res = optimize.minimize(
            _loss,
            x0=np.zeros(4),
            method='Nelder-Mead',
            options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': 2000},
        )
        w_opt = _softmax(res.x)
        raw_all = np.maximum(X @ w_opt, 1e-6)
        scale = weighted_median(y[tr] / raw_all[tr], raw_all[tr])

        base = raw_all * scale
        dow_factors: dict[str, float] = {}
        d_all = np.asarray(dow, dtype=int)
        for k in range(7):
            sel = tr & (d_all == k)
            dow_factors[str(k)] = weighted_median(y[sel] / base[sel], base[sel]) if sel.sum() >= 30 else 1.0

        mult_dow = np.array([dow_factors.get(str(int(k)), 1.0) for k in d_all])
        pred_dow = base * mult_dow

        fomc_f, nfp_f = 1.0, 1.0
        if self.use_events:
            f_flag = events_df['target_is_fomc'].to_numpy(dtype=int)
            n_flag = events_df['target_is_nfp'].to_numpy(dtype=int)
            sel_f = tr & (f_flag == 1)
            sel_n = tr & (n_flag == 1)
            if sel_f.sum() >= 20:
                fomc_f = weighted_median(y[sel_f] / pred_dow[sel_f], pred_dow[sel_f])
            if sel_n.sum() >= 20:
                nfp_f = weighted_median(y[sel_n] / pred_dow[sel_n], pred_dow[sel_n])

        self.params = HarEventsParams(
            garch_omega=par['omega'],
            garch_alpha=par['alpha'],
            garch_beta=par['beta'],
            garch_uncond_var=par['uncond_var'],
            weights=[float(x) for x in w_opt],
            scale=float(scale),
            dow_factors=dow_factors,
            fomc_factor=float(fomc_f),
            nfp_factor=float(nfp_f),
        )
        return self

    def predict(
        self,
        returns_pct: np.ndarray,
        har_df: pd.DataFrame,
        dow: np.ndarray,
        events_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if self.params is None:
            raise RuntimeError('fit first')
        p = self.params
        sigma = garch_sigma_path(
            returns_pct,
            {
                'omega': p.garch_omega,
                'alpha': p.garch_alpha,
                'beta': p.garch_beta,
                'uncond_var': p.garch_uncond_var,
            },
        )
        X = np.column_stack([
            sigma,
            har_df['pk_1'].to_numpy(dtype=float),
            har_df['pk_5'].to_numpy(dtype=float),
            har_df['pk_22'].to_numpy(dtype=float),
        ])
        w = np.asarray(p.weights, dtype=float)
        pred = np.maximum(X @ w, 1e-6) * p.scale
        mult_dow = np.array([p.dow_factors.get(str(int(k)), 1.0) for k in dow])
        pred = pred * mult_dow
        if self.use_events and events_df is not None:
            f_flag = events_df['target_is_fomc'].to_numpy(dtype=int)
            n_flag = events_df['target_is_nfp'].to_numpy(dtype=int)
            pred = pred * np.where(f_flag == 1, p.fomc_factor, 1.0) * np.where(n_flag == 1, p.nfp_factor, 1.0)
        return pred


def run_study(features_csv: str = 'results/eurusd_features.csv', out_dir: str = OUT_DIR) -> dict:
    """Run the pre-registered HAR-Parkinson + Macro Events volatility study."""
    df = build_daily_dataset(features_csv)
    tr, va, te = chronological_masks(len(df))

    r_pct = df['log_return_pct'].to_numpy(dtype=float)
    y_abs = df['target_volatility_pct'].to_numpy(dtype=float)
    y_signed = np.concatenate([r_pct[1:], [np.nan]])  # aligned with target_volatility_pct
    dow = df['dow'].to_numpy(dtype=int)
    har_df = build_har_parkinson_features(df)
    ev_df = scheduled_event_flags_for_next_session(df.index)

    # 1. Incumbent champion: CalendarVolatilityModel (GARCH x DoW)
    m_base = CalendarVolatilityModel(use_dow=True).fit(r_pct, y_abs, dow, tr)
    p_base = m_base.predict(r_pct, dow)

    # 2. Challenger 1: HAR-Parkinson + GARCH x DoW
    m_har = HarEventsVolatilityModel(use_events=False).fit(r_pct, har_df, y_abs, dow, ev_df, tr)
    p_har = m_har.predict(r_pct, har_df, dow, ev_df)

    # 3. Challenger 2: HAR-Parkinson + GARCH x DoW x FOMC/NFP
    m_ev = HarEventsVolatilityModel(use_events=True).fit(r_pct, har_df, y_abs, dow, ev_df, tr)
    p_ev = m_ev.predict(r_pct, har_df, dow, ev_df)

    # Validation arbiter (alpha = 0.025 -> 97.5% CI)
    boot_h1_val = bootstrap_delta_mae(y_abs[va], p_har[va], p_base[va], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261210)
    boot_h2_val = bootstrap_delta_mae(y_abs[va], p_ev[va], p_har[va], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261211)
    boot_h2_vs_base_val = bootstrap_delta_mae(y_abs[va], p_ev[va], p_base[va], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261212)

    v1 = 'KEEP' if boot_h1_val['ci_low'] > 0 else 'DROP'
    v2 = 'KEEP' if boot_h2_val['ci_low'] > 0 else 'DROP'

    # CRPS via train-only Student-t link
    crps = {}
    ok_tr = tr & np.isfinite(y_signed)
    for name, pred in (('garch_dow', p_base), ('har_parkinson_dow', p_har), ('har_parkinson_events_dow', p_ev)):
        nu, c_t = fit_student_t_link(y_signed[ok_tr], pred[ok_tr])
        ok_va = va & np.isfinite(y_signed)
        ok_te = te & np.isfinite(y_signed)
        crps[name] = {
            'nu': round(float(nu), 4),
            'c_t': round(float(c_t), 4),
            'val_crps': round(float(np.mean(crps_student_t(y_signed[ok_va], c_t * pred[ok_va], nu))), 6),
            'test_crps': round(float(np.mean(crps_student_t(y_signed[ok_te], c_t * pred[ok_te], nu))), 6),
        }

    # One-shot test-block report (confirmatory only; never alters validation verdicts)
    boot_h1_test = bootstrap_delta_mae(y_abs[te], p_har[te], p_base[te], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261210)
    boot_h2_test = bootstrap_delta_mae(y_abs[te], p_ev[te], p_har[te], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261211)
    boot_h2_vs_base_test = bootstrap_delta_mae(y_abs[te], p_ev[te], p_base[te], block_len=5, n_boot=5000, alpha=ALPHA, seed=20261212)

    result = {
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'n_total': int(len(df)),
        'n_train': int(tr.sum()),
        'n_val': int(va.sum()),
        'n_test': int(te.sum()),
        'alpha': ALPHA,
        'har_params': asdict(m_ev.params),
        'validation': {
            'garch_dow': metrics(y_abs[va], p_base[va]),
            'har_parkinson_dow': metrics(y_abs[va], p_har[va]),
            'har_parkinson_events_dow': metrics(y_abs[va], p_ev[va]),
            'H1_har_vs_base': {**boot_h1_val, 'verdict': v1},
            'H2_events_vs_har': {**boot_h2_val, 'verdict': v2},
            'combined_vs_base': boot_h2_vs_base_val,
        },
        'test_oneshot': {
            'garch_dow': metrics(y_abs[te], p_base[te]),
            'har_parkinson_dow': metrics(y_abs[te], p_har[te]),
            'har_parkinson_events_dow': metrics(y_abs[te], p_ev[te]),
            'H1_har_vs_base': boot_h1_test,
            'H2_events_vs_har': boot_h2_test,
            'combined_vs_base': boot_h2_vs_base_test,
        },
        'crps': crps,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(result, fh, indent=2)
        fh.write('\n')

    # Save hypothesis registry
    log_path = os.path.join(out_dir, 'vol_har_events_hypothesis_log.csv')
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    rows = [
        {
            'n': 1, 'date': today, 'hypothesis': 'H_har_cal.1_har_parkinson_vs_garch_dow',
            'arbiter': 'validation[70:80]', 'n_rows': int(va.sum()),
            'delta_mae': f"{boot_h1_val['delta_mae']:.6f}",
            'ci_low': f"{boot_h1_val['ci_low']:.6f}",
            'ci_high': f"{boot_h1_val['ci_high']:.6f}",
            'alpha': ALPHA, 'verdict': v1,
            'test_delta_mae': f"{boot_h1_test['delta_mae']:.6f}",
            'test_ci_low': f"{boot_h1_test['ci_low']:.6f}",
            'test_ci_high': f"{boot_h1_test['ci_high']:.6f}",
            'notes': f"weights(garch,pk1,pk5,pk22)={[round(x,3) for x in m_har.params.weights]}",
        },
        {
            'n': 2, 'date': today, 'hypothesis': 'H_har_cal.2_macro_events_vs_har_parkinson',
            'arbiter': 'validation[70:80]', 'n_rows': int(va.sum()),
            'delta_mae': f"{boot_h2_val['delta_mae']:.6f}",
            'ci_low': f"{boot_h2_val['ci_low']:.6f}",
            'ci_high': f"{boot_h2_val['ci_high']:.6f}",
            'alpha': ALPHA, 'verdict': v2,
            'test_delta_mae': f"{boot_h2_test['delta_mae']:.6f}",
            'test_ci_low': f"{boot_h2_test['ci_low']:.6f}",
            'test_ci_high': f"{boot_h2_test['ci_high']:.6f}",
            'notes': f"fomc_factor={m_ev.params.fomc_factor:.3f}, nfp_factor={m_ev.params.nfp_factor:.3f}",
        },
    ]
    with open(log_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

    return result


if __name__ == '__main__':
    res = run_study()
    print(json.dumps(res, indent=2))
