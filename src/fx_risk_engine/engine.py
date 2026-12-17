"""Main orchestrator for the HRP, VaR/CVaR & Circuit-Breaker Risk Engine.

Reads aligned standard-quote FX data (6 majors) + Gold D1 + latest /fx-lab snapshot +
latest RTS recommendations read-only, evaluates 4 deterministic circuit breakers, and
writes ``results/fx_risk_engine/{summary.json,REPORT.md}``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..fx_regime_adaptive import load_config as load_fx_cfg
from ..fx_regime_adaptive.data import load_standard_h1
from . import DISCLOSURE, INSTRUMENTS, REPO
from .hrp import compute_hrp
from .tail_risk import analyze_rts_usd_concentration, compute_instrument_risk


def _load_daily_closes(repo: str = REPO) -> pd.DataFrame:
    """Build aligned daily close DataFrame for the 6 standard FX majors + Gold (XAUUSD)."""
    fx_cfg = load_fx_cfg()
    series: dict[str, pd.Series] = {}
    for pair in fx_cfg['pairs']:
        h1 = load_standard_h1(pair, fx_cfg, repo=repo)
        d_close = h1['close'].resample('1D').last().dropna()
        d_close.index = pd.DatetimeIndex(d_close.index).tz_localize(None).normalize()
        series[pair] = d_close

    gold_path = os.path.join(repo, 'results', 'gold', 'gold_d1.csv')
    if os.path.exists(gold_path) and os.path.getsize(gold_path):
        gdf = pd.read_csv(gold_path)
        gdf['time'] = pd.to_datetime(gdf['time'], utc=True).dt.tz_localize(None).dt.normalize()
        gs = gdf.set_index('time')['close'].astype(float).sort_index()
        gs = gs[~gs.index.duplicated(keep='last')]
        series['XAUUSD'] = gs

    df = pd.DataFrame(series).dropna()
    return df[[c for c in INSTRUMENTS if c in df.columns]]


def evaluate_circuit_breakers(
    *,
    drift_info: dict,
    hmm_regimes: dict[str, str],
    inst_risks: dict[str, dict],
    rts_conc: dict,
) -> dict:
    """Evaluate 4 deterministic operational circuit breakers -> GREEN / AMBER / RED."""
    checks = []

    # 1. PSI Feature Drift
    d_lvl = str(drift_info.get('level', 'ok')).lower() if drift_info.get('available') else 'ok'
    max_psi = float(drift_info.get('max_psi', 0.0))
    if d_lvl == 'error' or max_psi >= 0.25:
        checks.append({
            'id': 'psi_drift',
            'status': 'RED',
            'detail': f"PSI drift error: {max_psi:.3f} ({drift_info.get('worst_pair')}/{drift_info.get('worst_feature')})",
        })
    elif d_lvl == 'warn' or max_psi >= 0.10:
        checks.append({
            'id': 'psi_drift',
            'status': 'AMBER',
            'detail': f"Elevated PSI drift: {max_psi:.3f} ({drift_info.get('worst_pair')}/{drift_info.get('worst_feature')})",
        })
    else:
        checks.append({'id': 'psi_drift', 'status': 'GREEN', 'detail': f'PSI normal ({max_psi:.3f})'})

    # 2. Cross-Pair HMM High-Volatility Breadth
    n_high = sum(1 for r in hmm_regimes.values() if r == 'high_vol')
    n_tot = max(len(hmm_regimes), 1)
    if n_high >= 5:
        checks.append({'id': 'hmm_regime_breadth', 'status': 'RED', 'detail': f'{n_high}/{n_tot} FX majors in high_vol regime'})
    elif n_high >= 3:
        checks.append({'id': 'hmm_regime_breadth', 'status': 'AMBER', 'detail': f'{n_high}/{n_tot} FX majors in high_vol regime'})
    else:
        checks.append({'id': 'hmm_regime_breadth', 'status': 'GREEN', 'detail': f'{n_high}/{n_tot} FX majors in high_vol regime'})

    # 3. 99% VaR 5-day Tail Breach
    breached = [sym for sym, r in inst_risks.items() if r.get('tail_breach_5d')]
    if len(breached) >= 2:
        checks.append({'id': 'tail_var_breach', 'status': 'RED', 'detail': f'99% VaR breached in last 5d: {", ".join(breached)}'})
    elif len(breached) == 1:
        checks.append({'id': 'tail_var_breach', 'status': 'AMBER', 'detail': f'99% VaR breached in last 5d: {breached[0]}'})
    else:
        checks.append({'id': 'tail_var_breach', 'status': 'GREEN', 'detail': 'No 99% VaR breaches in last 5 trading days'})

    # 4. RTS Hidden USD Concentration
    if rts_conc.get('available') and rts_conc.get('n_signals', 0) >= 3 and rts_conc.get('net_usd_alignment', 0.0) >= 0.80:
        checks.append({
            'id': 'rts_usd_concentration',
            'status': 'AMBER',
            'detail': f"RTS basket {rts_conc['bias']} alignment {rts_conc['net_usd_alignment']*100:.0f}% ({rts_conc['n_signals']} signals)",
        })
    elif rts_conc.get('available'):
        checks.append({
            'id': 'rts_usd_concentration',
            'status': 'GREEN',
            'detail': f"RTS basket {rts_conc['bias']} alignment {rts_conc['net_usd_alignment']*100:.0f}% ({rts_conc['n_signals']} signals)",
        })
    else:
        checks.append({'id': 'rts_usd_concentration', 'status': 'GREEN', 'detail': 'No active RTS basket loaded'})

    statuses = [c['status'] for c in checks]
    if 'RED' in statuses:
        overall = 'RED'
        budget_mult = 0.50
        action_bg = 'Риск-оф защита: препоръчителен таван 0.50× на стандартния риск бюджет.'
        action_en = 'Risk-off guard: recommended cap 0.50x of normal risk budget.'
    elif 'AMBER' in statuses:
        overall = 'AMBER'
        budget_mult = 0.75
        action_bg = 'Повишено внимание: препоръчителен таван 0.75× на стандартния риск бюджет.'
        action_en = 'Caution: recommended cap 0.75x of normal risk budget.'
    else:
        overall = 'GREEN'
        budget_mult = 1.00
        action_bg = 'Нормален режим: пълен 1.00× риск бюджет.'
        action_en = 'Normal regime: full 1.00x risk budget.'

    return {
        'overall': overall,
        'recommended_budget_multiplier': budget_mult,
        'action_bg': action_bg,
        'action_en': action_en,
        'checks': checks,
    }


def run_risk_engine(
    repo: str = REPO,
    *,
    closes_df: pd.DataFrame | None = None,
    fx_snapshot: dict | None = None,
    rts_df: pd.DataFrame | None = None,
    window_days: int = 126,
    target_ann_vol: float = 0.08,
    write_outputs: bool = True,
) -> dict:
    """Compute full HRP, VaR/CVaR, RTS USD concentration, and circuit-breaker snapshot."""
    closes = closes_df.copy() if closes_df is not None else _load_daily_closes(repo=repo)
    log_rets = np.log(closes / closes.shift(1)).dropna()
    tail_rets = log_rets.iloc[-int(window_days):] if len(log_rets) > int(window_days) else log_rets

    hrp = compute_hrp(tail_rets)

    if fx_snapshot is None:
        snap_path = os.path.join(repo, 'results', 'fx_regime_adaptive', 'latest_snapshot.json')
        if os.path.exists(snap_path) and os.path.getsize(snap_path):
            with open(snap_path, encoding='utf-8') as fh:
                fx_snapshot = json.load(fh)
        else:
            fx_snapshot = {}

    if rts_df is None:
        rts_path = os.path.join(repo, 'results', 'rts_signals', 'recommendations.csv')
        if os.path.exists(rts_path) and os.path.getsize(rts_path):
            rts_df = pd.read_csv(rts_path)

    snap_pairs = fx_snapshot.get('pairs') or {}
    hmm_regimes = {p: str(info.get('regime', 'low_vol')) for p, info in snap_pairs.items()}

    inst_risks: dict[str, dict] = {}
    for sym in closes.columns:
        p_info = snap_pairs.get(sym) or {}
        ny_pips = p_info.get('kalman_expected_pips') or p_info.get('harx_expected_pips')
        inst_risks[sym] = compute_instrument_risk(
            sym,
            log_rets[sym].to_numpy(dtype=float),
            float(closes[sym].iloc[-1]),
            target_ann_vol=target_ann_vol,
            hmm_regime=hmm_regimes.get(sym),
            expected_ny_pips=ny_pips,
        )
        inst_risks[sym]['hrp_weight_pct'] = round(hrp['weights'][sym] * 100.0, 2)

    rts_conc = analyze_rts_usd_concentration(rts_df)
    breakers = evaluate_circuit_breakers(
        drift_info=fx_snapshot.get('drift') or {},
        hmm_regimes=hmm_regimes,
        inst_risks=inst_risks,
        rts_conc=rts_conc,
    )

    # Combine HRP weight * vol_target_multiplier * circuit_breaker_budget (normalised)
    eff_alloc = {}
    for sym in closes.columns:
        raw_w = hrp['weights'][sym] * inst_risks[sym]['vol_target_multiplier'] * breakers['recommended_budget_multiplier']
        eff_alloc[sym] = round(raw_w * 100.0, 2)
        inst_risks[sym]['effective_risk_pct'] = eff_alloc[sym]

    summary = {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'disclosure': DISCLOSURE,
        'date_range': f"{log_rets.index[0].strftime('%Y-%m-%d')} .. {log_rets.index[-1].strftime('%Y-%m-%d')}",
        'n_aligned_days': int(len(log_rets)),
        'hrp_window_days': int(len(tail_rets)),
        'target_ann_vol_pct': round(target_ann_vol * 100.0, 1),
        'circuit_breakers': breakers,
        'hrp': hrp,
        'instruments': inst_risks,
        'rts_concentration': rts_conc,
    }

    if write_outputs:
        out_dir = os.path.join(repo, 'results', 'fx_risk_engine')
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(summary, fh, indent=2)
            fh.write('\n')
        _write_report_md(os.path.join(out_dir, 'REPORT.md'), summary)

    return summary


def _write_report_md(path: str, s: dict) -> None:
    cb = s['circuit_breakers']
    hrp = s['hrp']
    lines = [
        '# fx-risk-hrp-engine — Portfolio Risk, HRP & Circuit Breakers',
        '',
        f"> **{s['disclosure']}**",
        '',
        f"- Generated UTC: `{s['generated_at']}`",
        f"- Aligned daily history: `{s['date_range']}` (`{s['n_aligned_days']}` days; HRP trailing window `{s['hrp_window_days']}` days)",
        f"- Circuit-Breaker Status: **{cb['overall']}** · Recommended portfolio risk multiplier: **{cb['recommended_budget_multiplier']:.2f}x**",
        f"- HRP Portfolio Annual Vol: `{hrp['hrp_ann_vol_pct']}%` vs Equal-Weight `{hrp['equal_weight_ann_vol_pct']}%` (`{hrp['vol_reduction_vs_ew_pct']:+.2f}%`) · Diversification Ratio `{hrp['diversification_ratio']}` · Effective Bets `{hrp['effective_bets']}` / `{len(s['instruments'])}`",
        '',
        '## Instrument Risk, HRP Weights & Tail Risk (1-Day Student-t)',
        '',
        '| Instrument | HRP Weight | 20d Vol (ann) | HMM Regime | Vol-Target Mult | 95% VaR / CVaR | 99% VaR / CVaR | Stop Buffer Hint |',
        '|---|---:|---:|---|---:|---|---|---:|',
    ]
    for sym, r in s['instruments'].items():
        u = r['unit']
        lines.append(
            f"| `{sym}` | {r['hrp_weight_pct']:.1f}% | {r['ann_vol_20d_pct']:.1f}% | `{r['hmm_regime']}` | "
            f"{r['vol_target_multiplier']:.2f}x | {r['var95_units']:.0f} / {r['cvar95_units']:.0f} {u} | "
            f"{r['var99_units']:.0f} / {r['cvar99_units']:.0f} {u} | {r['stop_buffer_hint_units']:.0f} {u} |"
        )
    lines += ['', '## Operational Circuit Breakers', '']
    for c in cb['checks']:
        lines.append(f"- **{c['status']}** `{c['id']}` — {c['detail']}")
    rts = s['rts_concentration']
    if rts.get('available'):
        lines += [
            '',
            '## RTS Basket Hidden USD Concentration',
            '',
            f"- Latest report `{rts['report_date']}`: `{rts['n_signals']}` signals · bias **{rts['bias']}** "
            f"(`{rts['long_usd_count']}` Long-USD vs `{rts['short_usd_count']}` Short-USD, alignment `{rts['net_usd_alignment']*100:.0f}%`)",
        ]
    lines.append('')
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))


if __name__ == '__main__':
    res = run_risk_engine()
    print(json.dumps({
        'overall': res['circuit_breakers']['overall'],
        'budget_mult': res['circuit_breakers']['recommended_budget_multiplier'],
        'hrp_weights': res['hrp']['weights'],
        'effective_bets': res['hrp']['effective_bets'],
        'vol_reduction_vs_ew_pct': res['hrp']['vol_reduction_vs_ew_pct'],
        'rts_concentration': {k: res['rts_concentration'].get(k) for k in ('available', 'report_date', 'n_signals', 'bias', 'net_usd_alignment')},
    }, indent=2))
