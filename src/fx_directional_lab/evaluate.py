"""Unified evaluator for fx-directional-alpha-lab (Family A + Family B).

Enforces committed PRE_REGISTRATION gate before writing official verdicts to
``results/fx_directional_lab/fx_directional_lab_hypothesis_log.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone

from . import DISCLOSURE, REPO, config_digest, load_config, results_dir
from .cpi_drift import evaluate_cpi_drift
from .double_ml import evaluate_macro_dml
from .fomc_tone import evaluate_fomc_tone
from .prereg import check_preregistration
from .selective_h1 import evaluate_family_a


def run_evaluation(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    dry_run: bool = False,
    write_outputs: bool = True,
    h1_df=None,
    m15_df=None,
    panel_df=None,
    cpi_df=None,
    tone_df=None,
    eurusd_daily=None,
) -> dict:
    """Run Family A and Family B evaluations under the pre-registration gate."""
    cfg = cfg or load_config()
    if not dry_run:
        gate = check_preregistration(cfg, repo=repo)
        if not gate['ready']:
            raise RuntimeError(f"Pre-registration gate refused scoring: {gate['reason']}")

    fam_a = evaluate_family_a(cfg, repo=repo, h1_df=h1_df, m15_df=m15_df)
    b1 = evaluate_macro_dml(cfg, repo=repo, panel_df=panel_df)
    b2 = evaluate_cpi_drift(cfg, repo=repo, cpi_df=cpi_df, m15_df=m15_df)
    b3 = evaluate_fomc_tone(cfg, repo=repo, tone_df=tone_df, eurusd_daily=eurusd_daily)
    fam_b = {
        'family': cfg['family_b']['name'],
        'alpha': float(cfg['family_b']['alpha']),
        'family_size': int(cfg['family_b']['family_size']),
        'cells': [b1, b2, b3],
    }

    gen_utc = datetime.now(timezone.utc).isoformat(timespec='seconds')
    summary = {
        'project': cfg['project'],
        'generated_at': gen_utc,
        'dry_run': bool(dry_run),
        'config_digest': config_digest(cfg),
        'disclosure': DISCLOSURE,
        'family_a': fam_a,
        'family_b': fam_b,
    }

    hyp_rows = []
    for fam in (fam_a, fam_b):
        for c in fam['cells']:
            hyp_rows.append({
                'cell_id': c['cell_id'],
                'family': c['family'],
                'title': c['title'],
                'metric': c['metric'],
                'n_trades': c.get('n_trades', ''),
                'value': '' if c.get('value') is None else c['value'],
                'ci_lower': '' if c.get('ci_lower') is None else c['ci_lower'],
                'ci_upper': '' if c.get('ci_upper') is None else c['ci_upper'],
                'alpha': round(float(c['alpha']), 6),
                'verdict': c['verdict'],
            })

    if write_outputs:
        rdir = results_dir(cfg, repo)
        os.makedirs(rdir, exist_ok=True)
        with open(os.path.join(rdir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(summary, fh, indent=2)
            fh.write('\n')
        _write_results_md(os.path.join(rdir, 'RESULTS.md'), summary)
        if not dry_run:
            _write_hypothesis_log(os.path.join(rdir, 'fx_directional_lab_hypothesis_log.csv'), hyp_rows)

    return {'summary': summary, 'hypothesis_rows': hyp_rows}


def _write_hypothesis_log(path: str, rows: list[dict]) -> None:
    cols = ['cell_id', 'family', 'title', 'metric', 'n_trades', 'value', 'ci_lower', 'ci_upper', 'alpha', 'verdict']
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_results_md(path: str, summary: dict) -> None:
    fa = summary['family_a']
    fb = summary['family_b']
    lines = [
        '# fx-directional-alpha-lab — Out-of-Sample Evaluation Results',
        '',
        f"> **{summary['disclosure']}**",
        '',
        f"- Generated UTC: `{summary['generated_at']}`",
        f"- Cost model (Family A): `{fa['cost_model']['source']}`, London/NY median round-trip cost = `{fa['cost_model']['london_ny_median_cost_bps']} bps` (75th-pct spread + `{fa['cost_model']['slippage_bps']} bps` slippage), rollover blocked `{fa['cost_model']['rollover_hours_berlin']}` Berlin",
        '',
        f"## Family A — `{fa['family']}` (Bonferroni `alpha = {fa['alpha']:.6f}`)",
        '',
        '| Cell | Experiment | Trades / Obs | Value | Bonferroni CI | Verdict |',
        '|---|---|---:|---:|---|---|',
    ]
    for c in fa['cells']:
        val = '—' if c.get('value') is None else f"{c['value']:+.4f}"
        ci = '—' if c.get('ci_lower') is None else f"[{c['ci_lower']:+.4f}, {c['ci_upper']:+.4f}]"
        lines.append(f"| `{c['cell_id']}` | {c['title']} | {c.get('n_trades', 0)} | `{val}` | `{ci}` | **{c['verdict']}** |")

    lines += [
        '',
        f"## Family B — `{fb['family']}` (Bonferroni `alpha = {fb['alpha']:.6f}`)",
        '',
        '| Cell | Experiment | Events / Obs | Value (bps) | Bonferroni CI | Verdict |',
        '|---|---|---:|---:|---|---|',
    ]
    for c in fb['cells']:
        val = '—' if c.get('value') is None else f"{c['value']:+.3f}"
        ci = '—' if c.get('ci_lower') is None else f"[{c['ci_lower']:+.3f}, {c['ci_upper']:+.3f}]"
        lines.append(f"| `{c['cell_id']}` | {c['title']} | {c.get('n_trades', 0)} | `{val}` | `{ci}` | **{c['verdict']}** |")

    # Double ML causal effect table
    effs = (fb['cells'][0] or {}).get('causal_effects') or {}
    if effs:
        lines += [
            '',
            '### Double ML Partialling-Out Causal Effects (bps per 1-SD ALFRED first-print surprise)',
            '',
            '| Treatment (Foreign − US) | θ (bps / 1 SD) | 98.33% Month-Block CI | Excludes 0? |',
            '|---|---:|---|---|',
        ]
        for k, v in effs.items():
            lines.append(
                f"| `{k}` | `{v['theta_bps_per_sd']:+.2f}` | `[{v['ci_lower']:+.2f}, {v['ci_upper']:+.2f}]` | `{'yes' if v['significant'] else 'no'}` |"
            )
    lines.append('')
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Evaluate fx-directional-alpha-lab (Family A + Family B).')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    out = run_evaluation(dry_run=args.dry_run)
    print(json.dumps({
        'family_a': [{k: c.get(k) for k in ('cell_id', 'n_trades', 'value', 'ci_lower', 'ci_upper', 'verdict')} for c in out['summary']['family_a']['cells']],
        'family_b': [{k: c.get(k) for k in ('cell_id', 'n_trades', 'value', 'ci_lower', 'ci_upper', 'verdict')} for c in out['summary']['family_b']['cells']],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
