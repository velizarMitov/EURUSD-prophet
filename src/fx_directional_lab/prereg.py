"""Pre-registration writer and git-commit gate for fx_directional_lab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

from . import DISCLOSURE, REPO, config_digest, load_config, repo_path, results_dir

PREREG_JSON = 'PRE_REGISTRATION.json'
PREREG_MD = 'PRE_REGISTRATION.md'


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def prereg_paths(cfg: dict, repo: str = REPO) -> tuple[str, str]:
    rdir = results_dir(cfg, repo)
    return os.path.join(rdir, PREREG_JSON), os.path.join(rdir, PREREG_MD)


def input_digests(cfg: dict, repo: str = REPO) -> dict[str, str]:
    keys = ('eurusd_h1', 'eurusd_m15', 'spread_h1', 'macro_panel', 'fomc_dates', 'fomc_tone_cache')
    out: dict[str, str] = {}
    for k in keys:
        p = repo_path(cfg['paths'][k], repo)
        if os.path.exists(p) and os.path.getsize(p):
            out[k] = sha256_file(p)
    return out


def write_preregistration(cfg: dict | None = None, repo: str = REPO) -> tuple[str, str]:
    cfg = cfg or load_config()
    jp, mp = prereg_paths(cfg, repo)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    doc = {
        'project': cfg['project'],
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_digest': config_digest(cfg),
        'family_a': {'name': cfg['family_a']['name'], 'family_size': cfg['family_a']['family_size'], 'alpha': cfg['family_a']['alpha']},
        'family_b': {'name': cfg['family_b']['name'], 'family_size': cfg['family_b']['family_size'], 'alpha': cfg['family_b']['alpha']},
        'input_digests': input_digests(cfg, repo),
    }
    with open(jp, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write('\n')

    lines = [
        '# fx-directional-alpha-lab — Pre-registration',
        '',
        f'> **{DISCLOSURE}**',
        '',
        f"- Created UTC: `{doc['created_utc']}`",
        f"- Config SHA-256: `{doc['config_digest']}`",
        '',
        f"## Family A — `{cfg['family_a']['name']}` (`family_size = {cfg['family_a']['family_size']}`, Bonferroni `alpha = {cfg['family_a']['alpha']:.6f}`)",
        '',
        '| Cell | Hypothesis | Primary metric | KEEP rule |',
        '|---|---|---|---|',
        '| `H_dir_net.1` | Selective H1 Direction + Volatility Gate (net of empirical spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |',
        '| `H_dir_net.2` | Causal FracDiff features vs standard log-returns (same H1 folds) | Mean log-loss diff (FracDiff − Base) | 98.75% block-CI upper < 0 |',
        '| `H_dir_net.3` | Information-Driven M15 Range Bars direction (net of spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |',
        '| `H_dir_net.4` | Selective H1 + FracDiff 4H London/NY Hold (net of spread + slippage) | Mean net return (bps/trade) | 98.75% block-CI lower > 0 |',
        '',
        f"## Family B — `{cfg['family_b']['name']}` (`family_size = {cfg['family_b']['family_size']}`, Bonferroni `alpha = {cfg['family_b']['alpha']:.6f}`)",
        '',
        '| Cell | Hypothesis | Primary metric | KEEP rule |',
        '|---|---|---|---|',
        '| `H_macro.1` | Cross-fitted Double ML on ALFRED first-print G10 macro surprises | OOS directional return (bps/trade, causal score) | 98.33% month-block CI lower > 0 |',
        '| `H_macro.2` | US CPI Post-Announcement Drift (`14:45 → 21:00` Berlin, net of spread) | Mean net return (bps/event) | 98.33% event-block CI lower > 0 |',
        '| `H_macro.3` | Official FOMC Hawkish–Dovish Tone Delta → 1M EUR/USD direction | Mean directional return (bps/meeting) | 98.33% event-block CI lower > 0 |',
        '',
        '## Pinned input digests',
        '',
    ]
    for k, v in sorted(doc['input_digests'].items()):
        lines.append(f'- `{k}`: `{v}`')
    lines.append('')
    with open(mp, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))
    return jp, mp


def check_preregistration(cfg: dict | None = None, repo: str = REPO) -> dict:
    cfg = cfg or load_config()
    jp, mp = prereg_paths(cfg, repo)
    if not (os.path.exists(jp) and os.path.exists(mp)):
        return {'ready': False, 'reason': 'pre-registration files not written yet'}
    with open(jp, encoding='utf-8') as fh:
        doc = json.load(fh)
    if doc.get('config_digest') != config_digest(cfg):
        return {'ready': False, 'reason': 'ConfigChanged: config digest differs from PRE_REGISTRATION.json'}
    cur_in = input_digests(cfg, repo)
    if doc.get('input_digests') != cur_in:
        return {'ready': False, 'reason': 'InputChanged: input cache digests differ from PRE_REGISTRATION.json'}

    rel_j = os.path.relpath(jp, repo).replace('\\', '/')
    rel_m = os.path.relpath(mp, repo).replace('\\', '/')
    try:
        ls = subprocess.run(
            ['git', '-C', repo, 'ls-files', '--error-unmatch', rel_j, rel_m],
            capture_output=True, text=True, check=False,
        )
        if ls.returncode != 0:
            return {'ready': False, 'reason': 'pre-registration is not committed to git'}
        diff = subprocess.run(
            ['git', '-C', repo, 'diff', '--quiet', 'HEAD', '--', rel_j, rel_m],
            capture_output=True, text=True, check=False,
        )
        if diff.returncode != 0:
            return {'ready': False, 'reason': 'pre-registration has uncommitted modifications'}
    except Exception as e:
        return {'ready': False, 'reason': f'git check failed: {e}'}
    return {'ready': True, 'reason': 'committed and unchanged'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Pre-registration helper for fx_directional_lab.')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)
    if args.write:
        jp, mp = write_preregistration()
        print(json.dumps({'written': [jp, mp]}))
        return 0
    if args.check:
        res = check_preregistration()
        print(json.dumps(res))
        return 0 if res['ready'] else 1
    ap.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
