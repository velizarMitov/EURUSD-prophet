"""Pre-registration writer and git-commit gate for fx_regime_adaptive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

from . import GROSS_HEADER, REPO, config_digest, load_config, repo_path, results_dir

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
    raw_dir = repo_path(cfg['paths']['raw_h1_dir'], repo)
    out = {}
    for pair in cfg['pairs']:
        fn = cfg['cache_map'][pair]['file']
        p = os.path.join(raw_dir, fn)
        if os.path.exists(p):
            out[f'{pair}:{fn}'] = sha256_file(p)
    fomc = repo_path(cfg['paths']['fomc_dates'], repo)
    if os.path.exists(fomc):
        out['fomc_dates.csv'] = sha256_file(fomc)
    return out


def write_preregistration(cfg: dict | None = None, repo: str = REPO) -> tuple[str, str]:
    cfg = cfg or load_config()
    jp, mp = prereg_paths(cfg, repo)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    doc = {
        'family': cfg['family'],
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_digest': config_digest(cfg),
        'pairs': cfg['pairs'],
        'reference': 'static_harx',
        'scoring': cfg['scoring'],
        'input_digests': input_digests(cfg, repo),
    }
    with open(jp, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write('\n')

    sc = cfg['scoring']
    lines = [
        '# fx-regime-adaptive-range — Pre-registration',
        '',
        f'> **{GROSS_HEADER}**',
        '',
        f"- Created UTC: `{doc['created_utc']}`",
        f"- Config SHA-256: `{doc['config_digest']}`",
        f"- Pairs (standard quotes): `{', '.join(cfg['pairs'])}`",
        f"- Reference baseline: static expanding-window `HAR-X` (13 scale-free pre-session features)",
        f"- Primary family size: `{sc['family_size']}`, Bonferroni alpha: `{sc['alpha']:.6f}` "
        f"(one-sided 5-day day-block bootstrap on pooled cross-pair MSE diff < 0)",
        '',
        '## Registered pooled hypotheses',
        '',
        '| # | Challenger | Reference | Cell |',
        '|---|---|---|---|',
    ]
    for i, name in enumerate(sc['challengers'], start=1):
        lines.append(f'| {i} | `{name}` | `static_harx` | `H_adapt.{i}_{name}_vs_harx` |')
    lines += ['', '## Pinned input digests', '']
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
    cur_inputs = input_digests(cfg, repo)
    if doc.get('input_digests') != cur_inputs:
        return {'ready': False, 'reason': 'InputChanged: H1 cache digests differ from PRE_REGISTRATION.json'}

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
    ap = argparse.ArgumentParser(description='Pre-registration helper for fx_regime_adaptive.')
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
