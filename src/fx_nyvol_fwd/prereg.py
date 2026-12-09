"""Pre-registration and frozen-artifact verification for fx_nyvol_fwd."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

from . import CELLS, GROSS_HEADER, REPO, artifacts_dir, config_digest, load_config, results_dir

PREREG_JSON = 'PRE_REGISTRATION.json'
PREREG_MD = 'PRE_REGISTRATION.md'
MANIFEST_JSON = 'manifest.json'


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def prereg_paths(cfg: dict) -> tuple[str, str]:
    rdir = results_dir(cfg)
    return os.path.join(rdir, PREREG_JSON), os.path.join(rdir, PREREG_MD)


def manifest_path(cfg: dict) -> str:
    return os.path.join(artifacts_dir(cfg), 'frozen', MANIFEST_JSON)


def load_manifest(cfg: dict) -> dict | None:
    p = manifest_path(cfg)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as fh:
        return json.load(fh)


def write_preregistration(cfg: dict | None = None, repo: str = REPO) -> tuple[str, str]:
    """Write PRE_REGISTRATION.json and PRE_REGISTRATION.md pinning config & frozen digests."""
    cfg = cfg or load_config()
    man = load_manifest(cfg)
    if man is None:
        raise FileNotFoundError(
            f'frozen model manifest not found at {manifest_path(cfg)}; run --fit-frozen first'
        )
    jp, mp = prereg_paths(cfg)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    doc = {
        'family': cfg['family'],
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_digest': config_digest(cfg),
        'pairs': cfg['pairs'],
        'pair_models': cfg['pair_models'],
        'cells': CELLS,
        'scoring': cfg['scoring'],
        'forward': cfg['forward'],
        'frozen_manifest': man,
    }
    with open(jp, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write('\n')

    lines = [
        '# fx-nyvol-forward — Pre-registration',
        '',
        f'> **{GROSS_HEADER}**',
        '',
        f"- Created UTC: `{doc['created_utc']}`",
        f"- Config SHA-256: `{doc['config_digest']}`",
        f"- Family size: `{cfg['scoring']['family_size']}`, alpha: `{cfg['scoring']['alpha']}` "
        f"(Bonferroni 0.05/{cfg['scoring']['family_size']})",
        f"- Target: `y = log((mid_high - mid_low) / mid_close14)` over 15:00–21:00 Berlin.",
        f"- Window: first `{cfg['forward']['min_days']}` settled forward days after commit, "
        f"or deadline `{cfg['forward']['deadline']}`.",
        '',
        '## Registered cells',
        '',
        '| Pair | Challenger | Reference | Cell |',
        '|---|---|---|---|',
    ]
    for pair in cfg['pairs']:
        lines.append(f"| {pair} | `{cfg['pair_models'][pair]}` | `HAR(1,5,20)` | `{CELLS[pair]}` |")
    lines += ['', '## Frozen artifact digests', '']
    for k, v in sorted((man.get('files_sha256') or {}).items()):
        lines.append(f'- `{k}`: `{v}`')
    lines.append('')
    with open(mp, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines))
    return jp, mp


def check_preregistration(cfg: dict | None = None, repo: str = REPO) -> dict:
    """Verify pre-registration exists, matches current config, and is git-committed."""
    cfg = cfg or load_config()
    jp, mp = prereg_paths(cfg)
    if not (os.path.exists(jp) and os.path.exists(mp)):
        return {'ready': False, 'reason': 'pre-registration files not written yet'}
    with open(jp, encoding='utf-8') as fh:
        doc = json.load(fh)
    if doc.get('config_digest') != config_digest(cfg):
        return {'ready': False, 'reason': 'ConfigChanged: config digest differs from PRE_REGISTRATION.json'}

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
        log = subprocess.run(
            ['git', '-C', repo, 'log', '-1', '--format=%cs', '--', rel_j],
            capture_output=True, text=True, check=False,
        )
        commit_day = log.stdout.strip() or None
    except Exception as e:
        return {'ready': False, 'reason': f'git check failed: {e}'}

    return {'ready': True, 'reason': 'committed and unchanged', 'commit_day': commit_day}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Pre-registration helper for fx_nyvol_fwd.')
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
