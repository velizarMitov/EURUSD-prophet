"""Official FOMC Statement Hawkish-Dovish Tone Index & Tone Delta Evaluator (H_macro.3).

Inspired by Stefan Jansen (ML4T Ch. 24, Central Bank NLP):
  * Fetches official FOMC policy statements from federalreserve.gov into a local
    cache CSV (``results/fx_directional_lab/fomc_tone_cache.csv``) once, offline-safe.
  * Scores each statement deterministically with a curated Central Bank Hawkish vs
    Dovish phrase/word lexicon and computes meeting-to-meeting Tone Delta.
  * Evaluates post-FOMC 1M (21 trading days) EUR/USD direction without network calls
    during evaluation or read-only serving.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request
from html import unescape

import numpy as np
import pandas as pd

from . import REPO, load_config, repo_path

HAWKISH_PHRASES = (
    'inflation remains elevated',
    'elevated inflation',
    'upside risks to inflation',
    'inflation pressures',
    'higher inflation',
    'strongly committed to returning inflation',
    'raise the target range',
    'raising the target range',
    'increase the target range',
    'increases in the target range',
    'ongoing increases',
    'additional policy firming',
    'policy firming',
    'sufficiently restrictive',
    'restrictive stance',
    'tightening',
    'tighter financial',
    'tighter credit',
    'overheating',
    'robust job gains',
    'strong job gains',
    'solid pace',
    'strong pace',
    'expanding at a solid',
    'expanding at a strong',
    'reducing its holdings',
    'hawkish',
    'further firming',
    'above 2 percent',
    'well above',
)

DOVISH_PHRASES = (
    'accommodative stance',
    'accommodative',
    'downside risks',
    'lower the target range',
    'lowering the target range',
    'cut the target range',
    'rate cut',
    'easing',
    'ease the stance',
    'subdued inflation',
    'below 2 percent',
    'inflation has eased',
    'further progress on inflation',
    'moderated',
    'moderation in',
    'slowed',
    'slowing',
    'weakened',
    'weakness in',
    'patient',
    'support the economy',
    'support economic activity',
    'full range of tools',
    'increase its holdings',
    'asset purchases',
    'unemployment has moved up',
    'unemployment rate has moved up',
    'softer',
    'softening',
    'transitory',
)


def strip_html_to_article(html_text: str) -> str:
    """Extract main policy statement text from a Federal Reserve press-release page."""
    # Prefer the #article div if present
    m = re.search(r'<div[^>]+id=["\']article["\'][^>]*>(.*?)</div>\s*</div>', html_text, flags=re.S | re.I)
    body = m.group(1) if m else html_text
    body = re.sub(r'<script.*?</script>', ' ', body, flags=re.S | re.I)
    body = re.sub(r'<style.*?</style>', ' ', body, flags=re.S | re.I)
    body = re.sub(r'<[^>]+>', ' ', body)
    body = unescape(body)
    body = re.sub(r'\s+', ' ', body).strip()
    return body


def score_statement_text(text: str) -> dict:
    """Deterministic Hawkish-Dovish central-bank lexicon score in [-1, +1]."""
    low = ' ' + re.sub(r'\s+', ' ', str(text or '').lower()).strip() + ' '
    words = re.findall(r'[a-z]+', low)
    hawk = sum(low.count(p) for p in HAWKISH_PHRASES)
    dove = sum(low.count(p) for p in DOVISH_PHRASES)
    score = float(hawk - dove) / float(hawk + dove + 1)
    return {
        'word_count': int(len(words)),
        'hawk_count': int(hawk),
        'dove_count': int(dove),
        'tone_score': round(score, 5),
    }


def fetch_and_cache_fomc_statements(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    timeout: int = 8,
    max_fetch: int | None = None,
) -> dict:
    """Fetch official FOMC statements from federalreserve.gov into the local cache CSV."""
    cfg = cfg or load_config()
    fcfg = cfg['family_b']['fomc_tone']
    min_year = int(fcfg['min_year'])
    dates_path = repo_path(cfg['paths']['fomc_dates'], repo)
    cache_path = repo_path(cfg['paths']['fomc_tone_cache'], repo)

    df_dates = pd.read_csv(dates_path)
    col = 'date' if 'date' in df_dates.columns else df_dates.columns[0]
    dts = pd.to_datetime(df_dates[col], errors='coerce').dropna().sort_values().unique()
    dts = [pd.Timestamp(d) for d in dts if pd.Timestamp(d).year >= min_year and pd.Timestamp(d) <= pd.Timestamp('2026-12-31')]

    existing: dict[str, dict] = {}
    if os.path.exists(cache_path) and os.path.getsize(cache_path):
        old = pd.read_csv(cache_path)
        for _, r in old.iterrows():
            existing[str(r['date'])] = r.to_dict()

    fetched = 0
    failed = 0
    for dt in dts:
        dstr = dt.strftime('%Y-%m-%d')
        if dstr in existing:
            continue
        if max_fetch is not None and fetched >= int(max_fetch):
            break
        ymd = dt.strftime('%Y%m%d')
        url = f'https://www.federalreserve.gov/newsevents/pressreleases/monetary{ymd}a.htm'
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                html_txt = resp.read().decode('utf-8', 'ignore')
            txt = strip_html_to_article(html_txt)
            if len(txt) < 200:
                failed += 1
                continue
            sc = score_statement_text(txt)
            existing[dstr] = {'date': dstr, 'url': url, **sc}
            fetched += 1
        except Exception:
            failed += 1

    rows = [existing[k] for k in sorted(existing)]
    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df['tone_delta'] = out_df['tone_score'].astype(float).diff().round(5)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        out_df.to_csv(cache_path, index=False)

    return {'cache_path': cache_path, 'n_cached': len(out_df), 'newly_fetched': fetched, 'failed': failed}


def evaluate_fomc_tone(
    cfg: dict | None = None,
    *,
    repo: str = REPO,
    tone_df: pd.DataFrame | None = None,
    eurusd_daily: pd.DataFrame | None = None,
) -> dict:
    """Evaluate H_macro.3: FOMC Hawkish-Dovish Tone Delta -> 1M post-FOMC EUR/USD return."""
    cfg = cfg or load_config()
    fb = cfg['family_b']
    fcfg = fb['fomc_tone']
    alpha = float(fb['alpha'])
    block_ev = int(fb['block_events'])
    resamples = int(fb['resamples'])
    seed = int(fb['seed'])
    hold_days = int(fcfg['hold_trading_days'])

    if tone_df is None:
        cpath = repo_path(cfg['paths']['fomc_tone_cache'], repo)
        if not os.path.exists(cpath) or not os.path.getsize(cpath):
            return {
                'cell_id': 'H_macro.3',
                'family': fb['name'],
                'title': 'FOMC Hawkish-Dovish Tone Delta -> 1M EUR/USD Direction',
                'metric': 'mean_directional_bps',
                'n_trades': 0,
                'value': None,
                'ci_lower': None,
                'ci_upper': None,
                'alpha': alpha,
                'verdict': 'UNAVAILABLE',
                'reason': 'fomc_tone_cache.csv not populated yet',
            }
        tone_df = pd.read_csv(cpath)

    if eurusd_daily is None:
        fx_path = os.path.join(repo_path(cfg['paths']['macro_dir'], repo), 'DEXUSEU__level.csv')
        eurusd_daily = pd.read_csv(fx_path)

    fx = eurusd_daily.copy()
    dcol = 'date' if 'date' in fx.columns else fx.columns[0]
    vcol = 'value' if 'value' in fx.columns else fx.columns[1]
    fx['date'] = pd.to_datetime(fx[dcol], errors='coerce')
    fx['price'] = pd.to_numeric(fx[vcol], errors='coerce')
    fx = fx.dropna(subset=['date', 'price']).sort_values('date').reset_index(drop=True)
    fx_dates = fx['date'].to_numpy()
    fx_prices = fx['price'].to_numpy(dtype=float)

    tdf = tone_df.copy()
    tdf['date'] = pd.to_datetime(tdf['date'])
    tdf = tdf.sort_values('date').reset_index(drop=True)
    if 'tone_delta' not in tdf.columns:
        tdf['tone_delta'] = tdf['tone_score'].astype(float).diff()

    events = []
    for _, row in tdf.dropna(subset=['tone_delta']).iterrows():
        delta = float(row['tone_delta'])
        if abs(delta) < 1e-6:
            continue
        dt = np.datetime64(row['date'])
        # Entry at first available daily close strictly AFTER the FOMC meeting date (causal!)
        pos = int(np.searchsorted(fx_dates, dt, side='right'))
        exit_pos = pos + hold_days
        if exit_pos >= len(fx_prices):
            continue
        # Hawkish delta (> 0) -> stronger USD -> short EUR/USD (-1); Dovish (< 0) -> long (+1)
        sgn = -1.0 if delta > 0.0 else 1.0
        ret_bps = sgn * math.log(fx_prices[exit_pos] / fx_prices[pos]) * 1e4
        events.append({
            'date': row['date'].strftime('%Y-%m-%d'),
            'tone_score': round(float(row['tone_score']), 3),
            'tone_delta': round(delta, 3),
            'direction': 'SHORT' if sgn < 0 else 'LONG',
            'ret_1m_bps': round(ret_bps, 2),
        })

    rets = np.array([e['ret_1m_bps'] for e in events], dtype=float)
    n_ev = len(rets)
    point = float(np.mean(rets)) if n_ev else None
    ci_lo = ci_hi = None
    if n_ev >= max(block_ev, 12):
        rng = np.random.default_rng(seed + 33)
        b = max(1, min(block_ev, n_ev))
        nb = int(math.ceil(n_ev / b))
        starts = rng.integers(0, n_ev - b + 1, size=(resamples, nb))
        idx = (starts[:, :, None] + np.arange(b, dtype=int)[None, None, :]).reshape(resamples, nb * b)[:, :n_ev]
        boots = rets[idx].mean(axis=1)
        ci_lo = float(np.quantile(boots, alpha / 2.0))
        ci_hi = float(np.quantile(boots, 1.0 - alpha / 2.0))

    return {
        'cell_id': 'H_macro.3',
        'family': fb['name'],
        'title': 'Official FOMC Hawkish-Dovish Tone Delta -> 1M EUR/USD Direction',
        'metric': 'mean_directional_bps',
        'n_trades': int(n_ev),
        'n_cached_statements': int(len(tdf)),
        'win_rate': round(float(np.mean(rets > 0.0)), 4) if n_ev else None,
        'value': round(point, 3) if point is not None else None,
        'ci_lower': round(ci_lo, 3) if ci_lo is not None else None,
        'ci_upper': round(ci_hi, 3) if ci_hi is not None else None,
        'alpha': alpha,
        'verdict': 'KEEP' if (ci_lo is not None and ci_lo > 0.0) else 'DROP',
        'latest_statements': events[-8:],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Fetch & cache official FOMC statements.')
    ap.add_argument('--fetch', action='store_true')
    args = ap.parse_args(argv)
    if args.fetch:
        print(json.dumps(fetch_and_cache_fomc_statements(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
