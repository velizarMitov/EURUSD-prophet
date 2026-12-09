"""Tests for src/system_health.py and /api/health + /health routes."""
import pandas as pd

from src import system_health as SH


def test_build_health_detects_refit_and_rts_gmail_errors(tmp_path):
    (tmp_path / 'results' / 'forward_eval').mkdir(parents=True)
    (tmp_path / 'research_models' / 'rts_signals').mkdir(parents=True)
    (tmp_path / 'results' / 'prediction_log.csv').write_text(
        'as_of_date,forecasting_date\n2026-12-08,2026-12-09\n', encoding='utf-8'
    )
    pd.DataFrame([{
        'model': 'vol_ensemble',
        'cadence': 'D1',
        'horizon': 1,
        'as_of_bar': '2026-12-04 23:59:59+00:00',
        'error': 'TypeError: Cannot compare tz-naive and tz-aware timestamps',
        'logged_at': '2026-12-05T05:06:26+00:00',
    }]).to_csv(tmp_path / 'results' / 'forward_eval' / 'refit_failures.csv', index=False)

    (tmp_path / 'research_models' / 'rts_signals' / 'EURUSDProphet-RTSInbox.log').write_text(
        "{'utc': '2026-12-08T05:20:03+00:00', 'gmail': {'status': 'gmail not authorised (RefreshError)'}}\n",
        encoding='utf-8',
    )

    h = SH.build_health(str(tmp_path), now='2026-12-09T09:00:00Z')
    assert h['level'] == 'red'
    assert h['n_errors'] == 2
    by_id = {c['id']: c for c in h['checks']}
    assert by_id['monthly_refit']['level'] == 'error'
    assert by_id['rts_gmail']['level'] == 'error'
    assert by_id['daily_log']['level'] == 'ok'

    c = SH.compact_health(str(tmp_path), now='2026-12-09T09:00:00Z')
    assert c['available'] is True and c['level'] == 'red' and c['n_errors'] == 2


def test_build_health_on_repo_is_read_only_and_structured():
    h = SH.build_health()
    assert h['level'] in ('green', 'yellow', 'red')
    assert len(h['checks']) == 7
    assert all({'id', 'level', 'detail'} <= set(c) for c in h['checks'])
