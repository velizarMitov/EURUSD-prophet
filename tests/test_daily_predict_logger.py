"""Tests for src/daily_predict_logger.py."""
import json
import pandas as pd

from src import daily_predict_logger as DL


class _FakeService:
    models_ready = True
    load_errors = []

    def __init__(self):
        self.called = 0

    def predict(self):
        self.called += 1
        return {
            'as_of_date': '2026-12-08',
            'forecasting_date': '2026-12-09',
            'data_source': 'MT5',
            'baseline': {'consensus': {'direction': 'UP'}},
        }


def _setup_repo(tmp_path, rows):
    (tmp_path / 'results').mkdir()
    log = tmp_path / 'results' / 'prediction_log.csv'
    pd.DataFrame(rows).to_csv(log, index=False)
    cfg = {'tracking': {'log_path': 'results/prediction_log.csv'}}
    (tmp_path / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
    return str(tmp_path)


def test_last_closed_weekday_rolls_weekend_to_friday():
    # Sunday 2026-12-06 10:00 UTC -> Friday 2026-12-04
    assert DL.last_closed_weekday('2026-12-06T10:00:00Z') == '2026-12-04'
    # Wednesday 2026-12-09 00:35 Sofia (Tuesday 22:35 UTC) -> Tuesday 2026-12-08
    assert DL.last_closed_weekday('2026-12-08T22:35:00Z') == '2026-12-08'


def test_skips_when_already_logged_for_last_closed_weekday(tmp_path):
    base = _setup_repo(tmp_path, [{'as_of_date': '2026-12-08', 'forecasting_date': '2026-12-09'}])
    svc = _FakeService()
    res = DL.run_daily_pass(base_dir=base, now='2026-12-09T08:00:00Z', service=svc)
    assert res['status'] == 'already_current'
    assert res['logged'] is False
    assert svc.called == 0


def test_runs_when_stale_and_honours_dry_run_and_force(tmp_path):
    base = _setup_repo(tmp_path, [{'as_of_date': '2026-12-04', 'forecasting_date': '2026-12-07'}])
    svc = _FakeService()
    dry = DL.run_daily_pass(base_dir=base, dry_run=True, now='2026-12-09T08:00:00Z', service=svc)
    assert dry['status'] == 'dry_run_due'
    assert svc.called == 0

    live = DL.run_daily_pass(base_dir=base, now='2026-12-09T08:00:00Z', service=svc)
    assert live['status'] == 'ok' and live['logged'] is True
    assert svc.called == 1
