"""Tests for src/rts_signals/view.py and the new API/HTML routes."""
import pytest
from fastapi.testclient import TestClient

from src import app_shell
from src.rts_signals import view as RV


def test_build_rts_view_reads_committed_csvs_and_flags_gmail_error(tmp_path):
    (tmp_path / 'results' / 'rts_signals').mkdir(parents=True)
    (tmp_path / 'research_models' / 'rts_signals').mkdir(parents=True)
    (tmp_path / 'results' / 'rts_signals' / 'report.md').write_text(
        '# report\n## Forward trades: 19 / 300\n', encoding='utf-8'
    )
    (tmp_path / 'research_models' / 'rts_signals' / 'EURUSDProphet-RTSInbox.log').write_text(
        "{'gmail': {'status': 'gmail not authorised (RefreshError)'}}\n", encoding='utf-8'
    )
    d = RV.build_rts_view(str(tmp_path))
    assert d['forward_trades'] == 19 and d['min_trades'] == 300
    assert d['gmail']['state'] == 'error'


def test_build_rts_view_on_repo():
    d = RV.build_rts_view()
    assert d['min_trades'] == 300
    assert d['verdict'] == 'not_scored_yet'
    assert isinstance(d['recommendations'], list)
    assert isinstance(d['morning_positions'], list)


@pytest.fixture(scope='module')
def client():
    import api
    return TestClient(api.app)


def test_new_api_and_page_routes_work_and_receive_app_shell(client):
    for ep in ('/api/calendar-volatility', '/api/ny-range', '/api/rts', '/api/health'):
        r = client.get(ep)
        assert r.status_code == 200, (ep, r.text)
        assert isinstance(r.json(), dict)

    for page in ('/ny-range', '/rts', '/health'):
        r = client.get(page)
        assert r.status_code == 200, page
        assert app_shell.MARKER in r.text, f'shell missing on {page}'
