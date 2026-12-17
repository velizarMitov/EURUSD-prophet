"""Tests for read-only /fx-lab panel, /api/fx-lab endpoint, and fx_lab_drift health check."""
import json

from fastapi.testclient import TestClient

from api import app
from src import system_health as SH
from src.fx_regime_adaptive.view import build_fx_lab_view


def test_fx_lab_view_degrades_gracefully_without_results(tmp_path):
    v = build_fx_lab_view(str(tmp_path))
    assert v['available'] is False
    assert v['pairs'] == ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD']
    assert v['drift']['level'] == 'ok'


def test_fx_lab_api_and_html_with_shell():
    client = TestClient(app)
    r_api = client.get('/api/fx-lab')
    assert r_api.status_code == 200
    body = r_api.json()
    assert 'pairs' in body and 'EURUSD' in body['pairs'] and 'USDJPY' in body['pairs']
    assert 'JPYUSD' not in body['pairs']

    r_html = client.get('/fx-lab')
    assert r_html.status_code == 200
    assert 'data-ps-shell' in r_html.text
    assert 'FX Лаборатория' in r_html.text


def test_system_health_surfaces_fx_lab_drift_alert(tmp_path):
    res_dir = tmp_path / 'results' / 'fx_regime_adaptive'
    res_dir.mkdir(parents=True)
    (res_dir / 'latest_snapshot.json').write_text(json.dumps({
        'generated_at': '2026-12-17T18:00:00Z',
        'drift': {
            'available': True,
            'level': 'error',
            'max_psi': 0.341,
            'worst_pair': 'USDJPY',
            'worst_feature': 'log_london_range',
        },
    }), encoding='utf-8')

    h = SH.build_health(str(tmp_path), now='2026-12-17T12:00:00Z')
    by_id = {c['id']: c for c in h['checks']}
    assert by_id['fx_lab_drift']['level'] == 'error'
    assert 'USDJPY' in by_id['fx_lab_drift']['detail']
    assert 'log_london_range' in by_id['fx_lab_drift']['detail']
