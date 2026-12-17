"""Tests for pre-registration refusal and /api/fx-lab directional_lab integration."""
import copy

import pytest
from fastapi.testclient import TestClient

from api import app
from src.fx_directional_lab import load_config
from src.fx_directional_lab.evaluate import run_evaluation
from src.fx_directional_lab.prereg import write_preregistration


def test_directional_lab_refuses_missing_or_altered_preregistration(tmp_path):
    cfg = copy.deepcopy(load_config())
    with pytest.raises(RuntimeError, match='Pre-registration gate refused'):
        run_evaluation(cfg, repo=str(tmp_path), dry_run=False)
    reg = tmp_path / 'results' / 'fx_directional_lab' / 'fx_directional_lab_hypothesis_log.csv'
    assert not reg.exists()

    write_preregistration(cfg, repo=str(tmp_path))
    cfg_mut = copy.deepcopy(cfg)
    cfg_mut['costs']['slippage_bps'] = 9.9
    with pytest.raises(RuntimeError, match='ConfigChanged'):
        run_evaluation(cfg_mut, repo=str(tmp_path), dry_run=False)
    assert not reg.exists()


def test_fx_lab_endpoint_includes_directional_lab_block():
    client = TestClient(app)
    r = client.get('/api/fx-lab')
    assert r.status_code == 200
    body = r.json()
    assert 'directional_lab' in body
    assert isinstance(body['directional_lab'], dict)
