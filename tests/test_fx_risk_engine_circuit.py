"""Tests for circuit breakers, static safety guards, and /api/fx-lab risk_engine block."""
import ast
import glob
import os

from fastapi.testclient import TestClient

from api import app
from src.fx_risk_engine.engine import evaluate_circuit_breakers

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO, 'src', 'fx_risk_engine')
BANNED_TRADE = {'order_send', 'order_check', 'order_calc_margin', 'order_calc_profit'}
BANNED_PREFIXES = ('positions_', 'orders_', 'history_orders_', 'history_deals_')


def test_risk_engine_has_zero_trade_calls_and_zero_models_literals():
    paths = sorted(glob.glob(os.path.join(PKG_DIR, '*.py')))
    assert paths
    for p in paths:
        tree = ast.parse(open(p, encoding='utf-8').read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in BANNED_TRADE and not node.attr.startswith(BANNED_PREFIXES), p
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                assert not (s == 'models' or s.startswith('models/') or s.startswith('models\\')), (p, s)


def test_circuit_breakers_escalate_on_psi_error_or_broad_high_vol():
    cb_red = evaluate_circuit_breakers(
        drift_info={'available': True, 'level': 'error', 'max_psi': 0.42, 'worst_pair': 'USDJPY', 'worst_feature': 'f'},
        hmm_regimes={'EURUSD': 'low_vol', 'GBPUSD': 'low_vol'},
        inst_risks={'EURUSD': {'tail_breach_5d': False}},
        rts_conc={'available': False},
    )
    assert cb_red['overall'] == 'RED'
    assert cb_red['recommended_budget_multiplier'] == 0.50

    cb_green = evaluate_circuit_breakers(
        drift_info={'available': True, 'level': 'ok', 'max_psi': 0.04},
        hmm_regimes={'EURUSD': 'low_vol', 'GBPUSD': 'low_vol', 'AUDUSD': 'transition'},
        inst_risks={'EURUSD': {'tail_breach_5d': False}},
        rts_conc={'available': True, 'n_signals': 4, 'net_usd_alignment': 0.25, 'bias': 'LONG_USD'},
    )
    assert cb_green['overall'] == 'GREEN'
    assert cb_green['recommended_budget_multiplier'] == 1.00


def test_fx_lab_endpoint_exposes_risk_engine_read_only():
    client = TestClient(app)
    r = client.get('/api/fx-lab')
    assert r.status_code == 200
    body = r.json()
    assert 'risk_engine' in body and isinstance(body['risk_engine'], dict)
