"""Static isolation and cost-model guards for src/fx_directional_lab/."""
import ast
import glob
import os

import numpy as np

from src.fx_directional_lab import costs as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO, 'src', 'fx_directional_lab')
BANNED_TRADE = {'order_send', 'order_check', 'order_calc_margin', 'order_calc_profit'}
BANNED_PREFIXES = ('positions_', 'orders_', 'history_orders_', 'history_deals_')


def test_directional_lab_has_zero_trade_calls_and_zero_models_literals():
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


def test_empirical_cost_table_blocks_rollover_and_has_positive_bps():
    tbl = C.load_hourly_cost_bps()
    assert len(tbl['total_cost_bps_by_hour']) == 24
    assert all(v > 0.4 for v in tbl['total_cost_bps_by_hour'].values())
    flags = C.is_rollover_hour(np.array([10, 14, 22, 23, 0]), tbl)
    assert list(flags) == [False, False, True, True, True]
