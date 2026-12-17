"""Static safety & isolation guards for src/fx_regime_adaptive/."""
import ast
import glob
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO, 'src', 'fx_regime_adaptive')

BANNED_TRADE = {'order_send', 'order_check', 'order_calc_margin', 'order_calc_profit'}
BANNED_PREFIXES = ('positions_', 'orders_', 'history_orders_', 'history_deals_')
LAB_ONLY_IMPORTS = {'hmmlearn', 'shap', 'catboost', 'tabpfn'}


def test_package_has_zero_trade_calls_and_zero_models_literals():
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


def test_view_module_never_imports_lab_packages():
    view_path = os.path.join(PKG_DIR, 'view.py')
    if not os.path.exists(view_path):
        return
    tree = ast.parse(open(view_path, encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split('.')[0] not in LAB_ONLY_IMPORTS, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split('.')[0] not in LAB_ONLY_IMPORTS, node.module
