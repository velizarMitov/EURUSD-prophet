"""Isolated worker entry point intended to run inside ``.venv-fx-lab``.

Usage:
    .venv-fx-lab\\Scripts\\python.exe -m src.fx_regime_adaptive.worker
    .venv-fx-lab\\Scripts\\python.exe -m src.fx_regime_adaptive.worker --dry-run
"""

from __future__ import annotations

import os

from . import REPO
from .evaluate import main as eval_main


def main(argv=None) -> int:
    lab_root = os.path.join(REPO, 'research_models', 'fx_regime_adaptive')
    skrub_dir = os.path.join(lab_root, 'skrub_data')
    tabpfn_dir = os.path.join(lab_root, 'tabpfn_cache')
    os.makedirs(skrub_dir, exist_ok=True)
    os.makedirs(tabpfn_dir, exist_ok=True)
    os.environ.setdefault('SKRUB_DATA_DIRECTORY', skrub_dir)
    os.environ.setdefault('TABPFN_MODEL_CACHE_DIR', tabpfn_dir)
    os.environ.setdefault('TABPFN_MODEL_VERSION', 'v2')
    return eval_main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
