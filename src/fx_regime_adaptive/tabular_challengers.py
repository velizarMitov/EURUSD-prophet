"""Small-sample tabular challengers: CatBoost, TabPFN, and PyTorch TabM.

``CatBoost`` and ``TabPFN`` run inside the isolated ``.venv-fx-lab`` worker;
``TabM`` (Gorishniy et al., 2024: k-head BatchEnsemble rank-1 adapter MLP) runs
in pure PyTorch on CUDA (or CPU fallback) both inside and outside ``.venv-fx-lab``.
"""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import torch
from torch import nn


class _Standardiser:
    """Fold-fit-only z-score standardiser (pure numpy — avoids post-torch pandas/pyarrow imports)."""

    def __init__(self, arr: np.ndarray):
        a = np.asarray(arr, dtype=float)
        self.mean = np.mean(a, axis=0)
        std = np.std(a, axis=0)
        self.std = np.where(std > 1e-12, std, 1.0)

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return (np.asarray(arr, dtype=float) - self.mean) / self.std

    def inverse(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=float) * self.std + self.mean


def _pick_device(allow_cpu: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if allow_cpu:
        return torch.device('cpu')
    raise RuntimeError('CUDA unavailable and allow_cpu is False')


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── 1. CatBoost challenger (runs in .venv-fx-lab) ────────────────────────────

def fit_and_predict_catboost(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    params: dict,
):
    """Fit CatBoostRegressor with chronological early stopping. Returns (preds, model)."""
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        iterations=int(params.get('iterations', 1200)),
        depth=int(params.get('depth', 4)),
        learning_rate=float(params.get('learning_rate', 0.03)),
        l2_leaf_reg=float(params.get('l2_leaf_reg', 5.0)),
        loss_function='RMSE',
        random_seed=int(params.get('random_seed', 42)),
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        np.asarray(X_fit, dtype=float),
        np.asarray(y_fit, dtype=float),
        eval_set=(np.asarray(X_val, dtype=float), np.asarray(y_val, dtype=float)),
        early_stopping_rounds=int(params.get('early_stopping_rounds', 80)),
        verbose=False,
    )
    preds = np.asarray(model.predict(np.asarray(X_eval, dtype=float)), dtype=float)
    return preds, model


# ── 2. TabPFN challenger (runs in .venv-fx-lab; graceful offline handling) ───

def fit_and_predict_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    allow_cpu: bool = True,
) -> tuple[np.ndarray | None, dict]:
    """Run TabPFNRegressor if installed and pre-trained weights are accessible."""
    lab_root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'research_models', 'fx_regime_adaptive',
    )
    if 'SKRUB_DATA_DIRECTORY' not in os.environ:
        skrub_dir = os.path.join(lab_root, 'skrub_data')
        os.makedirs(skrub_dir, exist_ok=True)
        os.environ['SKRUB_DATA_DIRECTORY'] = skrub_dir
    if 'TABPFN_MODEL_CACHE_DIR' not in os.environ:
        cache_dir = os.path.join(lab_root, 'tabpfn_cache')
        os.makedirs(cache_dir, exist_ok=True)
        os.environ['TABPFN_MODEL_CACHE_DIR'] = cache_dir
    os.environ.setdefault('TABPFN_MODEL_VERSION', 'v2')
    try:
        from tabpfn import TabPFNRegressor
    except ImportError as e:
        return None, {'status': 'unavailable', 'reason': f'tabpfn not installed: {e}'}

    device = 'cuda' if torch.cuda.is_available() else ('cpu' if allow_cpu else 'cuda')
    try:
        model = TabPFNRegressor(device=device)
        model.fit(np.asarray(X_train, dtype=np.float32), np.asarray(y_train, dtype=np.float32))
        preds = np.asarray(model.predict(np.asarray(X_eval, dtype=np.float32)), dtype=float)
        return preds, {'status': 'ok', 'device': device}
    except Exception as e:
        return None, {'status': 'unavailable', 'reason': f'{type(e).__name__}: {e}'[:220]}


# ── 3. TabM: k-head BatchEnsemble rank-1 adapter MLP (PyTorch) ───────────────

class BatchEnsembleLinear(nn.Module):
    """Shared weight matrix W modulated by k rank-1 adapters (r_i, s_i) + per-head bias."""

    def __init__(self, in_features: int, out_features: int, k_heads: int):
        super().__init__()
        self.k_heads = int(k_heads)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k_heads, in_features) + 0.05 * torch.randn(k_heads, in_features))
        self.s = nn.Parameter(torch.ones(k_heads, out_features) + 0.05 * torch.randn(k_heads, out_features))
        self.bias = nn.Parameter(torch.zeros(k_heads, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_features)
        x_mod = x * self.r.unsqueeze(0)
        y = torch.matmul(x_mod, self.weight.t())
        return y * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMRegressor(nn.Module):
    """Parameter-efficient k-head TabM regressor for small-sample tabular data."""

    def __init__(self, n_features: int, hidden: list[int], k_heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.k_heads = int(k_heads)
        h1, h2 = int(hidden[0]), int(hidden[1])
        self.l1 = BatchEnsembleLinear(n_features, h1, k_heads)
        self.n1 = nn.LayerNorm(h1)
        self.d1 = nn.Dropout(dropout)
        self.l2 = BatchEnsembleLinear(h1, h2, k_heads)
        self.n2 = nn.LayerNorm(h2)
        self.d2 = nn.Dropout(dropout)
        self.head = BatchEnsembleLinear(h2, 1, k_heads)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, K) predictions (one per head)
        h = x.unsqueeze(1).expand(-1, self.k_heads, -1)
        h = self.d1(self.act(self.n1(self.l1(h))))
        h = self.d2(self.act(self.n2(self.l2(h))))
        return self.head(h).squeeze(-1)


def aggregate_tabm_heads(head_preds: np.ndarray, expected_heads: int) -> np.ndarray:
    """All-or-nothing mean across all k TabM heads; refuses partial or NaN heads."""
    arr = np.asarray(head_preds, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != int(expected_heads):
        raise ValueError(f'partial TabM ensemble: expected {expected_heads} heads, got shape {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError('non-finite prediction in one or more TabM heads')
    return np.mean(arr, axis=1)


def fit_and_predict_tabm(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, dict]:
    """Train TabM on fold-fit-only standardised inputs/target; return de-standardised eval mean."""
    seed = int(params.get('seed', 42))
    _seed_all(seed)
    device = _pick_device(bool(params.get('allow_cpu', True)))

    xs = _Standardiser(np.asarray(X_fit, dtype=float))
    ys = _Standardiser(np.asarray(y_fit, dtype=float))

    xf = torch.as_tensor(xs.transform(X_fit), dtype=torch.float32, device=device)
    yf = torch.as_tensor(ys.transform(y_fit), dtype=torch.float32, device=device)
    xv = torch.as_tensor(xs.transform(X_val), dtype=torch.float32, device=device)
    yv = torch.as_tensor(ys.transform(y_val), dtype=torch.float32, device=device)
    xe = torch.as_tensor(xs.transform(X_eval), dtype=torch.float32, device=device)

    k_heads = int(params.get('k_heads', 8))
    model = TabMRegressor(
        n_features=xf.shape[1],
        hidden=list(params.get('hidden', [32, 16])),
        k_heads=k_heads,
        dropout=float(params.get('dropout', 0.2)),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params.get('lr', 0.002)),
        weight_decay=float(params.get('weight_decay', 0.001)),
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=8)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    bs = int(params.get('batch_size', 128))
    max_epochs = int(params.get('max_epochs', 200))
    patience = int(params.get('patience', 20))

    best_loss = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad = 0

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(xf), generator=gen, device=device)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            out = model(xf[b])  # (B, K)
            target = yf[b].unsqueeze(1).expand_as(out)
            loss = nn.functional.mse_loss(out, target)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vo = model(xv)
            vl = float(nn.functional.mse_loss(vo.mean(dim=1), yv))
        sched.step(vl)
        if vl < best_loss - 1e-7:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        head_std = model(xe).detach().cpu().numpy().astype(float)
    mean_std = aggregate_tabm_heads(head_std, k_heads)
    preds = ys.inverse(mean_std)
    return preds, {'device': str(device), 'best_epoch': best_epoch, 'best_val_mse_std': best_loss, 'k_heads': k_heads}
