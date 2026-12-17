"""Cross-pair iTransformer (inverted variate attention) for 6-major FX NY range.

Each of the 6 FX pairs (EURUSD, GBPUSD, AUDUSD, USDJPY, USDCHF, USDCAD) is
represented as one variate token carrying:
  * Its 13 causal pre-session features for target day d (<= 14:00 Berlin)
  * Its strictly lagged realised NY log-ranges for days d-L .. d-1 (L = 5)

Pre-LayerNorm Transformer encoder layers apply multi-head self-attention ACROSS
the 6 currency tokens simultaneously and project each token to its NY log-range
forecast, trained jointly across all 6 pairs.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def build_cross_pair_tensors(
    aligned_dfs: dict,
    pairs: list[str],
    feature_cols: list[str],
    lookback_days: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct causal tensors X: (N_valid, P, F+L), Y: (N_valid, P), and row indices.

    Row index ``i`` corresponds to target day ``dates[i]``. Its lagged target
    features come strictly from ``[i - L, ..., i - 1]`` (never ``i``).
    """
    n_days = len(aligned_dfs[pairs[0]])
    n_pairs = len(pairs)
    n_feat = len(feature_cols)
    L = int(lookback_days)

    feat_cube = np.stack([aligned_dfs[p][feature_cols].to_numpy(dtype=float) for p in pairs], axis=1)  # (N, P, F)
    y_mat = np.stack([aligned_dfs[p]['y'].to_numpy(dtype=float) for p in pairs], axis=1)                # (N, P)

    valid_idx = np.arange(L, n_days, dtype=int)
    X = np.empty((len(valid_idx), n_pairs, n_feat + L), dtype=float)
    Y = np.empty((len(valid_idx), n_pairs), dtype=float)
    for out_i, day_i in enumerate(valid_idx):
        lag_y = y_mat[day_i - L:day_i, :].T  # (P, L) strictly prior days
        X[out_i] = np.concatenate([feat_cube[day_i], lag_y], axis=1)
        Y[out_i] = y_mat[day_i]
    return X, Y, valid_idx


class FXiTransformer(nn.Module):
    """Inverted Transformer applying self-attention across currency-pair tokens."""

    def __init__(
        self,
        token_dim: int,
        n_pairs: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.proj = nn.Linear(token_dim, d_model)
        self.pair_emb = nn.Parameter(torch.zeros(1, n_pairs, d_model))
        nn.init.normal_(self.pair_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, token_dim) -> (B, P)
        h = self.proj(x) + self.pair_emb
        h = self.norm(self.encoder(h))
        return self.head(h).squeeze(-1)


def fit_and_predict_itransformer(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_eval: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, dict]:
    """Train joint 6-pair iTransformer on fit-only standardised tensors."""
    seed = int(params.get('seed', 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not bool(params.get('allow_cpu', True)):
        raise RuntimeError('CUDA unavailable and allow_cpu is False')

    # Fit-only standardisation per (pair, feature) and per pair target
    x_mean = np.mean(X_fit, axis=0, keepdims=True)
    x_sd = np.std(X_fit, axis=0, keepdims=True)
    x_sd = np.where(x_sd > 1e-8, x_sd, 1.0)
    y_mean = np.mean(Y_fit, axis=0, keepdims=True)
    y_sd = np.std(Y_fit, axis=0, keepdims=True)
    y_sd = np.where(y_sd > 1e-8, y_sd, 1.0)

    xf = torch.as_tensor((X_fit - x_mean) / x_sd, dtype=torch.float32, device=device)
    yf = torch.as_tensor((Y_fit - y_mean) / y_sd, dtype=torch.float32, device=device)
    xv = torch.as_tensor((X_val - x_mean) / x_sd, dtype=torch.float32, device=device)
    yv = torch.as_tensor((Y_val - y_mean) / y_sd, dtype=torch.float32, device=device)
    xe = torch.as_tensor((X_eval - x_mean) / x_sd, dtype=torch.float32, device=device)

    _, n_pairs, token_dim = xf.shape
    model = FXiTransformer(
        token_dim=token_dim,
        n_pairs=n_pairs,
        d_model=int(params.get('d_model', 32)),
        nhead=int(params.get('nhead', 4)),
        num_layers=int(params.get('num_layers', 2)),
        dim_feedforward=int(params.get('dim_feedforward', 64)),
        dropout=float(params.get('dropout', 0.2)),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params.get('lr', 0.0015)),
        weight_decay=float(params.get('weight_decay', 0.001)),
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=8)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    bs = int(params.get('batch_size', 64))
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
            loss = nn.functional.mse_loss(model(xf[b]), yf[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = float(nn.functional.mse_loss(model(xv), yv))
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
        pred_std = model(xe).detach().cpu().numpy().astype(float)
    preds = pred_std * y_sd + y_mean
    return preds, {'device': str(device), 'best_epoch': best_epoch, 'best_val_mse_std': best_loss}
