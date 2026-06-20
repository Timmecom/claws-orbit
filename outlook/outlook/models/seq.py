"""Joint neural sequence models over the 10-step window (MLP + GRU).

Unlike the per-target GBDT, these predict all 12 targets jointly from one loss,
so the target scales must be comparable -- we rescale ships to SHIPS_JOINT_SCALE
(=600) here so it doesn't dominate. Reported metrics are RAW MAE, identical in
meaning to the GBDT report.

Features are standardised per-column (mean/std from the train split); neural nets
need this because raw features span angles (~0.03) to ship counts (~100s).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION

SHIPS_JOINT_SCALE = 600.0          # rescale ships for a balanced joint loss
_KIND_SCALE_BASE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def joint_scales(n_targets: int, ships_scale: float = SHIPS_JOINT_SCALE) -> np.ndarray:
    """Per-target divisor used for the joint model (ships -> ships_scale)."""
    kind = (ships_scale, SCALE_PLANETS, SCALE_PRODUCTION)
    return np.array([kind[t % 3] for t in range(n_targets)], dtype=np.float32)


def raw_scales(n_targets: int) -> np.ndarray:
    return np.array([_KIND_SCALE_BASE[t % 3] for t in range(n_targets)], dtype=np.float32)


class Standardizer:
    """Per-feature z-scoring fit on the train split."""

    def __init__(self, X3d: np.ndarray):
        flat = X3d.reshape(-1, X3d.shape[-1])
        self.mean = flat.mean(axis=0, keepdims=True)
        self.std = flat.std(axis=0, keepdims=True)
        self.std[self.std < 1e-6] = 1.0

    def apply(self, X3d: np.ndarray) -> np.ndarray:
        return (X3d - self.mean) / self.std


class MLP(nn.Module):
    def __init__(self, in_dim, n_targets, hidden=(512, 256)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
            d = h
        layers += [nn.Linear(d, n_targets)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: (B, window, F)
        return self.net(x.reshape(x.shape[0], -1))


class GRURegressor(nn.Module):
    def __init__(self, n_features, n_targets, hidden=128, layers=1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, n_targets))

    def forward(self, x):                       # x: (B, window, F)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])         # last timestep


class LSTMRegressor(nn.Module):
    def __init__(self, n_features, n_targets, hidden=128, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, n_targets))

    def forward(self, x):                       # x: (B, window, F)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])         # last timestep


def _rescale_targets(y: np.ndarray, ships_scale: float = SHIPS_JOINT_SCALE) -> np.ndarray:
    """Convert base-scaled targets (ships/200) to joint-scaled (ships/ships_scale)."""
    y = y.copy()
    factor = SCALE_SHIPS / ships_scale              # 200 / ships_scale
    y[:, 0::3] *= factor                            # ship columns
    return y


def train_seq(model_kind, ds, epochs=60, batch=512, lr=1e-3, weight_decay=1e-5,
              patience=8, seed=0, device="cpu", ships_scale=SHIPS_JOINT_SCALE):
    """Train MLP/GRU/LSTM; return (val_pred_raw, y_val_raw) in RAW units.

    ``ships_scale`` is the divisor applied to the ships target inside the joint
    loss (200 = ships dominates; 600 = balanced with planets/production).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    std = Standardizer(ds.X_train)
    Xtr = torch.tensor(std.apply(ds.X_train), dtype=torch.float32)
    Xva = torch.tensor(std.apply(ds.X_val), dtype=torch.float32)
    n_targets = ds.y_train.shape[1]
    ytr = torch.tensor(_rescale_targets(ds.y_train, ships_scale), dtype=torch.float32)
    yva = torch.tensor(_rescale_targets(ds.y_val, ships_scale), dtype=torch.float32)

    window, F = ds.X_train.shape[1], ds.X_train.shape[2]
    if model_kind == "mlp":
        model = MLP(window * F, n_targets)
    elif model_kind == "gru":
        model = GRURegressor(F, n_targets)
    elif model_kind == "lstm":
        model = LSTMRegressor(F, n_targets)
    else:
        raise ValueError(model_kind)
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.HuberLoss(delta=1.0)
    n = Xtr.shape[0]

    # joint->raw conversion factor per target (ships ships_scale, planets 5, prod 15)
    j2raw = torch.tensor(joint_scales(n_targets, ships_scale), dtype=torch.float32)

    best_mae, best_pred, since = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx].to(device)), ytr[idx].to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xva.to(device)).cpu()
            raw_err = (pred - yva) * j2raw            # raw-unit error
            mae = raw_err.abs().mean().item()
        if mae < best_mae - 1e-5:
            best_mae, since = mae, 0
            best_pred = (pred * j2raw).numpy()
        else:
            since += 1
            if since >= patience:
                break

    y_val_raw = (yva * j2raw).numpy()
    return best_pred, y_val_raw
