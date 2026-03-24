"""Compact PyTorch MLP for log-variance forecasting.

Deterministic (seeded), CPU-only by default, standardized inputs (fold-local
imputer + scaler), early stopping on validation QLIKE with best-state
checkpointing. Torch is imported lazily so the rest of the package works without
the optional ``torch`` dependency installed.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from vol_forecast.metrics import qlike
from vol_forecast.models.base import VolModel, from_model_space, prediction_bounds
from vol_forecast.splits import make_preprocessor


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "The MLP model requires PyTorch. Install it with: pip install -e '.[torch]'"
        ) from exc
    return torch


class MLPModel(VolModel):
    name = "mlp"

    def __init__(self, params: dict | None = None, seed: int = 0) -> None:
        p = params or {}
        self.hidden_layers = list(p.get("hidden_layers", [64, 32]))
        self.dropout = float(p.get("dropout", 0.1))
        self.lr = float(p.get("learning_rate", 1e-3))
        self.weight_decay = float(p.get("weight_decay", 1e-4))
        self.batch_size = int(p.get("batch_size", 256))
        self.max_epochs = int(p.get("max_epochs", 250))
        self.patience = int(p.get("patience", 25))
        self.seed = int(p.get("seed", seed))
        self.pre = make_preprocessor()
        self.state_dict = None
        self.run_info: dict = {}

    def _build(self, torch, input_dim: int):
        from torch import nn

        torch.manual_seed(self.seed)
        layers: list = []
        prev = input_dim
        for h in self.hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def _anchor(self, df) -> np.ndarray:
        """Log-persistence anchor: log of today's realized (Garman-Klass) variance."""
        return np.log(np.clip(df[self._anchor_col].to_numpy(dtype=float), self._floor, None))

    def fit(self, train, validation, features, target_col, config) -> MLPModel:
        torch = _require_torch()
        self._config = config
        self._features = features
        self._input_dim = len(features)
        self._anchor_col = "har_daily"
        self._floor = float(config.get("target", {}).get("positive_floor", 1e-12))

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # The network predicts a residual in log-variance space over a persistence
        # anchor (log of today's realized variance): z = anchor + net(x). Training
        # is stable MSE on the residual, and anchoring keeps forecasts near the
        # strong persistence baseline, avoiding catastrophic spike underprediction.
        x_train = self.pre.fit_transform(train[features]).astype("float32")
        y_log = np.log(np.clip(train[target_col].to_numpy(dtype=float), self._floor, None))
        resid_train = (y_log - self._anchor(train)).astype("float32")
        x_val = self.pre.transform(validation[features]).astype("float32")
        anchor_val = self._anchor(validation)
        y_val_true = validation[target_col].to_numpy(dtype=float)

        xt = torch.from_numpy(x_train)
        yt = torch.from_numpy(resid_train).view(-1, 1)
        xv = torch.from_numpy(x_val)

        net = self._build(torch, self._input_dim)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.MSELoss()
        gen = torch.Generator().manual_seed(self.seed)

        best = (np.inf, None, -1)  # (val_qlike, state_dict, epoch)
        n = xt.shape[0]
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(xt[idx]), yt[idx])
                loss.backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                resid_val = net(xv).view(-1).numpy()
            val_pred = from_model_space(anchor_val + resid_val, config)
            val_score = qlike(y_val_true, val_pred)
            if val_score < best[0] - 1e-9:
                best = (val_score, copy.deepcopy(net.state_dict()), epoch)
            elif epoch - best[2] >= self.patience:
                break  # early stopping

        net.load_state_dict(best[1])  # restore best checkpoint
        self.state_dict = best[1]
        self._lo, self._hi = prediction_bounds(train[target_col], config)
        self.run_info = {
            "validation_qlike": float(best[0]),
            "best_epoch": int(best[2]),
            "seed": self.seed,
            "n_features": len(features),
            "hidden_layers": self.hidden_layers,
            "lr": self.lr,
        }
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        torch = _require_torch()
        net = self._build(torch, self._input_dim)
        net.load_state_dict(self.state_dict)
        net.eval()
        x = self.pre.transform(df[self._features]).astype("float32")
        with torch.no_grad():
            resid = net(torch.from_numpy(x)).view(-1).numpy()
        pred = from_model_space(self._anchor(df) + resid, self._config)
        return np.clip(pred, self._lo, self._hi)
