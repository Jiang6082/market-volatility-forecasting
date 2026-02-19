from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_random_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_sklearn_model(name: str, seed: int = 42):
    if name == "linear_regression":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )
    if name == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        )
    if name == "hist_gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        learning_rate=0.05,
                        max_iter=400,
                        l2_regularization=0.01,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        min_samples_leaf=10,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model name: {name}")


def fit_sklearn_model(
    name: str,
    train: pd.DataFrame,
    feature_cols: Iterable[str],
    target: str,
    seed: int = 42,
    model_dir: str | Path | None = None,
):
    model = make_sklearn_model(name, seed)
    model.fit(train[list(feature_cols)], train[target])
    if model_dir is not None:
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        joblib.dump(model, Path(model_dir) / f"{name}.joblib")
    return model


class MLPRegressor(nn.Module):
    def __init__(self, n_features: int, hidden_layers: list[int], dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = n_features
        for width in hidden_layers:
            layers.extend([nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)])
            in_features = width
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class MLPResult:
    model: MLPRegressor
    imputer: SimpleImputer
    scaler: StandardScaler
    history: pd.DataFrame
    best_validation_loss: float


def _frame_to_tensor(
    df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    fit: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = df[feature_cols]
    if fit:
        x_arr = imputer.fit_transform(x)
        x_arr = scaler.fit_transform(x_arr)
    else:
        x_arr = scaler.transform(imputer.transform(x))
    y_arr = df[target].to_numpy(dtype=np.float32)
    return torch.tensor(x_arr, dtype=torch.float32), torch.tensor(y_arr, dtype=torch.float32)


def train_mlp(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    cfg: dict,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
) -> MLPResult:
    set_random_seeds(seed)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train, y_train = _frame_to_tensor(train, feature_cols, target, imputer, scaler, fit=True)
    x_val, y_val = _frame_to_tensor(validation, feature_cols, target, imputer, scaler, fit=False)

    model = MLPRegressor(
        n_features=len(feature_cols),
        hidden_layers=list(cfg.get("hidden_layers", [64, 32])),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 0.001)),
        weight_decay=float(cfg.get("weight_decay", 0.0001)),
    )
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=int(cfg.get("batch_size", 256)),
        shuffle=True,
    )
    patience = int(cfg.get("patience", 25))
    best_loss = np.inf
    best_state = None
    stale_epochs = 0
    rows = []

    for epoch in range(1, int(cfg.get("max_epochs", 250)) + 1):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val))
        train_loss = float(np.mean(batch_losses))
        rows.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "feature_cols": feature_cols,
                "imputer": imputer,
                "scaler": scaler,
                "config": cfg,
            },
            checkpoint_path,
        )
    return MLPResult(model, imputer, scaler, pd.DataFrame(rows), best_loss)


def predict_mlp(result: MLPResult, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    x_arr = result.scaler.transform(result.imputer.transform(df[feature_cols]))
    x = torch.tensor(x_arr, dtype=torch.float32)
    result.model.eval()
    with torch.no_grad():
        return result.model(x).numpy()
