"""Model registry.

Models are constructed by name from ``config['models']['enabled']``. Phase 6
registers the baselines and linear models; Phase 7 adds ``gbrt`` and ``mlp``.
"""

from __future__ import annotations

from vol_forecast.models.base import VolModel
from vol_forecast.models.baselines import PersistenceBaseline, RollingMeanBaseline
from vol_forecast.models.boosting import GBRTModel
from vol_forecast.models.econometric import EGARCHModel, GARCHModel
from vol_forecast.models.linear import HARModel, RidgeModel
from vol_forecast.models.mlp import MLPModel

__all__ = [
    "VolModel",
    "PersistenceBaseline",
    "RollingMeanBaseline",
    "HARModel",
    "RidgeModel",
    "GBRTModel",
    "MLPModel",
    "GARCHModel",
    "EGARCHModel",
    "build_models",
    "MODEL_FACTORIES",
]


def _seed(config: dict) -> int:
    return int(config.get("project", {}).get("random_seed", 0))


def _ridge(config: dict) -> RidgeModel:
    alphas = config.get("models", {}).get("ridge", {}).get("alphas")
    return RidgeModel(alphas=alphas)


def _rolling_mean(config: dict) -> RollingMeanBaseline:
    col = config.get("models", {}).get("rolling_mean", {}).get("source_col", "har_monthly")
    return RollingMeanBaseline(source_col=col)


def _gbrt(config: dict) -> GBRTModel:
    cfg = config.get("models", {}).get("gbrt", {})
    return GBRTModel(grid=cfg.get("grid"), l2=cfg.get("l2_regularization", 0.0), seed=_seed(config))


def _mlp(config: dict) -> MLPModel:
    return MLPModel(params=config.get("models", {}).get("mlp", {}), seed=_seed(config))


MODEL_FACTORIES: dict[str, callable] = {
    "persistence": lambda config: PersistenceBaseline(),
    "rolling_mean": _rolling_mean,
    "har_ols": lambda config: HARModel(),
    "ridge": _ridge,
    "gbrt": _gbrt,
    "mlp": _mlp,
    "garch": lambda config: GARCHModel(seed=_seed(config)),
    "egarch": lambda config: EGARCHModel(seed=_seed(config)),
}

_DEFAULT_ENABLED = [
    "persistence",
    "rolling_mean",
    "har_ols",
    "ridge",
    "gbrt",
    "mlp",
    "garch",
    "egarch",
]


def build_models(config: dict) -> list[tuple[str, VolModel]]:
    """Instantiate the enabled, registered models in config order.

    Names that are enabled but not yet registered (e.g. gbrt/mlp before Phase 7)
    are skipped so the pipeline stays runnable as models come online.
    """
    enabled = config.get("models", {}).get("enabled", _DEFAULT_ENABLED)
    models: list[tuple[str, VolModel]] = []
    for name in enabled:
        factory = MODEL_FACTORIES.get(name)
        if factory is not None:
            models.append((name, factory(config)))
    return models
