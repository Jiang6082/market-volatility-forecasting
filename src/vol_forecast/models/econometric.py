"""Econometric benchmarks: GARCH(1,1) and EGARCH(1,1) on daily returns.

These are classic conditional-variance models. Parameters are estimated per
ticker on the pre-test window (train + validation) only; forecasts for the test
window are genuine one-step-ahead conditional variances produced by ``arch``'s
``last_obs`` / ``forecast`` machinery (fixed params, filtered with realized
returns) — leakage-safe by construction.

Returns are scaled by 100 for numerical stability during estimation and the
resulting variance is scaled back by 1e4 to match the return-variance units of
the Garman-Klass target. ``arch`` is imported lazily (optional dependency).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from vol_forecast.models.base import VolModel, prediction_bounds

_RETURN_COL = "log_return_1"
_SCALE = 100.0


def _require_arch():
    try:
        from arch import arch_model
    except ImportError as exc:  # pragma: no cover - only without arch
        raise ImportError(
            "GARCH/EGARCH models require the 'arch' package. Install with: "
            "pip install -e '.[econometric]'"
        ) from exc
    return arch_model


class _ArchModel(VolModel):
    vol = "GARCH"

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.run_info: dict = {}

    def fit(self, train, validation, features, target_col, config):
        self._config = config
        pretest = pd.concat([train, validation]).sort_index()
        self._pretest: dict[str, pd.Series] = {}
        for tk, g in pretest.groupby(level="Ticker"):
            self._pretest[tk] = g.droplevel("Ticker").sort_index()[_RETURN_COL] * _SCALE
        self._lo, self._hi = prediction_bounds(train[target_col], config)
        # Fallback level: pre-test sample variance (return units) per ticker.
        self._fallback = {
            tk: float(np.nanvar(r.to_numpy() / _SCALE)) for tk, r in self._pretest.items()
        }
        self.run_info = {"vol": self.vol, "seed": self.seed, "n_tickers": len(self._pretest)}
        return self

    def _forecast_ticker(self, arch_model, pre: pd.Series, test_r: pd.Series) -> pd.Series:
        full = pd.concat([pre, test_r])
        full = full[~full.index.duplicated(keep="first")].sort_index()
        first_test = test_r.index[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(full, mean="Zero", vol=self.vol, p=1, q=1, dist="normal", rescale=False)
            res = am.fit(disp="off", last_obs=first_test)
            fc = res.forecast(horizon=1, start=first_test, reindex=False)
        var = fc.variance.iloc[:, 0] / (_SCALE**2)  # back to return-variance units
        return var.reindex(test_r.index)

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        arch_model = _require_arch()
        out = pd.Series(index=df.index, dtype=float)
        for tk, g in df.groupby(level="Ticker"):
            gg = g.droplevel("Ticker").sort_index()
            test_r = gg[_RETURN_COL] * _SCALE
            pre = self._pretest.get(tk)
            fallback = self._fallback.get(tk, self._lo)
            if pre is None or len(pre) < 100 or len(test_r) == 0:
                values = np.full(len(gg), fallback)
            else:
                try:
                    var = self._forecast_ticker(arch_model, pre, test_r)
                    values = var.to_numpy()
                    values = np.where(np.isfinite(values), values, fallback)
                except Exception:  # noqa: BLE001 - estimation can fail; fall back safely
                    values = np.full(len(gg), fallback)
            out.loc[[(d, tk) for d in gg.index]] = values
        return np.clip(out.to_numpy(dtype=float), self._lo, self._hi)


class GARCHModel(_ArchModel):
    name = "garch"
    vol = "GARCH"


class EGARCHModel(_ArchModel):
    name = "egarch"
    vol = "EGARCH"
