"""Market volatility forecasting package.

Leakage-controlled next-day realized-volatility forecasting for U.S. equity and
sector ETFs. Submodules: ``data``, ``targets``, ``features``, ``splits``,
``baselines``, ``models``, ``evaluate``, ``experiment``, ``plots``, ``train``.
"""

from __future__ import annotations

__version__ = "0.1.0"

from vol_forecast.data import load_config

__all__ = ["load_config", "__version__"]
