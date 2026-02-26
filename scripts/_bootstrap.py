"""Shared bootstrap for the scripts/ CLIs.

Puts the ``src/`` directory on ``sys.path`` so the scripts run from a fresh
checkout without requiring ``pip install -e .`` first. Importing this module
has the side effect of making ``vol_forecast`` importable.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
