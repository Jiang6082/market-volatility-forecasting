"""Build the visual report from saved artifacts (self-contained HTML dashboard).

Stage 4 of the pipeline. Consumes the CSVs/figures written by the backtest and
builds reports/dashboard.html.

    python scripts/build_report.py

Note: in Phase 8 this stage is extended with the full evaluation report
(QLIKE/DM tables, calibration and predicted-vs-realized figures) built from
saved predictions. For now it delegates to the existing dashboard builder.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from build_dashboard import main

if __name__ == "__main__":
    main()
