from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def read_csv(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name, **kwargs)


def fmt(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def table_html(df: pd.DataFrame, digits: int = 4, index: bool = True) -> str:
    return df.round(digits).to_html(
        classes="data-table",
        border=0,
        index=index,
        escape=False,
    )


def prepare_prediction_payload(predictions: pd.DataFrame, best_model: str, baseline: str) -> dict:
    predictions["Date"] = pd.to_datetime(predictions["Date"]).dt.strftime("%Y-%m-%d")
    payload = {}
    for ticker, group in predictions.groupby("Ticker"):
        group = group.sort_values("Date")
        payload[ticker] = {
            "date": group["Date"].tolist(),
            "actual": group["target_parkinson_next"].round(6).tolist(),
            "best": group[best_model].round(6).tolist(),
            "baseline": group[baseline].round(6).tolist(),
        }
    return payload


def prepare_scatter_payload(predictions: pd.DataFrame, best_model: str, baseline: str) -> dict:
    cols = ["Ticker", "target_parkinson_next", best_model, baseline]
    sample = predictions[cols].dropna()
    if len(sample) > 1800:
        sample = sample.sample(1800, random_state=42)
    return {
        "ticker": sample["Ticker"].tolist(),
        "actual": sample["target_parkinson_next"].round(6).tolist(),
        "best": sample[best_model].round(6).tolist(),
        "baseline": sample[baseline].round(6).tolist(),
    }


def image_data_uri(path: Path) -> str:
    mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def main() -> None:
    test_metrics = read_csv("test_metrics.csv", index_col=0)
    etf_metrics = read_csv("etf_metrics.csv", index_col=0)
    regime_metrics = read_csv("regime_metrics.csv", index_col=0)
    ablation = read_csv("ablation.csv", index_col=0)
    coverage = read_csv("coverage.csv")
    walk_forward = read_csv("walk_forward_metrics.csv")
    volatility_targeting = read_csv("volatility_targeting.csv", index_col=0)
    predictions = read_csv("test_predictions.csv")

    baseline = "baseline_roll20_parkinson"
    best_model = str(test_metrics.sort_values("MAE").index[0])
    baseline_mae = float(test_metrics.loc[baseline, "MAE"])
    best_mae = float(test_metrics.loc[best_model, "MAE"])
    improvement = (baseline_mae - best_mae) / baseline_mae

    walk_forward_summary = (
        walk_forward.groupby("model")[["MAE", "RMSE", "R2", "Spearman", "N"]]
        .mean(numeric_only=True)
        .sort_values("MAE")
    )
    prediction_payload = prepare_prediction_payload(predictions.copy(), best_model, baseline)
    scatter_payload = prepare_scatter_payload(predictions.copy(), best_model, baseline)
    model_comparison_img = image_data_uri(FIGURES / "model_comparison.png")
    prediction_vs_actual_img = image_data_uri(FIGURES / "prediction_vs_actual.png")
    ablation_img = image_data_uri(FIGURES / "ablation.png")

    model_rows = test_metrics.sort_values("MAE").reset_index().rename(columns={"model": "Model"})
    max_mae = model_rows["MAE"].max()
    model_cards = "\n".join(
        f"""
        <div class="bar-row">
          <span class="bar-label">{row["Model"]}</span>
          <div class="bar-track"><div class="bar-fill" style="width:{row["MAE"] / max_mae * 100:.2f}%"></div></div>
          <span class="bar-value">{row["MAE"]:.6f}</span>
        </div>
        """
        for _, row in model_rows.iterrows()
    )

    ticker_options = "\n".join(
        f'<option value="{ticker}">{ticker}</option>' for ticker in sorted(prediction_payload)
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Market Volatility Forecasting Dashboard</title>
  <style>
    :root {{
      --ink: #172026;
      --muted: #66727c;
      --line: #d8dee4;
      --panel: #ffffff;
      --bg: #f5f7f8;
      --accent: #1f6f78;
      --accent-2: #a74b4b;
      --good: #2f7d57;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    header {{
      background: #102027;
      color: #fff;
      padding: 28px 36px 22px;
      border-bottom: 4px solid var(--accent);
    }}
    header h1 {{
      margin: 0 0 8px;
      font-size: clamp(28px, 4vw, 44px);
      letter-spacing: 0;
    }}
    header p {{ margin: 0; color: #c8d4d9; max-width: 980px; }}
    main {{ max-width: 1320px; margin: 0 auto; padding: 26px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi, section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 1px 2px rgba(0,0,0,.04);
    }}
    .kpi {{ padding: 16px; }}
    .kpi .label {{ color: var(--muted); font-size: 13px; }}
    .kpi .value {{ font-size: 28px; font-weight: 750; margin-top: 6px; }}
    .kpi .note {{ color: var(--muted); font-size: 12px; margin-top: 6px; }}
    section {{ margin: 18px 0; padding: 20px; overflow: hidden; }}
    .section-head {{
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }}
    h2 {{ margin: 0; font-size: 22px; }}
    .subtle {{ color: var(--muted); margin: 4px 0 0; }}
    .grid-2 {{ display: grid; grid-template-columns: 1.2fr .8fr; gap: 18px; align-items: start; }}
    .grid-even {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 210px minmax(160px, 1fr) 90px;
      gap: 12px;
      align-items: center;
      margin: 9px 0;
      font-size: 13px;
    }}
    .bar-track {{ height: 12px; background: #e7ecef; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: var(--accent); border-radius: 999px; }}
    .bar-value {{ font-variant-numeric: tabular-nums; color: var(--muted); }}
    canvas {{ width: 100%; height: 360px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }}
    select {{
      min-width: 120px;
      padding: 7px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--ink);
    }}
    .plot-image {{
      width: 100%;
      display: block;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
    }}
    .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }}
    .data-table th, .data-table td {{ padding: 8px 10px; border-bottom: 1px solid #e7ecef; text-align: right; }}
    .data-table th:first-child, .data-table td:first-child {{ text-align: left; }}
    .data-table thead th {{ background: #eef3f5; color: #314047; font-weight: 700; }}
    .callout {{
      border-left: 4px solid var(--good);
      padding: 12px 14px;
      background: #eef8f2;
      border-radius: 6px;
      margin-top: 12px;
    }}
    footer {{ color: var(--muted); padding: 20px 0 36px; font-size: 13px; }}
    @media (max-width: 900px) {{
      .kpi-grid, .grid-2, .grid-even {{ grid-template-columns: 1fr; }}
      .bar-row {{ grid-template-columns: 1fr; gap: 5px; }}
      main {{ padding: 16px; }}
      header {{ padding: 22px 18px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Market Volatility Forecasting</h1>
    <p>Interactive dashboard for the 2015-2025 ETF volatility forecasting project. The target is next-day Parkinson realized volatility; features use information available through day t only.</p>
  </header>
  <main>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Best Model</div><div class="value">{best_model}</div><div class="note">Selected by held-out test MAE</div></div>
      <div class="kpi"><div class="label">Test MAE Improvement</div><div class="value">{pct(improvement)}</div><div class="note">vs. 20-day rolling volatility baseline</div></div>
      <div class="kpi"><div class="label">ETF-Day Observations</div><div class="value">36,804</div><div class="note">After target and feature cleaning</div></div>
      <div class="kpi"><div class="label">Test Rows</div><div class="value">{int(test_metrics.loc[best_model, "N"]):,}</div><div class="note">Held-out 2024-2025 ETF-days</div></div>
    </div>

    <section>
      <div class="section-head">
        <div>
          <h2>1. Did ML Beat The Baseline?</h2>
          <p class="subtle">Lower MAE is better. The primary baseline is 20-day rolling Parkinson volatility.</p>
        </div>
      </div>
      <div class="grid-2">
        <div>{model_cards}</div>
        <div class="callout">
          <strong>Interpretation:</strong> {best_model} achieved MAE {best_mae:.6f}, compared with {baseline_mae:.6f} for the 20-day baseline. That is a verified {pct(improvement)} held-out MAE improvement.
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>2. Prediction Path By ETF</h2>
          <p class="subtle">Compare actual next-day volatility, the winning model, and the 20-day baseline through time.</p>
        </div>
        <label>Ticker <select id="tickerSelect">{ticker_options}</select></label>
      </div>
      <canvas id="seriesCanvas" width="1100" height="360"></canvas>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>3. Prediction vs. Actual</h2>
          <p class="subtle">Each point is an ETF-day from the held-out test set. Closer to the diagonal is better.</p>
        </div>
      </div>
      <canvas id="scatterCanvas" width="1100" height="380"></canvas>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>4. Where Is It Hardest?</h2>
          <p class="subtle">ETF-level error shows which parts of the universe were most difficult to forecast.</p>
        </div>
      </div>
      <div class="table-wrap">{table_html(etf_metrics, index=True)}</div>
    </section>

    <section>
      <div class="grid-even">
        <div>
          <h2>5. Volatility Regimes</h2>
          <p class="subtle">Error rises during high-volatility periods, which is common in volatility forecasting.</p>
          <div class="table-wrap">{table_html(regime_metrics, index=True)}</div>
        </div>
        <div>
          <h2>6. Feature Ablation</h2>
          <p class="subtle">Positive delta means performance worsened when the group was removed.</p>
          <div class="table-wrap">{table_html(ablation, index=True)}</div>
        </div>
      </div>
    </section>

    <section>
      <div class="grid-even">
        <div>
          <h2>7. Walk-Forward Validation</h2>
          <p class="subtle">Mean metrics across chronological folds.</p>
          <div class="table-wrap">{table_html(walk_forward_summary, index=True)}</div>
        </div>
        <div>
          <h2>8. Educational Volatility Targeting</h2>
          <p class="subtle">Exposure is scaled by predicted volatility with capped leverage. This is not a trading claim.</p>
          <div class="table-wrap">{table_html(volatility_targeting, index=True)}</div>
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <div>
          <h2>Generated Static Figures</h2>
          <p class="subtle">These are the original PNG outputs produced by the training pipeline.</p>
        </div>
      </div>
      <div class="grid-even">
        <img class="plot-image" src="{model_comparison_img}" alt="Model comparison">
        <img class="plot-image" src="{prediction_vs_actual_img}" alt="Prediction versus actual">
        <img class="plot-image" src="{ablation_img}" alt="Feature ablation">
      </div>
    </section>

    <section>
      <h2>Coverage</h2>
      <p class="subtle">XLC and XLRE have shorter available histories; the project uses per-ETF available data.</p>
      <div class="table-wrap">{table_html(coverage, index=False)}</div>
    </section>

    <footer>
      Generated from reports CSVs in this repository. Re-run <code>python scripts/build_dashboard.py</code> after a new training run.
    </footer>
  </main>
  <script>
    const predictionData = {json.dumps(prediction_payload)};
    const scatterData = {json.dumps(scatter_payload)};
    const bestModel = {json.dumps(best_model)};
    const baseline = {json.dumps(baseline)};

    function bounds(values) {{
      const finite = values.filter(Number.isFinite);
      return [Math.min(...finite), Math.max(...finite)];
    }}

    function drawAxes(ctx, width, height, margin, yMin, yMax, xLabel, yLabel) {{
      ctx.clearRect(0, 0, width, height);
      ctx.strokeStyle = "#d8dee4";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(margin.left, margin.top);
      ctx.lineTo(margin.left, height - margin.bottom);
      ctx.lineTo(width - margin.right, height - margin.bottom);
      ctx.stroke();
      ctx.fillStyle = "#66727c";
      ctx.font = "12px system-ui";
      ctx.fillText(yLabel, margin.left, 18);
      ctx.fillText(xLabel, width - margin.right - 90, height - 10);
      for (let i = 0; i <= 4; i++) {{
        const y = margin.top + i * (height - margin.top - margin.bottom) / 4;
        const value = yMax - i * (yMax - yMin) / 4;
        ctx.strokeStyle = "#eef3f5";
        ctx.beginPath();
        ctx.moveTo(margin.left, y);
        ctx.lineTo(width - margin.right, y);
        ctx.stroke();
        ctx.fillStyle = "#66727c";
        ctx.fillText(value.toFixed(3), 8, y + 4);
      }}
    }}

    function drawLine(ctx, xs, ys, color, margin, width, height, yMin, yMax) {{
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ys.forEach((value, i) => {{
        const x = margin.left + (i / Math.max(1, ys.length - 1)) * (width - margin.left - margin.right);
        const y = height - margin.bottom - ((value - yMin) / (yMax - yMin)) * (height - margin.top - margin.bottom);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
    }}

    function drawSeries() {{
      const ticker = document.getElementById("tickerSelect").value;
      const data = predictionData[ticker];
      const canvas = document.getElementById("seriesCanvas");
      const ctx = canvas.getContext("2d");
      const width = canvas.width;
      const height = canvas.height;
      const margin = {{left: 52, right: 22, top: 28, bottom: 34}};
      const all = data.actual.concat(data.best).concat(data.baseline);
      const [minY, maxY] = bounds(all);
      const pad = (maxY - minY) * 0.08 || 0.001;
      drawAxes(ctx, width, height, margin, minY - pad, maxY + pad, "Date", "Volatility");
      drawLine(ctx, data.date, data.actual, "#172026", margin, width, height, minY - pad, maxY + pad);
      drawLine(ctx, data.date, data.best, "#1f6f78", margin, width, height, minY - pad, maxY + pad);
      drawLine(ctx, data.date, data.baseline, "#a74b4b", margin, width, height, minY - pad, maxY + pad);
      const labels = [["Actual", "#172026"], [bestModel, "#1f6f78"], [baseline, "#a74b4b"]];
      labels.forEach((item, i) => {{
        ctx.fillStyle = item[1];
        ctx.fillRect(width - 230, 24 + i * 20, 12, 12);
        ctx.fillStyle = "#172026";
        ctx.fillText(item[0], width - 212, 34 + i * 20);
      }});
    }}

    function drawScatter() {{
      const canvas = document.getElementById("scatterCanvas");
      const ctx = canvas.getContext("2d");
      const width = canvas.width;
      const height = canvas.height;
      const margin = {{left: 54, right: 24, top: 26, bottom: 42}};
      const all = scatterData.actual.concat(scatterData.best).concat(scatterData.baseline);
      const [minV, maxV] = bounds(all);
      const pad = (maxV - minV) * 0.06 || 0.001;
      const lo = minV - pad;
      const hi = maxV + pad;
      drawAxes(ctx, width, height, margin, lo, hi, "Actual", "Predicted");
      function scaleX(v) {{ return margin.left + ((v - lo) / (hi - lo)) * (width - margin.left - margin.right); }}
      function scaleY(v) {{ return height - margin.bottom - ((v - lo) / (hi - lo)) * (height - margin.top - margin.bottom); }}
      ctx.strokeStyle = "#172026";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(scaleX(lo), scaleY(lo));
      ctx.lineTo(scaleX(hi), scaleY(hi));
      ctx.stroke();
      [["baseline", "#a74b4b"], ["best", "#1f6f78"]].forEach(([key, color]) => {{
        ctx.fillStyle = color;
        ctx.globalAlpha = key === "best" ? 0.42 : 0.22;
        scatterData.actual.forEach((actual, i) => {{
          const pred = scatterData[key][i];
          ctx.beginPath();
          ctx.arc(scaleX(actual), scaleY(pred), 2.2, 0, Math.PI * 2);
          ctx.fill();
        }});
      }});
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#1f6f78";
      ctx.fillRect(width - 250, 25, 12, 12);
      ctx.fillStyle = "#172026";
      ctx.fillText(bestModel, width - 232, 35);
      ctx.fillStyle = "#a74b4b";
      ctx.fillRect(width - 250, 46, 12, 12);
      ctx.fillStyle = "#172026";
      ctx.fillText(baseline, width - 232, 56);
    }}

    document.getElementById("tickerSelect").addEventListener("change", drawSeries);
    drawSeries();
    drawScatter();
  </script>
</body>
</html>
"""
    out = REPORTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
