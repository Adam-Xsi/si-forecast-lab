"""Build charts and run the full analysis.

Usage:
    python -m si_forecast_lab.charts

Writes:
    site/index.html                      interactive page for GitHub Pages
    site/assets/compute-growth.png       static chart for the README
    site/assets/growth-by-period.png     static chart for the README
    site/assets/model-comparison.png     static chart for the README
    docs/results.json                    every fitted number, machine readable
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import load
from .fits import (
    bootstrap_band,
    bootstrap_exponential,
    fit_logistic,
    rmse,
)

ROOT = load.ROOT
SITE_DIR = ROOT / "site"
ASSETS_DIR = SITE_DIR / "assets"
RESULTS_FILE = ROOT / "docs" / "results.json"

N_BOOT = 5000
SEED = 0
BREAK_YEAR = 2010.0
HORIZON_YEAR = 2036.0
SNAPSHOT_DATE = "2026-12-29"

COLORS = {
    "point": "#8a94a6",
    "frontier": "#c2410c",
    "fit_recent": "#1d4ed8",
    "fit_early": "#0f766e",
    "logistic": "#7c3aed",
    "band": "rgba(29, 78, 216, 0.13)",
    "grid": "#e5e7eb",
    "text": "#1f2937",
}

LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=COLORS["text"]),
    margin=dict(l=70, r=30, t=60, b=110),
    hoverlabel=dict(bgcolor="white"),
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
)


def year_to_date(year) -> pd.DatetimeIndex:
    """Convert fractional years back to dates for date axes."""
    year = np.atleast_1d(np.asarray(year, dtype=float))
    base = np.floor(year)
    days = np.round((year - base) * 365.25)
    return pd.DatetimeIndex(
        [pd.Timestamp(year=int(b), month=1, day=1) + pd.Timedelta(days=float(d)) for b, d in zip(base, days)]
    )


def _log_axis(fig: go.Figure) -> go.Figure:
    fig.update_yaxes(type="log", gridcolor=COLORS["grid"], title="Training compute (FLOP, log scale)", exponentformat="power")
    fig.update_xaxes(gridcolor=COLORS["grid"])
    return fig


def _hover(df: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [
            df["model"].astype(str),
            df["organization"].fillna("unknown").astype(str),
            df["publication_date"].astype(str),
            df["confidence"].astype(str),
        ],
        axis=1,
    )


HOVER = (
    "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}"
    "<br>%{y:.2e} FLOP<br>Confidence: %{customdata[3]}<extra></extra>"
)


def subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frontier = df[df["frontier_model"]]
    return {
        "notable_all_years": df,
        "notable_before_2010": df[df["year"] < BREAK_YEAR],
        "notable_since_2010": df[df["year"] >= BREAK_YEAR],
        "frontier_since_2010": frontier[frontier["year"] >= BREAK_YEAR],
        "notable_since_2010_excluding_speculative": df[
            (df["year"] >= BREAK_YEAR) & (df["confidence"] != "Speculative")
        ],
    }


def run_analysis(df: pd.DataFrame) -> dict:
    results: dict = {"fits": {}, "logistic": {}}
    for name, s in subsets(df).items():
        fit = bootstrap_exponential(s["year"], s["log10_compute"], n_boot=N_BOOT, seed=SEED)
        results["fits"][name] = fit.to_dict()
        lg = fit_logistic(s["year"], s["log10_compute"])
        d = lg.to_dict()
        d["rmse_exponential"] = rmse(s["log10_compute"], fit.predict_log10(s["year"]))
        results["logistic"][name] = d
    return results


def fig_growth(df: pd.DataFrame, results: dict) -> go.Figure:
    fig = go.Figure()
    for part, name, color, size, opacity in [
        (df[~df["frontier_model"]], "Notable models", COLORS["point"], 6, 0.65),
        (df[df["frontier_model"]], "Frontier models (top 5 by compute at release)", COLORS["frontier"], 8, 0.9),
    ]:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(part["publication_date"]),
                y=part["training_compute_flop"],
                mode="markers",
                name=name,
                marker=dict(color=color, size=size, opacity=opacity),
                customdata=_hover(part),
                hovertemplate=HOVER,
            )
        )

    early = df[df["year"] < BREAK_YEAR]
    recent = df[df["year"] >= BREAK_YEAR]
    grid = np.linspace(recent["year"].min(), recent["year"].max(), 100)
    lo, hi = bootstrap_band(recent["year"], recent["log10_compute"], grid, n_boot=2000, seed=SEED)
    x = year_to_date(grid)
    fig.add_trace(
        go.Scatter(
            x=list(x) + list(x[::-1]),
            y=list(10**hi) + list(10 ** lo[::-1]),
            fill="toself",
            fillcolor=COLORS["band"],
            line=dict(width=0),
            hoverinfo="skip",
            name="95% bootstrap band, since 2010",
        )
    )
    for part, key, color, label in [
        (early, "notable_before_2010", COLORS["fit_early"], "Exponential fit, before 2010"),
        (recent, "notable_since_2010", COLORS["fit_recent"], "Exponential fit, since 2010"),
    ]:
        f = results["fits"][key]
        g = np.linspace(part["year"].min(), part["year"].max(), 100)
        fig.add_trace(
            go.Scatter(
                x=year_to_date(g),
                y=10 ** (f["intercept"] + f["slope_oom_per_year"] * g),
                mode="lines",
                name=f"{label}: doubling every {f['doubling_time_months']:.1f} months",
                line=dict(color=color, width=2.5),
                hovertemplate="%{x|%Y}: %{y:.2e} FLOP<extra>" + label + "</extra>",
            )
        )
    fig.update_layout(title="Training compute of notable AI models, 1950 to 2026", xaxis_title="Publication date", height=580, **LAYOUT)
    return _log_axis(fig)


PERIOD_ROWS = [
    ("Notable models, before 2010", "notable_before_2010", COLORS["fit_early"]),
    ("Notable models, since 2010", "notable_since_2010", COLORS["fit_recent"]),
    ("Frontier models, since 2010", "frontier_since_2010", COLORS["frontier"]),
    ("Notable since 2010, excluding speculative estimates", "notable_since_2010_excluding_speculative", "#475569"),
]


def fig_periods(results: dict) -> go.Figure:
    fig = go.Figure()
    for label, key, color in PERIOD_ROWS:
        f = results["fits"][key]
        m = f["doubling_time_months"]
        lo, hi = f["doubling_time_months_ci"]
        fig.add_trace(
            go.Scatter(
                x=[m],
                y=[label],
                mode="markers+text",
                marker=dict(color=color, size=14),
                error_x=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo], color=color, thickness=2, width=8),
                text=[f"   {m:.1f} ({lo:.1f} to {hi:.1f}), n = {f['n']}"],
                textposition="middle right",
                showlegend=False,
                hovertemplate=f"{label}<br>doubling time {m:.2f} months<br>95% CI {lo:.2f} to {hi:.2f}<extra></extra>",
            )
        )
    layout = dict(LAYOUT)
    layout["margin"] = dict(l=330, r=30, t=60, b=60)
    fig.update_layout(title="Doubling time of training compute by subset, with 95% bootstrap intervals", xaxis_title="Doubling time (months)", height=400, **layout)
    fig.update_xaxes(range=[0, 32], gridcolor=COLORS["grid"])
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_models(df: pd.DataFrame, results: dict) -> go.Figure:
    recent = df[df["year"] >= BREAK_YEAR]
    f = results["fits"]["notable_since_2010"]
    lg = fit_logistic(recent["year"], recent["log10_compute"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(recent["publication_date"]),
            y=recent["training_compute_flop"],
            mode="markers",
            name="Notable models since 2010",
            marker=dict(color=COLORS["point"], size=6, opacity=0.6),
            customdata=_hover(recent),
            hovertemplate=HOVER,
        )
    )
    grid = np.linspace(BREAK_YEAR, HORIZON_YEAR, 260)
    x = year_to_date(grid)
    obs_end = float(recent["year"].max())
    for label, curve, color in [
        ("Exponential fit", f["intercept"] + f["slope_oom_per_year"] * grid, COLORS["fit_recent"]),
        ("Logistic fit (in log space)", lg.predict_log10(grid), COLORS["logistic"]),
    ]:
        inside = grid <= obs_end
        beyond = grid >= obs_end - 0.01
        fig.add_trace(go.Scatter(x=x[inside], y=10 ** curve[inside], mode="lines", name=label, line=dict(color=color, width=2.5)))
        fig.add_trace(
            go.Scatter(
                x=x[beyond],
                y=10 ** curve[beyond],
                mode="lines",
                name=label + ", continued past the data",
                line=dict(color=color, width=2, dash="dash"),
            )
        )
    if lg.ceiling_identified:
        fig.add_hline(
            y=float(10**lg.ceiling_log10),
            line=dict(color=COLORS["logistic"], width=1, dash="dot"),
            annotation_text=f"Logistic ceiling: 1e{lg.ceiling_log10:.1f} FLOP",
            annotation_position="bottom right",
        )
    fig.add_vline(x=year_to_date([obs_end])[0], line=dict(color="#9ca3af", width=1))
    fig.update_layout(
        title="Exponential and logistic fits since 2010, continued to 2036 as trend lines, not predictions",
        xaxis_title="Publication date",
        height=580,
        **LAYOUT,
    )
    return _log_axis(fig)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>si-forecast-lab - training compute trends</title>
<meta name="description" content="Growth trends and doubling times of AI training compute, fitted to Epoch AI data on notable models.">
<meta property="og:type" content="website">
<meta property="og:title" content="si-forecast-lab - training compute trends">
<meta property="og:description" content="Growth trends and doubling times of AI training compute, fitted to Epoch AI data on notable models.">
<meta property="og:url" content="https://adam-xsi.github.io/si-forecast-lab/">
<meta property="og:image" content="https://adam-xsi.github.io/si-forecast-lab/assets/compute-growth.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M2 14C9 14 12 10 14 2' fill='none' stroke='%232563eb' stroke-width='2.5'/%3E%3C/svg%3E">
<style>
  :root {{ color-scheme: light; }}
  body {{ margin: 0; background: #fafafa; color: #1f2937;
         font-family: Inter, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; line-height: 1.55; }}
  main {{ max-width: 1080px; margin: 0 auto; padding: 48px 24px 64px; }}
  h1 {{ font-size: 28px; margin: 0 0 8px; letter-spacing: -0.01em; }}
  h2 {{ font-size: 19px; margin: 48px 0 8px; }}
  p {{ margin: 0 0 12px; max-width: 760px; }}
  .muted {{ color: #6b7280; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 8px; margin-top: 16px; overflow-x: auto; }}
  table {{ border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
  th, td {{ text-align: left; padding: 8px 14px; border-bottom: 1px solid #e5e7eb; }}
  th {{ color: #6b7280; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  a {{ color: #1d4ed8; }}
  footer {{ margin-top: 56px; font-size: 13px; color: #6b7280; }}
  .table-wrap {{ overflow-x: auto; }}
  @media (max-width: 640px) {{
    main {{ padding: 28px 12px 40px; }}
    .card {{ padding: 4px; }}
    .modebar-container {{ display: none; }}
    table {{ font-size: 14px; }}
    thead {{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }}
    tbody tr {{ display: block; padding: 10px 0; border-bottom: 1px solid #e5e7eb; }}
    td {{ display: block; padding: 3px 0; border: 0; font-weight: 600; }}
    td.num {{ display: flex; justify-content: space-between; gap: 12px; font-weight: 400; }}
    td.num::before {{ color: #6b7280; }}
    td:nth-child(2)::before {{ content: "Models"; }}
    td:nth-child(3)::before {{ content: "Growth per year"; }}
    td:nth-child(4)::before {{ content: "Doubling time, months"; }}
    td:nth-child(5)::before {{ content: "95% bootstrap CI"; }}
    td:nth-child(6)::before {{ content: "R squared"; }}
  }}
</style>
</head>
<body>
<main>
  <h1>Training compute trends of notable AI models</h1>
  <p class="muted">si-forecast-lab. Data: Epoch AI, "Data on AI models", notable models, snapshot of {snapshot_date}.</p>
  <p>Each point is one notable AI model with a training compute estimate. Lines are fitted trends in the historical data. They describe past growth and are not predictions of AI capabilities.</p>

  <h2>Compute over time</h2>
  <div class="card">{growth}</div>

  <h2>Doubling times by subset</h2>
  <div class="card">{periods}</div>
  <div class="table-wrap">
  <table>
    <thead><tr><th>Subset</th><th>Models</th><th>Growth per year</th><th>Doubling time, months</th><th>95% bootstrap CI</th><th>R squared</th></tr></thead>
    <tbody>
{rows}
    </tbody>
  </table>
  </div>

  <h2>Exponential and logistic fits</h2>
  <p>{logistic_note}</p>
  <div class="card">{models}</div>

  <footer>
    Data: <a href="https://epoch.ai/data/ai-models">Epoch AI, Data on AI models</a>, licensed under
    <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Code:
    <a href="https://github.com/Adam-Xsi/si-forecast-lab">Adam-Xsi/si-forecast-lab</a>, MIT license.
    Study log: <a href="https://github.com/Adam-Xsi/learning-in-public">learning-in-public</a>.
  </footer>
</main>
<script>{responsive}</script>
</body>
</html>
"""

RESPONSIVE_JS = r"""
// Narrow screens: wrap titles and legend entries, and move long category labels above their rows.
(function () {
  var ids = ["chart-growth", "chart-periods", "chart-models"];
  var saved = {}, mode = null;
  function wrap(text, n) {
    var out = [], line = "";
    text.split(" ").forEach(function (w) {
      if (line && (line + " " + w).length > n) { out.push(line); line = w; } else { line = line ? line + " " + w : w; }
    });
    out.push(line);
    return out.join("<br>");
  }
  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function apply() {
    var width = document.querySelector(".card").clientWidth;
    var next = width < 760 ? "narrow" : "wide";
    if (next === mode) return;
    var first = mode === null;
    mode = next;
    ids.forEach(function (id) {
      var gd = document.getElementById(id);
      if (!saved[id]) saved[id] = { data: gd.data.slice(), layout: Object.assign(clone(gd.layout), { height: gd._fullLayout.height }) };
      if (first && next === "wide") return;
      var data = saved[id].data.map(function (t) { return Object.assign({}, t); });
      var layout = clone(saved[id].layout);
      if (next === "narrow") {
        var chars = Math.max(24, Math.floor((width - 30) / 8.5));
        layout.title = { text: wrap(layout.title.text, chars), font: { size: 15 }, x: 0.03, xanchor: "left", y: 0.98, yref: "container", yanchor: "top" };
        layout.font = Object.assign({}, layout.font, { size: 12 });
        layout.dragmode = false;
        var lines = layout.title.text.split("<br>").length;
        var top = 24 + lines * 20;
        if (id === "chart-periods") {
          layout.margin = { l: 16, r: 16, t: top, b: 56, autoexpand: false };
          layout.height = 460;
          layout.annotations = data.map(function (t) {
            return { xref: "paper", x: 0, xanchor: "left", yref: "y", y: t.y[0], yshift: 12, yanchor: "bottom", showarrow: false, align: "left",
                     text: "<b>" + wrap(t.y[0], chars + 8) + "</b><br>" + t.text[0].trim(), font: { size: 12 } };
          });
          data.forEach(function (t) { t.mode = "markers"; });
          layout.yaxis = Object.assign({}, layout.yaxis, { showticklabels: false, automargin: false, autorange: false, range: [data.length - 0.7, -0.8] });
          layout.xaxis = Object.assign({}, layout.xaxis, { fixedrange: true });
          layout.yaxis.fixedrange = true;
        } else {
          data.forEach(function (t) { if (t.name) t.name = wrap(t.name, chars); });
          var rows = data.reduce(function (n, t) { return n + (t.name ? t.name.split("<br>").length * 15 + 8 : 0); }, 0);
          var plot = 340;
          layout.margin = { l: 62, r: 14, t: top, b: 70 + rows, autoexpand: false };
          layout.height = top + plot + 70 + rows;
          layout.legend = { orientation: "v", yanchor: "top", y: -56 / plot, xanchor: "left", x: -0.2, font: { size: 11 } };
          layout.xaxis = Object.assign({}, layout.xaxis, { fixedrange: true });
          layout.yaxis = Object.assign({}, layout.yaxis, { fixedrange: true });
        }
      }
      gd.parentNode.style.height = layout.height + "px";
      gd.style.height = layout.height + "px";
      Plotly.react(gd, data, layout);
    });
  }
  function ready() { return window.Plotly && ids.every(function (id) { var g = document.getElementById(id); return g && g._fullLayout; }); }
  (function wait() {
    if (!ready()) { setTimeout(wait, 50); return; }
    apply();
    window.addEventListener("resize", apply);
  })();
})();
"""

SUBSET_LABELS = {
    "notable_all_years": "Notable models, all years",
    "notable_before_2010": "Notable models, before 2010",
    "notable_since_2010": "Notable models, since 2010",
    "frontier_since_2010": "Frontier models, since 2010",
    "notable_since_2010_excluding_speculative": "Notable models since 2010, excluding speculative estimates",
}


def _table_rows(results: dict) -> str:
    out = []
    for key, label in SUBSET_LABELS.items():
        f = results["fits"][key]
        lo, hi = f["doubling_time_months_ci"]
        out.append(
            f'      <tr><td>{html.escape(label)}</td><td class="num">{f["n"]}</td>'
            f'<td class="num">{f["growth_factor_per_year"]:.2f}x</td>'
            f'<td class="num">{f["doubling_time_months"]:.1f}</td>'
            f'<td class="num">{lo:.1f} to {hi:.1f}</td>'
            f'<td class="num">{f["r_squared"]:.2f}</td></tr>'
        )
    return "\n".join(out)


def _logistic_note(results: dict) -> str:
    lg = results["logistic"]["notable_since_2010"]
    full = results["logistic"]["notable_all_years"]
    parts = []
    if lg["ceiling_identified"]:
        parts.append(
            f"For notable models since 2010, the logistic fit bends toward a ceiling near "
            f"1e{lg['ceiling_log10']:.1f} FLOP. Its residual error is {lg['rmse']:.2f} orders of magnitude, "
            f"compared with {lg['rmse_exponential']:.2f} for the exponential fit."
        )
    else:
        parts.append("For notable models since 2010, the logistic fit does not identify a ceiling.")
    if not full["ceiling_identified"]:
        parts.append(
            "Over all years since 1950, the logistic fit does not identify a ceiling: its midpoint lies far "
            "in the future, so the curve is still in its accelerating part."
        )
    parts.append("A fitted ceiling is a property of the curve, not evidence of a physical or economic limit.")
    return html.escape(" ".join(parts))


def build_site(df: pd.DataFrame, results: dict) -> None:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    figs = {
        "growth": fig_growth(df, results),
        "periods": fig_periods(results),
        "models": fig_models(df, results),
    }
    config = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    divs = {}
    for i, (k, fig) in enumerate(figs.items()):
        divs[k] = fig.to_html(full_html=False, include_plotlyjs=True if i == 0 else False, config=config, div_id=f"chart-{k}")
    page = PAGE.format(snapshot_date="29 December 2026", rows=_table_rows(results), logistic_note=_logistic_note(results), responsive=RESPONSIVE_JS, **divs)
    (SITE_DIR / "index.html").write_text(page, encoding="utf-8")
    (SITE_DIR / ".nojekyll").write_text("")
    pngs = {"growth": "compute-growth.png", "periods": "growth-by-period.png", "models": "model-comparison.png"}
    for k, fname in pngs.items():
        figs[k].write_image(ASSETS_DIR / fname, width=1200, height=figs[k].layout.height, scale=2)


def main() -> None:
    df, summary = load.build()
    results = run_analysis(df)
    results["dataset"] = summary
    results["snapshot_date"] = SNAPSHOT_DATE
    results["bootstrap"] = {"n_boot": N_BOOT, "seed": SEED, "ci_level": 0.95}
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=float) + "\n")
    build_site(df, results)
    for key, f in results["fits"].items():
        lo, hi = f["doubling_time_months_ci"]
        print(
            f"{key:42s} n={f['n']:4d}  {f['growth_factor_per_year']:.2f}x/yr  "
            f"doubling {f['doubling_time_months']:.2f} months (95% CI {lo:.2f} to {hi:.2f})  R2={f['r_squared']:.3f}"
        )
    for key, lg in results["logistic"].items():
        print(
            f"logistic {key:33s} ceiling 1e{lg['ceiling_log10']:.2f}  midpoint {lg['midpoint_year']:.1f}  "
            f"identified={lg['ceiling_identified']}  rmse {lg['rmse']:.3f} vs exp {lg['rmse_exponential']:.3f}"
        )
    print("wrote site/index.html, site/assets/*.png, docs/results.json")


if __name__ == "__main__":
    main()
