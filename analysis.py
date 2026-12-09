"""Demo module for the practical project (Python + NumPy + Pandas + Matplotlib).

Split from analytics.py on purpose, so the instructor can see the two roles:
* analytics.py -> the report module: Monte-Carlo, Pandas frames, 4 Matplotlib
  charts, build_report() / build_zip() for a real analysed device.
* analysis.py (this file) -> the demo module: loads data/sample_history.csv
  with Pandas, analyses it with NumPy (stats, polyfit slopes, threshold
  crossing) and draws 2 Matplotlib charts — no upload, no server scan.

* NumPy    -> mean/median/std/min/max, percentiles, months-until-threshold
              (interpolation), battery-decay slope (np.polyfit).
* Pandas   -> pd.read_csv("data/sample_history.csv"), DataFrames, .describe(),
              groupby(status), DataFrame.to_csv() for the CSV export.
* Matplotlib (Agg) -> two professional PNG charts, returned as base64.

If any of the three libraries is missing, AVAILABLE is False and every
public function degrades gracefully instead of breaking the FastAPI app.
"""
import base64
import io
import os

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    AVAILABLE = True
except Exception:  # pragma: no cover - safe fallback
    np = pd = plt = None
    AVAILABLE = False

# Palette shared with index.html (professional, no neon)
BLUE = "#2563EB"
TEAL = "#0D9488"
GREEN = "#059669"
AMBER = "#D97706"
RED = "#DC2626"
TEXT = "#E5E7EB"
MUTED = "#94A3B8"
SURFACE = "#111827"
GRID = "#334155"
THRESHOLD = 40.0


def _r(x, nd=2):
    """Round a float (or None) safely for JSON."""
    return None if x is None else round(float(x), nd)


def _np_stats(values):
    """NumPy summary: mean / median / std / min / max / p10 / p90."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {}
    return {
        "count": int(arr.size),
        "mean": _r(np.mean(arr)),
        "median": _r(np.median(arr)),
        "std": _r(np.std(arr)),
        "min": _r(np.min(arr)),
        "max": _r(np.max(arr)),
        "p10": _r(np.percentile(arr, 10)),
        "p90": _r(np.percentile(arr, 90)),
    }


def months_until_threshold(months, values, threshold=THRESHOLD):
    """First crossing of `threshold`, linearly interpolated (NumPy).

    Returns None when the forecast never drops below the threshold.
    """
    m = np.asarray(months, dtype=float)
    v = np.asarray(values, dtype=float)
    below = np.where(v < threshold)[0]
    if below.size == 0:
        return None
    i = int(below[0])
    if i == 0:
        return 0.0
    # Linear interpolation between (m[i-1], v[i-1]) and (m[i], v[i]).
    x0, x1 = m[i - 1], m[i]
    y0, y1 = v[i - 1], v[i]
    if y1 == y0:
        return _r(x1)
    return _r(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0))


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight",
                facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=11)
    ax.tick_params(colors=MUTED, labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.7)
    ax.set_facecolor(SURFACE)
    ax.legend(facecolor=SURFACE, edgecolor=GRID, labelcolor=TEXT,
              fontsize=10, loc="best")


def chart_degradation(months, overall, battery=None, ssd=None):
    """Line chart: 60-month degradation vs the 40-point replacement line."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.patch.set_facecolor(SURFACE)
    m = np.asarray(months, dtype=float)
    ax.plot(m, np.asarray(overall, dtype=float), color=BLUE, lw=2.6,
            label="Longevity Index (overall)")
    if battery is not None:
        ax.plot(m, np.asarray(battery, dtype=float), color=TEAL, lw=2,
                label="Battery health %")
    if ssd is not None:
        ax.plot(m, np.asarray(ssd, dtype=float), color=GREEN, lw=2,
                label="Storage remaining %")
    ax.axhline(THRESHOLD, color=RED, lw=1.8, ls="--",
               label="Replacement threshold (40)")
    ax.set_xlim(0, max(m) if len(m) else 60)
    ax.set_ylim(0, 105)
    _style_axes(ax, "Degradation Forecast — 60 Months",
                "Months from now", "Score / Health")
    return _fig_to_b64(fig)


def chart_components(cards):
    """Horizontal bar chart of component health (0-100), coloured by status."""
    names = [c.get("title", c.get("key", "?")) for c in cards]
    scores = [float(c.get("score", 0)) for c in cards]
    colours = [GREEN if c.get("status") == "ok" else
               AMBER if c.get("status") == "warn" else RED for c in cards]
    order = np.argsort(scores)  # weakest at the bottom -> top in plot
    names = [names[i] for i in order]
    scores = [scores[i] for i in order]
    colours = [colours[i] for i in order]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor(SURFACE)
    ax.barh(names, scores, color=colours, height=0.55, edgecolor="none")
    for i, v in enumerate(scores):
        ax.text(v + 1.5, i, f"{v:.1f}", color=TEXT, va="center", fontsize=10)
    ax.axvline(THRESHOLD, color=RED, lw=1.8, ls="--",
               label="Replacement threshold (40)")
    ax.set_xlim(0, 112)
    _style_axes(ax, "Component Health (0-100)", "Score", "Component")
    return _fig_to_b64(fig)


# ── Demo: sample monthly history (Pandas read_csv + NumPy + Matplotlib) ──
def demo_analysis(base_dir):
    """Load data/sample_history.csv and analyse it.

    Returns a full result-shaped dict (score/cards/risks/curve/actions/
    notes/evidence + analysis + charts) so the same frontend render()
    can display it with no upload.
    """
    if not AVAILABLE:
        return {"demo": True, "analysis": {"available": False, "stats": {},
                                           "tables": {}},
                "charts": {}, "notes": ["NumPy/Pandas/Matplotlib غير متاحة."]}
    path = os.path.join(base_dir, "data", "sample_history.csv")
    df = pd.read_csv(path)  # Pandas: load the monthly history
    months = df["month"].to_numpy(dtype=float)
    overall = df["overall_score"].to_numpy(dtype=float)
    battery = df["battery_health"].to_numpy(dtype=float)
    ssd = df["ssd_health"].to_numpy(dtype=float)

    # NumPy: per-column stats, trend slopes (polyfit), threshold crossing
    stats = {
        "overall": _np_stats(overall),
        "battery": _np_stats(battery),
        "ssd": _np_stats(ssd),
        "thermal": _np_stats(df["thermal_score"].to_numpy(dtype=float)),
        "overall_slope_per_month": _r(np.polyfit(months, overall, 1)[0], 3),
        "battery_slope_per_month": _r(np.polyfit(months, battery, 1)[0], 3),
        "months_until_threshold": months_until_threshold(
            np.arange(0, 61), np.concatenate([
                overall, np.maximum(
                    overall[-1] + np.polyfit(months, overall, 1)[0] *
                    np.arange(1, 61 - len(months) + 1), 0)])),
        "rows": int(len(df)),
    }
    last = df.iloc[-1]
    cards = [
        {"key": "battery", "title": "البطارية",
         "value": f"{last['battery_health']:.1f}% صحة",
         "score": float(last["battery_health"]), "status": "ok"
         if last["battery_health"] >= 70 else "warn",
         "note": "من السجل الشهري التجريبي"},
        {"key": "ssd", "title": "التخزين",
         "value": f"{last['ssd_health']:.1f}% صحة",
         "score": float(last["ssd_health"]), "status": "ok",
         "note": "من السجل الشهري التجريبي"},
        {"key": "thermal", "title": "الحرارة",
         "value": f"{last['thermal_score']:.1f}/100",
         "score": float(last["thermal_score"]), "status": "ok",
         "note": "من السجل الشهري التجريبي"},
        {"key": "overall", "title": "الصحة العامة",
         "value": f"{last['overall_score']:.1f}/100",
         "score": float(last["overall_score"]), "status": "ok",
         "note": "من السجل الشهري التجريبي"},
    ]
    # Extend the 24-month history to a 60-month forecast with the fitted slope
    slope = float(np.polyfit(months, overall, 1)[0])
    future = np.maximum(overall[-1] + slope * np.arange(1, 38), 0)
    curve = {"months": list(range(61)),
             "overall": [round(float(v), 1) for v in
                         np.concatenate([overall, future])],
             "battery": [round(float(v), 1) for v in
                         np.concatenate([battery, np.maximum(
                             battery[-1] + float(
                                 np.polyfit(months, battery, 1)[0]) *
                             np.arange(1, 38), 0)])],
             "ssd": [round(float(v), 1) for v in
                     np.concatenate([ssd, np.maximum(
                         ssd[-1] + float(
                             np.polyfit(months, ssd, 1)[0]) *
                         np.arange(1, 38), 0)])],
             "threshold": 40}
    result = {
        "demo": True,
        "score": round(float(last["overall_score"]), 1),
        "status": "ok",
        # Threshold is not reached within 60 months for this sample:
        # report ">60 months" honestly as 60.0 rather than 0/None.
        "remaining_months": (stats["months_until_threshold"]
                             if stats["months_until_threshold"] is not None
                             else 60.0),
        "remaining_years": (_r(stats["months_until_threshold"] / 12)
                            if stats["months_until_threshold"] is not None
                            else 5.0),
        "useful_until": "—",
        "confidence": 80,
        "age_years": 2.0,
        "age_source": "user",
        "device": "Demo device — sample_history.csv (24 months)",
        "cards": cards,
        "risks": [{"name": "الصحة العامة (تصل 40)", "months": (stats["months_until_threshold"] or 60.0),
                   "from": "—", "to": "—", "sev": "ok",
                   "why": "اتجاه خطي من السجل الشهري (NumPy polyfit)"}],
        "curve": curve,
        "actions": [{"id": "demo-bkp", "title": "جرّب التحليل على جهازك الحقيقي",
                     "detail": "ارفع battery-report.html و dxdiag.txt أو اضغط «افحص جهازي الآن» على ويندوز.",
                     "prio": "med"}],
        "notes": ["تحليل تجريبي من data/sample_history.csv — 24 شهرًا، بدون رفع ملفات."],
        "evidence": [{"k": "السجل الشهري", "v": "data/sample_history.csv (24 rows)",
                      "real": True}],
    }
    tables = {
        "components": pd.DataFrame(cards).to_dict(orient="records"),
        "components_describe": pd.DataFrame(cards)["score"].describe().round(2).to_dict(),
        "components_by_status": pd.DataFrame(cards).groupby("status").agg(
            count=("score", "size"), mean_score=("score", "mean")).round(2)
        .reset_index().to_dict(orient="records"),
        "risks": result["risks"],
        "forecast_describe": df.describe().round(2).to_dict(),
        "forecast_head": df.head(6).round(2).to_dict(orient="records"),
        "history": df.round(2).to_dict(orient="records"),
    }
    result["analysis"] = {"available": True, "stats": stats, "tables": tables}
    result["charts"] = {
        "degradation_b64": chart_degradation(
            curve["months"], curve["overall"],
            battery=curve["battery"], ssd=curve["ssd"]),
        "components_b64": chart_components(cards),
    }
    return result


def demo_forecast_csv(base_dir):
    """CSV export for the demo history + 60-month forecast (Pandas)."""
    if not AVAILABLE:
        return "month,overall,battery,ssd\n"
    demo = demo_analysis(base_dir)
    curve = demo["curve"]
    df = pd.DataFrame({
        "month": curve["months"],
        "overall": curve["overall"],
        "battery": curve.get("battery"),
        "ssd": curve.get("ssd"),
    })
    return df.to_csv(index=False)
