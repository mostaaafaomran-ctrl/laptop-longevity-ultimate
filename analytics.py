"""Laptop Longevity Master - data-science layer.

Course topics used here:
  * Python  : dataclass-free pure functions, type hints, zipfile/io, f-strings
  * NumPy   : vectorised degradation curves + Monte-Carlo simulation (random, percentile, histogram)
  * Pandas  : DataFrames for components / risks / evidence / trajectory, describe(), diff(), to_csv()
  * Matplotlib : 4 report charts rendered to PNG (object-oriented API, thread-safe for FastAPI)

Chart labels are English on purpose: Matplotlib does not shape Arabic text without extra libraries.
"""
import io
import json
import base64
import zipfile
import datetime as dt
from typing import Dict, List

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

# Palette shared with the web UI
BG, PANEL, GRID = "#0b1220", "#111a2e", "#24324d"
TXT, MUTE = "#e8edf6", "#8b97ad"
PRI, TEAL, GOLD = "#4c8dff", "#2dd4bf", "#f5b942"
OK, WARN, CRIT = "#34d399", "#f5b942", "#f87171"
STATUS_COLOR = {"ok": OK, "warn": WARN, "crit": CRIT}


# ───────────────────────── NumPy: Monte-Carlo ─────────────────────────
def monte_carlo(model: dict, n: int = 5000, seed: int = 42):
    """Simulate remaining life (months) by perturbing each component's wear rate.

    A shared lognormal factor models usage intensity (correlates all components),
    an independent one models unit-to-unit variation. Lower confidence -> wider spread.
    Same formula as the deterministic engine: 0.6 * weakest + 0.4 * mean.
    """
    rng = np.random.default_rng(seed)
    f = np.asarray(model["f"], dtype=float)
    r = np.asarray(model["r"], dtype=float)
    unc = 1 - model["confidence"] / 100
    common = rng.lognormal(0, 0.08 + 0.25 * unc, size=(n, 1))
    indep = rng.lognormal(0, 0.10 + 0.45 * unc, size=(n, f.size))
    rem = np.clip((1 - f) / (r * common * indep), 0, None)          # (n, components)
    overall = 0.6 * rem.min(axis=1) + 0.4 * rem.mean(axis=1)          # (n,)
    return overall, rem


def mc_summary(model: dict, n: int = 5000) -> dict:
    """Compact, JSON-friendly Monte-Carlo summary for the web UI."""
    overall, _ = monte_carlo(model, n)
    p10, p50, p90 = np.percentile(overall, [10, 50, 90])
    lo, hi = float(np.percentile(overall, 0.5)), float(np.percentile(overall, 99.5))
    hi = max(hi, lo + 1.0)
    counts, edges = np.histogram(overall, bins=28, range=(lo, hi))
    return {"n": n, "p10": round(float(p10), 1), "p50": round(float(p50), 1), "p90": round(float(p90), 1),
            "mean": round(float(overall.mean()), 1), "std": round(float(overall.std()), 1),
            "prob12": round(float((overall <= 12).mean() * 100), 1),
            "prob24": round(float((overall <= 24).mean() * 100), 1),
            "prob36": round(float((overall <= 36).mean() * 100), 1),
            "hist": {"x": [round(float(v), 1) for v in (edges[:-1] + edges[1:]) / 2],
                     "y": [int(c) for c in counts]}}


# ───────────────────────── Pandas: tables ─────────────────────────
def frames(result: dict) -> Dict[str, pd.DataFrame]:
    comp = pd.DataFrame(result["cards"]).set_index("key")[["title", "value", "score", "status", "note"]]

    risks = pd.DataFrame(result["risks"])
    risks["years"] = (risks["months"] / 12).round(2)
    risks = risks.sort_values("months").reset_index(drop=True)[["name", "months", "years", "lo", "hi", "from", "to", "sev", "why"]]

    ev = pd.DataFrame(result["evidence"]).rename(columns={"k": "metric", "v": "value", "real": "measured"})

    c = result["curve"]
    series = {k: v for k, v in c.items() if k not in ("months", "threshold")}
    curve = pd.DataFrame(series, index=pd.Index(c["months"], name="month"))
    curve["threshold"] = c["threshold"]
    curve["monthly_drop"] = curve["overall"].diff().round(2)      # pandas diff(): change per month
    return {"components": comp, "risks": risks, "evidence": ev, "curve": curve}


def _records(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", force_ascii=False))


# ───────────────────────── Matplotlib: charts ─────────────────────────
def _fig(w=8.6, h=4.4):
    fig = Figure(figsize=(w, h), dpi=130, facecolor=BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTE, labelsize=8)
    ax.grid(color=GRID, alpha=.55, lw=.6)
    ax.set_axisbelow(True)
    return fig, ax


def _title(ax, text):
    ax.set_title(text, color=TXT, fontsize=11, fontweight="bold", loc="left", pad=12)


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    return buf.getvalue()


def chart_degradation(df: pd.DataFrame, remaining: float) -> bytes:
    fig, ax = _fig()
    m = df.index.to_numpy()
    ax.fill_between(m, df["overall"], color=PRI, alpha=.14)
    ax.plot(m, df["overall"], color=PRI, lw=2.6, label="Longevity index")
    if "battery" in df:
        ax.plot(m, df["battery"], color=TEAL, lw=1.8, label="Battery health %")
    ax.plot(m, df["ssd"], color=GOLD, lw=1.8, label="Storage life left %")
    ax.axhline(float(df["threshold"].iloc[0]), color=CRIT, ls="--", lw=1.6, label="Replacement threshold")
    if remaining <= m.max():
        ax.axvline(remaining, color=MUTE, ls=":", lw=1.4)
        ax.text(remaining + .8, 94, f"estimated end of life\n≈ {remaining:.0f} months", color=TXT, fontsize=8, va="top")
    ax.set_xlim(0, m.max())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Months from today", color=MUTE, fontsize=9)
    ax.set_ylabel("Score / %", color=MUTE, fontsize=9)
    _title(ax, "Degradation trajectory")
    ax.legend(frameon=False, labelcolor=TXT, fontsize=8, loc="lower left")
    return _png(fig)


def chart_components(comp: pd.DataFrame) -> bytes:
    fig, ax = _fig(8.6, 4.0)
    d = comp.sort_values("score")
    ax.axvspan(0, 45, color=CRIT, alpha=.07)
    ax.axvspan(45, 70, color=WARN, alpha=.07)
    ax.axvspan(70, 100, color=OK, alpha=.07)
    bars = ax.barh(d["title_en"], d["score"], color=[STATUS_COLOR[s] for s in d["status"]], height=.55)
    for b, v in zip(bars, d["score"]):
        ax.text(min(v + 1.5, 93), b.get_y() + b.get_height() / 2, f"{v:.0f}", color=TXT, va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9, colors=TXT)
    ax.set_xlabel("Health score (0-100)", color=MUTE, fontsize=9)
    _title(ax, "Component health")
    return _png(fig)


def chart_montecarlo(overall: np.ndarray, det: float) -> bytes:
    fig, ax = _fig()
    lo, hi = float(np.percentile(overall, 0.5)), float(np.percentile(overall, 99.5))
    hi = max(hi, lo + 1.0)
    ax.hist(overall, bins=40, range=(lo, hi), color=PRI, alpha=.8, edgecolor=BG, lw=.4)
    p10, p50, p90 = np.percentile(overall, [10, 50, 90])
    for v, c, t in ((p10, CRIT, "P10"), (p50, TEAL, "P50"), (p90, OK, "P90")):
        ax.axvline(v, color=c, lw=1.8)
        ax.text(v, ax.get_ylim()[1] * .97, f" {t}={v:.0f}", color=c, fontsize=8, va="top")
    ax.axvline(det, color=GOLD, ls="--", lw=1.6, label=f"Deterministic = {det:.0f}")
    ax.set_xlabel("Remaining life (months)", color=MUTE, fontsize=9)
    ax.set_ylabel("Simulations", color=MUTE, fontsize=9)
    ax2 = ax.twinx()                                     # empirical CDF
    xs = np.sort(overall)
    ax2.plot(xs, np.arange(1, xs.size + 1) / xs.size * 100, color=TEAL, lw=1.6, alpha=.9)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Probability of failure by month (%)", color=TEAL, fontsize=8)
    ax2.tick_params(colors=TEAL, labelsize=8)
    for s in ax2.spines.values():
        s.set_color(GRID)
    _title(ax, f"Monte-Carlo simulation ({overall.size:,} runs)")
    ax.legend(frameon=False, labelcolor=TXT, fontsize=8, loc="center right")
    return _png(fig)


def chart_risks(risks: pd.DataFrame) -> bytes:
    fig, ax = _fig(8.6, 4.0)
    d = risks.iloc[::-1]
    y = np.arange(len(d))
    cols = [STATUS_COLOR[s] for s in d["sev"]]
    ax.hlines(y, d["lo"], d["hi"], color=cols, lw=7, alpha=.35, capstyle="round")
    ax.scatter(d["months"], y, color=cols, s=70, zorder=3, edgecolor=BG)
    ax.set_yticks(y)
    ax.set_yticklabels(d["name_en"], color=TXT, fontsize=9)
    ax.axvline(12, color=MUTE, ls=":", lw=1)
    ax.set_xlabel("Months until action is needed (dot = estimate, bar = confidence window)", color=MUTE, fontsize=8)
    ax.grid(axis="y", visible=False)
    _title(ax, "Failure windows")
    return _png(fig)


EN_COMP = {"cpu": "CPU", "gpu": "GPU", "ram": "RAM", "battery": "Battery", "ssd": "Storage", "thermal": "Thermal"}
EN_RISK = ["Battery", "Storage", "Thermal paste", "Fans", "Silicon (CPU/GPU)"]


def _english_names(frs: dict) -> None:
    """Add ASCII labels for Matplotlib (Arabic names stay in the tables)."""
    comp = frs["components"]
    comp["title_en"] = [EN_COMP.get(k, k) for k in comp.index]
    r = frs["risks"]
    r["name_en"] = [("Battery" if "بطار" in n else "Storage" if "SSD" in n else "Thermal paste" if "المعجون" in n
                     else "Fans" if "المراوح" in n else "Silicon (CPU/GPU)") for n in r["name"]]


# ───────────────────────── Public API ─────────────────────────
def build_report(result: dict) -> dict:
    """Charts (base64 PNG) + tables (JSON) + descriptive statistics for the UI."""
    frs = frames(result)
    _english_names(frs)
    overall, rem = monte_carlo(result["model"])
    stats = pd.Series(overall, name="remaining_months").describe(percentiles=[.1, .5, .9]).round(1)
    charts = {
        "degradation": chart_degradation(frs["curve"], result["remaining_months"]),
        "components": chart_components(frs["components"]),
        "montecarlo": chart_montecarlo(overall, result["remaining_months"]),
        "risks": chart_risks(frs["risks"]),
    }
    return {"charts": {k: base64.b64encode(v).decode() for k, v in charts.items()},
            "tables": {"components": _records(frs["components"].reset_index()),
                       "risks": _records(frs["risks"].drop(columns=["name_en", "lo", "hi"])),
                       "stats": {k: float(v) for k, v in stats.items()}},
            "measured_pct": round(float(frs["evidence"]["measured"].mean() * 100), 1)}


def build_zip(result: dict) -> bytes:
    """Downloadable bundle: CSV tables + PNG charts + text summary."""
    frs = frames(result)
    _english_names(frs)
    overall, _ = monte_carlo(result["model"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("components", "risks", "evidence", "curve"):
            z.writestr(f"{name}.csv", frs[name].drop(columns=[c for c in ("title_en", "name_en", "lo", "hi") if c in frs[name]])
                       .to_csv(encoding="utf-8-sig").encode("utf-8-sig"))
        z.writestr("degradation.png", chart_degradation(frs["curve"], result["remaining_months"]))
        z.writestr("components.png", chart_components(frs["components"]))
        z.writestr("montecarlo.png", chart_montecarlo(overall, result["remaining_months"]))
        z.writestr("risks.png", chart_risks(frs["risks"]))
        mc = result["mc"]
        z.writestr("summary.txt", (
            f"Laptop Longevity Master - report {dt.date.today()}\n"
            f"Device: {result.get('device') or 'n/a'}\n"
            f"Longevity score: {result['score']}/100 ({result['status']})\n"
            f"Remaining life: {result['remaining_months']} months (useful until {result['useful_until']})\n"
            f"Monte-Carlo P10/P50/P90: {mc['p10']} / {mc['p50']} / {mc['p90']} months\n"
            f"Probability of failure within 12/24/36 months: {mc['prob12']}% / {mc['prob24']}% / {mc['prob36']}%\n"
            f"Confidence: {result['confidence']}%\n"))
    return buf.getvalue()
