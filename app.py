"""Laptop Longevity Master - backend (parsers + longevity engine + API)."""
import os, re, math, time, json, platform, subprocess, tempfile, datetime as dt
from typing import Optional
# Data-science layer (NumPy / Pandas / Matplotlib). Graceful fallback:
# if the libraries are missing, the app still starts and /api/analyze still
# returns the core score / remaining life / confidence, with mc marked
# unavailable. When they ARE present, behaviour is identical to the
# Monte-Carlo version (same formulas, same numbers).
try:
    import numpy as np
    import analytics  # NumPy / Pandas / Matplotlib layer
    DS_AVAILABLE = True
except Exception:  # pragma: no cover - libraries not installed
    np = None
    analytics = None
    DS_AVAILABLE = False
try:
    from analysis import demo_analysis, demo_forecast_csv  # demo module (CSV history)
    DEMO_AVAILABLE = True
except Exception:  # pragma: no cover
    DEMO_AVAILABLE = False

    def demo_analysis(base_dir):
        return {"demo": True, "analysis": {"available": False, "stats": {}, "tables": {}},
                "charts": {}, "notes": ["NumPy/Pandas/Matplotlib غير متاحة."]}

    def demo_forecast_csv(base_dir):
        return "month,overall,battery,ssd\n"

from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware

try:
    import psutil
except ImportError:
    psutil = None

BASE = os.path.dirname(os.path.abspath(__file__))
# True when this process runs on a shared host (Vercel / Lambda) instead of the
# user's own laptop. Then psutil/WMI describe the SERVER, so the API must never
# present those numbers as the visitor's hardware.
HOSTED = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
              or os.path.isdir("/var/task"))
app = FastAPI(title="Laptop Longevity Master")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ───────────────────────── Module 1: parsers ─────────────────────────
def decode(b: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            t = b.decode(enc)
            if "\x00" not in t:
                return t
        except UnicodeError:
            pass
    return b.decode("latin-1", "ignore")


def fl(s) -> Optional[float]:
    try:
        return float(str(s).strip().replace(",", "."))
    except (ValueError, TypeError):
        return None


def _parse_report_date(s: str):
    """Parse a date cell from a powercfg report (ISO, US, or 'Jan 5, 2024')."""
    s = (s or "").strip().split(" ")[0] if (s or "").strip() else ""
    # keep only the date part when a time follows it
    s = re.split(r"\s+", (s or "").strip())[0] if s else ""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    try:
        return dt.datetime.strptime((s or "").strip(), "%b %d, %Y").date()
    except ValueError:
        return None


def _linfit_slope(xs, ys):
    """Least-squares slope (per unit x) without NumPy — used when NumPy is absent."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def parse_battery_report(html: str) -> dict:
    """Parses `powercfg /batteryreport` (English locale).

    Besides design/full capacity and cycle count it also parses the
    "Battery capacity history" table (date + full-charge capacity over
    time) and counts the "Battery usage" rows, when the report has them.
    History points let the engine fit the REAL decay slope instead of
    fitting decay from age alone.
    """
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))

    def cap(label):
        m = re.search(label + r"\s*([\d,\.]+)\s*mWh", text, re.I)
        return float(m.group(1).replace(",", "")) if m else None

    m = re.search(r"CYCLE COUNT\s*([\d,]+)", text, re.I)
    cycles = float(m.group(1).replace(",", "")) if m else None
    design = cap("DESIGN CAPACITY")
    full = cap("FULL CHARGE CAPACITY")

    # --- capacity history: <tr><td>date</td><td>XX,XXX mWh</td><td>... ---
    history = []
    seen = set()
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"<[^>]+>", " ", c).strip() for c in
                 re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)]
        if len(cells) < 2:
            continue
        d = _parse_report_date(cells[0])
        mwh = re.search(r"([\d,\.]+)\s*mWh", cells[1], re.I)
        if d is None or not mwh:
            continue
        val = float(mwh.group(1).replace(",", ""))
        if val <= 0 or d in seen:
            continue
        seen.add(d)
        history.append({"date": d.isoformat(), "full": val,
                        "design": design})
    history.sort(key=lambda r: r["date"])

    # --- usage history: rows in the "Battery usage" section, if present ---
    usage_days = None
    mu = re.search(r"Battery usage", html, re.I)
    if mu:
        chunk = html[mu.end():mu.end() + 200000]
        chunk = re.split(r"<h[12][^>]*>", chunk, maxsplit=1)[0]
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", chunk, re.S | re.I)
        # count rows whose first cell parses as a date
        n = 0
        for r in rows:
            cs = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S | re.I)
            if cs and _parse_report_date(re.sub(r"<[^>]+>", " ", cs[0]).strip()):
                n += 1
        usage_days = n if n else None

    return {"design": design, "full": full,
            "cycles": cycles if cycles else None,
            "history": history, "history_n": len(history),
            "usage_days": usage_days}


def fit_battery_history(bat: dict):
    """Fit the REAL battery decay slope from capacity history (NumPy if present).

    Returns (slope_pct_per_month, n_points, span_days) or None when the
    history is too thin (< 3 points or < 30 days) to trust.
    Slope is in health-% points per month (negative = decaying).
    """
    hist = (bat or {}).get("history") or []
    design = (bat or {}).get("design")
    if len(hist) < 3 or not design:
        return None
    try:
        d0 = dt.date.fromisoformat(hist[0]["date"])
        d1 = dt.date.fromisoformat(hist[-1]["date"])
    except ValueError:
        return None
    span = (d1 - d0).days
    if span < 30:
        return None
    xs, ys = [], []
    for r in hist:
        try:
            d = dt.date.fromisoformat(r["date"])
        except ValueError:
            continue
        xs.append((d - d0).days / 30.44)
        ys.append(min(100.0, r["full"] / design * 100))
    if len(xs) < 3:
        return None
    if np is not None:
        slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        slope = _linfit_slope(xs, ys)
    return (round(slope, 3), len(xs), span)


def cpu_class(name: str):
    n = (name or "").upper()
    m = re.search(r"\d{3,5}([A-Z]{1,2})\b", n)
    s = m.group(1) if m else ""
    if s in ("HX", "HK"):
        return 55, "HX/HK (أداء عالي)"
    if s in ("H", "HS", "HQ"):
        return 45, "H-Series (أداء)"
    if s == "P":
        return 28, "P-Series (متوازن)"
    if s in ("U", "G", "Y"):
        return (9, "Y-Series") if s == "Y" else (15, "U-Series (موفّر)")
    return 28, "معالج متوسط (تقدير)"


def parse_dxdiag(t: str) -> dict:
    def f(k):
        m = re.search(r"^\s*" + k + r":\s*(.+)$", t, re.M | re.I)
        return m.group(1).strip() if m else None

    s = {}
    cpu = f("Processor")
    if cpu:
        s["cpu"] = re.split(r"\s*\(\d+\s*CPUs?\)", cpu)[0].strip()
        m = re.search(r"\((\d+)\s*CPUs?\)", cpu)
        s["cores"] = int(m.group(1)) if m else None
        m = re.search(r"~\s*([\d.]+)\s*GHz", cpu)
        s["ghz"] = float(m.group(1)) if m else None
    m = re.search(r"^\s*Memory:\s*([\d,]+)\s*MB", t, re.M | re.I)
    if m:
        s["ram_gb"] = round(float(m.group(1).replace(",", "")) / 1024, 1)
    m = re.search(r"Available OS Memory:\s*([\d,]+)\s*MB", t, re.I)
    if m:
        s["ram_avail_gb"] = round(float(m.group(1).replace(",", "")) / 1024, 1)
    s["gpus"] = [g.strip() for g in re.findall(r"Card name:\s*(.+)", t)]
    vr = [float(v.replace(",", "")) for v in re.findall(r"Dedicated Memory:\s*([\d,]+)\s*MB", t)]
    s["vram_gb"] = round(max(vr) / 1024, 1) if vr else 0
    s["os"] = f("Operating System")
    s["model"] = " ".join(x for x in (f("System Manufacturer"), f("System Model")) if x)
    m = re.search(r"BIOS:.*?(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            s["bios_iso"] = dt.date(y, a if a <= 12 else b, b if a <= 12 else a).isoformat()
        except ValueError:
            pass
    return s


def local_specs() -> dict:
    """Native metrics from psutil (+ wmi on Windows) for the machine running the server."""
    out = {}
    if psutil:
        vm = psutil.virtual_memory()
        du = psutil.disk_usage(os.path.abspath(os.sep))
        fq = psutil.cpu_freq()
        out.update({"cpu": platform.processor() or platform.machine(),
                    "cores": psutil.cpu_count(logical=True),
                    "ghz": round(fq.max / 1000, 2) if fq and fq.max else None,
                    "ram_gb": round(vm.total / 2 ** 30, 1),
                    "ram_avail_gb": round(vm.available / 2 ** 30, 1),
                    "free_pct": round(du.free / du.total * 100, 1),
                    "os": f"{platform.system()} {platform.release()}",
                    "uptime_h": round((time.time() - psutil.boot_time()) / 3600, 1),
                    "gpus": [], "vram_gb": 0})
        # --- live load (measured, right now) ---
        live = {}
        try:
            live["cpu_percent"] = round(psutil.cpu_percent(interval=0.1), 1)
        except Exception:
            pass
        try:
            if fq and fq.current:
                live["cpu_freq_ghz"] = round(fq.current / 1000, 2)
        except Exception:
            pass
        try:
            b = psutil.sensors_battery()
            if b is not None:
                live["battery_percent"] = round(b.percent, 1)
                live["plugged"] = bool(b.power_plugged)
        except Exception:
            pass
        try:
            io = psutil.disk_io_counters()
            if io is not None:
                live["disk_read_gb"] = round(io.read_bytes / 2 ** 30, 2)
                live["disk_write_gb"] = round(io.write_bytes / 2 ** 30, 2)
        except Exception:
            pass
        # --- real temperature sensor where the OS exposes one (never invented) ---
        try:
            temps = psutil.sensors_temperatures() or {}
            for _name, entries in temps.items():
                for e in entries:
                    if e.current is not None and 0 < e.current < 125:
                        out["thermal_zone_c"] = round(float(e.current), 1)
                        out["thermal_zone_src"] = "psutil sensors"
                        break
                if "thermal_zone_c" in out:
                    break
        except Exception:
            pass
        if live:
            out["live"] = live
    try:
        import wmi
        c = wmi.WMI()
        out["cpu"] = c.Win32_Processor()[0].Name.strip()
        vc = c.Win32_VideoController()
        out["gpus"] = [g.Name for g in vc]
        out["vram_gb"] = round(max((g.AdapterRAM or 0) for g in vc) / 2 ** 30, 1) if vc else 0
        w = wmi.WMI(namespace="root\\wmi")
        bat = {"design": float(w.BatteryStaticData()[0].DesignedCapacity),
               "full": float(w.BatteryFullChargedCapacity()[0].FullChargedCapacity), "cycles": None}
        try:
            cc = float(w.BatteryCycleCount()[0].CycleCount)
            bat["cycles"] = cc or None
        except Exception:
            pass
        out["battery"] = bat
    except Exception:
        pass
    return out


def client_spec(cores=None, ram_gb=None, gpu=None, platform_name=None,
                battery_pct=None, plugged=None) -> dict:
    """Specs the visitor's BROWSER reports about the visitor's own machine.

    Used in hosted mode, where local_specs() would describe the server. Only
    values the browser really exposes; nothing is invented. The browser cannot
    report battery design/full capacity, drive wear or temperatures, so those
    stay absent and the engine marks them as estimates.
    """
    out = {}
    try:
        if cores not in (None, ""):
            c = int(float(cores))
            if 1 <= c <= 256:
                out["cores"] = c
    except (TypeError, ValueError):
        pass
    try:
        if ram_gb not in (None, ""):
            r = float(ram_gb)
            if 0 < r <= 1024:
                out["ram_gb"] = round(r, 1)
    except (TypeError, ValueError):
        pass
    gpu = (gpu or "").strip()[:120]
    if gpu:
        out["gpus"] = [gpu]
        out["vram_gb"] = 0
    pn = (platform_name or "").strip()[:80]
    if pn:
        out["os"] = pn
    try:
        if battery_pct not in (None, ""):
            bp = float(battery_pct)
            if 0 <= bp <= 100:
                out["live"] = {"battery_percent": round(bp, 1),
                               "plugged": str(plugged) == "1"}
    except (TypeError, ValueError):
        pass
    return out


# ───────────────────────── Module 2: longevity engine ─────────────────────────
def score(f: float) -> float:
    """Consumed-life fraction f (1.0 = replacement threshold) -> 0..100 score (threshold = 40)."""
    return max(0.0, min(100.0, 100 - 60 * f))


def status(s: float) -> str:
    return "ok" if s >= 70 else "warn" if s >= 45 else "crit"


def fmt_date(months: float) -> str:
    return (dt.date.today() + dt.timedelta(days=max(0, months) * 30.44)).strftime("%Y-%m")


def analyze_core(bat, spec, p):
    today = dt.date.today()
    age_y, age_src = p.get("age_years"), "user"
    if age_y is None and spec.get("bios_iso"):
        age_y, age_src = (today - dt.date.fromisoformat(spec["bios_iso"])).days / 365.25, "bios"
    if age_y is None:
        age_y, age_src = 3.0, "assumed"
    age_y = max(0.1, age_y)
    age_m = age_y * 12
    hours = p.get("hours") or 6.0
    habit = p.get("habit") or "normal"
    dust = p.get("dust") or "normal"
    comps, notes = {}, []

    # --- Battery: exponential capacity decay  H(t)=100*exp(-lambda*t), threshold 70% ---
    h = None
    bat_src = "age"          # "history" when the slope is fitted from real history
    bat_slope = None         # health-% points lost per month, measured from history
    bat_hist_n = 0
    if bat and bat.get("design") and bat.get("full"):
        h = min(100.0, bat["full"] / bat["design"] * 100)
        lam_t = -math.log(max(h, 1) / 100) / age_m
        cyc = p.get("cycles") or bat.get("cycles")
        lam = lam_t
        if cyc:
            lam = 0.5 * lam_t + 0.5 * (-math.log(max(h, 1) / 100) / cyc) * (cyc / age_m)
        lam = max(lam, 0.0015) * {"always_plugged": 1.25, "normal": 1.0, "careful": 0.8}[habit]
        k = math.log(1 / 0.7)
        # Real history first: fit the decay slope from the capacity-history
        # table (needs >= 3 points over >= 30 days). Only then use it.
        fit = fit_battery_history(bat)
        if fit is not None:
            slope, bat_hist_n, _span = fit
            if -5.0 <= slope < -0.01 and h > 70:
                bat_src, bat_slope = "history", slope
                # linear extrapolation to 70%: remaining months, then r from it
                rem_hist = max(1.0, (h - 70) / (-slope))
                f_b = math.log(100 / max(h, 1)) / k
                comps["battery"] = {"f": f_b, "r": (1 - f_b) / rem_hist,
                                    "h": h, "cyc": cyc, "slope": slope,
                                    "source": "history", "history_n": bat_hist_n}
                notes.append(f"ميل البطارية مقاس من سجل السعة الفعلي "
                             f"({bat_hist_n} نقطة، {slope:.2f}%/شهر) بدل تقدير العمر.")
        if "battery" not in comps:
            comps["battery"] = {"f": math.log(100 / max(h, 1)) / k, "r": lam / k,
                                "h": h, "cyc": cyc, "slope": None,
                                "source": "age", "history_n": bat.get("history_n") or 0}
    else:
        notes.append("لا توجد بيانات بطارية: ارفع battery-report.html لنتيجة أدق.")

    # --- Storage: TBW consumption (SSD/NVMe) or mechanical-age model (HDD) ---
    st = p.get("storage") or "ssd"
    free = p.get("free") if p.get("free") is not None else 30.0
    amp = 1 + max(0.0, 15 - free) / 30  # write amplification when drive is nearly full
    est = False
    if st == "hdd":
        f_s, r_s, tbw, wr = age_m / 72, (1 / 72) * (1 + hours / 24), None, None
    else:
        tbw = p.get("tbw") or (300 if st == "nvme" else 150)
        wp = (spec.get("disk") or {}).get("wear")
        wr = p.get("written")
        if wp is not None:  # real drive-reported "percentage used"
            wear = wp / 100
            wr, est = wear * tbw, p.get("tbw") is None
        else:
            if wr is None:
                wr, est = 18 * hours / 6 * 30.44 * age_m / 1000, True
            wear = wr / tbw
        f_s = wear / 0.9
        r_s = max((wear / age_m * amp) / 0.9, 1 / 144)
    comps["ssd"] = {"f": f_s, "r": r_s, "tbw": tbw, "written": wr, "est": est, "type": st, "free": free}
    dk0 = spec.get("disk") or {}
    if dk0.get("errors"):
        notes.append("⚠ القرص سجّل أخطاء قراءة/كتابة: خد نسخة احتياطية فورًا.")
    if (dk0.get("temp") or 0) >= 60:
        notes.append(f"⚠ حرارة القرص {dk0['temp']}°C عالية.")
    if dk0.get("smart_predict") is True:
        notes.append("⚠ SMART يتوقع فشل القرص (PredictFailure): انسخ بياناتك فورًا وبدّل القرص.")
    if dk0.get("drive_status") and dk0["drive_status"] not in ("OK", "Ok"):
        notes.append(f"⚠ حالة القرص حسب النظام: {dk0['drive_status']}.")

    # --- Thermal / silicon stress ---
    # A measured temperature only ADJUSTS the model stress score; when no
    # sensor reports a temperature, thermal stays a pure model estimate
    # (never an invented CPU temperature).
    tdp, cls = cpu_class(spec.get("cpu", ""))
    dmul = {"low": 0, "normal": 8, "high": 18}[dust]
    temp_c = spec.get("thermal_zone_c")
    temp_adj = 0
    if temp_c is not None:
        temp_adj = 12 if temp_c >= 80 else 7 if temp_c >= 70 else 3 if temp_c >= 60 else 0 if temp_c >= 50 else -3
    stress = min(100.0, max(0.0, tdp / 65 * 45 + age_m / 12 * 5 + hours * 1.8 + dmul + temp_adj))
    L = max(36.0, 144 * (1 - stress / 140))
    comps["thermal"] = {"f": age_m / L, "r": 1 / L, "stress": stress,
                        "temp_c": temp_c, "temp_adj": temp_adj,
                        "temp_source": "measured" if temp_c is not None else "estimated"}
    pm = (p["paste_age_years"] if p.get("paste_age_years") is not None else age_y) * 12
    dk = {"low": 0, "normal": .1, "high": .3}[dust]
    paste_rem = 48 / (1 + (tdp - 15) / 70 + (hours - 6) / 24 + dk) - pm
    fan_rem = 72 / (1 + hours / 16 + dk * 1.3) - age_m

    # --- Performance obsolescence (RAM / cores) ---
    ram = spec.get("ram_gb") or 8
    cores = spec.get("cores") or 4
    Lp = 12 if ram <= 4 else 36 if ram <= 8 else 66 if ram <= 16 else 96 if ram <= 32 else 120
    Lp *= 0.6 if cores <= 2 else 1.15 if cores >= 8 else 1
    comps["perf"] = {"f": age_m / Lp, "r": 1 / Lp}

    for c in comps.values():
        c["score"] = score(c["f"])
        c["rem"] = max(0.0, (1 - c["f"]) / c["r"])

    W = {"battery": .30, "ssd": .25, "thermal": .25, "perf": .20}
    W = {k: w for k, w in W.items() if k in comps}
    tw = sum(W.values())
    W = {k: w / tw for k, w in W.items()}
    keys = list(W)
    if np is not None:
        w_vec = np.array([W[k] for k in keys])
        overall = float(w_vec @ np.array([comps[k]["score"] for k in keys]))  # weighted dot product
        rems = np.array([comps[k]["rem"] for k in keys])
        remaining = float(0.6 * rems.min() + 0.4 * rems.mean())
    else:  # pure-Python fallback: identical formula, no NumPy
        w_vec = None
        overall = sum(W[k] * comps[k]["score"] for k in keys)
        _rems = [comps[k]["rem"] for k in keys]
        remaining = 0.6 * min(_rems) + 0.4 * (sum(_rems) / len(_rems))

    # --- confidence ---
    conf = 40
    conf += 20 if h is not None else 0
    conf += 10 if comps.get("battery", {}).get("cyc") else 0
    conf += 8 if spec.get("cpu") else 0
    conf += {"user": 8, "bios": 6, "assumed": 0}[age_src]
    conf += 6 if p.get("written") is not None else 0
    conf += 4 if p.get("tbw") else 0
    conf += 4 if bat_src == "history" else 0
    conf = min(95, conf)
    spread = 0.1 + 0.9 * (1 - conf / 100)

    def risk(name, m, why):
        m = max(0.0, m)
        sev = "crit" if m <= 3 else "warn" if m <= 12 else "ok"
        return {"name": name, "months": round(m, 1), "lo": round(m * (1 - spread), 1), "hi": round(m * (1 + spread), 1),
                "from": fmt_date(m * (1 - spread)),
                "to": fmt_date(m * (1 + spread)), "sev": sev, "why": why}

    risks = []
    if "battery" in comps:
        risks.append(risk("البطارية (تصل 70% سعة)", comps["battery"]["rem"], f"صحة حالية {h:.1f}%"))
    risks += [risk("الـ SSD/HDD (استهلاك 90% عمر)", comps["ssd"]["rem"], "TBW مقدّر" if est else "TBW فعلي"),
              risk("المعجون الحراري (استبدال)", paste_rem, f"فئة {cls}"),
              risk("المراوح (صيانة/استبدال)", fan_rem, f"{hours:g} ساعة/يوم"),
              risk("السيليكون (CPU/GPU)", comps["thermal"]["rem"], f"Stress {stress:.0f}/100")]

    # --- cards ---
    gp = spec.get("gpus") or []
    disc = any(re.search(r"NVIDIA|GeForce|RTX|GTX|Radeon RX|Radeon Pro", g, re.I) for g in gp) or spec.get("vram_gb", 0) >= 2
    cs = {"cpu": 0.6 * comps["thermal"]["score"] + 0.4 * comps["perf"]["score"],
          "gpu": score(comps["thermal"]["f"] * (1.1 if disc else 0.9)),
          "ram": comps["perf"]["score"]}
    cards = [
        {"key": "cpu", "title": "المعالج", "value": spec.get("cpu") or "غير معروف", "score": cs["cpu"],
         "note": f"{cls} · ~{tdp}W · {cores} نواة/Thread"},
        {"key": "gpu", "title": "كارت الشاشة", "value": " + ".join(gp) or "غير معروف", "score": cs["gpu"],
         "note": ("منفصل" if disc else "مدمج") + f" · VRAM {spec.get('vram_gb', 0)} GB"},
        {"key": "ram", "title": "الرامات", "value": f"{ram} GB", "score": cs["ram"],
         "note": f"متاح {spec['ram_avail_gb']} GB" if spec.get("ram_avail_gb") else "من dxdiag"},
        {"key": "ssd", "title": "التخزين", "value": st.upper(), "score": comps["ssd"]["score"],
         "note": f"فاضي {free:g}%" + (f" · كتابة {wr:.0f}TB من {tbw:g}TB" + (" (تقدير)" if est else "") if wr else "")},
        {"key": "thermal", "title": "الحرارة", "value": f"{stress:.0f}/100", "score": 100 - stress,
         "note": f"عمر السيليكون ~{L / 12:.1f} سنة" + (f" · حرارة مقاسة {temp_c:.1f}°C" if temp_c is not None else " · الحرارة تقدير من الفئة")}]
    if "battery" in comps:
        cards.insert(3, {"key": "battery", "title": "البطارية", "value": f"{h:.1f}% صحة",
                         "score": comps["battery"]["score"],
                         "note": f"{bat['full']:.0f}/{bat['design']:.0f} mWh · {comps['battery']['cyc'] or '—'} دورة"})
    for c in cards:
        c["score"] = round(c["score"], 1)
        c["status"] = status(c["score"])

    # --- degradation trajectory (60 months) ---
    if np is not None:
        mo = np.arange(61)
        F = np.array([comps[k]["f"] for k in keys])[:, None]       # consumed life now      (k, 1)
        R = np.array([comps[k]["r"] for k in keys])[:, None]       # consumption per month  (k, 1)
        cons = F + R * mo[None, :]                                  # broadcast -> (k, 61)
        overall_curve = w_vec @ np.clip(100 - 60 * cons, 0, 100)    # weighted score per month
        ssd_i = keys.index("ssd")
        curve = {"months": mo.tolist(),
                 "overall": np.round(overall_curve, 1).tolist(),
                 "ssd": np.round(np.clip(100 - 90 * cons[ssd_i], 0, 100), 1).tolist(),
                 "threshold": 40}
        if "battery" in comps:
            b = comps["battery"]
            curve["battery"] = np.round(np.minimum(100 * 0.7 ** (b["f"] + b["r"] * mo), 100), 1).tolist()
    else:  # pure-Python fallback: identical formula, no NumPy
        mo = list(range(61))
        curve = {"months": mo,
                 "overall": [round(sum(W[k] * score(comps[k]["f"] + comps[k]["r"] * m) for k in keys), 1) for m in mo],
                 "ssd": [round(max(0, 100 - 90 * (comps["ssd"]["f"] + comps["ssd"]["r"] * m)), 1) for m in mo],
                 "threshold": 40}
        if "battery" in comps:
            b = comps["battery"]
            curve["battery"] = [round(min(100, 100 * 0.7 ** (b["f"] + b["r"] * m)), 1) for m in mo]

    # --- Monte-Carlo (NumPy) on the same wear model ---
    model = {"keys": keys, "f": [round(float(comps[k]["f"]), 4) for k in keys],
             "r": [round(float(comps[k]["r"]), 5) for k in keys], "confidence": conf}
    if DS_AVAILABLE:
        mc = analytics.mc_summary(model)
    else:
        mc = {"available": False, "n": 0, "p10": None, "p50": None, "p90": None,
              "mean": None, "std": None, "prob12": None, "prob24": None, "prob36": None,
              "hist": {"x": [], "y": []}}

    # --- action plan ---
    A = []
    def add(i, title, detail, prio): A.append({"id": i, "title": title, "detail": detail, "prio": prio})
    if "battery" in comps:
        if h <= 75:
            add("bat-rep", f"جهّز بطارية بديلة خلال {max(1, round(comps['battery']['rem']))} شهر",
                "السعة قربت من حد الاستبدال (70%).", "high")
        if habit != "careful":
            add("bat-80", "حدّد الشحن عند 80% (Battery Limit من BIOS/برنامج الشركة)",
                "الشحن الكامل والحرارة العالية هما أكبر سبب لتآكل ليثيوم-أيون.", "high" if h < 90 else "med")
        if habit == "always_plugged":
            add("bat-unplug", "اشتغل على البطارية بين 20% و80% بدل التوصيل الدائم", "يقلل الإجهاد الكيميائي.", "med")
    if st == "hdd":
        add("hdd", "ترقية لـ SSD", "أكبر تحسين في السرعة والعمر والمتانة.", "high")
    if free < 15:
        add("free", "فضّي 15% على الأقل من مساحة التخزين",
            "المساحة الممتلئة تزوّد Write Amplification وتسرّع استهلاك الـ SSD.", "high")
    if paste_rem < 12:
        add("paste", f"غيّر المعجون الحراري {'الآن' if paste_rem <= 0 else f'خلال {round(paste_rem)} شهر'}",
            "ارتفاع الحرارة يختصر عمر السيليكون والبطارية.", "high")
    else:
        add("paste-chk", f"افحص حرارة الجهاز وخطّط للمعجون بعد ~{round(paste_rem)} شهر", "استخدم HWMonitor أثناء الحِمل.", "low")
    if fan_rem < 12 or dust != "low":
        add("fan", "نضّف المراوح والمداخل من الغبار (هواء مضغوط كل 6 شهور)", "تنظيف المراوح أرخص طريقة لخفض الحرارة.", "med")
    if ram <= 8:
        add("ram", "زوّد الرامات إلى 16GB (لو الجهاز يسمح)", "تقلل ضغط التخزين (Paging) وتطوّل مدة الاستخدام.", "med")
    if tdp >= 45 or hours > 9:
        add("cool", "استخدم Cooling Pad وارفع اللاب عن الأسطح الناعمة", "المعالج بفئة استهلاك عالي أو ساعات تشغيل طويلة.", "med")
    if (spec.get("uptime_h") or 0) > 168:
        add("reboot", "اعمل Restart (الجهاز شغّال من أكتر من أسبوع)", "يحرر الذاكرة ويطبّق التحديثات.", "low")
    if dk0.get("errors"):
        add("disk-err", "انسخ بياناتك المهمة الآن وافحص القرص (chkdsk / CrystalDiskInfo)",
            f"القرص سجّل {dk0['errors']} خطأ قراءة/كتابة.", "high")
    if dk0.get("smart_predict") is True:
        add("disk-smart", "بدّل القرص فورًا — SMART يتوقع الفشل",
            "PredictFailure = true من MSStorageDriver_FailurePredictStatus. انسخ كل بياناتك أولًا.", "high")
    add("bkp", "خد نسخة احتياطية دورية للملفات المهمة", "أي قرص قد يفشل قبل التوقعات.", "low")

    ev = []

    def E(k, v, real):
        ev.append({"k": k, "v": str(v), "real": bool(real)})

    if h is not None:
        E("سعة البطارية", f"{bat['full']:.0f} / {bat['design']:.0f} mWh", True)
        E("دورات الشحن", comps["battery"]["cyc"] or "غير متاح", comps["battery"]["cyc"])
        if bat_src == "history":
            E("ميل تدهور البطارية", f"{bat_slope:.2f}%/شهر — من سجل السعة ({bat_hist_n} نقطة)", True)
        else:
            E("ميل تدهور البطارية", "تقدير من العمر (لا يوجد سجل سعة كافٍ)", False)
        if (bat or {}).get("usage_days"):
            E("أيام استخدام البطارية (من التقرير)", f"{bat['usage_days']} يوم", True)
    E("المعالج", spec.get("cpu") or "غير متاح", spec.get("cpu"))
    E("الرامات", f"{ram} GB", spec.get("ram_gb"))
    E("عمر الجهاز", f"{age_y:.1f} سنة", age_src != "assumed")
    if dk0.get("wear") is not None:
        E("استهلاك التخزين (Wear)", f"{dk0['wear']}%", True)
    else:
        E("استهلاك التخزين (Wear)", "غير متاح — الكتابة تقدير من العمر والاستخدام", False)
    if dk0.get("temp"):
        E("حرارة القرص", f"{dk0['temp']}°C", True)
    if dk0.get("smart_predict") is not None:
        E("SMART PredictFailure", "نعم — متوقع فشل" if dk0["smart_predict"] else "لا", True)
    else:
        E("SMART PredictFailure", "غير متاح (يلزم تشغيل كـ Administrator)", False)
    if dk0.get("drive_status"):
        E("حالة القرص (Win32_DiskDrive)", dk0["drive_status"], True)
    if temp_c is not None:
        E("حرارة الجهاز (Thermal Zone)", f"{temp_c:.1f}°C — مقاسة", True)
    else:
        E("حرارة الجهاز (Thermal Zone)", "غير متاح — الحرارة تقدير من فئة المعالج", False)
    live = spec.get("live") or {}
    if live.get("cpu_percent") is not None:
        E("حمل المعالج الآن (CPU %)", f"{live['cpu_percent']}%", True)
    if live.get("cpu_freq_ghz") is not None:
        E("تردد المعالج الآن", f"{live['cpu_freq_ghz']} GHz", True)
    if live.get("battery_percent") is not None:
        E("شحن البطارية الآن", f"{live['battery_percent']}%"
          + (" (متصل بالشاحن)" if live.get("plugged") else " (على البطارية)"), True)
    if live.get("disk_write_gb") is not None:
        E("قراءة/كتابة القرص (منذ التشغيل)", f"{live.get('disk_read_gb')} / {live.get('disk_write_gb')} GB", True)
    E("ساعات التشغيل يوميًا", f"{hours:g}", p.get("hours"))
    E("مساحة التخزين الفاضية", f"{free:g}%", p.get("free") is not None)
    # Model estimates — NEVER labelled measured:
    E("عمر المعجون الحراري المتبقي", f"~{max(0, round(paste_rem))} شهر (نموذج)", False)
    E("عمر المراوح المتبقي", f"~{max(0, round(fan_rem))} شهر (نموذج)", False)
    E("تقادم الأداء (RAM/أنوية)", f"عمر افتراضي ~{Lp:.0f} شهر (نموذج)", False)
    measured_n = sum(1 for e in ev if e["real"])
    measured_pct = round(100 * measured_n / len(ev), 1) if ev else 0.0

    return {"evidence": ev, "measured_pct": measured_pct,
            "score": round(overall, 1), "status": status(overall), "remaining_months": round(remaining, 1),
            "remaining_years": round(remaining / 12, 1), "useful_until": fmt_date(remaining),
            "confidence": conf, "age_years": round(age_y, 1), "age_source": age_src,
            "device": spec.get("model") or spec.get("os") or "", "cards": cards, "risks": risks,
            "curve": curve, "actions": A, "notes": notes, "model": model, "mc": mc}


# ───────────────────────── API ─────────────────────────
@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "index.html"))


@app.post("/api/report")
async def api_report(request: Request):
    """Pandas tables + Matplotlib charts for a previously computed result."""
    if not DS_AVAILABLE:
        raise HTTPException(503, "NumPy/Pandas/Matplotlib غير متثبتة على السيرفر.")
    return await run_in_threadpool(analytics.build_report, await request.json())


@app.post("/api/report.zip")
async def api_report_zip(request: Request):
    if not DS_AVAILABLE:
        raise HTTPException(503, "NumPy/Pandas/Matplotlib غير متثبتة على السيرفر.")
    data = await run_in_threadpool(analytics.build_zip, await request.json())
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=laptop-longevity-report.zip"})


@app.get("/api/local")
def api_local():
    spec = local_specs()
    spec["hosted"] = HOSTED
    if HOSTED:  # the server's own live load is not the visitor's machine
        spec.pop("live", None)
    return spec


@app.get("/api/demo-analysis")
def api_demo_analysis():
    """No-upload demo: Pandas read_csv + NumPy + Matplotlib on sample history.

    Loads data/sample_history.csv (24 months), analyses it and returns a full
    result-shaped dict, so the same frontend render() can display it.
    Works on any machine — ideal for the instructor demo.
    """
    return demo_analysis(BASE)


@app.get("/api/export/csv")
def api_export_csv():
    """Forecast CSV for the demo data (Pandas DataFrame.to_csv)."""
    csv_text = demo_forecast_csv(BASE)
    return Response(content=csv_text, media_type="text/csv",
                    headers={"Content-Disposition":
                             "attachment; filename=longevity-forecast.csv"})


@app.post("/api/analyze")
async def analyze(battery: Optional[UploadFile] = File(None), dxdiag: Optional[UploadFile] = File(None),
                  age_years: str = Form(""), hours: str = Form(""), habit: str = Form("normal"),
                  storage: str = Form("ssd"), free: str = Form(""), tbw: str = Form(""),
                  written: str = Form(""), cycles: str = Form(""), dust: str = Form("normal"),
                  paste_age_years: str = Form(""), use_local: str = Form(""),
                  client_cores: str = Form(""), client_ram_gb: str = Form(""), client_gpu: str = Form(""),
                  client_platform: str = Form(""), client_battery_pct: str = Form(""),
                  client_plugged: str = Form("")):
    bat, spec = None, {}
    if battery and battery.filename:
        bat = parse_battery_report(decode(await battery.read()))
    if dxdiag and dxdiag.filename:
        spec = parse_dxdiag(decode(await dxdiag.read()))
    if use_local:
        # Hosted: only what the browser reported. Local: the real machine.
        loc = (client_spec(client_cores, client_ram_gb, client_gpu, client_platform,
                           client_battery_pct, client_plugged) if HOSTED else local_specs())
        lb = loc.pop("battery", None)
        for k, v in loc.items():
            if not spec.get(k):
                spec[k] = v
        if not (bat and bat.get("design")) and lb:
            bat = lb
    p = {"age_years": fl(age_years), "hours": fl(hours), "habit": habit if habit in
         ("always_plugged", "normal", "careful") else "normal",
         "storage": storage if storage in ("nvme", "ssd", "hdd") else "ssd",
         "free": fl(free) if fl(free) is not None else spec.get("free_pct"), "tbw": fl(tbw),
         "written": fl(written), "cycles": fl(cycles), "dust": dust if dust in ("low", "normal", "high") else "normal",
         "paste_age_years": fl(paste_age_years)}
    res = analyze_core(bat, spec, p)
    if HOSTED and use_local:
        res["notes"].append("النسخة الأونلاين: المواصفات جاية من المتصفح، وسعة البطارية وحالة القرص "
                            "والحرارة محتاجين battery-report.html و dxdiag.txt أو تشغيل app.py محليًا.")
    return res


PS_SCRIPT = r"""
[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ErrorActionPreference='SilentlyContinue'; $o=@{};
$o.cpu=Get-CimInstance Win32_Processor|Select-Object -First 1 Name,NumberOfLogicalProcessors,MaxClockSpeed;
$o.gpu=@(Get-CimInstance Win32_VideoController|Select-Object Name,AdapterRAM);
$b=Get-CimInstance Win32_BIOS; if($b.ReleaseDate){$o.bios=$b.ReleaseDate.ToString('yyyy-MM-dd')};
$o.sys=Get-CimInstance Win32_ComputerSystem|Select-Object Manufacturer,Model;
$o.os=(Get-CimInstance Win32_OperatingSystem).Caption;
$o.ram=@(Get-CimInstance Win32_PhysicalMemory|Select-Object Capacity,Speed);
$o.disks=@(Get-PhysicalDisk|ForEach-Object{$r=$_|Get-StorageReliabilityCounter;[pscustomobject]@{Name=$_.FriendlyName;Media=[string]$_.MediaType;Bus=[string]$_.BusType;Size=$_.Size;Wear=$r.Wear;POH=$r.PowerOnHours;Temp=$r.Temperature;Err=([int64]$r.ReadErrorsTotal+[int64]$r.WriteErrorsTotal)}});
$o.smart=@(Get-CimInstance -Namespace root/wmi -Class MSStorageDriver_FailurePredictStatus -ErrorAction SilentlyContinue|Select-Object PredictFailure,Reason,InstanceName);
$o.drive=@(Get-CimInstance Win32_DiskDrive|Select-Object Model,Status,MediaType);
$o.thermal=@(Get-CimInstance -Namespace root/wmi -Class MSAcpi_ThermalZoneTemperature -ErrorAction SilentlyContinue|Select-Object CurrentTemperature,InstanceName);
$o|ConvertTo-Json -Depth 4 -Compress
"""


def ps(cmd: str, timeout: int = 60) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                           capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def L(x):
    return x if isinstance(x, list) else ([x] if x else [])


def collect_windows():
    """Reads real hardware data with the permissions of the user running the server."""
    spec = local_specs()
    lb = spec.pop("battery", None)
    try:
        d = json.loads(ps(PS_SCRIPT))
    except Exception:
        d = {}
    c = d.get("cpu") or {}
    if c.get("Name"):
        spec["cpu"] = c["Name"].strip()
        spec["cores"] = c.get("NumberOfLogicalProcessors") or spec.get("cores")
        if c.get("MaxClockSpeed"):
            spec["ghz"] = round(c["MaxClockSpeed"] / 1000, 2)
    g = L(d.get("gpu"))
    if g:
        spec["gpus"] = [x["Name"] for x in g if x.get("Name")]
        spec["vram_gb"] = round(max((x.get("AdapterRAM") or 0) for x in g) / 2 ** 30, 1)
    if d.get("bios"):
        spec["bios_iso"] = d["bios"]
    s = d.get("sys") or {}
    spec["model"] = " ".join(x for x in (s.get("Manufacturer"), s.get("Model")) if x)
    if d.get("os"):
        spec["os"] = d["os"]
    if not spec.get("ram_gb"):
        cap = sum((x.get("Capacity") or 0) for x in L(d.get("ram")))
        if cap:
            spec["ram_gb"] = round(cap / 2 ** 30, 1)
    disks = L(d.get("disks"))
    if disks:
        k = next((x for x in disks if x.get("Wear") is not None), disks[0])
        t = "nvme" if "NVMe" in (k.get("Bus") or "") else "hdd" if "HDD" in (k.get("Media") or "") else "ssd"
        spec["disk"] = {"name": k.get("Name"), "type": t, "wear": k.get("Wear"), "poh": k.get("POH"),
                        "temp": k.get("Temp"), "errors": k.get("Err") or 0}
    # SMART failure prediction (needs Administrator on most machines)
    sm = L(d.get("smart"))
    if sm:
        pred = next((x for x in sm if x.get("PredictFailure")), sm[0])
        spec["disk"] = spec.get("disk") or {}
        spec["disk"]["smart_predict"] = bool(pred.get("PredictFailure"))
        spec["disk"]["smart_reason"] = pred.get("Reason")
    dr = L(d.get("drive"))
    if dr and dr[0].get("Status"):
        spec["disk"] = spec.get("disk") or {}
        spec["disk"]["drive_status"] = dr[0]["Status"]
    # Thermal zone: CurrentTemperature is Kelvin*10 -> Celsius (never invented)
    th = L(d.get("thermal"))
    for z in th:
        try:
            c = float(z.get("CurrentTemperature")) / 10 - 273.15
        except (TypeError, ValueError):
            continue
        if 0 < c < 125:
            spec["thermal_zone_c"] = round(c, 1)
            spec["thermal_zone_src"] = "MSAcpi_ThermalZoneTemperature"
            break
    bat = None
    tmp = os.path.join(tempfile.gettempdir(), "llm-battery.html")
    try:
        subprocess.run(["powercfg", "/batteryreport", "/output", tmp], capture_output=True, timeout=60)
        if os.path.exists(tmp):
            with open(tmp, "rb") as fh:
                bat = parse_battery_report(decode(fh.read()))
            os.remove(tmp)
    except Exception:
        pass
    if not (bat and bat.get("design")):
        bat = lb
    return bat, spec


@app.post("/api/scan")
async def scan(age_years: str = Form(""), hours: str = Form(""), habit: str = Form("normal"),
               dust: str = Form("normal"), paste_age_years: str = Form(""), tbw: str = Form(""),
               written: str = Form(""), cycles: str = Form(""), free: str = Form(""),
               client_cores: str = Form(""), client_ram_gb: str = Form(""), client_gpu: str = Form(""),
               client_platform: str = Form(""), client_battery_pct: str = Form(""),
               client_plugged: str = Form("")):
    extra = []
    if HOSTED:
        # Never analyse the server's own hardware: use what the browser reports.
        spec = client_spec(client_cores, client_ram_gb, client_gpu, client_platform,
                           client_battery_pct, client_plugged)
        bat = None
        extra.append("إنت فاتح النسخة الأونلاين: السيرفر بيشوف بيانات السيرفر مش لابتوبك، "
                     "فالأرقام هنا جاية من المتصفح (أنوية المعالج، الرامات، كارت الشاشة، نسبة البطارية). "
                     "المتصفح مش بيوصّل سعة البطارية أو Wear القرص أو الحرارة. "
                     "للفحص الكامل: شغّل python app.py على اللابتوب، أو ارفع battery-report.html "
                     "و dxdiag.txt من الإعدادات المتقدمة.")
        if spec.get("ram_gb"):
            extra.append("المتصفح بيقول الرامات 8GB كحد أقصى: لو جهازك فيه أكتر، اكتب الرقم الصح في "
                         "«الرامات (GB)» جوه الإعدادات المتقدمة قبل الفحص.")
    elif platform.system() == "Windows":
        bat, spec = await run_in_threadpool(collect_windows)
    else:
        spec = local_specs()
        bat = spec.pop("battery", None)
        extra.append("الفحص العميق (Wear/BIOS/تقرير البطارية) مدعوم على ويندوز فقط، وده فحص أساسي.")
    dk = spec.get("disk") or {}
    p = {"age_years": fl(age_years), "hours": fl(hours),
         "habit": habit if habit in ("always_plugged", "normal", "careful") else "normal",
         "dust": dust if dust in ("low", "normal", "high") else "normal",
         "storage": dk.get("type", "ssd"),
         "free": fl(free) if fl(free) is not None else spec.get("free_pct"),
         "tbw": fl(tbw), "written": fl(written), "cycles": fl(cycles), "paste_age_years": fl(paste_age_years)}
    res = analyze_core(bat, spec, p)
    res["notes"] += extra
    if not (bat and bat.get("design")) and not HOSTED:
        res["notes"].append("لم يتم العثور على بطارية (جهاز مكتبي؟) أو الفحص محتاج صلاحيات Administrator.")
    if HOSTED and p.get("free") is None:
        res["notes"].append("مساحة التخزين الفاضية مش مقروءة من المتصفح: اكتب النسبة في «إعدادات "
                            "متقدمة» عشان تقدير الكتابة على القرص يبقى أدق.")
    if platform.system() == "Windows" and dk.get("wear") is None:
        res["notes"].append("قراءة Wear للقرص غير متاحة: شغّل السيرفر كـ Administrator لنتيجة أدق.")
    return res


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
