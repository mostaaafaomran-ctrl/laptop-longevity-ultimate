# Laptop Longevity Master — Ultimate

Estimates a laptop's remaining life from real diagnostic files, predicts failure windows with a Monte-Carlo simulation, and builds a personalised action plan — plus a full Python data-science layer for the practical project.

## Architecture

```
 battery-report.html ─┐                 ┌──────────────────────────────────────┐
 dxdiag.txt ──────────┼─► index.html ──►│ FastAPI  /api/analyze  /api/scan    │
 manual inputs ───────┘  (Chart.js,     │  ├─ parsers (battery, dxdiag)        │
 psutil / WMI (local) ──────Monte-Carlo) │  ├─ longevity engine (NumPy)         │
 sample_history.csv ───────────────────►│  ├─ Monte-Carlo (NumPy, 5,000 runs) │
                                        │  ├─ analytics.py (Pandas + Matplotlib)│
                                        │  ├─ analysis.py (demo module)        │
                                        │  └─ risk matrix + action plan        │
                                        └──────────────────────────────────────┘
```

## Data-science layer (course topics: Python, NumPy, Pandas, Matplotlib)

| Topic | Where it is used |
|---|---|
| **Python** | FastAPI backend (`app.py`), regex parsers, type hints, `zipfile`/`io`, `demo.py` |
| **NumPy** | Weighted dot product `w_vec @ scores` and 60-month curve by broadcasting in `app.py` (`analyze_core`); Monte-Carlo simulation (`default_rng`, `lognormal`, `percentile`, `histogram`) in `analytics.py — monte_carlo / mc_summary`; stats + battery slope `np.polyfit` in `analysis.py` |
| **Pandas** | DataFrames for components / failure windows / evidence / trajectory, `describe()`, `diff()`, `sort_values()`, `to_csv()` in `analytics.py — frames()`; `pd.read_csv("data/sample_history.csv")`, `groupby(status)` in `analysis.py — demo_analysis()` |
| **Matplotlib** | 4 report charts (trajectory, component health, Monte-Carlo + CDF, failure windows) in `analytics.py`; 2 demo charts in `analysis.py`; all rendered to PNG (object-oriented API / Agg) |

Two modules, two roles — no duplicated chart code for the same job:

- `analytics.py` — **the report module** for a real analysed device: `monte_carlo()`, `mc_summary()`, `frames()`, `build_report()` (4 charts + tables + stats), `build_zip()` (4 CSVs + 4 PNGs + `summary.txt`).
- `analysis.py` — **the demo module**: `demo_analysis()` loads `data/sample_history.csv` (24 months of realistic monthly health history) with Pandas, analyses it with NumPy (stats, `polyfit` slopes, threshold crossing) and draws 2 Matplotlib charts. `demo_forecast_csv()` exports the 61-month forecast as CSV.
- `demo.py` — run `python demo.py` to see the tables in the terminal and get PNG + CSV + ZIP in `demo_output/` (no server needed).

In the web page: **Monte-Carlo** section (NumPy), **معمل البيانات** section (Pandas tables + Matplotlib charts + ZIP download), **عرض تحليل تجريبي** button (no upload), and a **المكتبات المستخدمة في العملي** section mapping each library to its exact file/function.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py        # or: uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## One-click local scan (recommended, Windows)

Run the server from a terminal opened **as Administrator**, then press **Scan my laptop**. The agent reads, with your permissions:
CPU/GPU/RAM/BIOS date (CIM), per-disk Wear / power-on hours / temperature / error counters (`Get-StorageReliabilityCounter`),
and generates `powercfg /batteryreport` itself. The "source of every number" panel marks each value as measured or estimated.
Browsers cannot read your disk, which is why a local agent does the scan.

## Test with uploaded reports (Windows, CMD/PowerShell)

```bash
powercfg /batteryreport /output battery-report.html
dxdiag /t dxdiag.txt
```
Upload both files, fill the optional fields (SSD TBW and total writes from CrystalDiskInfo give the best SSD estimate), then click **Analyze**.
Tick "use local readings" to merge psutil/WMI values from the machine running the server.

## API

| Route | What it does |
|---|---|
| `GET /` | Web UI |
| `GET /api/local` | psutil/WMI readings of the machine running the server |
| `POST /api/analyze` | Analyse uploaded `battery-report.html` + `dxdiag.txt` (+ manual fields); returns score, remaining life, cards, risks, curve, actions, evidence, `model` + `mc` (Monte-Carlo) |
| `POST /api/scan` | One-click Windows scan (falls back to a basic scan on Linux/macOS) |
| `POST /api/report` | Pandas tables + 4 Matplotlib charts (base64 PNG) for a previously computed result (send the `/api/analyze` JSON back) |
| `POST /api/report.zip` | Downloadable report ZIP: `components.csv`, `risks.csv`, `evidence.csv`, `curve.csv`, 4 PNG charts, `summary.txt` |
| `GET /api/demo-analysis` | No-upload demo from `data/sample_history.csv` (Pandas + NumPy + Matplotlib) |
| `GET /api/export/csv` | 61-month forecast CSV for the demo data |

## Deploy on Vercel

This project is meant to run locally: it measures the machine it runs on, so the numbers only mean something on the laptop you run it on.

The repo does include a Vercel entrypoint (`api/index.py` wraps the FastAPI app with Mangum, `vercel.json` rewrites all routes to it, `.python-version` pins Python 3.12), but a hosted deploy does not serve the page as it stands: every request is rewritten into the Python function, so `index.html` is never served and the site answers 404 on every path. `index.html` also calls `http://127.0.0.1:8000`, and the scan endpoints read the specs of whatever machine runs the backend, so a hosted copy cannot read the visitor's hardware even if the page were served.

To demo it, run it locally (`python app.py`, see Run above) and open http://127.0.0.1:8000.

## How to demo it to the instructor

1. **Fastest, no upload:** open the site and click **«عرض تحليل تجريبي»** — it calls `GET /api/demo-analysis`, which loads `data/sample_history.csv` with Pandas, analyses it with NumPy, and draws the Matplotlib charts. Works on any machine.
2. **Real device (Windows):** run as Administrator and click **«افحص جهازي الآن»** — live CPU/GPU/RAM/BIOS, real disk Wear, self-generated battery report, Monte-Carlo P10/P50/P90.
3. **Uploaded reports:** `powercfg /batteryreport` + `dxdiag /t dxdiag.txt`, upload both, click **تحليل الملفات المرفوعة**, then **توليد تقرير Python** and **تحميل ZIP** in the data lab.
4. **No server at all:** `python demo.py` — prints the DataFrames in the terminal and writes charts + CSVs + `report.zip` into `demo_output/`.

## Model summary

- Battery: `H(t) = 100·e^(−λt)`, λ from age and cycle count, threshold 70% capacity; habit factor ×0.8 / ×1.0 / ×1.25. **When the battery report contains a capacity-history table (≥ 3 points over ≥ 30 days), the decay slope is fitted from the real history with NumPy `polyfit` and the remaining life is extrapolated linearly to 70% instead — the response marks the source as `history` vs `age`.**
- SSD: TBW consumed ÷ 0.9; write amplification grows when free space < 15%; HDD uses a 6-year mechanical model.
- Thermal: stress index from CPU TDP class (from model suffix), age, daily hours and dust; drives silicon, paste and fan windows.
- Each component maps to a 0–100 score where the replacement threshold = 40. Overall = weighted score (NumPy dot product); remaining life = 0.6·weakest + 0.4·mean.
- Monte-Carlo: 5,000 simulations perturb each component's wear rate (shared lognormal usage factor + independent unit variation); wider spread when confidence is lower. Reported as P10 / P50 / P90 and probability of failure within 12 / 24 / 36 months.
- Confidence rises with each real data source supplied; failure windows widen as it drops.

## Real data: how to get the most measured numbers (Windows)

Run the server from a terminal opened **as Administrator** — otherwise Windows hides the deepest readings and the app labels those fields as estimates instead of inventing them:

| Reading | Source | Needs Admin? | If unavailable |
|---|---|---|---|
| Battery capacity + cycles | `powercfg /batteryreport` (uploaded or self-generated) | No | No battery data — note shown |
| Battery decay slope | Capacity-history table in the report, fitted with NumPy `polyfit` (needs ≥ 3 points over ≥ 30 days) | No | Falls back to the age-based λ, labelled "تقدير من العمر" |
| Disk Wear / PowerOnHours / temp / errors | `Get-StorageReliabilityCounter` | Yes | Wear shown as "غير متاح — الكتابة تقدير" |
| SMART failure prediction | `MSStorageDriver_FailurePredictStatus` (`root/wmi`) | Yes | Labelled "غير متاح (يلزم تشغيل كـ Administrator)"; `PredictFailure = true` raises a high-priority backup/replace action |
| Disk status | `Win32_DiskDrive Status` | No | Omitted |
| Device temperature | `MSAcpi_ThermalZoneTemperature` (Kelvin×10 → °C) or `psutil.sensors_temperatures()` | Yes (WMI) | Thermal stays a model estimate from the CPU class — **no CPU temperature is ever invented** |
| Live load | `psutil`: CPU %, current frequency, battery %, plugged state, disk I/O counters | No | Omitted |

**Measured vs still estimated** (the evidence panel tags every row, and the response carries `measured_pct` = share of genuinely measured rows):

- **Measured when available:** battery capacity/cycles, battery decay slope (history fit), disk Wear, disk temperature, SMART PredictFailure, drive status, thermal-zone temperature, live CPU load/frequency, battery % now, disk I/O counters, CPU/RAM/model/BIOS date.
- **Always model estimates (labelled as such):** paste remaining, fan remaining, performance obsolescence (RAM/cores), the 60-month forecast itself, Monte-Carlo probabilities, and the overall score — these are statistical model outputs, not sensor readings.

## Notes

- `battery-report.html` parsing expects the English-language report.
- Predictions are statistical estimates, not guarantees.
- The demo history in `data/sample_history.csv` is realistic sample data, not a real device.
- One-click scan is Windows-only and needs Administrator for the disk Wear reading. On Linux/macOS (and on Vercel) `/api/scan` falls back to the basic `psutil` scan and adds a note — the upload (`/api/analyze`), report (`/api/report`, `/api/report.zip`) and demo (`/api/demo-analysis`) routes still work everywhere.
- If NumPy/Pandas/Matplotlib are not installed, the app still starts and `/api/analyze` still returns the core score, remaining life and confidence (Monte-Carlo and the report routes report themselves unavailable) instead of crashing on import.
