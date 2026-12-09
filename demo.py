"""Standalone demo (no server): runs the engine and shows NumPy / Pandas / Matplotlib output.

    python demo.py            -> prints tables, writes ./demo_output/*.png + CSVs + ZIP
"""
import os, pandas as pd
import analytics
from app import analyze_core

# Sample laptop (values like the ones parsed from battery-report.html / dxdiag.txt)
bat = {"design": 50000.0, "full": 38500.0, "cycles": 410.0}
spec = {"cpu": "Intel(R) Core(TM) i7-11800H @ 2.30GHz", "cores": 16, "ram_gb": 16.0, "gpus": ["NVIDIA GeForce RTX 3050 Ti"],
        "vram_gb": 4.0, "model": "Demo Laptop 15", "bios_iso": "2023-03-10"}
p = {"age_years": None, "hours": 8, "habit": "always_plugged", "dust": "normal", "storage": "nvme", "free": 12,
     "tbw": 300, "written": 95, "cycles": None, "paste_age_years": None}

res = analyze_core(bat, spec, p)
frames = analytics.frames(res)

pd.set_option("display.width", 160, "display.max_columns", 20)
print("\n== Components (DataFrame) =="); print(frames["components"][["title", "score", "status"]])
print("\n== Failure windows =="); print(frames["risks"][["name", "months", "years", "sev"]])
print("\n== Curve summary (describe) =="); print(frames["curve"][["overall", "ssd"]].describe().round(1))
print("\n== Monte-Carlo =="); print(pd.Series(res["mc"]).drop("hist"))

out = "demo_output"; os.makedirs(out, exist_ok=True)
rep = analytics.build_report(res)
import base64
for name, b64 in rep["charts"].items():
    open(f"{out}/{name}.png", "wb").write(base64.b64decode(b64))
for name, df in frames.items():
    df.to_csv(f"{out}/{name}.csv", encoding="utf-8-sig")
open(f"{out}/report.zip", "wb").write(analytics.build_zip(res))
print(f"\nSaved charts + CSVs + report.zip in ./{out}/")
