"""Error attribution in the imperfect-records synthetic world: which record errors hurt which forecaster?

    python experiments/attrib_records.py --data data/synth/test2k_rec_s212.pt --eval runs/rec_fm_s0/eval --m4 runs/rec_m4_s0/eval --out runs/report_explain
Per forecast row, compares the charted dosing (rates) with the true dosing (rates_true) in the 24 h before the draw,
and uses the known draw-time error and unrecorded-loading flag. Reports per-row mean CRPS of FM, B0 and M4 in each
category (synthetic data only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--m4", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
DT = 0.25
W = int(24 / DT)

d = torch.load(a.data, weights_only=False)
z = np.load(Path(a.eval) / "per_row.npz")
zm = np.load(Path(a.m4) / "per_row.npz")
course, kk = z["course"], z["k"]
assert np.array_equal(course, zm["course"]) and np.array_equal(kk, zm["k"])
fm_key = [k for k in z.files if k.startswith("FM_") and k.endswith("__crps")][0]
b0_key = [k for k in z.files if k.startswith("B0_") and k.endswith("__crps")]
m4_key = [k for k in zm.files if k.endswith("__crps")][0]
crps = {"FM": z[fm_key], "M4": zm[m4_key]}
if b0_key:
    crps["B0"] = z[b0_key[0]]

r, rt = d["rates"].numpy(), d["rates_true"].numpy()
lt = d["lev_t"].numpy()
shift = d["rec_lev_shift"].numpy()
load = d["rec_load"].numpy()
mass_mis, shape_mis, dshift = [], [], []
for c, k in zip(course, kk):
    s = int(lt[c, k] / DT)
    w0 = max(0, s - W)
    a_, b_ = r[c, w0:s], rt[c, w0:s]
    mt = b_.sum()
    mass_mis.append(abs(a_.sum() - mt) / mt if mt > 0 else (1.0 if a_.sum() > 0 else 0.0))
    shape_mis.append(np.abs(a_ - b_).sum() / max(mt, 1e-9) if mt > 0 else 0.0)
    dshift.append(abs(shift[c, k]))
mass_mis, shape_mis, dshift = map(np.asarray, (mass_mis, shape_mis, dshift))
ld = load[course]

bay = kk > 0
cats = {
    "before any level: unrecorded loading dose": (kk == 0) & ld,
    "before any level: no unrecorded loading dose": (kk == 0) & ~ld,
    "after levels: all": bay,
    "after levels: records essentially correct (24 h mass and timing within 5%/15%, draw time within 15 min)":
        bay & (mass_mis < 0.05) & (shape_mis < 0.15) & (dshift < 0.25),
    "after levels: dose MASS wrong in last 24 h (>10%: missing/phantom/loading dose)": bay & (mass_mis > 0.10),
    "after levels: mass right but TIMING/DURATION wrong (shape >30%)": bay & (mass_mis <= 0.10) & (shape_mis > 0.30),
    "after levels: draw time off >30 min (records otherwise within 10%)": bay & (dshift > 0.5) & (mass_mis <= 0.10) & (shape_mis <= 0.30),
    "after levels: course had unrecorded loading dose": bay & ld,
}
L = ["# Error attribution, imperfect-records synthetic world (per-row mean CRPS; lower is better)", "",
     "| category | share of rows | rows | " + " | ".join(f"{m} CRPS" for m in crps) + " | M4 vs FM |", "|---" * (4 + len(crps)) + "|"]
res = {}
for name, sel in cats.items():
    vals = {m: float(np.nanmean(v[sel])) for m, v in crps.items()}
    base = (kk == 0) if name.startswith("before") else bay
    res[name] = dict(rows=int(sel.sum()), share=float(sel.sum() / max(base.sum(), 1)), **vals)
    L.append(f"| {name} | {res[name]['share']:.0%} | {sel.sum()} | " + " | ".join(f"{vals[m]:.3f}" for m in crps) +
             f" | {(vals['M4'] / vals['FM'] - 1) * 100:+.0f}% |")
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / "attribution.json").write_text(json.dumps(res, indent=1))
(Path(a.out) / "attribution.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
