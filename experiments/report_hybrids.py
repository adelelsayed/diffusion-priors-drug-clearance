"""Exploratory family (E4, E6, E8, ablations; added 2026-11-17 at the investigator's request): paired per-course CRPS contrasts,
seed-averaged, ALL Holm-adjusted together as one exploratory family. Aggregate-only output.

Methods (forecasts after levels and before any level; per-row CRPS averaged over the seeds available for each method):
  FM        real_main_s*/eval/per_row.npz
  M4        real_m4_s*/eval/per_row.npz
  M4guard   M4 draws rebuilt from real_m4_s*/eval/q_test.npz, clipped to [0.1, 80] mg/L
  M4phys    real_m4phys_s*/eval/per_row.npz
  ArmC      guided FM with lambda chosen per seed on VALIDATION (guided_val_s*, guided2_val_s*), test rows from the matching dir
  abl_*     real_abl_<name>_s*/eval/per_row.npz (contrasted with FM averaged over the SAME seeds)

    python experiments/report_hybrids.py --runs <runs_v2> --test <real_test.pt> --out <runs_v2>/report_hybrids
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, metrics as mt, stats as S  # noqa: E402

def draws(q, qs, S_=128, seed=0):
    """Inverse-CDF sampling from piecewise-linear quantiles with linear tails (as in run_blackbox.draws)."""
    gen = torch.Generator().manual_seed(seed)
    u = torch.rand(len(q), S_, generator=gen)
    nq = len(qs)
    lo_slope = (q[:, 1] - q[:, 0]) / (qs[1] - qs[0])
    hi_slope = (q[:, -1] - q[:, -2]) / (qs[-1] - qs[-2])
    idx = torch.searchsorted(qs, u.contiguous()).clamp(1, nq - 1)
    q_lo, q_hi = torch.gather(q, 1, idx - 1), torch.gather(q, 1, idx)
    x = q_lo + (u - qs[idx - 1]) / (qs[idx] - qs[idx - 1]) * (q_hi - q_lo)
    x = torch.where(u < qs[0], q[:, :1] + (u - qs[0]) * lo_slope[:, None], x)
    x = torch.where(u > qs[-1], q[:, -1:] + (u - qs[-1]) * hi_slope[:, None], x)
    return x.clamp(min=0.1)


ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--family", choices=["hybrids", "ablations", "all"], default="all")
a = ap.parse_args()
R = Path(a.runs)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
seed_of = lambda p: int(re.search(r"_s(\d+)$", str(p).rstrip("/\\")).group(1))  # noqa: E731
REF = {}


def rows_of(z):
    c, k = z["course"], z["k"]
    if not REF:
        REF["course"], REF["k"] = c, k
    assert np.array_equal(c, REF["course"]) and np.array_equal(k, REF["k"]), "forecast rows differ"


LOSSES = ("crps", "ape", "se")    # v3: every family includes all reported losses (ANALYSIS_PLAN R3); claims are made on CRPS


def crps_of(npz, key=None):
    """All losses of one method: {loss: per-row array}. key = '<method>__crps' selects the method (default: the first)."""
    z = np.load(npz)
    rows_of(z)
    key = key or [k for k in z.files if k.endswith("__crps")][0]
    pre = key[:-len("__crps")]
    return {l: z[f"{pre}__{l}"] for l in LOSSES if f"{pre}__{l}" in z.files}


per_seed = {}          # method -> {seed: per-row CRPS}
for name, pat in (("FM", "real_main_s*"), ("M4", "real_m4_s*"), ("M4phys", "real_m4phys_s*")):
    for p in sorted(glob.glob(str(R / pat))):
        f = Path(p) / "eval" / "per_row.npz"
        if f.exists():
            per_seed.setdefault(name, {})[seed_of(p)] = crps_of(f)
for p in sorted(glob.glob(str(R / "real_abl_*_s*"))):
    f = Path(p) / "eval" / "per_row.npz"
    if f.exists():
        nm = "abl_" + re.match(r"real_abl_(.+)_s\d+$", Path(p).name).group(1)
        per_seed.setdefault(nm, {})[seed_of(p)] = crps_of(f)

# guarded M4: same draw rule and seed as report_guarded_m4.py
d = torch.load(a.test, weights_only=False)
S.set_groups(data=d)
for p in sorted(glob.glob(str(R / "real_m4_s*"))):
    qf = Path(p) / "eval" / "q_test.npz"
    if not qf.exists():
        continue
    z = np.load(qf)
    rows_of(z)
    course, kk = torch.tensor(z["course"]), torch.tensor(z["k"])
    s = seed_of(p)
    ys = draws(torch.tensor(z["q"]).float(), torch.tensor(z["qs"]).float(), seed=s).clamp(0.1, 80.0)
    pr = mt.per_row(ys, d["lev_v"][course, kk], d["lev_cens"][course, kk])
    per_seed.setdefault("M4guard", {})[s] = {l: pr[l].numpy() for l in LOSSES if l in pr}

# arm C: lambda chosen on validation per seed
lam_of = lambda n: float(re.match(r"FMG([0-9.]+)_", n).group(1)) if re.match(r"FMG([0-9.]+)_", n) else 0.0  # noqa: E731
val, tdir = {}, {}
for pat in ("guided_val_s*", "guided2_val_s*"):
    for p in glob.glob(str(R / pat)):
        if (Path(p) / "metrics.json").exists():
            val.setdefault(seed_of(p), {}).update(json.loads((Path(p) / "metrics.json").read_text()))
for pat in ("guided_test_s*", "guided2_test_s*"):
    for p in glob.glob(str(R / pat)):
        if (Path(p) / "metrics.json").exists():
            for k in json.loads((Path(p) / "metrics.json").read_text()):
                tdir[(seed_of(p), lam_of(k))] = (Path(p), k)
chosen = {}
for s, v in val.items():
    lam = min(v, key=lambda k: v[k]["bayesian"]["CRPS"])
    lam = lam_of(lam)
    if (s, lam) in tdir:
        p, k = tdir[(s, lam)]
        per_seed.setdefault("ArmC", {})[s] = crps_of(p / "per_row.npz", f"{k}__crps")
        chosen[s] = lam

kk, course = REF["k"], REF["course"]
PARTS = {"after levels": kk > 0, "before any level": kk == 0}


def avg(name, seeds=None, loss="crps"):
    ss = sorted(per_seed[name]) if seeds is None else seeds
    return np.nanmean(np.stack([per_seed[name][s][loss] for s in ss]), 0), ss


HYB = [("M4", "FM"), ("ArmC", "FM"), ("M4guard", "FM"), ("M4phys", "FM"), ("M4phys", "M4"), ("ArmC", "M4guard"), ("ArmC", "M4phys"),
       ("M4phys", "M4guard")]
ABL = [(m, "FM") for m in sorted(per_seed) if m.startswith("abl_")]
# v3 analysis plan: black box/hybrids and ablations are SEPARATE Holm families (--family); 'all' reproduces the v2 report
CONTRASTS = {"hybrids": HYB, "ablations": ABL, "all": HYB + ABL}[a.family]
res = {}
for A, B in CONTRASTS:
    if A not in per_seed or B not in per_seed:
        print("skip (missing):", A, B)
        continue
    for loss in LOSSES:
        if not all(loss in per_seed[m][s] for m in (A, B) for s in per_seed[m]):
            continue
        va, sa = avg(A, loss=loss)
        vb, sb = avg(B, sa if A.startswith("abl_") else None, loss=loss)       # ablations: FM over the same seeds
        for part, sel in PARTS.items():
            key = f"{A} vs {B}|{part}" + ("" if loss == "crps" else f"|{loss}")     # CRPS keys unchanged (readers rely on them)
            res[key] = {**S.paired(va[sel], vb[sel], course[sel]), "seeds_a": sa, "seeds_b": sb, "loss": loss}
holm = S.holm({k: v["p"] for k, v in res.items()})
for k in res:
    res[k]["holm_p"] = holm[k]

L = ["# Exploratory family: hybrids, guarded black box and ablations (paired per course; Holm-adjusted together)", "",
     f"Arm C lambda chosen on validation per seed: {json.dumps({str(k): v for k, v in sorted(chosen.items())})}", "",
     "## Mean CRPS per method (seed-averaged per-row CRPS)", "", "| method | seeds | after levels | before any level |", "|---|---|---|---|"]
for m in sorted(per_seed):
    v, ss = avg(m)
    L.append(f"| {m} | {len(ss)} | {np.nanmean(v[kk > 0]):.3f} | {np.nanmean(v[kk == 0]):.3f} |")
L += ["", "## Seed-level CRPS after levels (one value per seed)", "", "| method | per seed | mean ± sd |", "|---|---|---|"]
for m in sorted(per_seed):
    xs = [float(np.nanmean(per_seed[m][s]["crps"][kk > 0])) for s in sorted(per_seed[m])]
    L.append(f"| {m} | {', '.join(f'{x:.3f}' for x in xs)} | {np.mean(xs):.3f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:.3f} |")
L += ["", "## Contrasts (A minus B; negative = A better)", "",
      "| contrast | part | diff | 95% CI | rel % | courses where A better | p (permutation if clustered) | Holm p (whole family) |", "|---" * 8 + "|"]
for k, v in res.items():
    c, part = k.split("|")[:2]
    part = part + ("" if v["loss"] == "crps" else f" ({v['loss']})")
    L.append(f"| {c} | {part} | {v['diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['rel_diff_pct']:+.1f} | "
             f"{v['frac_courses_better']:.2f} | {v['p']:.2g} | {v['holm_p']:.2g} |")
ckpt.atomic_json({"chosen_lambda": chosen, "contrasts": res}, out / "hybrids.json")
ckpt.atomic_text("\n".join(L), out / "hybrids.md")
print("\n".join(L))
