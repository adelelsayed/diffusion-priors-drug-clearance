"""Data-efficiency learning curve: FM vs B3 vs black box (M4) by training-set size (stratified nested subsets).

    python experiments/report_learning_curve.py --runs "<runs>/real_lc_*" --full_fm "<runs>/real_main_s*" \
        --full_b3 "<runs>/real_b3_s*" --full_m4 "<runs>/real_m4_s*" --baselines <runs>/eval_baselines --out <dir>
Per model x size: mean +/- sd over repeats of CRPS (after levels / before any level), R2, and the count of forecasts off by
> 100 mg/L. Per size: paired per-course comparison FM vs M4 and FM vs B3 (per-row losses averaged over repeats first).
PopPK baselines (training-size independent) are listed as reference lines. Aggregate-only output.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, stats as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--full_fm", required=True)
ap.add_argument("--full_b3", required=True)
ap.add_argument("--full_m4", required=True)
ap.add_argument("--full_sde", default=None, help="v3 R3.5: full-data OU runs (glob)")
ap.add_argument("--full_sde2", default=None, help="v3 R3.5: full-data OU-2vol runs (glob)")
ap.add_argument("--baselines", required=True)
ap.add_argument("--pp_lc", default=None, help="v3: glob of per-subset PopPK refit dirs (<runs>/pp_lc_*_r*); adds PopPK-refit (B0local) per size")
ap.add_argument("--out", required=True)
a = ap.parse_args()
warnings.filterwarnings("ignore", message="Mean of empty slice")     # all-censored rows -> NaN, excluded later
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sup = lambda v: "<11" if 0 < v < 11 else str(v)  # noqa: E731


def load(run_dir, method=None, sub="eval"):
    ev = Path(run_dir) / sub
    if not (ev / "metrics.json").exists():
        return None
    mj = json.loads((ev / "metrics.json").read_text())
    if method is not None and method not in mj:
        return None
    m = mj[method] if method is not None else list(mj.values())[0]
    z = np.load(ev / "per_row.npz")
    S.set_groups_npz(z)
    key = method or [k for k in z.files if k.endswith("__crps")][0].split("__")[0]
    return {"m": m, "course": z["course"], "k": z["k"], "crps": z[f"{key}__crps"], "se": z[f"{key}__se"]}


groups = {}                                            # (model, size) -> list of runs
for d in sorted(glob.glob(a.runs)):
    mt = re.search(r"real_lc_(fm|b3|m4|sde2|sde)_(\d+)_r\d+$", d.rstrip("/\\"))
    if mt and (r := load(d)):
        groups.setdefault((mt.group(1), int(mt.group(2))), []).append(r)
if a.pp_lc:                                            # PopPK refitted on exactly each training subset (v3)
    for d in sorted(glob.glob(a.pp_lc)):
        mt = re.search(r"pp_lc_(\d+)_r\d+$", d.rstrip("/\\"))
        if mt and (r := load(d, "B0local_PopPK_refit")):
            groups.setdefault(("pp", int(mt.group(1))), []).append(r)
    if r := load(a.baselines, "B0local_PopPK_refit", sub="."):          # full-data refit = size 0
        groups.setdefault(("pp", 0), []).append(r)
for model, pat in (("fm", a.full_fm), ("b3", a.full_b3), ("m4", a.full_m4), ("sde", a.full_sde), ("sde2", a.full_sde2)):
    if not pat:
        continue
    for d in sorted(glob.glob(pat)):
        if r := load(d):
            groups.setdefault((model, 0), []).append(r)            # size 0 = full training set

name = {"fm": "FM (flow + physics)", "b3": "B3 (neural Gaussian + physics)", "m4": "M4 (black box)", "pp": "PopPK refitted on the subset", "sde": "SDE (neural SDE + physics)",
        "sde2": "SDE2 (two-volatility neural SDE + physics)"}
sizes = sorted({s for _, s in groups}, key=lambda s: (s == 0, s))
L = ["# Data-efficiency learning curve (stratified nested training subsets; same full test set)", "",
     "| model | training courses | repeats | CRPS after levels | CRPS before any level | R2 after levels | forecasts off >100 mg/L |",
     "|---" * 7 + "|"]
res = {}
for model in ("fm", "b3", "m4", "sde", "sde2", "pp"):
    for s in sizes:
        rs = groups.get((model, s))
        if not rs:
            continue
        f = lambda part, k: [r["m"][part][k] for r in rs]  # noqa: E731
        big = sum(int(np.nansum(np.sqrt(r["se"]) > 100)) for r in rs)
        ms = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")  # noqa: E731
        res[f"{model}|{s}"] = {"crps": f("bayesian", "CRPS"), "crps_apriori": f("a_priori", "CRPS"), "r2": f("bayesian", "R2"), "big_errors": big}
        L.append(f"| {name[model]} | {'full' if s == 0 else s} | {len(rs)} | {ms(f('bayesian', 'CRPS'))} | {ms(f('a_priori', 'CRPS'))} | "
                 f"{ms(f('bayesian', 'R2'))} | {sup(big)} |")
bl = Path(a.baselines) / "metrics.json"
if bl.exists():
    for k, v in json.loads(bl.read_text()).items():
        if k.startswith(("B0", "M5")):
            L.append(f"| {k} (reference, no size dependence) | – | 1 | {v['bayesian']['CRPS']:.3f} | {v['a_priori']['CRPS']:.3f} | {v['bayesian']['R2']:.3f} | – |")

L += ["", "## Paired per-course comparisons at each size (negative = first model better; per-row losses averaged over repeats)", "",
      "| size | contrast | CRPS after levels: diff | 95% CI | rel % | courses where first is better | Wilcoxon p |", "|---" * 7 + "|"]
pvals = {}
for s in sizes:
    for A, B in (("fm", "m4"), ("fm", "b3"), ("fm", "pp"), ("sde", "fm"), ("sde2", "fm"), ("sde", "pp"), ("sde2", "pp")):
        ra, rb = groups.get((A, s)), groups.get((B, s))
        if not ra or not rb:
            continue
        bay = ra[0]["k"] > 0
        assert all(np.array_equal(r["course"], ra[0]["course"]) for r in ra + rb)
        la = np.nanmean(np.stack([r["crps"] for r in ra]), 0)[bay]
        lb = np.nanmean(np.stack([r["crps"] for r in rb]), 0)[bay]
        p = S.paired(la, lb, ra[0]["course"][bay])
        key = f"{A}-{B}|{s}"
        res[key] = p
        pvals[key] = p["p"]
        L.append(f"| {'full' if s == 0 else s} | {A.upper()} vs {B.upper()} | {p['diff']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | "
                 f"{p['rel_diff_pct']:+.1f} | {p['frac_courses_better']:.2f} | {p['p']:.2g} |")
if pvals:
    holm = S.holm(pvals)
    L += ["", "Holm-adjusted p (family = all size x contrast comparisons above): " +
          "; ".join(f"{k.split('|')[0]} @ {'full' if k.endswith('|0') else k.split('|')[1]}: {v:.2g}" for k, v in holm.items())]
ckpt.atomic_json(res, out / "learning_curve.json")
ckpt.atomic_text("\n".join(L), out / "learning_curve.md")
print("\n".join(L))
