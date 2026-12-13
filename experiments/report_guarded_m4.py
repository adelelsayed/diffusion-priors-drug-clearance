"""Guarded black box (sensitivity, investigator-approved 2026-11-11): clip M4's forecast draws to a physiological range and re-score.

    python experiments/report_guarded_m4.py --test <real_test.pt> --m4 "<runs>/real_m4_s*" --fm "<runs>/real_main_s*" --out <dir>
For every finished M4 seed: rebuild its 128 predictive draws from the saved quantiles (eval/q_test.npz; the same inverse-CDF
rule as run_blackbox.py), then score (a) unguarded and (b) guarded = draws clipped to [0.1, 80] mg/L (the cohort excludes
levels > 80). Also: paired per-course CRPS comparison guarded-M4 vs FM (seed-matched), and counts of forecasts off by
more than 100 mg/L. Aggregate-only output (cells 1-10 suppressed).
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

ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--m4", required=True)
ap.add_argument("--fm", required=True)
ap.add_argument("--lo", type=float, default=0.1)
ap.add_argument("--hi", type=float, default=80.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sup = lambda v: "<11" if 0 < v < 11 else str(v)  # noqa: E731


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


d = torch.load(a.test, weights_only=False)
S.set_groups(data=d)
fm_runs = {re.search(r"_s(\d+)$", p.rstrip("/\\")).group(1): Path(p) for p in glob.glob(a.fm)
           if (Path(p) / "eval" / "per_row.npz").exists()}
L = ["# Guarded black box: forecasts clipped to [%g, %g] mg/L (sensitivity analysis)" % (a.lo, a.hi), "",
     "| M4 seed | version | CRPS after levels | R2 after | MAPE % after | cov80 | CRPS before any level | R2 before | forecasts off >100 mg/L |",
     "|---" * 9 + "|"]
res, paired = {}, []
for p in sorted(glob.glob(a.m4)):
    qf = Path(p) / "eval" / "q_test.npz"
    if not qf.exists():
        continue
    s = re.search(r"_s(\d+)$", p.rstrip("/\\")).group(1)
    z = np.load(qf)
    course, kk = torch.tensor(z["course"]), torch.tensor(z["k"])
    y = d["lev_v"][course, kk]
    cens = d["lev_cens"][course, kk]
    base = draws(torch.tensor(z["q"]).float(), torch.tensor(z["qs"]).float(), seed=int(s))
    for ver, ys in (("unguarded", base), ("guarded", base.clamp(a.lo, a.hi))):
        g = torch.Generator().manual_seed(0)
        bay, apr = kk > 0, kk == 0
        mb = mt.level_metrics(ys[bay], y[bay], cens[bay], g)
        ma = mt.level_metrics(ys[apr], y[apr], cens[apr], g)
        pr = mt.per_row(ys, y, cens)
        big = int(np.nansum(np.sqrt(pr["se"].numpy()) > 100))
        res[f"s{s}|{ver}"] = {"bayesian": mb, "a_priori": ma, "big_errors": big}
        L.append(f"| {s} | {ver} | {mb['CRPS']:.3f} | {mb['R2']:.3f} | {mb['MAPE']:.1f} | {mb['cov80']:.2f} | {ma['CRPS']:.3f} | "
                 f"{ma['R2']:.3f} | {sup(big)} |")
        if ver == "guarded" and s in fm_runs:
            zf = np.load(fm_runs[s] / "eval" / "per_row.npz")
            assert np.array_equal(zf["course"], z["course"]) and np.array_equal(zf["k"], z["k"]), "row order differs"
            key = [k for k in zf.files if k.endswith("__crps")][0]
            b = (kk > 0).numpy()
            pp = S.paired(pr["crps"].numpy()[b], zf[key][b], z["course"][b])
            paired.append((s, pp))
if paired:
    L += ["", "## Guarded M4 vs FM (same seed, paired per course, forecasts after levels; negative = guarded M4 better)", "",
          "| seed | CRPS diff | 95% CI | rel % | courses where guarded M4 better | Wilcoxon p |", "|---" * 6 + "|"]
    for s, pp in paired:
        L.append(f"| {s} | {pp['diff']:+.3f} | [{pp['ci95'][0]:+.3f}, {pp['ci95'][1]:+.3f}] | {pp['rel_diff_pct']:+.1f} | "
                 f"{pp['frac_courses_better']:.2f} | {pp['p']:.2g} |")
        res[f"paired_vs_fm|s{s}"] = pp
ckpt.atomic_json(res, out / "guarded_m4.json")
ckpt.atomic_text("\n".join(L), out / "guarded_m4.md")
print("\n".join(L))
