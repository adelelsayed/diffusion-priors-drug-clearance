"""Pre-specified subgroup analysis (ANALYSIS_PLAN.md section 6): descriptive, per-course paired differences.

    python experiments/subgroups.py --data data/synth/test2k_s202.pt --baselines runs/eval_baselines \
        --group "FM=runs/main_n11k_s*" --ref B0_PopPK_tvCrCl_IOV --out runs/report_main
Subgroups:
  ICU vs ward; level index k (2, 3, >=4; Bayesian rows only); prior-year SCr available;
  AKI at start (admission SCr >= 1.5 x prior-year SCr, only where prior is available);
  SCr values seen before the cut-off (tertiles).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import stats as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--baselines", required=True)
ap.add_argument("--group", action="append", default=[])
ap.add_argument("--ref", default="B0_PopPK_tvCrCl_IOV")
ap.add_argument("--loss", default="crps")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def load(p):
    z = np.load(p)
    m = {}
    for key in z.files:
        if "__" in key:
            name, metric = key.split("__", 1)
            m.setdefault(name, {})[metric] = z[key]
    return z["course"], z["k"], m


course, kk, methods = load(Path(a.baselines) / "per_row.npz")
for spec in a.group:
    g, pat = spec.split("=", 1)
    mem = []
    for d in sorted(glob.glob(pat)):
        f = Path(d) / "eval" / "per_row.npz"
        if f.exists():
            c2, k2, m2 = load(f)
            assert np.array_equal(c2, course) and np.array_equal(k2, kk)
            mem.append(list(m2.values())[0])
    if mem:
        methods[g] = {l: np.nanmean(np.stack([m[l] for m in mem]), 0) for l in mem[0]}

d = torch.load(a.data, weights_only=False)
S.set_groups(data=d)
names = d["cov_names"]
X, M = d["X"].numpy(), d["M"].numpy()
icu = X[:, names.index("icu")] > 0
prior_ok = M[:, names.index("scr_prior")] > 0
aki0 = prior_ok & (X[:, names.index("scr_adm")] >= 1.5 * np.where(prior_ok, X[:, names.index("scr_prior")], np.inf))
cut = d["lev_t"].numpy()[course, kk]
scr_t = d["scr_t"].numpy()[course]
n_scr = ((scr_t > -900) & (scr_t <= cut[:, None])).sum(1)
t1, t2 = np.quantile(n_scr, [1 / 3, 2 / 3])

bayes = kk > 0
defs = {
    "all Bayesian": bayes,
    "ICU": bayes & icu[course], "ward": bayes & ~icu[course],
    "k=2": kk == 1, "k=3": kk == 2, "k>=4": kk >= 3,
    "prior-year SCr available": bayes & prior_ok[course], "no prior-year SCr": bayes & ~prior_ok[course],
    "AKI at start": bayes & aki0[course], "no AKI at start (prior available)": bayes & prior_ok[course] & ~aki0[course],
    f"SCr before cut-off <= {t1:.0f}": bayes & (n_scr <= t1),
    f"SCr before cut-off {t1:.0f}-{t2:.0f}": bayes & (n_scr > t1) & (n_scr <= t2),
    f"SCr before cut-off > {t2:.0f}": bayes & (n_scr > t2),
}
ref = methods[a.ref]
res = {}
L = [f"# Subgroups: {a.loss}, per-course paired difference vs {a.ref} (descriptive; not adjusted)", "",
     "| method | subgroup | courses | forecasts | method mean | ref mean | diff | 95% CI | rel % |", "|---" * 9 + "|"]
for name, m in methods.items():
    if name == a.ref or a.loss not in m:
        continue
    for sg, sel in defs.items():
        if sel.sum() < 30 or len(np.unique(course[sel])) < 11:   # small-cell suppression (PhysioNet DUA)
            continue
        r = S.paired(m[a.loss][sel], ref[a.loss][sel], course[sel], n_boot=1000)
        r["n_forecasts"] = int(sel.sum())
        res[f"{name}|{sg}"] = r
        L.append(f"| {name} | {sg} | {r['n_courses']} | {r['n_forecasts']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | "
                 f"{r['diff']:.3f} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | {r['rel_diff_pct']:.1f} |")
(out / f"subgroups_{a.loss}.json").write_text(json.dumps(res, indent=1))
(out / f"subgroups_{a.loss}.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
