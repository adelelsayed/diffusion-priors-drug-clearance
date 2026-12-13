"""Arm C report: black-box-guided FM. Per seed, lambda is chosen on VALIDATION (lambda = 0 = unguided FM is a candidate);
the TEST result is reported for that lambda only, with a paired per-course comparison against unguided FM.

    python experiments/report_guided.py --val "<runs>/guided_val_s*" --test "<runs>/guided_test_s*" --out <dir>
Aggregate-only output (means, CIs, p-values).
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, stats as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def lam_of(name):
    m = re.match(r"FMG([0-9.]+)_", name)
    return float(m.group(1)) if m else 0.0


def seed_of(path):
    m = re.search(r"_s(\d+)$", path.rstrip("/\\"))
    return m.group(1) if m else "0"


vals, tests, tdir = {}, {}, {}
for pat in a.val.split(";"):
    for p in sorted(glob.glob(pat)):
        if (Path(p) / "metrics.json").exists():
            vals.setdefault(seed_of(p), {}).update(json.loads((Path(p) / "metrics.json").read_text()))
for pat in a.test.split(";"):
    for p in sorted(glob.glob(pat)):
        if (Path(p) / "metrics.json").exists():
            m = json.loads((Path(p) / "metrics.json").read_text())
            tests.setdefault(seed_of(p), {}).update(m)
            for k in m:
                tdir[(seed_of(p), k)] = Path(p)
L = ["# Arm C: black-box-guided FM (lambda chosen on validation)", "",
     "| seed | chosen lambda | val CRPS (FM -> chosen) | test CRPS after levels FM | guided | rel % | 95% CI (per course) | Wilcoxon p | test CRPS before any level FM | guided | cov80 after FM | guided | width80 FM | guided |",
     "|---" * 14 + "|"]
res = {}
for s in sorted(set(vals) & set(tests)):
    v = vals[s]
    by_lam = {lam_of(k): (k, m["bayesian"]["CRPS"]) for k, m in v.items()}
    lam = min(by_lam, key=lambda l: by_lam[l][1])
    tm = tests[s]
    fm_key = next(k for k in tm if lam_of(k) == 0.0)
    g_key = next(k for k in tm if lam_of(k) == lam)
    zf = np.load(tdir[(s, fm_key)] / "per_row.npz")
    z = np.load(tdir[(s, g_key)] / "per_row.npz")
    S.set_groups_npz(z)
    bay = z["k"] > 0
    pr = S.paired(z[f"{g_key}__crps"][bay], zf[f"{fm_key}__crps"][bay], z["course"][bay])
    res[s] = {"lambda": lam, "val_fm": by_lam[0.0][1], "val_chosen": by_lam[lam][1], "test_fm": tm[fm_key]["bayesian"]["CRPS"],
              "test_guided": tm[g_key]["bayesian"]["CRPS"], "paired": pr,
              "apriori_fm": tm[fm_key]["a_priori"]["CRPS"], "apriori_guided": tm[g_key]["a_priori"]["CRPS"]}
    L.append(f"| {s} | {lam:g} | {by_lam[0.0][1]:.3f} -> {by_lam[lam][1]:.3f} | {res[s]['test_fm']:.3f} | {res[s]['test_guided']:.3f} | "
             f"{pr['rel_diff_pct']:+.1f} | [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}] | {pr['p']:.2g} | "
             f"{res[s]['apriori_fm']:.3f} | {res[s]['apriori_guided']:.3f} | {tm[fm_key]['bayesian']['cov80']:.2f} | {tm[g_key]['bayesian']['cov80']:.2f} | "
             f"{tm[fm_key]['bayesian']['width80']:.1f} | {tm[g_key]['bayesian']['width80']:.1f} |")
    res[s]["cov80_fm"], res[s]["cov80_guided"] = tm[fm_key]["bayesian"]["cov80"], tm[g_key]["bayesian"]["cov80"]
    res[s]["all_lambdas_test"] = {lam_of(k): (m["bayesian"]["CRPS"], m["bayesian"]["cov80"]) for k, m in tm.items()}
if res:
    f = [r["test_fm"] for r in res.values()]
    g = [r["test_guided"] for r in res.values()]
    sm = S.seed_summary(g, f)
    L += ["", f"Seed-level: guided {np.mean(g):.3f} vs FM {np.mean(f):.3f} after levels; guided better in {sm.get('seed_wins')}/{len(g)} seeds "
          f"(exact sign test p = {sm.get('sign_test_p', float('nan')):.3g})."]
if res:
    lams = sorted({l for r in res.values() for l in r["all_lambdas_test"]})
    L += ["", "## Every lambda on the test set (mean over seeds; for transparency, the choice above was made on validation)", "",
          "| lambda | CRPS after levels | 80% coverage after levels |", "|---|---|---|"]
    for l in lams:
        xs = [r["all_lambdas_test"][l] for r in res.values() if l in r["all_lambdas_test"]]
        L.append(f"| {l:g} | {np.mean([x[0] for x in xs]):.3f} | {np.mean([x[1] for x in xs]):.2f} |")
ckpt.atomic_json(res, out / "guided.json")
ckpt.atomic_text("\n".join(L), out / "guided.md")
print("\n".join(L))
