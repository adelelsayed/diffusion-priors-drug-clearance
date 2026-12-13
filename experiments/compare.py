"""Results tables + statistical tests from evaluation outputs.

Pairs every method with a reference (default B0) on the identical forecast rows, aggregates per
course, and reports mean difference, paired bootstrap 95% CI, Wilcoxon p, Holm-adjusted p, and
seed-level summaries for run groups (e.g. main_n11k_s*).

    python experiments/compare.py --baselines runs/eval_baselines --runs "runs/main_n11k_s*" --out runs/report_main
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import stats as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--baselines", default=str(ROOT / "runs/eval_baselines"))
ap.add_argument("--runs", action="append", default=[], help="glob(s) of run dirs with eval/")
ap.add_argument("--ref", default="B0_PopPK_tvCrCl_IOV")
ap.add_argument("--out", required=True)
ap.add_argument("--group", action="append", default=[], help="NAME=GLOB: seed-averaged method group, e.g. FM=runs/main_n11k_s*")
ap.add_argument("--contrast", action="append", default=[], help="A:B pre-specified contrast between groups/methods (A minus B)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

LOSSES = [("ape", "level APE %"), ("crps", "level CRPS"), ("se", "level squared error"),
          ("auc24_ape", "AUC24 APE %"), ("logcl_next24_mse", "log-CL MSE next 24 h")]
PARTS = {"a_priori": lambda k: k == 0, "bayesian": lambda k: k > 0}


def load(npz_path):
    z = np.load(npz_path)
    methods = {}
    for key in z.files:
        if "__" in key:
            m, metric = key.split("__", 1)
            methods.setdefault(m, {})[metric] = z[key]
    return z["course"], z["k"], methods


course, kk, base = load(Path(a.baselines) / "per_row.npz")
print("patient-cluster inference:", S.set_groups_npz(np.load(Path(a.baselines) / "per_row.npz")))
base_metrics = json.loads((Path(a.baselines) / "metrics.json").read_text())
methods = dict(base)
summary_metrics = dict(base_metrics)
run_dirs = sorted({d for g in a.runs for d in glob.glob(g)})
for d in run_dirs:
    ev = Path(d) / "eval"
    if not (ev / "per_row.npz").exists():
        print("skip (no eval yet):", d)
        continue
    c2, k2, m2 = load(ev / "per_row.npz")
    assert np.array_equal(c2, course) and np.array_equal(k2, kk), f"forecast rows differ for {d}"
    methods.update(m2)
    summary_metrics.update(json.loads((ev / "metrics.json").read_text()))

ref = methods[a.ref]
tests = {}
for name, m in methods.items():
    if name == a.ref:
        continue
    for part, sel in PARTS.items():
        rows = sel(kk)
        for loss, _ in LOSSES:
            if loss not in m or loss not in ref:
                continue
            r = S.paired(m[loss][rows], ref[loss][rows], course[rows])
            tests[f"{name}|{part}|{loss}"] = r
holm = S.holm({k: v["p"] for k, v in tests.items()})
for k in tests:
    tests[k]["holm_p"] = holm[k]

# seed groups: strip trailing _s<digit>
groups = {}
for name in summary_metrics:
    if name.startswith("FM_") and "_s" in name:
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(name)
seed_tab = {}
for g, names in groups.items():
    for part in PARTS:
        for metric in ("MAPE", "RMSE", "R2", "CRPS", "cov80", "cov95", "AUC24_MAPE", "logCL_RMSE_next24h"):
            vals = [summary_metrics[n][part].get(metric) for n in names]
            refv = [summary_metrics[a.ref][part].get(metric)] * len(vals)
            if None in vals:
                continue
            if metric in ("cov80", "cov95"):   # calibration: distance from nominal, lower is better
                nom = 0.80 if metric == "cov80" else 0.95
                vals = [abs(v - nom) for v in vals]
                refv = [abs(v - nom) for v in refv]
                metric = metric + "_abs_err"
            lower_better = metric not in ("R2",)
            sv = S.seed_summary(vals if lower_better else [-v for v in vals], refv if lower_better else [-v for v in refv])
            if not lower_better:
                sv["mean"] = -sv["mean"]
            seed_tab[f"{g}|{part}|{metric}"] = {**sv, "ref": refv[0]}

# ---- pre-specified seed-averaged contrasts (ANALYSIS_PLAN.md section 4) ----------------------------
group_rows = {}
for spec in a.group:
    gname, pat = spec.split("=", 1)
    members = []
    for d in sorted(glob.glob(pat)):
        ev = Path(d) / "eval" / "per_row.npz"
        if ev.exists():
            c2, k2, m2 = load(ev)
            assert np.array_equal(c2, course) and np.array_equal(k2, kk)
            members.append(list(m2.values())[0])
    if members:
        group_rows[gname] = {loss: np.nanmean(np.stack([m[loss] for m in members]), 0)
                             for loss in members[0] if all(loss in m for m in members)}
        group_rows[gname]["_n_seeds"] = len(members)
contrasts = {}
for spec in a.contrast:
    A, B = spec.split(":")
    ra = group_rows.get(A) or methods.get(A)
    rb = group_rows.get(B) or methods.get(B)
    if ra is None or rb is None:
        print("contrast skipped (missing):", spec)
        continue
    for part, sel in PARTS.items():
        rows = sel(kk)
        for loss, _ in LOSSES:
            if loss in ra and loss in rb:
                contrasts[f"{A} vs {B}|{part}|{loss}"] = S.paired(ra[loss][rows], rb[loss][rows], course[rows])
if contrasts:
    ch = S.holm({k: v["p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p_contrasts"] = ch[k]
(out / "contrasts.json").write_text(json.dumps({"groups": {g: v["_n_seeds"] for g, v in group_rows.items()},
                                                "contrasts": contrasts}, indent=1))
(out / "tests.json").write_text(json.dumps(tests, indent=1))
(out / "seeds.json").write_text(json.dumps(seed_tab, indent=1))
# v3: aggregate headline metrics per method (row-level, as in metrics.json; no PIT histograms) for the paper filler
(out / "metrics_summary.json").write_text(json.dumps({m: {p_: {k: v for k, v in r[p_].items() if not isinstance(v, list)}
                                                          for p_ in ("a_priori", "bayesian") if p_ in r}
                                                      for m, r in summary_metrics.items()}, indent=1))

# markdown report
L = ["# Results vs " + a.ref, "", "## Headline metrics (test set)", "",
     "| method | part | MAPE | RMSE | R2 | CRPS | cov80 | cov95 | AUC24 MAPE | logCL RMSE next24h |", "|---" * 10 + "|"]
for name, r in summary_metrics.items():
    for part in PARTS:
        x = r[part]
        L.append(f"| {name} | {part} | {x['MAPE']:.1f} | {x['RMSE']:.2f} | {x['R2']:.3f} | {x['CRPS']:.3f} | "
                 f"{x['cov80']:.3f} | {x['cov95']:.3f} | {x.get('AUC24_MAPE', float('nan')):.1f} | {x.get('logCL_RMSE_next24h', float('nan')):.3f} |")
L += ["", "## Paired tests vs " + a.ref + " (per-course means; negative diff = better than reference)", "",
      "| method | part | loss | diff | 95% CI | rel % | courses better | Wilcoxon p | Holm p |", "|---" * 9 + "|"]
for k, r in tests.items():
    name, part, loss = k.split("|")
    L.append(f"| {name} | {part} | {loss} | {r['diff']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | "
             f"{r['rel_diff_pct']:.1f} | {r['frac_courses_better']:.2f} | {r['p']:.2g} | {r['holm_p']:.2g} |")
if seed_tab:
    L += ["", "## Across seeds", "", "| group | part | metric | mean | sd | seeds | ref | seed wins | sign-test p |", "|---" * 9 + "|"]
    for k, r in seed_tab.items():
        g, part, metric = k.split("|")
        L.append(f"| {g} | {part} | {metric} | {r['mean']:.3f} | {r['sd']:.3f} | {r['n_seeds']} | {r['ref']:.3f} | "
                 f"{r.get('seed_wins', '')} | {r.get('sign_test_p', float('nan')):.3g} |")
(out / "report.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:4 + 2 * len(summary_metrics) + 2]))
print(f"... {len(tests)} paired tests -> {out / 'report.md'}")
