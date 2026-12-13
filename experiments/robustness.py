"""Robustness summaries per run (ANALYSIS_PLAN change log E5; exploratory). Aggregate-only output.

    python experiments/robustness.py --runs "<root>/real_*" --out <report dir>
For each run with eval/per_row.npz: forecast rows, median CRPS, mean CRPS, mean CRPS excluding the worst 1% of rows,
counts of forecasts with absolute percentage error > 100 / 300 / 1000 % and absolute error > 100 / 1000 mg/L (cells 1-10 shown as "<11").
Separately for before-any-level (k = 0) and after-level (k >= 1) rows.
"""
import argparse
import glob
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", action="append", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sup = lambda n: "<11" if 0 < n < 11 else str(n)  # noqa: E731

L = ["# Robustness summaries (exploratory; E5)", "",
     "| run | forecasts | rows | median CRPS | mean CRPS | mean CRPS excl. worst 1% | APE>100% | APE>300% | APE>1000% | abs err>100 mg/L | abs err>1000 mg/L |",
     "|---" * 11 + "|"]
for pat in a.runs:
    for d in sorted(glob.glob(pat)):
        for ev in sorted(Path(d).glob("eval*/per_row.npz")):
            z = np.load(ev)
            keys = sorted({k.split("__")[0] for k in z.files if k.endswith("__crps")})
            for key in keys:
                crps, ape, se = z[f"{key}__crps"], z[f"{key}__ape"], z[f"{key}__se"]
                for part, sel in (("before any level", z["k"] == 0), ("after levels", z["k"] > 0)):
                    c, e, ae = crps[sel], ape[sel], np.sqrt(se[sel])
                    ok = ~np.isnan(c)
                    if ok.sum() < 30:
                        continue
                    c = c[ok]
                    q99 = np.quantile(c, 0.99)
                    L.append(f"| {key} ({ev.parent.name}) | {part} | {ok.sum()} | {np.median(c):.3f} | {c.mean():.3f} | "
                             f"{c[c <= q99].mean():.3f} | {sup(int(np.nansum(e > 100)))} | {sup(int(np.nansum(e > 300)))} | "
                             f"{sup(int(np.nansum(e > 1000)))} | {sup(int(np.nansum(ae > 100)))} | {sup(int(np.nansum(ae > 1000)))} |")
(out / "robustness.md").write_text("\n".join(L), encoding="utf-8")
print("written", out / "robustness.md", len(L) - 4, "rows")
