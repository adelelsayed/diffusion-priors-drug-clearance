"""Where does the black box (M4) beat the physics prior (FM)?  Descriptive, aggregate-only.

    python experiments/diag_m4.py --data <real_test.pt> --a "M4=<runs>/real_m4_s*" --b "FM=<runs>/real_main_s*" --out <report dir>
Per-course paired CRPS difference (A - B) within strata of the forecast rows, plus mean PIT (0.5 = unbiased;
> 0.5 = method under-predicts) for each method. Strata with < 30 forecasts or < 11 courses are suppressed (DUA).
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
from scorepk import pk, stats as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def group(spec):
    name, pat = spec.split("=", 1)
    mem, ck = [], None
    for dd in sorted(glob.glob(pat)):
        f = Path(dd) / "eval" / "per_row.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if ck is None:
            ck = (z["course"], z["k"])
        assert np.array_equal(z["course"], ck[0]) and np.array_equal(z["k"], ck[1])
        key = [k for k in z.files if k.endswith("__crps")][0].split("__")[0]
        mem.append({m: z[f"{key}__{m}"] for m in ("crps", "pit", "ape")})
    avg = {m: np.nanmean(np.stack([x[m] for x in mem]), 0) for m in mem[0]}
    return name, len(mem), ck, avg


na, sa, (course, kk), A = group(a.a)
nb, sb, ck_b, B = group(a.b)
assert np.array_equal(ck_b[0], course) and np.array_equal(ck_b[1], kk)

d = torch.load(a.data, weights_only=False)
S.set_groups(data=d)
cut = d["lev_t"].numpy()[course, kk]
rates = d["rates"].numpy()
step = (cut / pk.DT).astype(int)
# hours since the END of the last infusion step before the draw, and mg given in the 24 h windows before it
since, mg24, mg24p, ndose = [], [], [], []
for c, s in zip(course, step):
    r = rates[c, :max(s, 0)]
    on = np.nonzero(r > 0)[0]
    since.append((s - on[-1] - 1) * pk.DT if len(on) else np.nan)
    w = int(24 / pk.DT)
    mg24.append(r[max(0, s - w):s].sum() * pk.DT)
    mg24p.append(r[max(0, s - 2 * w):max(0, s - w)].sum() * pk.DT)
    st = (r > 0) & ~np.r_[False, r[:-1] > 0] if len(r) else np.array([], bool)
    ndose.append(int(st.sum()))
since, mg24, mg24p, ndose = map(np.asarray, (since, mg24, mg24p, ndose))
prev = np.where(kk > 0, d["lev_v"].numpy()[course, np.maximum(kk - 1, 0)], np.nan)
inf = d["lev_inf"].numpy()[course, kk] if "lev_inf" in d else np.zeros(len(kk), bool)
names = d["cov_names"]
icu = d["X"].numpy()[course, names.index("icu")] > 0
stable = (mg24p > 0) & (np.abs(mg24 / np.maximum(mg24p, 1e-9) - 1) <= 0.1)

bay = kk > 0
defs = {
    "a priori (k=1st level)": kk == 0, "all after-level": bay,
    "k=2": kk == 1, "k=3": kk == 2, "k>=4": kk >= 3,
    "drawn during/<30 min after infusion": bay & inf, "not during infusion": bay & ~inf,
    "0-2 h after infusion end": bay & (since < 2), "2-6 h": bay & (since >= 2) & (since < 6),
    "6-10 h": bay & (since >= 6) & (since < 10), ">=10 h (trough-like)": bay & (since >= 10),
    "regimen stable (24 h mg within 10%)": bay & stable, "regimen changed / first day": bay & ~stable,
    "previous level < 10": bay & (prev < 10), "previous level 10-20": bay & (prev >= 10) & (prev <= 20),
    "previous level > 20": bay & (prev > 20),
    "<=4 doses before draw": bay & (ndose <= 4), "5-10 doses": bay & (ndose > 4) & (ndose <= 10), ">10 doses": bay & (ndose > 10),
    "ICU": bay & icu, "ward": bay & ~icu,
}
L = [f"# {na} ({sa} seeds) vs {nb} ({sb} seeds): CRPS per-course paired difference (A - B; negative = {na} better)", "",
     f"Mean PIT 0.5 = unbiased; > 0.5 = the method under-predicts the measured level. Descriptive, not adjusted. Cells < 11 courses suppressed.", "",
     f"| stratum | courses | forecasts | {na} CRPS | {nb} CRPS | diff | 95% CI | rel % | {na} mean PIT | {nb} mean PIT |", "|---" * 10 + "|"]
res = {}
for sg, sel in defs.items():
    sel = sel & ~np.isnan(A["crps"]) & ~np.isnan(B["crps"])
    if sel.sum() < 30 or len(np.unique(course[sel])) < 11:
        L.append(f"| {sg} | <11 | – | – | – | – | – | – | – | – |")
        continue
    r = S.paired(A["crps"][sel], B["crps"][sel], course[sel], n_boot=1000)
    r["pit_a"], r["pit_b"], r["n_forecasts"] = float(np.nanmean(A["pit"][sel])), float(np.nanmean(B["pit"][sel])), int(sel.sum())
    res[sg] = r
    L.append(f"| {sg} | {r['n_courses']} | {r['n_forecasts']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['diff']:+.3f} | "
             f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['rel_diff_pct']:+.1f} | {r['pit_a']:.2f} | {r['pit_b']:.2f} |")
(out / "diag_m4.json").write_text(json.dumps(res, indent=1))
(out / "diag_m4.md").write_text("\n".join(L), encoding="utf-8")
print("written", out / "diag_m4.md")
