"""PopPK fallback (post-hoc, investigator-approved 2026-11-13): per training run, choose between the learned prior and the best
re-fitted PopPK by VALIDATION CRPS (after levels), then report the chosen model's TEST CRPS. Aggregate-only.

    python experiments/report_fallback.py --runs "<runs>/real_lc_fm_*_r*;<runs>/real_lc_b3_*_r*;<runs>/real_main_s*;<runs>/real_b3_s*" \
        --val_baselines <runs>/eval_baselines_val --test_baselines <runs>/eval_baselines --out <dir>
Each run needs <run>/eval_val/metrics.json (validation) and <run>/eval/metrics.json (test).
"""
import argparse
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--val_baselines", required=True)
ap.add_argument("--test_baselines", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--subset_baselines", default=None, help="v3: template with {size} and {rep}, e.g. <runs>/pp_lc_{size}_r{rep}; each learning-curve run then falls back to the PopPK refitted on ITS OWN training subset (dirs with eval_val/ and eval/)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
first = lambda p: list(json.loads(Path(p).read_text()).values())[0]  # noqa: E731
vb = json.loads((Path(a.val_baselines) / "metrics.json").read_text())
tb = json.loads((Path(a.test_baselines) / "metrics.json").read_text())
pp = min(("B0local_PopPK_refit", "M5GP_PopPK"), key=lambda k: vb[k]["bayesian"]["CRPS"])   # best PopPK, chosen on validation
pp_val, pp_test = vb[pp]["bayesian"]["CRPS"], tb[pp]["bayesian"]["CRPS"]
groups = {}
def pp_for(size, rep_):
    """Best PopPK refit (chosen on validation) for this training size; full-data refit for size 0 or without --subset_baselines."""
    if not size or not a.subset_baselines:
        return pp_val, pp_test
    base = Path(a.subset_baselines.format(size=size, rep=rep_))
    v_, t_ = json.loads((base / "eval_val" / "metrics.json").read_text()), json.loads((base / "eval" / "metrics.json").read_text())
    k = min(("B0local_PopPK_refit", "M5GP_PopPK"), key=lambda q: v_[q]["bayesian"]["CRPS"])
    return v_[k]["bayesian"]["CRPS"], t_[k]["bayesian"]["CRPS"]


def add(model, size, cv, ct, rep_=0):
    pv, pt = pp_for(size, rep_)
    use_pp = pv < cv
    groups.setdefault((model, size), []).append((ct, pt if use_pp else ct, use_pp))


for pat in a.runs.split(";"):
    for d in sorted(glob.glob(pat)):
        v, t = Path(d) / "eval_val" / "metrics.json", Path(d) / "eval" / "metrics.json"
        if not (v.exists() and t.exists()):
            continue
        name = Path(d).name
        m = re.match(r"real_lc_(fm|b3|m4|sde2|sde)_(\d+)_r\d+$", name) or re.match(r"real_(main|b3|m4)_s\d+$", name)
        if not m:
            continue
        size = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else 0
        rep_ = int(re.search(r"_r(\d+)$", name).group(1)) if size else 0
        if m.group(1) == "m4":   # black box: raw and guarded ([0.1, 80] mg/L), both from run_blackbox.py --score_val
            jv, tg = json.loads(v.read_text()), Path(d) / "eval" / "metrics_guard.json"
            add("M4", size, jv["M4BB"]["bayesian"]["CRPS"], first(t)["bayesian"]["CRPS"], rep_)
            if tg.exists():
                add("M4guard", size, jv["M4BB_guard"]["bayesian"]["CRPS"], json.loads(tg.read_text())["M4BB_guard"]["bayesian"]["CRPS"], rep_)
            continue
        model = {"fm": "FM", "main": "FM", "b3": "B3", "sde": "SDE", "sde2": "SDE2"}[m.group(1)]
        add(model, size, first(v)["bayesian"]["CRPS"], first(t)["bayesian"]["CRPS"], rep_)
L = [f"# PopPK fallback (post-hoc): use {pp} when it beats the learned prior on VALIDATION CRPS", "",
     f"Reference: {pp} test CRPS after levels = {pp_test:.3f} (validation {pp_val:.3f}).", "",
     "| model | training courses | repeats | learned prior alone: test CRPS | with fallback: test CRPS | runs that fell back |", "|---" * 6 + "|"]
res = {}
for (model, size) in sorted(groups, key=lambda x: (x[0], x[1] == 0, x[1])):
    rs = groups[(model, size)]
    ms = lambda xs: f"{st.mean(xs):.3f}" + (f" ± {st.stdev(xs):.3f}" if len(xs) > 1 else "")  # noqa: E731
    res[f"{model}|{size}"] = {"alone": [r[0] for r in rs], "fallback": [r[1] for r in rs], "n_fallback": sum(r[2] for r in rs)}
    L.append(f"| {model} | {'full' if size == 0 else size} | {len(rs)} | {ms([r[0] for r in rs])} | {ms([r[1] for r in rs])} | "
             f"{sum(r[2] for r in rs)}/{len(rs)} |")
ckpt.atomic_json(res, out / "fallback.json")
ckpt.atomic_text("\n".join(L), out / "fallback.md")
print("\n".join(L))
