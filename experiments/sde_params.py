"""E9 H3 (descriptive): per-course SDE parameters (kappa, sigma) from the prior at the full prompt, averaged over
seeds, summarised by subgroup with bootstrap 95% CIs over courses. Aggregate-only output (no per-course values).

    python experiments/sde_params.py --data <test.pt> --train <train.pt> --runs "<runs_v2>/real_sde_s*" --out <runs_v2>/report_sde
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
from scorepk import ckpt, em, model as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
d = torch.load(a.data, weights_only=False)
tr = torch.load(a.train, weights_only=False)
N = len(d["end"])
logk, logs = [], []
end = d["end"].float()
nk = torch.clamp((end / 12.0).ceil().long() + 1, 2, M.N_W - 1)
RA, RE = [], []   # v3: nominal a and effective reversion per course
for rd in sorted(glob.glob(a.runs)):
    rd = Path(rd)
    if not (rd / "DONE").exists():
        continue
    cfg = json.loads((rd / "config.json").read_text())
    n = cfg["n"] if cfg["n"] > 0 else len(tr["end"])
    mu, sd = M.cov_stats(tr["X"][:n], tr["M"][:n])
    p = M.NeuralSDEPrior(d["cov_names"], mu, sd, d_h=cfg.get("d_h", 64), width=cfg.get("width", 128),
                         use_scr=not cfg.get("no_scr", False), n_ts=0 if cfg.get("no_ts", False) else len(d.get("ts_names", [])))
    p.load_state_dict(torch.load(rd / ("model_best.pt" if (rd / "model_best.pt").exists() else "model.pt")))
    p.eval()
    ks, ss, ra, re_ = [], [], [], []
    with torch.no_grad():
        for s in range(0, N, 2048):
            idx = torch.arange(s, min(N, s + 2048))
            ha = p.embed(em.take(d, idx), d["end"][idx])
            k, sg = p.kappa_sigma(ha)
            ks.append(k)
            ss.append(sg)
            a_, ae_, _ = p.reversion_diag(ha, nk[idx])
            ra.append(a_); re_.append(ae_)
    logk.append(torch.log(torch.cat(ks)).numpy())
    logs.append(torch.log(torch.cat(ss)).numpy())
    RA.append(torch.cat(ra).numpy()); RE.append(torch.cat(re_).numpy())
assert logk, "no finished SDE runs"
lk, ls = np.mean(logk, 0), np.mean(logs, 0)            # seed-averaged per course (log scale)

names = d["cov_names"]
X, Mk = d["X"].numpy(), d["M"].numpy()
icu = X[:, names.index("icu")] > 0
sep = X[:, names.index("sepsis")] > 0 if "sepsis" in names else None      # real covariates have no sepsis flag
ckd = X[:, names.index("dx_ckd")] > 0 if "dx_ckd" in names else None      # added 2026-11-18 (before any H3 result)
prior_ok = Mk[:, names.index("scr_prior")] > 0
aki0 = prior_ok & (X[:, names.index("scr_adm")] >= 1.5 * np.where(prior_ok, X[:, names.index("scr_prior")], np.inf))
rng = np.random.default_rng(0)


def boot_diff(x, g1, g2, B=2000):
    a1, a2 = x[g1], x[g2]
    obs = a1.mean() - a2.mean()
    bs = [rng.choice(a1, len(a1)).mean() - rng.choice(a2, len(a2)).mean() for _ in range(B)]
    return obs, np.percentile(bs, [2.5, 97.5])


L = [f"# E9 H3: SDE prior parameters by subgroup (test courses, full prompt, {len(logk)} seeds averaged; descriptive)", "",
     "kappa = pull toward the kidney-predicted clearance (1/h); sigma = clearance volatility (log-CL per sqrt(h)).",
     "Ratios are exp(difference of mean logs) with bootstrap 95% CIs over courses.", "",
     "## Overall", "", f"- courses: {N}",
     f"- kappa: median {np.exp(np.median(lk)):.4f} /h (IQR {np.exp(np.percentile(lk, 25)):.4f}-{np.exp(np.percentile(lk, 75)):.4f}); "
     f"half-life of a deviation {np.log(2) / np.exp(np.median(lk)):.0f} h",
     f"- sigma: median {np.exp(np.median(ls)):.4f} (IQR {np.exp(np.percentile(ls, 25)):.4f}-{np.exp(np.percentile(ls, 75)):.4f}); "
     f"stationary spread of the deviation sigma/sqrt(2 kappa) = {np.exp(np.median(ls)) / np.sqrt(2 * np.exp(np.median(lk))):.3f} (clearance typically within +-{100 * (np.exp(np.exp(np.median(ls)) / np.sqrt(2 * np.exp(np.median(lk)))) - 1):.0f}% of anchor + offset)", "",
     "## Comparisons", "", "| comparison | n (A / B) | sigma ratio A/B [95% CI] | kappa ratio A/B [95% CI] |", "|---|---|---|---|"]
res = {}
for nm, g1, g2 in (("ICU vs ward", icu, ~icu), ("sepsis vs no sepsis", sep, None if sep is None else ~sep), ("chronic kidney disease vs not", ckd, None if ckd is None else ~ckd),
                   ("AKI at start vs not (prior SCr available)", aki0, prior_ok & ~aki0)):
    if g1 is None:
        L.append(f"| {nm} | not available in these covariates | | |")
        continue
    if g1.sum() < 11 or g2.sum() < 11:
        L.append(f"| {nm} | <11 | suppressed | suppressed |")
        continue
    ds, cs = boot_diff(ls, g1, g2)
    dk, ck = boot_diff(lk, g1, g2)
    res[nm] = dict(n=[int(g1.sum()), int(g2.sum())], sigma_ratio=float(np.exp(ds)), sigma_ci=np.exp(cs).tolist(),
                   kappa_ratio=float(np.exp(dk)), kappa_ci=np.exp(ck).tolist())
    L.append(f"| {nm} | {int(g1.sum())} / {int(g2.sum())} | {np.exp(ds):.2f} [{np.exp(cs[0]):.2f}, {np.exp(cs[1]):.2f}] | "
             f"{np.exp(dk):.2f} [{np.exp(ck[0]):.2f}, {np.exp(ck[1]):.2f}] |")
ra_m, re_m = np.mean(RA, 0), np.mean(RE, 0)
L += ["", f"- nominal 12-h reversion a: median {np.median(ra_m):.3f}; effective reversion a - df/dx: median {np.median(re_m):.3f} (IQR {np.percentile(re_m, 25):.3f}-{np.percentile(re_m, 75):.3f}); reversion faster than the 12-h knot grid is not resolved"]
EXTRA = {"a_median": float(np.median(ra_m)), "a_eff_median": float(np.median(re_m)), "a_eff_iqr": [float(np.percentile(re_m, 25)), float(np.percentile(re_m, 75))]}
ckpt.atomic_json({**EXTRA, "seeds": len(logk), "comparisons": res,
                  "kappa_median": float(np.exp(np.median(lk))), "sigma_median": float(np.exp(np.median(ls)))}, out / "sde_params.json")
ckpt.atomic_text("\n".join(L), out / "sde_params.md")
print("\n".join(L))
