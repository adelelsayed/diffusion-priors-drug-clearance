"""E10 H3 (descriptive): stable vs variable volatility of the two-component SDE prior, from the prior at the full prompt on
test courses, averaged over seeds, by subgroup with bootstrap 95% CIs over courses. Aggregate-only output.

    python experiments/sde2_params.py --data <test.pt> --train <train.pt> --runs "<runs_v2>/real_sde2_s*" --out <runs_v2>/report_sde2
Per course: kappa (1/h); sigma_s (stable, log-CL per sqrt h); sigma_v = course-mean variable volatility over knots inside the
course window; variable share = mean(sigma_v^2) / (sigma_s^2 + mean(sigma_v^2)).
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
end = d["end"].float()
nk = torch.clamp((end / 12.0).ceil().long() + 1, 2, M.N_W - 1)      # knots 1..nk inside the course window
K, SS, SV, SH = [], [], [], []
RA, RE, RU = [], [], []   # v3: nominal a, effective reversion, share of flat-anchor transitions
for rd in sorted(glob.glob(a.runs)):
    rd = Path(rd)
    if not (rd / "DONE").exists():
        continue
    cfg = json.loads((rd / "config.json").read_text())
    n = cfg["n"] if cfg["n"] > 0 else len(tr["end"])
    mu, sd = M.cov_stats(tr["X"][:n], tr["M"][:n])
    p = M.NeuralSDE2Prior(d["cov_names"], mu, sd, d_h=cfg.get("d_h", 64), width=cfg.get("width", 128),
                          use_scr=not cfg.get("no_scr", False), n_ts=0 if cfg.get("no_ts", False) else len(d.get("ts_names", [])))
    p.load_state_dict(torch.load(rd / ("model_best.pt" if (rd / "model_best.pt").exists() else "model.pt")))
    p.eval()
    ks, ss, sv, sh, ra, re_, ru = [], [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, N, 2048):
            idx = torch.arange(s, min(N, s + 2048))
            ha = p.embed(em.take(d, idx), d["end"][idx])
            k, s_s, s_v = p.vol_parts(ha)
            a_, ae_, u0_ = p.reversion_diag(ha, nk[idx])
            ra.append(a_); re_.append(ae_); ru.append(u0_)
            j = torch.arange(1, M.N_W - 1)[None]
            win = (j <= nk[idx][:, None]).float()
            v2 = ((s_v ** 2) * win).sum(1) / win.sum(1)
            ks.append(k); ss.append(s_s); sv.append(v2.sqrt()); sh.append(v2 / (s_s ** 2 + v2))
    K.append(torch.log(torch.cat(ks)).numpy()); SS.append(torch.log(torch.cat(ss)).numpy())
    SV.append(torch.cat(sv).numpy()); SH.append(torch.cat(sh).numpy())
    RA.append(torch.cat(ra).numpy()); RE.append(torch.cat(re_).numpy()); RU.append(torch.cat(ru).numpy())
assert K, "no finished SDE2 runs"
lk, lss, sv, sh = np.mean(K, 0), np.mean(SS, 0), np.mean(SV, 0), np.mean(SH, 0)

names = d["cov_names"]
X, Mk = d["X"].numpy(), d["M"].numpy()
icu = X[:, names.index("icu")] > 0
sep = X[:, names.index("sepsis")] > 0 if "sepsis" in names else None      # real covariates have no sepsis flag
ckd = X[:, names.index("dx_ckd")] > 0 if "dx_ckd" in names else None      # added 2026-11-18 (before any H3 result)
prior_ok = Mk[:, names.index("scr_prior")] > 0
aki0 = prior_ok & (X[:, names.index("scr_adm")] >= 1.5 * np.where(prior_ok, X[:, names.index("scr_prior")], np.inf))
rng = np.random.default_rng(0)


def boot(x, g1, g2, ratio, B=2000):
    f = (lambda u, v: np.exp(u.mean() - v.mean())) if ratio else (lambda u, v: u.mean() - v.mean())
    a1, a2 = x[g1], x[g2]
    bs = [f(rng.choice(a1, len(a1)), rng.choice(a2, len(a2))) for _ in range(B)]
    return float(f(a1, a2)), np.percentile(bs, [2.5, 97.5]).tolist()


L = [f"# E10 H3: stable vs variable clearance volatility by subgroup (test courses, full prompt, {len(K)} seeds averaged; descriptive)", "",
     "sigma_s = stable volatility (constant over the course); sigma_v = variable volatility driven by recent creatinine instability",
     "(course RMS over knots in the window); both log-CL per sqrt(h). Variable share = sigma_v^2 / (sigma_s^2 + sigma_v^2).", "",
     "## Overall", "", f"- courses: {N}",
     f"- kappa: median {np.exp(np.median(lk)):.4f} /h; half-life of a deviation {np.log(2) / np.exp(np.median(lk)):.0f} h",
     f"- sigma_s: median {np.exp(np.median(lss)):.4f} (IQR {np.exp(np.percentile(lss, 25)):.4f}-{np.exp(np.percentile(lss, 75)):.4f})",
     f"- sigma_v: median {np.median(sv):.4f} (IQR {np.percentile(sv, 25):.4f}-{np.percentile(sv, 75):.4f}; 90th pct {np.percentile(sv, 90):.4f})",
     f"- variable share: median {np.median(sh):.2f} (IQR {np.percentile(sh, 25):.2f}-{np.percentile(sh, 75):.2f})", "",
     "## Comparisons (A vs B)", "",
     "| comparison | n (A / B) | sigma_s ratio [95% CI] | sigma_v difference [95% CI] | variable-share difference [95% CI] | kappa ratio [95% CI] |",
     "|---|---|---|---|---|---|"]
res = {}
for nm, g1, g2 in (("ICU vs ward", icu, ~icu), ("sepsis vs no sepsis", sep, None if sep is None else ~sep), ("chronic kidney disease vs not", ckd, None if ckd is None else ~ckd),
                   ("AKI at start vs not (prior SCr available)", aki0, prior_ok & ~aki0)):
    if g1 is None:
        L.append(f"| {nm} | not available in these covariates | | | | |")
        continue
    if g1.sum() < 11 or g2.sum() < 11:
        L.append(f"| {nm} | <11 | suppressed | suppressed | suppressed | suppressed |")
        continue
    r_s, c_s = boot(lss, g1, g2, True)
    d_v, c_v = boot(sv, g1, g2, False)
    d_h, c_h = boot(sh, g1, g2, False)
    r_k, c_k = boot(lk, g1, g2, True)
    res[nm] = dict(n=[int(g1.sum()), int(g2.sum())], sigma_s_ratio=r_s, sigma_s_ci=c_s, sigma_v_diff=d_v, sigma_v_ci=c_v,
                   share_diff=d_h, share_ci=c_h, kappa_ratio=r_k, kappa_ci=c_k)
    L.append(f"| {nm} | {int(g1.sum())} / {int(g2.sum())} | {r_s:.2f} [{c_s[0]:.2f}, {c_s[1]:.2f}] | {d_v:+.4f} [{c_v[0]:+.4f}, {c_v[1]:+.4f}] | "
             f"{d_h:+.2f} [{c_h[0]:+.2f}, {c_h[1]:+.2f}] | {r_k:.2f} [{c_k[0]:.2f}, {c_k[1]:.2f}] |")
ra_m, re_m, ru_m = np.mean(RA, 0), np.mean(RE, 0), np.mean(RU, 0)
L += ["", f"- nominal 12-h reversion a: median {np.median(ra_m):.3f}; effective reversion a - df/dx: median {np.median(re_m):.3f} "
      f"(IQR {np.percentile(re_m, 25):.3f}-{np.percentile(re_m, 75):.3f}); reversion faster than the 12-h grid is not resolved",
      f"- share of in-window transitions with anchor instability u < 1e-3: mean {ru_m.mean():.3f}"]
ckpt.atomic_json({"a_median": float(np.median(ra_m)), "a_eff_median": float(np.median(re_m)),
                  "a_eff_iqr": [float(np.percentile(re_m, 25)), float(np.percentile(re_m, 75))], "frac_u_below_1e3": float(ru_m.mean()),
                  "seeds": len(K), "comparisons": res, "kappa_median": float(np.exp(np.median(lk))),
                  "sigma_s_median": float(np.exp(np.median(lss))), "sigma_v_median": float(np.median(sv)),
                  "variable_share_median": float(np.median(sh))}, out / "sde2_params.json")
ckpt.atomic_text("\n".join(L), out / "sde2_params.md")
print("\n".join(L))
