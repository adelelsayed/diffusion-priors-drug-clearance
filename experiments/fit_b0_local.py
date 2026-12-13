"""B0-local: re-estimate the PopPK prior on the training data by maximum marginal likelihood.

Estimates (log scale where positive): CL multiplier, CrCl exponent, V1 multiplier, omega_CL, omega_V1,
IOV, residual proportional and additive error. This is what a pharmacometrician would do with NONMEM on
local data, using the same PK model, likelihood and sampler as every other method.

Objective: sum over courses of log( mean_k exp(loglik(levels | z_k)) ), with z_k = prior(eps_k) and FIXED
eps (common random numbers), so the Monte-Carlo objective is a smooth deterministic function of the
parameters. Optimised with Nelder-Mead; then checked on the validation set.

    python experiments/fit_b0_local.py --train data/synth/train20k_s101.pt --val data/synth/val1k_s303.pt \
        --n_fit 1500 --k 192 --out runs/b0_local
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, em, model as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--val", required=True)
ap.add_argument("--n_fit", type=int, default=1500)
ap.add_argument("--k", type=int, default=192)
ap.add_argument("--maxiter", type=int, default=250)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", required=True)
ap.add_argument("--subset", default=None, help="file with training course indices (learning-curve refit); n_fit <= 0 uses all of them")
ap.add_argument("--gp", action="store_true", help="M5 GP-PopPK: GP drift (sd, lengthscale) instead of daily IOV")
a = ap.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out)
if (out / "b0_local.json").exists():
    print(f"{out}: fit already finished, nothing to do")
    sys.exit(0)
out.mkdir(parents=True, exist_ok=True)
logf = open(out / "log.jsonl", "w", encoding="utf-8")

tr = torch.load(a.train, weights_only=False)
va = torch.load(a.val, weights_only=False)
g = torch.Generator().manual_seed(a.seed)
has_lev = torch.where((tr["lev_idx"] >= 0).any(1))[0]
if a.subset:                                    # learning curve: refit PopPK on exactly the courses the learned models saw
    sub = torch.load(a.subset)
    has_lev = sub[(tr["lev_idx"][sub] >= 0).any(1)]
perm = torch.randperm(len(has_lev), generator=g)
rows = has_lev[perm] if a.n_fit <= 0 else has_lev[perm[:a.n_fit]]   # n_fit <= 0: every training course with a level

NAMES = ["log_cl_mult", "crcl_exp", "log_v1_mult", "log_om_cl", "log_om_v1", "log_iov", "log_prop", "log_add"]
x0 = np.array([0.0, 0.8, 0.0, math.log(0.35), math.log(0.25), math.log(0.15), math.log(0.15), math.log(2.0)])
if a.gp:   # replace log_iov by log_gp_sd, append log_gp_ell (hours)
    NAMES = NAMES[:5] + ["log_gp_sd"] + NAMES[6:] + ["log_gp_ell"]
    x0 = np.append(x0, math.log(36.0))


def unpack(x):
    pp = dict(cl_mult=math.exp(x[0]), crcl_exp=float(x[1]), v1_mult=math.exp(x[2]), om_cl=math.exp(x[3]),
              om_v1=math.exp(x[4]))
    if a.gp:
        pp.update(gp_sd=math.exp(x[5]), gp_ell=math.exp(x[8]))
    else:
        pp.update(iov=math.exp(x[5]))
    return pp, dict(prop=math.exp(x[6]), add=math.exp(x[7]))


def make_batch(d, idx, k, gen):
    b = em.take(d, idx)
    use = d["lev_idx"][idx] >= 0
    eps = torch.randn(len(idx) * k, M.D_Z, generator=gen)
    return b, use, eps


@torch.no_grad()
def total_logz(x, d, idx, b, use, eps, k, chunk=400):
    pp, ep = unpack(x)
    prior = em.GaussPrior(d["cov_names"], True, **pp)
    err = em.ErrorModel(**ep)
    tot = 0.0
    for s in range(0, len(idx), chunk):
        sl = slice(s, s + chunk)
        bb = {kk: (v[sl] if torch.is_tensor(v) else v) for kk, v in b.items()}
        n = len(idx[sl])
        e = eps[s * k:(s + n) * k]
        z = prior.sample_z(bb, d["end"][idx[sl]], e)
        ref = M.reference(bb["X"], bb["M"], d["cov_names"]).repeat_interleave(k, 0)
        u = use[sl]
        oi = torch.where(u, bb["lev_idx"], torch.full_like(bb["lev_idx"], -1))
        c = em.predict_conc(M.z_to_theta(z, ref), bb, k, obs_idx=oi).view(n, k, -1)
        ll = err.loglik(c, bb["lev_v"], bb["lev_cens"], u.float())
        tot += float((torch.logsumexp(ll, -1) - math.log(k)).sum())
    return tot


b, use, eps = make_batch(tr, rows, a.k, g)
t0 = time.time()
it = [0]


def f(x):
    v = -total_logz(x, tr, rows, b, use, eps, a.k) / len(rows)
    it[0] += 1
    if it[0] % 10 == 0:
        rec = dict(eval=it[0], neg_mean_logz=v, sec=round(time.time() - t0), **dict(zip(NAMES, map(float, x))))
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps(rec), flush=True)
    return v


print(f"start: mean train log Z at published values = {-f(x0):.4f}")
res = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=a.maxiter, xatol=1e-3, fatol=1e-4, adaptive=True))
pp, ep = unpack(res.x)

# validation check (fresh random numbers): published vs local
gv = torch.Generator().manual_seed(a.seed + 1)
vidx = torch.where((va["lev_idx"] >= 0).any(1))[0]
vb, vuse, veps = make_batch(va, vidx, 256, gv)
val_pub = total_logz(x0, va, vidx, vb, vuse, veps, 256) / len(vidx)
val_loc = total_logz(res.x, va, vidx, vb, vuse, veps, 256) / len(vidx)
result = dict(prior=pp, error=ep, train_mean_logz=float(-res.fun), train_mean_logz_published=float(-f(x0)),
              val_mean_logz_published=val_pub, val_mean_logz_local=val_loc, n_fit=len(rows), k=a.k,
              nm_iterations=int(res.nit), nm_success=bool(res.success), sec=round(time.time() - t0))
ckpt.atomic_json(result, out / "b0_local.json")
print(json.dumps(result, indent=1))
