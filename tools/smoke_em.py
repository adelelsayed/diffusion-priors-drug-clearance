import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scorepk import em, model as M  # noqa: E402

torch.set_num_threads(12)
torch.manual_seed(0)
root = Path(__file__).resolve().parents[1]
tr = torch.load(root / "data/synth/train20k_s101.pt", weights_only=False)
te = torch.load(root / "data/synth/test2k_s202.pt", weights_only=False)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
rows = torch.arange(N)


def true_z(d, idx):
    ref = M.reference(d["X"][idx], d["M"][idx], d["cov_names"])
    th = torch.cat([M.project_log_cl(torch.log(d["cl_true"][idx])), torch.log(d["v1_true"][idx])[:, None]], 1)
    return M.theta_to_z(th, ref)


# oracle M-step on true z (one particle per course)
mu, sd = M.cov_stats(tr["X"][:N], tr["M"][:N])
fp = M.FlowPrior(tr["cov_names"], mu, sd, width=128)
t = time.time()
opt, loss = em.m_step(fp, tr, rows, true_z(tr, rows)[:, None], em.MConfig(steps=EPOCHS * max(1, N // 512)), log=None)
print(f"oracle m-step {time.time() - t:.0f}s")

# compare priors / posteriors on 500 test courses with >=1 level: error of log CL over the observed window
idx = torch.arange(500)
use = te["lev_idx"][idx] >= 0
end = te["end"][idx]
err = em.ErrorModel(prop=0.12, add=1.5)
hrs = torch.arange(336)[None]
win = (hrs < end[:, None]).float()
truth = torch.log(te["cl_true"][idx])


def score(name, prior, cond):
    t = time.time()
    u = use if cond else torch.zeros_like(use)
    out = em.e_step(prior, te, idx, end, u, err, em.EConfig())
    ref = M.reference(te["X"][idx], te["M"][idx], te["cov_names"])
    th = M.z_to_theta(out["z"], ref[:, None])
    logcl = th[..., :M.N_W] @ M.BASIS.T
    pm = logcl.mean(1)
    rmse = (((pm - truth) ** 2 * win).sum() / win.sum()).sqrt()
    lo, hi = torch.quantile(logcl, 0.1, 1), torch.quantile(logcl, 0.9, 1)
    cov = ((((truth >= lo) & (truth <= hi)).float() * win).sum() / win.sum())
    print(f"{name:28s} logCL RMSE {rmse:.3f}  80%-cov {cov:.2f}  meanESS {out['ess'].mean():.0f}  "
          f"meanK {out['k'].mean():.0f}  {time.time() - t:.0f}s")


print(f"N={N} epochs={EPOCHS} final loss {loss:.4f}")
score("oracle-FM prior", em.FlowPriorWrap(fp), False)
score("oracle-FM posterior", em.FlowPriorWrap(fp), True)
torch.save(fp.state_dict(), root / f"data/synth/oracle_fm_{N}_{EPOCHS}.pt")
