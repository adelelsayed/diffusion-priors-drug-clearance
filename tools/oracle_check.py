"""Oracle check for a prior family (fairness protocol, ANALYSIS_PLAN 4b): fit the family directly to the TRUE
z of 20k synthetic training courses (same step budget as the flow oracle), then report prior/posterior log-CL
RMSE vs truth on 500 test courses and z-space calibration on 1,000 test courses.

    python tools/oracle_check.py <prior_type> [steps] [out_dir]
Writes <out_dir>/<prior_type>.json (default runs/oracle_checks).
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import em, model as M  # noqa: E402

ptype = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2340
out_dir = sys.argv[3] if len(sys.argv) > 3 else "runs/oracle_checks"   # optional output folder (re-runs with the current code)
torch.set_num_threads(4)
torch.manual_seed(0)
tr = torch.load(ROOT / "data/synth/train20k_s101.pt", weights_only=False)
te = torch.load(ROOT / "data/synth/test2k_s202.pt", weights_only=False)
ref = M.reference(tr["X"], tr["M"], tr["cov_names"])
z = M.theta_to_z(torch.cat([M.project_log_cl(torch.log(tr["cl_true"])), torch.log(tr["v1_true"])[:, None]], 1), ref)
mu, sd = M.cov_stats(tr["X"], tr["M"])
C = M.PRIOR_CLASSES[ptype]
m = C(tr["cov_names"], mu, sd, width=96 if ptype == "coupling" else 128)
t0 = time.time()
_, loss = em.m_step(m, tr, torch.arange(20000), z[:, None], em.MConfig(steps=steps))
fit_s = time.time() - t0
wrap = em.FlowPriorWrap(m)

idx = torch.arange(500)
use = te["lev_idx"][idx] >= 0
end = te["end"][idx]
err = em.ErrorModel(prop=0.12, add=1.5)
win = (torch.arange(336)[None] < end[:, None]).float()
truth = torch.log(te["cl_true"][idx])
rf = M.reference(te["X"][idx], te["M"][idx], te["cov_names"])
res = dict(prior_type=ptype, steps=steps, final_loss=loss, fit_sec=round(fit_s), params=sum(p.numel() for p in m.parameters()))
for tag, u in (("prior", torch.zeros_like(use)), ("posterior", use)):
    torch.manual_seed(1)
    out = em.e_step(wrap, te, idx, end, u, err, em.EConfig())
    lc = (M.z_to_theta(out["z"], rf[:, None])[..., :M.N_W] @ M.BASIS.T).mean(1)
    res[f"{tag}_logcl_rmse"] = float((((lc - truth) ** 2 * win).sum() / win.sum()).sqrt())
b = em.take(te, torch.arange(1000))
torch.manual_seed(2)
zz = wrap.sample_z(b, te["end"][:1000], torch.randn(1000 * 200, M.D_Z)).view(1000, 200, -1)
rf2 = M.reference(b["X"], b["M"], te["cov_names"])
tz = M.theta_to_z(torch.cat([M.project_log_cl(torch.log(te["cl_true"][:1000])), torch.log(te["v1_true"][:1000])[:, None]], 1), rf2)
pit = (zz < tz[:, None]).float().mean(1)
res["z_cov80"] = float(((pit > 0.1) & (pit < 0.9)).float().mean())
res["z_sd"] = float(zz.std(1).mean())
out = ROOT / out_dir
out.mkdir(parents=True, exist_ok=True)
(out / f"{ptype}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
