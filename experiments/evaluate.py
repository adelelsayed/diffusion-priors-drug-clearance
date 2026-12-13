"""Causal level-forecasting evaluation on a held-out set.

For every course and every level k (0-based):
    cut-off   = draw time of level k (SCr measured up to then is visible)
    condition = levels 0..k-1
    target    = level k
k = 0 is the a-priori forecast (no levels yet); k >= 1 is the Bayesian TDM forecast.
Synthetic data additionally scores log CL error vs truth (past window and next 24 h) and the
AUC(t_k, t_k + 24 h) error.

    python experiments/evaluate.py --data data/synth/test2k_s202.pt --out runs/eval_x \
        --flow runs/main_n11k_s0  [--flow ...]  [--oracle data/synth/oracle_fm_20000_60.pt]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import zlib  # noqa: E402
from scorepk import ckpt, em, metrics as mt, model as M, pk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/synth/test2k_s202.pt"))
ap.add_argument("--train", default=str(ROOT / "data/synth/train20k_s101.pt"), help="for covariate stats")
ap.add_argument("--out", required=True)
ap.add_argument("--flow", action="append", default=[], help="run dir(s) with model.pt/config.json/error.json")
ap.add_argument("--oracle", default=None)
ap.add_argument("--n_courses", type=int, default=0)
ap.add_argument("--n_keep", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--baselines", default="B2,B1,B0")
ap.add_argument("--b0_error", default=None, help="error_b0.json from an EM run (PopPK error-model fit)")
ap.add_argument("--b0_local", default=None, help="b0_local.json from fit_b0_local.py -> adds method B0local")
ap.add_argument("--gp_poppk", default=None, help="b0_local.json fitted with --gp -> adds method M5 GP-PopPK")
ap.add_argument("--exclude_inf", action="store_true", help="sensitivity: drop levels drawn during/<30 min after an infusion (targets and evidence)")
ap.add_argument("--error_override", default=None, help="sensitivity: use this error-model JSON for every method")
ap.add_argument("--save_q", default=None, help="save per-row predictive quantiles (M4 quantile grid) of the first method to this .npz")
ap.add_argument("--skip_logz", action="store_true", help="skip the held-out log-evidence pass (faster)")
ap.add_argument("--guide_q", default=None, help="black-box quantile file (run_blackbox eval/q_<split>.npz) for THIS --data: adds guided flow methods")
ap.add_argument("--guide_lambda", default="0.25,0.5,1", help="comma list of guide strengths (lambda) for --guide_q")
a = ap.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

d = torch.load(a.data, weights_only=False)
truth = "cl_true" in d
N = len(d["end"]) if not a.n_courses else a.n_courses
nlev = (d["lev_idx"][:N] >= 0).sum(1)

# forecast rows
course, kk = [], []
for i in range(N):
    for k in range(int(nlev[i])):
        course.append(i)
        kk.append(k)
course = torch.tensor(course)
kk = torch.tensor(kk)
if a.exclude_inf and "lev_inf" in d:
    keep = ~d["lev_inf"][course, kk]
    course, kk = course[keep], kk[keep]
    print(f"excluded {int((~keep).sum())} forecast rows drawn during/<30 min after an infusion")
R = len(course)
cut = d["lev_t"][course, kk]
use = torch.arange(d["lev_idx"].shape[1])[None] < kk[:, None]
if a.exclude_inf and "lev_inf" in d:
    use = use & ~d["lev_inf"][course]
target_idx = d["lev_idx"][course, kk]
y = d["lev_v"][course, kk]
cens = d["lev_cens"][course, kk]
print(f"{N} courses, {R} forecast rows ({int((kk == 0).sum())} a priori, {int((kk > 0).sum())} Bayesian)")

ecfg = em.EConfig(k0=128, k_max=2048, ess_min=48, n_keep=a.n_keep)


def build_methods():
    tr = torch.load(a.train, weights_only=False)
    ms = {}
    eb = em.ErrorModel(**json.loads(Path(a.b0_error).read_text())) if a.b0_error else em.ErrorModel()
    if "B2" in a.baselines:
        ms["B2_constCL"] = (em.GaussPrior(d["cov_names"], time_varying=False), eb, False)
    if "B1" in a.baselines:
        ms["B1_PopPK_prior_only"] = (em.GaussPrior(d["cov_names"], time_varying=True), eb, True)
    if "B0" in a.baselines:
        ms["B0_PopPK_tvCrCl_IOV"] = (em.GaussPrior(d["cov_names"], time_varying=True), eb, False)
    if a.b0_local:
        bl = json.loads(Path(a.b0_local).read_text())
        ms["B0local_PopPK_refit"] = (em.GaussPrior(d["cov_names"], True, **bl["prior"]), em.ErrorModel(**bl["error"]), False)
    if a.gp_poppk:
        gl = json.loads(Path(a.gp_poppk).read_text())
        ms["M5GP_PopPK"] = (em.GaussPrior(d["cov_names"], True, **gl["prior"]), em.ErrorModel(**gl["error"]), False)
    for rd in a.flow:
        rd = Path(rd)
        cfg = json.loads((rd / "config.json").read_text())
        n = cfg["n"] if cfg["n"] > 0 else len(tr["end"])
        mu, sd = M.cov_stats(tr["X"][:n], tr["M"][:n])
        ptype = cfg.get("prior_type", "flow")
        PriorCls = M.PRIOR_CLASSES[ptype]
        w = cfg.get("width", 128)
        w = 96 if ptype == "coupling" and w == 128 else w
        fp = PriorCls(d["cov_names"], mu, sd, d_h=cfg.get("d_h", 64), width=w, use_scr=not cfg.get("no_scr", False),
                       n_ts=0 if cfg.get("no_ts", False) else len(d.get("ts_names", [])))
        fp.load_state_dict(torch.load(rd / ("model_best.pt" if (rd / "model_best.pt").exists() else "model.pt")))
        fp.eval()
        src = em.GaussPrior(d["cov_names"], True) if cfg.get("source") == "informed" else None
        e = em.ErrorModel(**{k: v for k, v in json.loads((rd / ("error_best.json" if (rd / "error_best.json").exists() else "error.json")).read_text()).items()})
        tag = {"flow": "FM", "gauss_nn": "B3NN", "mdn": "M1MDN", "diffusion": "M2DIFF", "coupling": "M3NF", "sde": "SDE", "sde2": "SDE2"}[ptype]
        ms[f"{tag}_{rd.name}"] = (em.FlowPriorWrap(fp, source=src), e, False)
        if a.guide_q:
            for lam in [float(x) for x in a.guide_lambda.split(",")]:
                ms[f"{tag}G{lam:g}_{rd.name}"] = (em.FlowPriorWrap(fp, source=src), e, False, lam)
    if a.oracle:
        mu, sd = M.cov_stats(tr["X"], tr["M"])
        fp = M.FlowPrior(d["cov_names"], mu, sd, width=128)
        fp.load_state_dict(torch.load(a.oracle))
        fp.eval()
        ms["ORACLE_FM_true_CL"] = (em.FlowPriorWrap(fp), em.ErrorModel(prop=0.12, add=1.5), False)
    return ms


if a.error_override:
    _eo = json.loads(Path(a.error_override).read_text())

hrs = torch.arange(pk.HOURS)[None]
results = {}
per_rows = {}
PART = out / "partial"                 # one file per finished method: a restart skips them
PART.mkdir(exist_ok=True)
if (out / "EVAL_DONE").exists():
    print(f"{out}: evaluation already complete, nothing to do")
    sys.exit(0)
for f in sorted(PART.glob("*.pt")):
    p_ = torch.load(f, weights_only=False)
    results[p_["name"]], per_rows[p_["name"]] = p_["res"], p_["pr"]
if results:
    print(f"resuming: {len(results)} method(s) already done: {sorted(results)}")
gen = torch.Generator().manual_seed(a.seed)
GUIDE = None
if a.guide_q:
    gz = np.load(a.guide_q)
    look = {(int(c), int(k)): i for i, (c, k) in enumerate(zip(gz["course"], gz["k"]))}
    gi = torch.tensor([look.get((int(c), int(k)), -1) for c, k in zip(course.tolist(), kk.tolist())])
    assert (gi >= 0).all(), f"{int((gi < 0).sum())} forecast rows have no black-box quantiles"
    GQ = torch.tensor(gz["q"])[gi].double()                       # [R, NQ] quantile values per forecast row
    GP = torch.tensor(gz["qs"]).double()                          # [NQ] quantile levels

    def guide_logpdf(pos, x):
        """log density of the black-box predictive distribution (piecewise-linear CDF, exponential tails)."""
        q = GQ[pos]
        x = x.double()
        dq = (q[:, 1:] - q[:, :-1]).clamp(min=1e-3)
        dens_in = (GP[1:] - GP[:-1]) / dq                         # [n, NQ-1]
        j = torch.searchsorted(q.contiguous(), x.contiguous()).clamp(1, q.shape[1] - 1) - 1
        dens = torch.gather(dens_in, 1, j)
        d0, d1 = dens_in[:, :1], dens_in[:, -1:]
        w0, w1 = GP[0] / d0, (1 - GP[-1]) / d1
        lo = d0 * torch.exp(-(q[:, :1] - x) / w0)
        hi = d1 * torch.exp(-(x - q[:, -1:]) / w1)
        dens = torch.where(x < q[:, :1], lo, torch.where(x > q[:, -1:], hi, dens))
        return torch.log(dens.clamp(min=1e-12)).float()

    GUIDE = guide_logpdf
for name, spec in build_methods().items():
    if name in results:
        print(f"{name}: done earlier, skipped")
        continue
    prior, err, prior_only = spec[:3]
    lam = spec[3] if len(spec) > 3 else None
    if a.error_override:
        err = em.ErrorModel(**_eo)
    t0 = time.time()
    mseed = a.seed * 100003 + zlib.crc32(name.encode()) % 100000      # per-method seed: order/resume independent
    torch.manual_seed(mseed)
    gen = torch.Generator().manual_seed(mseed)
    u = torch.zeros_like(use) if prior_only else use
    guide = (target_idx, GUIDE, lam) if lam is not None else None
    post = em.e_step(prior, d, course, cut, u, err, ecfg, gen, guide=guide)
    z = post["z"]                                            # [R, P, D]
    b = em.take(d, course)
    ref = M.reference(b["X"], b["M"], d["cov_names"])
    theta = M.z_to_theta(z, ref[:, None])
    P = z.shape[1]
    # predictive draws at the target level
    oi = torch.full_like(b["lev_idx"], -1)
    oi[:, 0] = target_idx
    c = torch.empty(R, P)
    for s in range(0, R, 1024):
        sl = slice(s, s + 1024)
        bb = {k: v[sl] for k, v in b.items() if torch.is_tensor(v)}
        cc = em.predict_conc(theta[sl].reshape(-1, M.D_Z), bb, P, obs_idx=oi[sl, :1])
        c[sl] = cc.view(-1, P)
    ysamp = err.sample(c)
    rows_k0, rows_k1 = kk == 0, kk > 0
    res = {"a_priori": mt.level_metrics(ysamp[rows_k0], y[rows_k0], cens[rows_k0], gen),
           "bayesian": mt.level_metrics(ysamp[rows_k1], y[rows_k1], cens[rows_k1], gen),
           "ess_mean": float(post["ess"].mean()), "k_mean": float(post["k"].mean())}
    pr = mt.per_row(ysamp, y, cens)
    if truth:
        logcl = theta[..., :M.N_W] @ M.BASIS.T               # [R, P, 336]
        tl = torch.log(d["cl_true"][course])
        pm = logcl.mean(1)
        past = (hrs < cut[:, None]).float()
        fut = ((hrs >= cut[:, None]) & (hrs < cut[:, None] + 24)).float()
        sq = (pm - tl) ** 2
        pr["logcl_past_mse"] = ((sq * past).sum(1) / past.sum(1).clamp(min=1)).masked_fill(past.sum(1) == 0, float("nan"))
        pr["logcl_next24_mse"] = (sq * fut).sum(1) / fut.sum(1).clamp(min=1)
        # AUC over the next 24 h: truth (true CL, V1, true dose times) vs posterior mean (recorded doses)
        k0 = (cut / pk.DT).long().clamp(max=pk.T_STEPS - 1)
        k1 = (k0 + int(24 / pk.DT)).clamp(max=pk.T_STEPS)
        auc_true = torch.empty(R)
        auc_pred = torch.empty(R)
        for s in range(0, R, 256):
            sl = slice(s, s + 256)
            idx = course[sl]
            ct = pk.simulate(d["cl_true"][idx], d["v1_true"][idx], d["rates_true"][idx][:, :int(k1[sl].max())])
            cl_p, v1_p = M.theta_to_cl_v1(theta[sl].reshape(-1, M.D_Z))
            cp = pk.simulate(cl_p, v1_p, d["rates"][idx][:, :int(k1[sl].max())], rep=P).view(len(idx), P, -1)
            stp = torch.arange(ct.shape[1])[None]
            w = ((stp >= k0[sl, None]) & (stp < k1[sl, None])).float() * pk.DT
            auc_true[sl] = (ct * w).sum(1)
            auc_pred[sl] = (cp.mean(1) * w).sum(1)
        pr["auc24_ape"] = (auc_pred - auc_true).abs() / auc_true * 100
        for part, m in (("a_priori", rows_k0), ("bayesian", rows_k1)):
            res[part]["logCL_RMSE_past"] = float(np.sqrt(np.nanmean(pr["logcl_past_mse"][m].numpy())))
            res[part]["logCL_RMSE_next24h"] = float(pr["logcl_next24_mse"][m].mean().sqrt())
            res[part]["AUC24_MAPE"] = float(pr["auc24_ape"][m].mean())
            res[part]["AUC24_within20pct"] = float((pr["auc24_ape"][m] <= 20).float().mean() * 100)
    # held-out marginal likelihood: all levels of each test course, full prompt (overfitting check vs validation)
    allc = torch.arange(N)
    if not a.skip_logz:
        lz = em.e_step(prior, d, allc, d["end"][:N], d["lev_idx"][:N] >= 0, err, em.EConfig(), gen)
        res["test_logz"] = float(lz["logz"].mean())
        res["test_ess_mean"] = float(lz["ess"].mean())
        res["test_frac_kmax"] = float((lz["k"] >= em.EConfig().k_max).float().mean())
    if a.save_q and not Path(a.save_q).exists():
        QG = torch.tensor([0.025, 0.05] + [0.1 * i for i in range(1, 10)] + [0.95, 0.975, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85]).sort().values
        np.savez_compressed(a.save_q, n_courses=N, course=course.numpy(), k=kk.numpy(), q=torch.quantile(ysamp, QG, dim=-1).T.numpy().astype(np.float32))
    res["sec"] = round(time.time() - t0)
    results[name] = res
    per_rows[name] = {k: v.numpy() for k, v in pr.items()}
    ckpt.atomic_save({"name": name, "res": res, "pr": per_rows[name]}, PART / f"{name}.pt")
    print(name, json.dumps({p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[p].items() if k != "PIT_hist10"} for p in ("a_priori", "bayesian")}), f"{res['sec']}s", flush=True)

ckpt.atomic_json(results, out / "metrics.json")
ckpt.atomic_npz(out / "per_row.npz", course=course.numpy(), k=kk.numpy(), grp=(d["grp"] if "grp" in d else torch.arange(len(d["end"])))[course].numpy(), 
                **{f"{m}__{k}": v for m, r in per_rows.items() for k, v in r.items()})
ckpt.atomic_text(time.strftime("%Y-%m-%d %H:%M:%S"), out / "EVAL_DONE")
print("saved", out)
