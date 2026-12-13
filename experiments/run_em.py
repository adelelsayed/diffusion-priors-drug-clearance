"""Monte-Carlo EM for the flow-matching prior (semi-synthetic or real course tensors).

    python experiments/run_em.py --name main_n11k_s0 --n 11000 --seed 0
Options select the ablations (source, augmentation, sampler settings, error-model refit).
Writes runs/<name>/{config.json, log.jsonl, model.pt, error.json}.

Resumable: a checkpoint (state.pt) is written atomically after each E-step, every 500 M-step steps and after each
round. Re-running the same command continues from the last checkpoint; a finished run (DONE file) exits at once.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, em, model as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--train", default=str(ROOT / "data/synth/train20k_s101.pt"))
ap.add_argument("--val", default=str(ROOT / "data/synth/val1k_s303.pt"))
ap.add_argument("--n", type=int, default=11000)
ap.add_argument("--subset", default=None, help="file with training course indices (stratified learning curve); overrides --n")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--iters", type=int, default=6)
ap.add_argument("--steps0", type=int, default=3000)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--k0", type=int, default=64)
ap.add_argument("--k_max", type=int, default=1024)
ap.add_argument("--ess_min", type=float, default=24.0)
ap.add_argument("--no_truncate", action="store_true")
ap.add_argument("--sampler", choices=["is", "smc"], default="is", help="E-step sampler (S-a IS / S-b SMC-pCN)")
ap.add_argument("--source", choices=["gauss", "informed"], default="gauss")
ap.add_argument("--no_augment", action="store_true")
ap.add_argument("--fit_error", action="store_true", default=True)
ap.add_argument("--fixed_error", action="store_true")
ap.add_argument("--width", type=int, default=128)
ap.add_argument("--lr_decay", type=float, default=0.7)
ap.add_argument("--d_h", type=int, default=64, help="prompt summary size")
ap.add_argument("--prior_type", choices=["flow", "gauss_nn", "mdn", "diffusion", "coupling", "sde", "sde2"], default="flow", help="prior family (ANALYSIS_PLAN 4b)")
ap.add_argument("--no_scr", action="store_true", help="ablation: no SCr series in the prompt")
ap.add_argument("--no_ts", action="store_true", help="ablation: no extra time-stamped series (labs/ICU/meds) in the prompt")
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--out_root", default=str(ROOT / "runs"), help="real data: put runs under the credentialed derived folder")
ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
a = ap.parse_args()

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
gen = torch.Generator().manual_seed(a.seed)
out = Path(a.out_root) / a.name
out.mkdir(parents=True, exist_ok=True)
if (out / "DONE").exists() and not a.fresh:
    print(f"{a.name}: already finished (DONE present), nothing to do")
    sys.exit(0)
STATE = out / "state.pt"
state = None if a.fresh else ckpt.load(STATE)
cfg_now = {k: v for k, v in vars(a).items() if k != "fresh"}
if state is not None:
    diff = ckpt.same_config(state["config"], cfg_now)
    if diff:
        raise SystemExit(f"checkpoint config differs in {diff}; use --fresh to restart")
ckpt.atomic_json(cfg_now, out / "config.json")
logf = open(out / "log.jsonl", "a", encoding="utf-8")


def log(msg, **kw):
    rec = {"t": time.strftime("%H:%M:%S"), "msg": msg, **kw}
    print(json.dumps(rec), flush=True)
    logf.write(json.dumps(rec) + "\n")
    logf.flush()


tr = torch.load(a.train, weights_only=False)
if a.n <= 0:
    a.n = len(tr["end"])
va = torch.load(a.val, weights_only=False)
has_truth = "cl_true" in tr
rows = torch.load(a.subset) if a.subset else torch.arange(a.n)
if a.subset:
    a.n = len(rows)
use = tr["lev_idx"][rows] >= 0
end = tr["end"][rows]
v_rows = torch.arange(len(va["end"]))
v_use = va["lev_idx"] >= 0
v_end = va["end"]

err = em.ErrorModel()
ecfg = em.EConfig(k0=a.k0, k_max=a.k_max, ess_min=a.ess_min, truncate=not a.no_truncate)
mcfg = em.MConfig(steps=a.steps0, augment=not a.no_augment)
b0 = em.GaussPrior(tr["cov_names"], time_varying=True)
source = b0 if a.source == "informed" else None
mu, sd = M.cov_stats(tr["X"][rows], tr["M"][rows])
PriorCls = M.PRIOR_CLASSES[a.prior_type]
fp = PriorCls(tr["cov_names"], mu, sd, d_h=a.d_h, width=(96 if a.prior_type == "coupling" and a.width == 128 else a.width),
              use_scr=not a.no_scr, n_ts=0 if a.no_ts else len(tr.get("ts_names", [])))


def truth_rmse(d, idx, z):
    """Posterior-mean log CL error vs truth over each course's observed window (synthetic only)."""
    ref = M.reference(d["X"][idx], d["M"][idx], d["cov_names"])
    logcl = (M.z_to_theta(z, ref[:, None])[..., :M.N_W] @ M.BASIS.T).mean(1)
    win = (torch.arange(336)[None] < d["end"][idx][:, None]).float()
    return float((((logcl - torch.log(d["cl_true"][idx])) ** 2 * win).sum() / win.sum()).sqrt())


def evaluate(prior, it):
    t0 = time.time()
    r = em.e_step(prior, va, v_rows, v_end, v_use, err, ecfg, gen)
    rec = dict(iter=it, val_logz=float(r["logz"].mean()), val_ess=float(r["ess"].mean()))
    if has_truth:
        rec["val_post_rmse"] = truth_rmse(va, v_rows, r["z"])
        rp = em.e_step(prior, va, v_rows, v_end, torch.zeros_like(v_use), err, ecfg, gen)
        rec["val_prior_rmse"] = truth_rmse(va, v_rows, rp["z"])
    rec["sec"] = round(time.time() - t0)
    return rec


prior = b0
opt = None
best = -1e9
it0, phase, r, m_start, m_losses = 0, "e", None, 0, None


def save_state(it, phase, particles=None, m_done=0, losses=None):
    ckpt.atomic_save({"config": cfg_now, "it": it, "phase": phase, "best": best, "err": asdict(err),
                      "mcfg_steps": mcfg.steps, "fp": fp.state_dict(), "opt": opt.state_dict() if opt is not None else None,
                      "particles": particles, "m_done": m_done, "losses": losses, "rng": ckpt.rng_state(gen)}, STATE)


if state is not None:                                     # ---- resume
    err = em.ErrorModel(**state["err"])
    best, mcfg.steps = state["best"], state["mcfg_steps"]
    fp.load_state_dict(state["fp"])
    if state["opt"] is not None:
        opt = torch.optim.AdamW(fp.parameters(), lr=mcfg.lr, weight_decay=1e-4)
        opt.load_state_dict(state["opt"])
    ckpt.set_rng_state(state["rng"], gen)
    it0, phase = state["it"], state["phase"]
    if phase in ("m", "m_mid"):
        r = {"z": state["particles"]}
        m_start, m_losses = state["m_done"], state["losses"]
    if it0 > 0 or phase != "e":
        prior = em.FlowPriorWrap(fp, source=source) if (it0 > 0) else b0
    log("resume", iter=it0, phase=phase, m_done=m_start)

for it in range(it0, a.iters + 1):
    if not (it == it0 and phase in ("m", "m_mid")):
        t0 = time.time()
        if a.sampler == "smc":
            r = em.e_step_smc(prior, tr, rows, end, use, err, em.SMCConfig(), gen)
        else:
            r = em.e_step(prior, tr, rows, end, use, err, ecfg, gen)
        rec = dict(iter=it, prior="B0" if it == 0 else "flow", train_logz=float(r["logz"].mean()),
                   ess_mean=float(r["ess"].mean()), k_mean=float(r["k"].mean()),
                   frac_kmax=float((r["k"] >= a.k_max).float().mean()), e_sec=round(time.time() - t0))
        if has_truth:
            rec["train_post_rmse"] = truth_rmse(tr, rows, r["z"])
        rec.update({f"err_{k}": v for k, v in asdict(err).items() if k != "df"})
        rec.update(evaluate(prior, it))
        if it > 0 and rec["val_logz"] > best:     # model selection by held-out marginal likelihood (levels only)
            best = rec["val_logz"]
            rec["best"] = True
            ckpt.atomic_save(fp.state_dict(), out / "model_best.pt")
            ckpt.atomic_json(asdict(err), out / "error_best.json")
        log("e-step", **rec)
        if it == a.iters:
            break
        # error model refit on posterior particles
        if not a.fixed_error:
            sub = rows[:min(len(rows), 3000)]
            b = em.take(tr, sub)
            ref = M.reference(b["X"], b["M"], tr["cov_names"])
            zz = r["z"][:len(sub), :8]
            c = em.predict_conc(M.z_to_theta(zz.reshape(-1, M.D_Z), ref.repeat_interleave(8, 0)), b, 8).view(len(sub), 8, -1)
            err.fit(c.detach(), b["lev_v"], b["lev_cens"], use[:len(sub)].float())
            if it == 0:   # the classic PopPK (B0) error-model estimate, reused by the baselines
                ckpt.atomic_json(asdict(err), out / "error_b0.json")
        if it == 1:
            mcfg.steps = a.steps
        if opt is not None:
            for g in opt.param_groups:
                g["lr"] *= a.lr_decay
        m_start, m_losses = 0, None
        save_state(it, "m", particles=r["z"])             # E-step done: a crash from here on skips it
    t0 = time.time()
    opt, loss = em.m_step(fp, tr, rows, r["z"], mcfg, opt=opt, gen=gen, source=source, start=m_start, losses=m_losses,
                          ckpt_fn=lambda done, o, ls, _it=it, _z=r["z"]: (globals().__setitem__("opt", o),
                                                                          save_state(_it, "m_mid", _z, done, ls)))
    log("m-step", iter=it, loss=loss, m_sec=round(time.time() - t0), resumed_from=m_start or None)
    prior = em.FlowPriorWrap(fp, source=source)
    ckpt.atomic_save(fp.state_dict(), out / "model.pt")
    ckpt.atomic_json(asdict(err), out / "error.json")
    m_start, m_losses = 0, None
    save_state(it + 1, "e")                                # next round starts with its E-step
log("done")
ckpt.atomic_text(time.strftime("%Y-%m-%d %H:%M:%S"), out / "DONE")
STATE.unlink(missing_ok=True)
