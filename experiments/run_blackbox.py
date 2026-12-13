"""M4: black-box sequence model (no PK physics), the DeepTDM/JointMLP family (ANALYSIS_PLAN 4b).

For each forecast row (course i, level k) it sees the admission covariates and every event before the draw
time of level k (doses: time/mg/duration; earlier levels: time/value/censored; SCr: time/value). A 2-layer
transformer outputs 19 monotone quantiles of level k, trained by pinball loss on the training courses' rows;
the step with the best validation pinball loss is kept. 128 predictive draws (inverse-CDF interpolation of the
quantiles) are scored with the same code as every other method; per-row outputs share the evaluation row order.

    python experiments/run_blackbox.py --name m4_bb_n11k_s0 --n 11000 --seed 0
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt, metrics as mt, model as M, pk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--train", default=str(ROOT / "data/synth/train20k_s101.pt"))
ap.add_argument("--val", default=str(ROOT / "data/synth/val1k_s303.pt"))
ap.add_argument("--test", default=str(ROOT / "data/synth/test2k_s202.pt"))
ap.add_argument("--n", type=int, default=11000)
ap.add_argument("--subset", default=None, help="file with training course indices (stratified learning curve); overrides --n")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out_root", default=str(ROOT / "runs"))
ap.add_argument("--phys_train", nargs="*", default=None, help="cross-fitted physics quantile .npz files, in course order (half A then half B)")
ap.add_argument("--phys_val", default=None)
ap.add_argument("--phys_test", default=None)
ap.add_argument("--predict_only", action="store_true", help="load <run>/model.pt, skip training, (re)write eval outputs incl. quantile files")
ap.add_argument("--score_val", action="store_true", help="load <run>/model.pt and write eval_val/metrics.json (M4 and guarded M4 on validation) and eval/metrics_guard.json (guarded M4 on test); other outputs untouched")
ap.add_argument("--no_prev_levels", action="store_true", help="variant without earlier levels as inputs (covariates, doses, SCr only)")
ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
out = Path(a.out_root) / a.name
(out / "eval").mkdir(parents=True, exist_ok=True)
if a.score_val:
    a.predict_only = True
if (out / "DONE").exists() and not (a.fresh or a.predict_only):
    print(f"{a.name}: already finished (DONE present), nothing to do")
    sys.exit(0)
STATE = out / "state.pt"
cfg_now = {**{k: v for k, v in vars(a).items() if k not in ("fresh", "predict_only")}, "prior_type": "blackbox"}
state = None if (a.fresh or a.predict_only) else ckpt.load(STATE)
if state is not None and ckpt.same_config(state["config"], cfg_now):
    raise SystemExit(f"checkpoint config differs in {ckpt.same_config(state['config'], cfg_now)}; use --fresh")
if not a.predict_only:
    ckpt.atomic_json(cfg_now, out / "config.json")
logf = open(out / "log.jsonl", "a", encoding="utf-8")
QS = torch.tensor([0.025, 0.05] + [0.1 * i for i in range(1, 10)] + [0.95, 0.975, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85]).sort().values
NQ = len(QS)
MAXEV = 96


def log(**kw):
    kw["t"] = time.strftime("%H:%M:%S")
    print(json.dumps(kw), flush=True)
    logf.write(json.dumps(kw) + "\n")
    logf.flush()


def dose_events(rates):
    """[N, T] recorded infusion rates -> list per course of (start_h, dur_h, mg)."""
    r = rates.numpy()
    out = []
    for row in r:
        on = row > 0
        st = np.where(on & ~np.r_[False, on[:-1]])[0]
        en = np.where(on & ~np.r_[on[1:], False])[0]
        out.append([(s * pk.DT, (e - s + 1) * pk.DT, float(row[s:e + 1].sum() * pk.DT)) for s, e in zip(st, en)])
    return out


def build_rows(d, courses):
    """Forecast rows in evaluate.py order + event tensors [R, MAXEV, 6] (type one-hot 3, dt, value, extra)."""
    courses = [int(c) for c in courses]
    nlev = {c: int(v) for c, v in zip(courses, (d["lev_idx"][courses] >= 0).sum(1).tolist())}
    doses = dict(zip(courses, dose_events(d["rates"][courses])))
    course, kk, ev, evm, y, cens = [], [], [], [], [], []
    for i in courses:
        st, sv = d["scr_t"][i], d["scr_v"][i]
        for k in range(int(nlev[i])):
            cut = float(d["lev_t"][i, k])
            E = []
            for (s, du, mg) in doses[i]:
                if s < cut:
                    E.append((0, s - cut, mg / 1000.0, du))
            for j in (range(0) if a.no_prev_levels else range(k)):
                E.append((1, float(d["lev_t"][i, j]) - cut, float(d["lev_v"][i, j]) / 20.0, float(d["lev_cens"][i, j])))
            for t_, v_ in zip(st.tolist(), sv.tolist()):
                if -900 < t_ <= cut:
                    E.append((2, t_ - cut, math.log(max(v_, 0.1)), 0.0))
            E = sorted(E, key=lambda e: e[1])[-MAXEV:]
            arr = np.zeros((MAXEV, 6), np.float32)
            m = np.zeros(MAXEV, bool)
            for j, (ty, dt, v, x) in enumerate(E):
                arr[j, ty] = 1
                arr[j, 3] = dt / 100.0
                arr[j, 4] = v
                arr[j, 5] = x
                m[j] = True
            course.append(i)
            kk.append(k)
            ev.append(arr)
            evm.append(m)
            y.append(float(d["lev_v"][i, k]))
            cens.append(bool(d["lev_cens"][i, k]))
    return dict(course=torch.tensor(course), k=torch.tensor(kk), ev=torch.tensor(np.stack(ev)), evm=torch.tensor(np.stack(evm)),
                y=torch.tensor(y), cens=torch.tensor(cens))


class BlackBox(nn.Module):
    def __init__(self, n_cov, cov_mean, cov_std, d=64, n_phys=0):
        super().__init__()
        self.register_buffer("cm", cov_mean)
        self.register_buffer("cs", cov_std)
        self.cov = nn.Sequential(nn.Linear(2 * n_cov, d), nn.SiLU(), nn.Linear(d, d))
        self.tok = nn.Sequential(nn.Linear(6 + 16, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, 2)
        self.n_phys = n_phys
        self.head = nn.Sequential(nn.Linear(2 * d + n_phys, 2 * d), nn.SiLU(), nn.Linear(2 * d, NQ))

    def forward(self, X, Mk, ev, evm, phys=None):
        hc = self.cov(torch.cat([(X - self.cm) / self.cs * Mk, Mk], -1))
        f = torch.arange(8, dtype=torch.float32)
        te = ev[..., 3:4] * torch.exp(f)[None, None] / 10
        tok = self.tok(torch.cat([ev, torch.sin(te), torch.cos(te)], -1)) + hc[:, None]
        h = self.tr(tok, src_key_padding_mask=~evm)
        h = (h * evm[..., None]).sum(1) / evm.sum(1, keepdim=True).clamp(min=1)
        z = [h, hc] + ([torch.log1p(phys.clamp(min=0)) / 3] if self.n_phys else [])
        raw = self.head(torch.cat(z, -1))
        q0 = raw[:, :1]
        inc = F.softplus(raw[:, 1:]) + 1e-3
        return torch.cat([q0, q0 + torch.cumsum(inc, -1)], -1) * 10.0        # mg/L, monotone


def pinball(q, y):
    diff = y[:, None] - q
    return torch.maximum(QS * diff, (QS - 1) * diff).mean()


def draws(q, S=128, gen=None):
    """Inverse-CDF sampling from piecewise-linear quantiles (linear tail extrapolation)."""
    u = torch.rand(len(q), S, generator=gen)
    qs = QS
    lo_slope = (q[:, 1] - q[:, 0]) / (qs[1] - qs[0])
    hi_slope = (q[:, -1] - q[:, -2]) / (qs[-1] - qs[-2])
    idx = torch.searchsorted(qs, u.contiguous()).clamp(1, NQ - 1)
    q_lo, q_hi = torch.gather(q, 1, idx - 1), torch.gather(q, 1, idx)
    u_lo, u_hi = qs[idx - 1], qs[idx]
    x = q_lo + (u - u_lo) / (u_hi - u_lo) * (q_hi - q_lo)
    x = torch.where(u < qs[0], q[:, :1] + (u - qs[0]) * lo_slope[:, None], x)
    x = torch.where(u > qs[-1], q[:, -1:] + (u - qs[-1]) * hi_slope[:, None], x)
    return x.clamp(min=0.1)


tr = torch.load(a.train, weights_only=False)
va = torch.load(a.val, weights_only=False)
te = torch.load(a.test, weights_only=False)
if a.n <= 0:
    a.n = len(tr["end"])
t0 = time.time()
# building rows is slow and identical for every seed: cache once per (data files, n, options), next to the training data
import hashlib  # noqa: E402
TR_IDX = torch.load(a.subset) if a.subset else torch.arange(a.n)
_key = (str(Path(a.train).resolve()), str(Path(a.val).resolve()), str(Path(a.test).resolve()), a.n, a.subset, a.no_prev_levels, MAXEV,
        *(Path(f).stat().st_mtime_ns for f in (a.train, a.val, a.test)))
ROWS = Path(a.train).with_name(f"_m4rows_{hashlib.sha1(repr(_key).encode()).hexdigest()[:12]}.pt")
cache = ckpt.load(ROWS) if not a.fresh else None
if cache is not None and cache.get("key") == _key:
    R_tr, R_va, R_te = cache["tr"], cache["va"], cache["te"]
else:
    R_tr = build_rows(tr, TR_IDX.tolist())
    R_va = build_rows(va, range(len(va["end"])))
    R_te = build_rows(te, range(len(te["end"])))
    ckpt.atomic_save({"key": _key, "tr": R_tr, "va": R_va, "te": R_te}, ROWS)
log(msg="rows", train=len(R_tr["y"]), val=len(R_va["y"]), test=len(R_te["y"]), sec=round(time.time() - t0))
mu, sd = M.cov_stats(tr["X"][TR_IDX], tr["M"][TR_IDX])
def attach_phys(R, files):
    """Physics predictive quantiles per forecast row, matched on (course, k). Files are in course order; each file's
    course index restarts at 0 (one file per half), so later files are offset by the courses before them."""
    if not files:
        return None
    look, off = {}, 0
    for f in files:
        z = np.load(f)
        for c, k, q in zip(z["course"], z["k"], z["q"]):
            look[(int(c) + off, int(k))] = q
        off += int(z["n_courses"]) if "n_courses" in z.files else int(z["course"].max()) + 1
    miss = 0
    out = np.zeros((len(R["y"]), NQ), np.float32)
    for i, (c, k) in enumerate(zip(R["course"].tolist(), R["k"].tolist())):
        q = look.get((c, k))
        if q is None:
            miss += 1
        else:
            out[i] = q
    log(msg="phys features", rows=len(out), missing=miss)
    return torch.tensor(out)


P_tr = attach_phys(R_tr, a.phys_train)
P_va = attach_phys(R_va, [a.phys_val] if a.phys_val else None)
P_te = attach_phys(R_te, [a.phys_test] if a.phys_test else None)
net = BlackBox(tr["X"].shape[1], mu, sd, n_phys=NQ if P_tr is not None else 0)
log(msg="params", n=sum(p.numel() for p in net.parameters()))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
ok_tr = ~R_tr["cens"]
idx_tr = torch.where(ok_tr)[0]
gen = torch.Generator().manual_seed(a.seed)


def batch(R, d, sel, P=None):
    c = R["course"][sel]
    return d["X"][c], d["M"][c], R["ev"][sel], R["evm"][sel], (P[sel] if P is not None else None)


@torch.no_grad()
def predict(R, d, P=None):
    net.eval()
    qs = []
    for s in range(0, len(R["y"]), 2048):
        sel = torch.arange(s, min(s + 2048, len(R["y"])))
        qs.append(net(*batch(R, d, sel, P)))
    net.train()
    return torch.cat(qs)


best, best_state = 1e9, None
step0 = 1
if a.predict_only:
    best_state = torch.load(out / "model.pt")
    best = float("nan")
elif state is not None:
    net.load_state_dict(state["net"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    best, best_state = state["best"], state["best_state"]
    ckpt.set_rng_state(state["rng"], gen)
    step0 = state["step"] + 1
    log(msg="resume", step=state["step"])
for step in range(step0, 0 if a.predict_only else a.steps + 1):
    sel = idx_tr[torch.randint(0, len(idx_tr), (256,), generator=gen)]
    loss = pinball(net(*batch(R_tr, tr, sel, P_tr)), R_tr["y"][sel])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 500 == 0:
        qv = predict(R_va, va, P_va)
        vl = float(pinball(qv[~R_va["cens"]], R_va["y"][~R_va["cens"]]))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        log(msg="train", step=step, train_pinball=float(loss), val_pinball=vl, best=vl == best)
        ckpt.atomic_save({"config": cfg_now, "step": step, "net": net.state_dict(), "opt": opt.state_dict(),
                          "sched": sched.state_dict(), "best": best, "best_state": best_state,
                          "rng": ckpt.rng_state(gen)}, STATE)
net.load_state_dict(best_state)
if not a.predict_only:
    ckpt.atomic_save(best_state, out / "model.pt")

if a.score_val:   # fallback analysis: validation scores (raw and guarded [0.1, 80] mg/L) + guarded test score
    def _score(R_, d_, P_, tag):
        ys_ = draws(predict(R_, d_, P_), 128, torch.Generator().manual_seed(a.seed))
        k_, y_, c_ = R_["k"], R_["y"], R_["cens"]
        g = torch.Generator().manual_seed(a.seed)
        r = {}
        for nm_, yy in (("M4BB", ys_), ("M4BB_guard", ys_.clamp(0.1, 80.0))):
            r[nm_] = {"a_priori": mt.level_metrics(yy[k_ == 0], y_[k_ == 0], c_[k_ == 0], g),
                      "bayesian": mt.level_metrics(yy[k_ > 0], y_[k_ > 0], c_[k_ > 0], g)}
        return r
    (out / "eval_val").mkdir(exist_ok=True)
    rv = _score(R_va, va, P_va, "val")
    ckpt.atomic_json(rv, out / "eval_val" / "metrics.json")
    rt = _score(R_te, te, P_te, "test")
    ckpt.atomic_json({"M4BB_guard": rt["M4BB_guard"], "M4BB_check": rt["M4BB"]}, out / "eval" / "metrics_guard.json")
    print(f"{a.name}: score_val written")
    sys.exit(0)

q = predict(R_te, te, P_te)
for nm, R_, d_, P_, qq in (("val", R_va, va, P_va, None), ("test", R_te, te, P_te, q)):
    qq = predict(R_, d_, P_) if qq is None else qq
    ckpt.atomic_npz(out / "eval" / f"q_{nm}.npz", course=R_["course"].numpy(), k=R_["k"].numpy(), q=qq.numpy().astype(np.float32),
                    qs=QS.numpy(), n_courses=len(d_["end"]))
ys = draws(q, 128, torch.Generator().manual_seed(a.seed))
kk, y, cens = R_te["k"], R_te["y"], R_te["cens"]
name = f"M4BB_{a.name}"
res = {"a_priori": mt.level_metrics(ys[kk == 0], y[kk == 0], cens[kk == 0], gen),
       "bayesian": mt.level_metrics(ys[kk > 0], y[kk > 0], cens[kk > 0], gen),
       "best_val_pinball": best, "sec": round(time.time() - t0)}
ckpt.atomic_json({name: res}, out / "eval" / "metrics.json")
pr = mt.per_row(ys, y, cens)
ckpt.atomic_npz(out / "eval" / "per_row.npz", course=R_te["course"].numpy(), k=kk.numpy(),
                grp=(te["grp"] if "grp" in te else torch.arange(len(te["end"])))[R_te["course"]].numpy(),
                **{f"{name}__{k}": v.numpy() for k, v in pr.items()})
log(msg="done", **{p: {k: round(v, 3) for k, v in res[p].items() if isinstance(v, float)} for p in ("a_priori", "bayesian")})
if not a.predict_only:
    ckpt.atomic_text(time.strftime("%Y-%m-%d %H:%M:%S"), out / "DONE")
    STATE.unlink(missing_ok=True)
