"""Score-PK dosing explorer: model loading, patient tensors, posterior (E-step), regimen simulation and planning.

The trained prior describes a patient's CLEARANCE trajectory (and V1). It is conditioned on covariates, creatinine and
(real models) lab series, never on doses, and vancomycin PK is linear. So for one patient and one "now":
  1. run the E-step once (condition on the levels measured before now) -> P posterior curves (CL(t), V1);
  2. any regimen is then just a new infusion-rate vector pushed through the exact 2-compartment model for each curve.
Planning uses linearity: concentration = (past doses) + sum_k amount_k * (response to unit basis regimen k).

RESEARCH PROTOTYPE. Not a medical device; not for clinical decisions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import em, model as M, pk  # noqa: E402

torch.set_num_threads(int(os.environ.get("SCOREPK_APP_THREADS", "4")))
HOURS, DT, T = pk.HOURS, pk.DT, pk.T_STEPS
HOURLY_IDX = torch.arange(HOURS) * pk.STEPS_PER_HOUR + (pk.STEPS_PER_HOUR - 1)    # end of each hour -> t = h + 1
S_MAX, L_MAX = 40, 12
SYN_COV = ["age", "female", "weight", "height", "icu", "sepsis", "chf", "diabetes", "scr_prior", "scr_adm"]
REAL_COV = ["age", "female", "weight", "height", "icu", "scr_prior", "scr_adm", "scr_prior_n", "scr_prior_sd", "egfr_omr",
            "bmi_omr", "service_surgical", "dx_chf", "dx_diabetes", "dx_ckd", "dx_cirrhosis"]
REAL_N_TS = 16

# ------------------------------------------------------------------------------------------------ models
DEFAULT_MODELS = [
    dict(id="fm_syn", name="FM flow matching (synthetic-trained, 11k courses, 6 EM rounds)", kind="run", dir="runs/main_n11k_s0", cov="synthetic"),
    dict(id="sde2_syn", name="SDE2 stable + variable volatility (synthetic, demo-trained: 3k courses, 2 rounds)", kind="run",
         dir="runs/sde2_smoke_synth", cov="synthetic"),
    dict(id="sde_syn", name="SDE one volatility (synthetic, demo-trained: 3k courses, 2 rounds)", kind="run", dir="runs/sde_v5_smoke_synth", cov="synthetic"),
    dict(id="b0_syn", name="B0 published PopPK (Goti 2018 + Cockcroft-Gault)", kind="b0", cov="synthetic"),
]


def model_specs():
    """Default synthetic models, plus the investigator's own models from SCOREPK_APP_MODELS (a JSON file, same fields;
    cov = "real" for models trained on the real-data covariate set)."""
    specs = [dict(s) for s in DEFAULT_MODELS]
    extra = os.environ.get("SCOREPK_APP_MODELS")
    if extra and Path(extra).exists():
        specs += json.loads(Path(extra).read_text())
        specs.append(dict(id="b0_real", name="B0 published PopPK (real covariate set)", kind="b0", cov="real"))
    return specs


class LoadedModel:
    def __init__(self, spec):
        self.spec = spec
        self.cov_names = SYN_COV if spec.get("cov", "synthetic") == "synthetic" else REAL_COV
        if spec["kind"] == "b0":
            self.prior = em.GaussPrior(self.cov_names, True)
            self.err = em.ErrorModel(prop=0.15, add=2.0)
            return
        rd = Path(spec["dir"])
        rd = rd if rd.is_absolute() else ROOT / rd
        cfg = json.loads((rd / "config.json").read_text())
        ptype = cfg.get("prior_type") or "flow"
        n_ts = 0 if (self.cov_names is SYN_COV or cfg.get("no_ts")) else REAL_N_TS
        C = M.PRIOR_CLASSES[ptype]
        nf = len(self.cov_names)
        w = cfg.get("width", 128)
        w = 96 if ptype == "coupling" and w == 128 else w
        fp = C(self.cov_names, torch.zeros(nf), torch.ones(nf), d_h=cfg.get("d_h") or 64, width=w,
               use_scr=not cfg.get("no_scr", False), n_ts=n_ts)
        fp.load_state_dict(torch.load(rd / ("model_best.pt" if (rd / "model_best.pt").exists() else "model.pt")))   # also restores cov_mean/std
        fp.eval()
        self.prior = em.FlowPriorWrap(fp)
        ef = rd / ("error_best.json" if (rd / "error_best.json").exists() else "error.json")
        self.err = em.ErrorModel(**json.loads(ef.read_text()))


_MODELS: dict[str, LoadedModel] = {}


def get_model(mid):
    if mid not in _MODELS:
        spec = next(s for s in model_specs() if s["id"] == mid)
        _MODELS[mid] = LoadedModel(spec)
    return _MODELS[mid]


# ------------------------------------------------------------------------------------------------ example patients (synthetic)
_SYN = None


def _syn():
    global _SYN
    if _SYN is None:
        _SYN = torch.load(ROOT / "data/synth/test2k_s202.pt", weights_only=False)
    return _SYN


def _doses_from_rates(r):
    r = r.numpy()
    on = r > 0
    st = np.where(on & ~np.r_[False, on[:-1]])[0]
    en = np.where(on & ~np.r_[on[1:], False])[0]
    return [dict(start=round(s * DT, 2), dur=round((e - s + 1) * DT, 2), mg=round(float(r[s:e + 1].sum() * DT), 1)) for s, e in zip(st, en)]


def example_list():
    d = _syn()
    nl = (d["lev_idx"] >= 0).sum(1)
    out = []
    picks = {"AKI": torch.where(d["aki"] & (nl >= 3))[0][:5], "augmented clearance (ARC)": torch.where(d["arc"] & (nl >= 3))[0][:4],
             "stable kidney function": torch.where(~d["aki"] & ~d["arc"] & (nl >= 3))[0][:4]}
    for lab, idx in picks.items():
        for i in idx.tolist():
            X = d["X"][i]
            out.append(dict(pid=f"syn{i}", label=f"#{i} {lab}: {X[0]:.0f} y, {'F' if X[1] > 0 else 'M'}, {X[2]:.0f} kg, "
                                                 f"{'ICU' if X[4] > 0 else 'ward'}, admission SCr {X[9]:.2f}, {int(nl[i])} levels"))
    return out


def example_patient(pid):
    d = _syn()
    i = int(pid[3:])
    sc = d["scr_t"][i] > -900
    lv = d["lev_idx"][i] >= 0
    return dict(pid=pid, cov_set="synthetic",
                cov={n: (None if float(d["M"][i, k]) == 0 else round(float(d["X"][i, k]), 3)) for k, n in enumerate(SYN_COV)},
                scr=[[round(float(t), 2), round(float(v), 2)] for t, v in zip(d["scr_t"][i][sc], d["scr_v"][i][sc])],
                doses=_doses_from_rates(d["rates"][i]),
                levels=[[round(float(t), 2), round(float(v), 2)] for t, v in zip(d["lev_t"][i][lv], d["lev_v"][i][lv])],
                end=round(float(d["end"][i]), 1),
                true_cl=[round(float(x), 3) for x in d["cl_true"][i]], true_v1=round(float(d["v1_true"][i]), 1))


def blank_patient(cov_set):
    names = SYN_COV if cov_set == "synthetic" else REAL_COV
    cov = {n: None for n in names}
    cov.update(age=65, female=0, weight=80, icu=0, scr_adm=1.0)
    return dict(pid="custom", cov_set=cov_set, cov=cov, scr=[[0, 1.0]], doses=[dict(start=0, dur=1.5, mg=1500)], levels=[], end=168)


# ------------------------------------------------------------------------------------------------ tensors
def rates_from_doses(doses):
    return torch.tensor(pk.infusion_rates([(float(x["start"]), float(x["dur"]), float(x["mg"])) for x in doses if float(x["mg"]) > 0]),
                        dtype=torch.float32)


def build_batch(p, names, now, doses):
    X = torch.zeros(1, len(names))
    Mk = torch.zeros(1, len(names))
    for k, n in enumerate(names):
        v = p["cov"].get(n)
        if v is not None and v != "":
            X[0, k], Mk[0, k] = float(v), 1.0
    scr = sorted(p.get("scr", []))[:S_MAX]
    st = torch.full((1, S_MAX), -999.0)
    sv = torch.ones(1, S_MAX)
    for k, (t, v) in enumerate(scr):
        st[0, k], sv[0, k] = float(t), float(v)
    levs = [l for l in sorted(p.get("levels", [])) if float(l[0]) <= now][:L_MAX]
    li = torch.full((1, L_MAX), -1, dtype=torch.long)
    lvv = torch.zeros(1, L_MAX)
    lc = torch.zeros(1, L_MAX, dtype=torch.bool)
    for k, (t, v) in enumerate(levs):
        li[0, k] = max(int(float(t) / DT) - 1, 0)
        lvv[0, k] = float(v)
        lc[0, k] = float(v) < em.LLOQ
    d = dict(X=X, M=Mk, scr_t=st, scr_v=sv, rates=rates_from_doses(doses)[None], lev_idx=li, lev_v=lvv, lev_cens=lc, cov_names=names)
    return d, li[0] >= 0


# ------------------------------------------------------------------------------------------------ posterior (cached)
_CACHE: "OrderedDict[str, dict]" = OrderedDict()


def posterior(mid, p, now, n=200, seed=0):
    """Condition the model on the levels measured up to `now` (past doses only). Returns P curves (CL hourly, V1)."""
    lm = get_model(mid)
    past = [x for x in p.get("doses", []) if float(x["start"]) < now]
    key = hashlib.sha1(json.dumps([mid, p.get("cov"), p.get("scr"), past, p.get("levels"), round(now, 2), n, seed], sort_keys=True,
                                  default=str).encode()).hexdigest()
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    d, use = build_batch(p, lm.cov_names, now, past)
    torch.manual_seed(seed)
    out = em.e_step(lm.prior, d, torch.tensor([0]), torch.tensor([float(now)]), use[None], lm.err,
                    em.EConfig(k0=256, k_max=4096, ess_min=48, n_keep=n))
    z = out["z"][0]
    ref = M.reference(d["X"], d["M"], lm.cov_names).expand(len(z), -1)
    cl, v1 = M.theta_to_cl_v1(M.z_to_theta(z, ref))
    # prior (no levels) for comparison
    torch.manual_seed(seed + 1)
    zp = lm.prior.sample_z(em.take(d, torch.tensor([0])), torch.tensor([float(now)]), torch.randn(n, M.D_Z))
    clp, _ = M.theta_to_cl_v1(M.z_to_theta(zp, ref))
    res = dict(cl=cl, v1=v1, cl_prior=clp, past=past, n_levels=int(use.sum()), ess=float(out["ess"][0]), k=int(out["k"][0]),
               logz=float(out["logz"][0]))
    _CACHE[key] = res
    if len(_CACHE) > 24:
        _CACHE.popitem(last=False)
    return res


# ------------------------------------------------------------------------------------------------ forecast
def _q(x, qs=(0.1, 0.5, 0.9)):
    return torch.quantile(x, torch.tensor(qs), dim=0)


def simulate(post, doses):
    P = len(post["v1"])
    r = rates_from_doses(doses)[None].expand(P, -1).contiguous()
    return pk.simulate(post["cl"], post["v1"], r, obs_idx=HOURLY_IDX[None].expand(P, -1).contiguous())   # [P, 336]


def windows(now, n):
    w0 = float(now)
    return [(w0 + 24 * k, w0 + 24 * (k + 1)) for k in range(n) if w0 + 24 * (k + 1) <= HOURS]


def auc_windows(conc, wins):
    """conc [P, 336] at t = 1..336 h. Trapezoid AUC over each window (hours), mg*h/L. [P, W]."""
    t = torch.arange(1, HOURS + 1, dtype=torch.float32)
    c0 = torch.cat([torch.zeros(len(conc), 1), conc], 1)
    t0 = torch.cat([torch.zeros(1), t])
    out = []
    for a, b in wins:
        tt = torch.linspace(a, b, int((b - a) * 4) + 1)
        idx = torch.clamp(torch.searchsorted(t0, tt) - 1, 0, HOURS - 1)
        fr = ((tt - t0[idx]) / (t0[idx + 1] - t0[idx]))[None]
        ci = c0[:, idx] * (1 - fr) + c0[:, idx + 1] * fr
        out.append(torch.trapezoid(ci, tt, dim=1))
    return torch.stack(out, 1) if out else torch.zeros(len(conc), 0)


def summarise(post, doses, now, lo, hi, n_win, true_cl=None, true_v1=None):
    conc = simulate(post, doses)
    q = _q(conc)
    wins = windows(now, n_win)
    A = auc_windows(conc, wins)
    hourly_after = torch.arange(1, HOURS + 1) > now
    med = q[1]
    dist = ((torch.log(conc.clamp(min=0.05)) - torch.log(med.clamp(min=0.05))) ** 2 * hourly_after).sum(1)
    rep = int(dist.argmin())
    win_stats = []
    for k, (a, b) in enumerate(wins):
        sel = (torch.arange(1, HOURS + 1) > a) & (torch.arange(1, HOURS + 1) <= b)
        trough = conc[:, sel].min(1).values
        peak = conc[:, sel].max(1).values
        aq = _q(A[:, k])
        win_stats.append(dict(start=a, end=b, auc_q=[round(float(x), 1) for x in aq],
                              p_target=round(float(((A[:, k] >= lo) & (A[:, k] <= hi)).float().mean()), 3),
                              p_above=round(float((A[:, k] > hi).float().mean()), 3), p_below=round(float((A[:, k] < lo).float().mean()), 3),
                              trough_q=[round(float(x), 1) for x in _q(trough)], peak_q=[round(float(x), 1) for x in _q(peak)],
                              p_trough_gt20=round(float((trough > 20).float().mean()), 3)))
    g = torch.Generator().manual_seed(1)
    spag = torch.randperm(len(conc), generator=g)[:30]
    out = dict(conc_q=[[round(float(x), 2) for x in row] for row in q], conc_rep=[round(float(x), 2) for x in conc[rep]],
               conc_samples=[[round(float(x), 2) for x in conc[i]] for i in spag.tolist()],
               cl_q=[[round(float(x), 3) for x in row] for row in _q(post["cl"])],
               cl_prior_q=[[round(float(x), 3) for x in row] for row in _q(post["cl_prior"])],
               cl_samples=[[round(float(x), 3) for x in post["cl"][i]] for i in spag[:15].tolist()],
               v1_q=[round(float(x), 1) for x in _q(post["v1"])], windows=win_stats,
               n_levels_used=post["n_levels"], ess=round(post["ess"], 1), n_candidates=post["k"], n_curves=len(post["v1"]))
    if true_cl is not None:      # synthetic patients only: concentrations under the TRUE clearance, for honesty checks
        tc = torch.tensor(true_cl)[None]
        r = rates_from_doses(doses)[None]
        out["conc_true"] = [round(float(x), 2) for x in pk.simulate(tc, torch.tensor([float(true_v1)]), r, obs_idx=HOURLY_IDX[None])[0]]
    return out


# ------------------------------------------------------------------------------------------------ regimens
def intermittent(start, interval, dur, mg, n, loading=0.0):
    ds = []
    for k in range(int(n)):
        amt = float(loading) if (k == 0 and loading) else float(mg)
        ds.append(dict(start=round(start + k * interval, 2), dur=dur, mg=round(amt, 1)))
    return [x for x in ds if x["start"] < HOURS]


def continuous(start, rates_per_window, loading=0.0, loading_dur=1.5, win=24.0):
    ds = []
    if loading:
        ds.append(dict(start=start, dur=loading_dur, mg=float(loading)))
    for k, r in enumerate(rates_per_window):
        a = start + k * win
        b = min(a + win, HOURS)
        if b > a and r > 0:
            ds.append(dict(start=round(a, 2), dur=round(b - a, 2), mg=round(float(r) * (b - a), 1)))
    return ds


# ------------------------------------------------------------------------------------------------ planning (linearity)
def _unit_auc(post, doses_unit, wins):
    return auc_windows(simulate(post, doses_unit), wins)       # [P, W]


def plan(post, now, mode, prm, lo, hi, n_win):
    """Returns the proposed future regimen (list of doses from `now`). Past doses are kept as given."""
    wins = windows(now, n_win)
    target = 0.5 * (lo + hi)
    A0 = _unit_auc(post, post["past"], wins)                                     # [P, W] from doses already given
    start = float(now) + float(prm.get("first_in_h", 0.5))
    if mode == "fixed":
        interval, dur = float(prm.get("interval", 12)), float(prm.get("dur", 1.5))
        n = int(math.ceil((wins[-1][1] - start) / interval)) if wins else 1
        AD0 = _unit_auc(post, intermittent(start, interval, dur, 1.0, n), wins)                    # 1 mg per dose from `start`
        AD1 = _unit_auc(post, intermittent(start + interval, interval, dur, 1.0, n - 1), wins)     # same, after a loading dose
        load_opts = [0.0] + ([float(x) for x in range(1000, 3001, 250)] if prm.get("auto_loading") else [])
        best = None
        for L in load_opts:
            AL = _unit_auc(post, [dict(start=start, dur=max(dur, L / 1000.0), mg=1.0)], wins) if L else 0 * A0
            AD = AD1 if L else AD0
            for D in np.arange(125, 4001, 125):
                A = A0 + L * AL + float(D) * AD
                pta = float(((A >= lo) & (A <= hi)).float().mean())
                over = float((A > hi).float().mean())
                score = (round(pta, 3), -over, -float(D) - 0.1 * L)
                if best is None or score > best[0]:
                    best = (score, L, float(D))
        _, L, D = best
        if L:
            reg = [dict(start=start, dur=max(dur, L / 1000.0), mg=L)] + intermittent(start + interval, interval, dur, D, n - 1)
        else:
            reg = intermittent(start, interval, dur, D, n)
        return reg, dict(maintenance_mg=D, loading_mg=L, interval_h=interval)
    from scipy.optimize import nnls

    def solve(bases, A0x, step):
        G = torch.stack([_unit_auc(post, b, wins).mean(0) for b in bases], 1)          # [W, K] expected AUC per unit
        rhs = (target - A0x.mean(0)).clamp(min=0)
        lam = 1.0 * float(G.abs().mean())                                              # smoothness between neighbours
        Dm = np.zeros((max(len(bases) - 1, 0), len(bases)))
        for k in range(len(bases) - 1):
            Dm[k, k], Dm[k, k + 1] = -lam, lam
        x, _ = nnls(np.vstack([G.numpy(), Dm]), np.concatenate([rhs.numpy(), np.zeros(len(Dm))]))
        x = np.round(x / step) * step
        U = torch.stack([_unit_auc(post, b, wins) for b in bases], -1)                 # [P, W, K]
        A = A0x + (U * torch.tensor(x, dtype=torch.float32)).sum(-1)
        return x, float(((A >= lo) & (A <= hi)).float().mean()), float((A > hi).float().mean())

    if mode == "variable":
        interval, dur = float(prm.get("interval", 12)), float(prm.get("dur", 1.5))
        n = int(math.ceil((wins[-1][1] - start) / interval))
        x, _, _ = solve([[dict(start=start + k * interval, dur=dur, mg=1.0)] for k in range(n)], A0, 50.0)
        x = np.where(x < 250, 0.0, x)                    # doses below 250 mg are not given ("hold this dose")
        reg = [dict(start=round(start + k * interval, 2), dur=dur, mg=float(x[k])) for k in range(len(x)) if x[k] > 0]
        return reg, dict(doses_mg=[float(v) for v in x], interval_h=interval)
    # continuous: loading dose chosen by the planner (0-2,500 mg) unless the caller fixes it
    bases = [[dict(start=wins[k][0], dur=24.0, mg=24.0)] for k in range(len(wins))]       # 1 mg/h over window k
    AL = _unit_auc(post, [dict(start=start, dur=1.5, mg=1.0)], wins)
    opts = [float(prm["loading"])] if prm.get("fix_loading") else [float(v) for v in range(0, 2501, 250)]
    best = None
    for L in opts:
        x, pta, over = solve(bases, A0 + L * AL, 5.0)
        score = (round(pta, 3), -over, -L)
        if best is None or score > best[0]:
            best = (score, L, x)
    _, L, x = best
    reg = continuous(wins[0][0], [float(v) for v in x], loading=L, win=24.0)
    return reg, dict(rates_mg_per_h=[float(v) for v in x], loading_mg=L)
