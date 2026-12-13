"""Priors, level likelihood, ESS-adaptive importance-sampling E-step, CFM M-step.

Every prior exposes  z = prior.sample_z(batch, cutoff, eps)  with eps ~ N(0, I) of shape
[B*K, D_Z] (course-major). The E-step therefore works in eps-space, where the prior is a standard
normal for every prior family (Gaussian PopPK or flow), and never needs a prior log-density.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import model as M
from . import pk

LLOQ = 4.0


# ---------------------------------------------------------------------------------------------
# Level likelihood: Student-t(4) with combined proportional + additive scale; LLOQ censoring
# ---------------------------------------------------------------------------------------------
@dataclass
class ErrorModel:
    prop: float = 0.15
    add: float = 2.0
    df: float = 4.0  # closed-form CDF below assumes df = 4

    def loglik(self, c, y, cens, use):
        """c: [R, K, Mx] predicted conc; y, cens, use: [R, Mx]. Returns [R, K]."""
        s = torch.sqrt((self.prop * c) ** 2 + self.add ** 2)
        x = (y[:, None] - c) / s
        nu = self.df
        logpdf = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
                  - (nu + 1) / 2 * torch.log1p(x * x / nu) - torch.log(s))
        xc = (LLOQ - c) / s
        cdf = 0.5 + 0.375 * xc / torch.sqrt(1 + xc * xc / 4) * (1 - xc * xc / (12 * (1 + xc * xc / 4)))
        logcdf = torch.log(cdf.clamp(min=1e-30))
        ll = torch.where(cens[:, None], logcdf, logpdf)
        return (ll * use[:, None]).sum(-1)

    def sample(self, c, gen=None):
        """Predictive draw from the SAME model as loglik: y = c + s * t4, s = sqrt((prop c)^2 + add^2), floored at 0.1.
        (v2 drew c(1 + prop t) + add t with two independent t4 draws, which differs from the likelihood.)"""
        s = torch.sqrt((self.prop * c) ** 2 + self.add ** 2)
        y = c + s * torch.distributions.StudentT(self.df).sample(c.shape)
        return y.clamp(min=0.1)

    def fit(self, c, y, cens, use, iters=200):
        """Weighted-free MLE of (prop, add) given matched predictions c [R, P, Mx] (posterior particles)."""
        lp = torch.tensor([math.log(self.prop), math.log(self.add)], requires_grad=True)
        opt = torch.optim.Adam([lp], lr=0.05)
        for _ in range(iters):
            self.prop, self.add = lp[0].exp(), lp[1].exp()
            loss = -self.loglik(c, y, cens, use).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.prop, self.add = float(lp[0].detach().exp()), float(lp[1].detach().exp())
        return self


# ---------------------------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------------------------
def scr_locf_hourly(b, cutoff):
    """Hourly SCr, last observation carried forward, using only measurements <= cutoff. [B, 336]"""
    t = b["scr_t"]
    ok = (t > -900) & (t <= cutoff[:, None])
    hrs = torch.arange(pk.HOURS, dtype=torch.float32) + 0.5
    # for every hour, the latest allowed measurement at or before it (else the first allowed one)
    tt = torch.where(ok, t, torch.full_like(t, 1e9))
    before = (tt[:, None, :] <= hrs[None, :, None]) & ok[:, None, :]
    score = torch.where(before, tt[:, None, :], torch.full_like(before, -1e9, dtype=torch.float32))
    j = score.argmax(-1)
    first = torch.where(ok, -t, torch.full_like(t, -1e9)).argmax(-1)
    j = torch.where(before.any(-1), j, first[:, None].expand_as(j))
    v = torch.gather(b["scr_v"], 1, j)
    fallback = torch.where(b["M"][:, b["_i_scr_adm"]] > 0, b["X"][:, b["_i_scr_adm"]], torch.ones(len(t)))
    return torch.where(ok.any(-1, keepdim=True), v, fallback[:, None])


class GaussPrior:
    """PopPK prior in z-space.

    time_varying=True  (B0): mean log CL(t) from Cockcroft-Gault on causal LOCF SCr; between-subject
                            eta on CL and V1 plus inter-occasion variability (independent per day).
    time_varying=False (B2): mean from admission SCr only, eta only (constant CL).
    """

    def __init__(self, cov_names, time_varying=True, om_cl=0.35, om_v1=0.25, iov=0.15,
                 cl_mult=1.0, crcl_exp=None, v1_mult=1.0, gp_sd=None, gp_ell=None):
        """cl_mult, crcl_exp, v1_mult: typical-value parameters; defaults = Goti 2018 (B0-published).
        B0-local re-estimates them and the variability terms on the training data (fit_b0_local.py)."""
        self.cov_names = list(cov_names)
        self.tv = time_varying
        self.om_cl, self.om_v1, self.iov = om_cl, om_v1, iov
        self.cl_mult, self.v1_mult = cl_mult, v1_mult
        self.crcl_exp = pk.POP["crcl_exp"] if crcl_exp is None else crcl_exp
        # M5 GP-PopPK: smooth drift of log CL as a Gaussian process over spline-knot times (replaces daily IOV)
        self.gp = gp_sd is not None
        if self.gp:
            c = 12.0 * (torch.arange(M.N_W, dtype=torch.float32) - 1)          # knot centres (h)
            K = gp_sd ** 2 * torch.exp(-0.5 * ((c[:, None] - c[None]) / gp_ell) ** 2) + 1e-6 * torch.eye(M.N_W)
            ev, V = torch.linalg.eigh(K)
            top = torch.argsort(ev, descending=True)[:M.D_Z - 2]            # 30 leading components
            self.gp_map = V[:, top] * ev[top].clamp(min=0).sqrt()          # [31, 30]
        # day-indicator basis projected to spline space: IOV on each of the 14 days
        days = torch.zeros(pk.HOURS, 14)
        days[torch.arange(pk.HOURS), torch.arange(pk.HOURS) // 24] = 1
        self.iov_map = (M.BASIS_PINV @ days)          # [31, 14]

    def mean_z(self, b, cutoff):
        ref = M.reference(b["X"], b["M"], self.cov_names)
        shift = torch.zeros_like(ref)
        shift[:, :M.N_W] = math.log(self.cl_mult)
        shift[:, M.N_W] = math.log(self.v1_mult)
        if not self.tv:
            return shift / M.Z_SCALE
        c = {n: b["X"][:, i] for i, n in enumerate(self.cov_names)}
        m = {n: b["M"][:, i] for i, n in enumerate(self.cov_names)}
        wt = torch.where(m["weight"] > 0, c["weight"], torch.full_like(c["weight"], 70.0))
        scr = scr_locf_hourly(b, cutoff)
        if getattr(self, "scr_lead", 0):     # E9 SDE anchor: SCr lags GFR, so CL(t) is read from SCr at t + lead
            i = torch.clamp(torch.arange(scr.shape[1]) + int(self.scr_lead), max=scr.shape[1] - 1)
            scr = scr[:, i]                  # still only SCr measured <= cutoff (LOCF beyond the last value)
        crcl = M.cg_crcl(c["age"][:, None], c["female"][:, None], wt[:, None], scr).clamp(5, 250)
        log_cl = math.log(pk.POP["cl"] * self.cl_mult) + self.crcl_exp * torch.log(crcl / pk.POP["crcl_ref"])
        w = M.project_log_cl(log_cl)
        theta = torch.cat([w, ref[:, -1:] + math.log(self.v1_mult)], 1)
        return M.theta_to_z(theta, ref)

    def sample_z(self, b, cutoff, eps):
        mu = self.mean_z(b, cutoff)
        k = len(eps) // len(mu)
        mu = mu.repeat_interleave(k, 0)
        sc = M.Z_SCALE
        eta = eps[:, 0:1] * self.om_cl / sc[0]
        z = mu.clone()
        z[:, :M.N_W] += eta
        if self.tv and self.gp:
            z[:, :M.N_W] += eps[:, 2:] @ self.gp_map.T / sc[0]
        elif self.tv:
            z[:, :M.N_W] += (eps[:, 2:16] * self.iov) @ self.iov_map.T / sc[0]
        z[:, M.N_W] += eps[:, 1] * self.om_v1 / sc[-1]
        return z


class FlowPriorWrap:
    """source=None: flow from N(0, I). source=GaussPrior: 'informed' source, the flow transports a
    PopPK prior draw (same eps) to the learned prior."""

    def __init__(self, fp: M.FlowPrior, steps=8, guidance=0.0, source=None):
        self.fp, self.steps, self.guidance, self.source = fp, steps, guidance, source
        self.cov_names = fp.cov_names

    @torch.no_grad()
    def sample_z(self, b, cutoff, eps):
        h = self.fp.embed(b, cutoff)
        h_null = None
        if self.guidance:
            h_null = self.fp.enc.null.expand_as(h)
        z0 = eps if self.source is None else self.source.sample_z(b, cutoff, eps)
        return self.fp.sample(h, z0, self.steps, self.guidance, h_null)


# ---------------------------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------------------------
KEYS = ["X", "M", "scr_t", "scr_v", "rates", "lev_idx", "lev_v", "lev_cens"]


def take(d, idx):
    b = {k: d[k][idx] for k in KEYS}
    for k in ("ts_t", "ts_type", "ts_v"):           # optional multi-series prompt (real data)
        if k in d:
            b[k] = d[k][idx]
    b["_i_scr_adm"] = d["cov_names"].index("scr_adm")
    return b


def predict_conc(theta, b, k, obs_idx=None, max_step=None):
    """theta [B*K, D]; returns conc at obs_idx (default: the course's level steps) [B*K, Mx]."""
    cl, v1 = M.theta_to_cl_v1(theta)
    oi = b["lev_idx"] if obs_idx is None else obs_idx
    return pk.simulate(cl, v1, b["rates"], obs_idx=oi, rep=k)      # dosing record shared by the k candidates


# ---------------------------------------------------------------------------------------------
# E-step: ESS-adaptive self-normalised importance sampling from the prior, truncated weights
# ---------------------------------------------------------------------------------------------
@dataclass
class EConfig:
    k0: int = 64
    k_max: int = 1024
    ess_min: float = 24.0
    n_keep: int = 32
    truncate: bool = True
    max_samples_per_chunk: int = 131072


def _ess(logw):
    w = torch.softmax(logw, -1)
    return 1.0 / (w * w).sum(-1)


def _truncate(logw):
    k = logw.shape[-1]
    lse = torch.logsumexp(logw, -1, keepdim=True)
    cap = lse - math.log(k) + 0.5 * math.log(k)       # mean(w) * sqrt(K)
    return torch.minimum(logw, cap)


def e_step(prior, d, rows, cutoff, use, err: ErrorModel, cfg: EConfig, gen=None, guide=None):
    """rows: [R] course indices; cutoff: [R] hours; use: [R, Mx] bool levels to condition on.
    guide: optional (target_idx [R] step index, logpdf_fn(pos [n], conc [n, K]) -> [n, K], lam). Each candidate is also
    simulated at the target step and its log-weight gets lam * logpdf (a tempered external forecast, e.g. M4).
    Returns dict(z=[R, n_keep, D] resampled posterior particles, ess=[R], k=[R], logz=[R])."""
    R = len(rows)
    out_z = torch.empty(R, cfg.n_keep, M.D_Z)
    out_ess = torch.empty(R)
    out_k = torch.empty(R)
    out_logz = torch.empty(R)
    horizon = torch.where(use, d["lev_idx"][rows], torch.full_like(d["lev_idx"][rows], -1)).max(-1).values
    todo = torch.argsort(horizon)          # homogeneous simulation lengths per chunk
    k = cfg.k0
    store = {}
    while len(todo):
        chunk = max(1, cfg.max_samples_per_chunk // k)
        fail = []
        for s in range(0, len(todo), chunk):
            sel = todo[s:s + chunk]
            b = take(d, rows[sel])
            eps = torch.randn(len(sel) * k, M.D_Z, generator=gen)
            z = prior.sample_z(b, cutoff[sel], eps)
            ref = M.reference(b["X"], b["M"], prior.cov_names).repeat_interleave(k, 0)
            u = use[sel]
            # only simulate up to the last conditioning level (saves time)
            oi = torch.where(u, b["lev_idx"], torch.full_like(b["lev_idx"], -1))
            oi = torch.where(u.any(-1, keepdim=True), oi, torch.zeros_like(oi))
            if guide is not None:
                oi = torch.cat([oi, guide[0][sel][:, None]], 1)
            c = predict_conc(M.z_to_theta(z, ref), b, k, obs_idx=oi).view(len(sel), k, -1)
            if guide is not None:
                c, c_t = c[..., :-1], c[..., -1]
            logw = err.loglik(c, b["lev_v"], b["lev_cens"], u.float())
            if guide is not None:
                logw = logw + guide[2] * guide[1](sel, c_t)
            logw = torch.nan_to_num(logw, nan=-1e30, posinf=-1e30, neginf=-1e30)   # invalid draw -> zero weight
            z = z.view(len(sel), k, -1)
            for j, r in enumerate(sel.tolist()):
                if r in store:
                    zz = torch.cat([store[r][0], z[j]], 0)
                    lw = torch.cat([store[r][1], logw[j]], 0)
                else:
                    zz, lw = z[j], logw[j]
                ess = float(_ess(lw))
                if ess < cfg.ess_min and len(lw) < cfg.k_max:
                    store[r] = (zz, lw)
                    fail.append(r)
                    continue
                store.pop(r, None)
                lwt = _truncate(lw) if cfg.truncate else lw
                p = torch.softmax(lwt, -1)
                if not bool(u[j].any()) and len(lw) >= cfg.n_keep:
                    # no conditioning level (a-priori forecast): all weights are equal, so keep n_keep DISTINCT prior draws
                    # instead of resampling with replacement (v3; v2 resampled, leaving ~63% unique particles)
                    pick = torch.randperm(len(lw), generator=gen)[:cfg.n_keep]
                else:
                    pick = torch.multinomial(p, cfg.n_keep, replacement=True, generator=gen)
                out_z[r] = zz[pick]
                out_ess[r] = ess
                out_k[r] = len(lw)
                out_logz[r] = torch.logsumexp(lw, -1) - math.log(len(lw))
        todo = torch.tensor(fail, dtype=torch.long)
        if len(todo):
            todo = todo[torch.argsort(horizon[todo])]
        k = k  # same batch size per round; samples accumulate until ESS or k_max is reached
        k = min(k * 2, cfg.k_max) if len(todo) else k
    return dict(z=out_z, ess=out_ess, k=out_k, logz=out_logz)


# ---------------------------------------------------------------------------------------------
# M-step: CFM on posterior particles with prompt augmentation
# ---------------------------------------------------------------------------------------------
@dataclass
class MConfig:
    steps: int = 2000
    batch: int = 512
    lr: float = 2e-3
    p_full_prompt: float = 0.2      # otherwise a random causal cut-off in [-6 h, course end]
    p_cov_drop: float = 0.15        # drop each observed covariate
    p_prompt_drop: float = 0.10     # whole-prompt (null) dropout -> enables guidance
    augment: bool = True


def m_step(fp: M.FlowPrior, d, rows, particles, cfg: MConfig, opt=None, gen=None, log=None, source=None,
           start: int = 0, losses=None, ckpt_fn=None, ckpt_every: int = 500):
    """particles: [N, P, D] equally weighted posterior samples for courses `rows`.
    start/losses: resume part-way (from a checkpoint). ckpt_fn(step_done, opt, losses) is called every ckpt_every steps."""
    opt = opt or torch.optim.AdamW(fp.parameters(), lr=cfg.lr, weight_decay=1e-4)
    N, P, _ = particles.shape
    fp.train()
    losses = list(losses) if losses else []
    for step in range(start, cfg.steps):
        sel = torch.randint(0, N, (min(cfg.batch, N),), generator=gen)
        b = take(d, rows[sel])
        z1 = particles[sel, torch.randint(0, P, (len(sel),), generator=gen)]
        end = d["end"][rows[sel]]
        Mk = b["M"].clone()
        if cfg.augment:
            u = torch.rand(len(sel), generator=gen)
            cut = -6 + torch.rand(len(sel), generator=gen) * (end + 6)
            cutoff = torch.where(u < cfg.p_full_prompt, end, cut)
            Mk = Mk * (torch.rand(Mk.shape, generator=gen) > cfg.p_cov_drop)
            drop = torch.rand(len(sel), generator=gen) < cfg.p_prompt_drop
        else:
            cutoff, drop = end, None
        b["M_full"] = b["M"]                # undropped mask: physics anchors (SDE prior) use the full record
        b["M"] = Mk
        h = fp.embed(b, cutoff, drop)
        z0 = None
        if source is not None:
            bs = take(d, rows[sel])
            z0 = source.sample_z(bs, cutoff, torch.randn(len(sel), M.D_Z, generator=gen))
        loss = fp.loss(z1, h, z0=z0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fp.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if log and (step + 1) % 500 == 0:
            log(f"    m-step {step + 1}/{cfg.steps}: loss {np.mean(losses[-200:]):.4f}")
        if ckpt_fn is not None and (step + 1) % ckpt_every == 0 and step + 1 < cfg.steps:
            ckpt_fn(step + 1, opt, losses)
    fp.eval()
    return opt, float(np.mean(losses[-200:]))


# ---------------------------------------------------------------------------------------------
# E-step variant S-b: adaptive-tempering SMC with pCN rejuvenation in eps-space
# ---------------------------------------------------------------------------------------------
@dataclass
class SMCConfig:
    k: int = 128
    n_keep: int = 32
    cess_target: float = 0.5
    n_moves: int = 3
    rho0: float = 0.5
    max_temps: int = 30
    max_samples_per_chunk: int = 65536


def _loglik_eps(prior, b, cutoff, u, eps, k, err, cov_names):
    z = prior.sample_z(b, cutoff, eps)
    ref = M.reference(b["X"], b["M"], cov_names).repeat_interleave(k, 0)
    oi = torch.where(u, b["lev_idx"], torch.full_like(b["lev_idx"], -1))
    oi = torch.where(u.any(-1, keepdim=True), oi, torch.zeros_like(oi))
    c = predict_conc(M.z_to_theta(z, ref), b, k, obs_idx=oi).view(len(cutoff), k, -1)
    return err.loglik(c, b["lev_v"], b["lev_cens"], u.float()), z


def _next_beta(ll, beta, target):
    """Per-row bisection for the next temperature. Particles are equally weighted after each
    resampling, so the ESS of the incremental weights exp((b - beta) * ll) is the conditional ESS."""
    def ess(b):
        inc = (b - beta)[:, None] * ll
        return torch.exp(2 * torch.logsumexp(inc, -1) - torch.logsumexp(2 * inc, -1))

    lo = beta.clone()
    hi = torch.ones_like(beta)
    ok_one = ess(hi) >= target
    for _ in range(40):
        mid = (lo + hi) / 2
        good = ess(mid) >= target
        lo = torch.where(good, mid, lo)
        hi = torch.where(good, hi, mid)
    return torch.where(ok_one, torch.ones_like(beta), torch.maximum(lo, beta + 1e-6).clamp(max=1.0))


def e_step_smc(prior, d, rows, cutoff, use, err: ErrorModel, cfg: SMCConfig, gen=None):
    R = len(rows)
    K = cfg.k
    out_z = torch.empty(R, cfg.n_keep, M.D_Z)
    out_logz = torch.zeros(R)
    out_temps = torch.zeros(R)
    out_acc = torch.zeros(R)
    chunk = max(1, cfg.max_samples_per_chunk // K)
    horizon = torch.where(use, d["lev_idx"][rows], torch.full_like(d["lev_idx"][rows], -1)).max(-1).values
    order = torch.argsort(horizon)
    for s in range(0, R, chunk):
        sel = order[s:s + chunk]
        n = len(sel)
        b = take(d, rows[sel])
        cut, u = cutoff[sel], use[sel]
        eps = torch.randn(n * K, M.D_Z, generator=gen)
        ll, z = _loglik_eps(prior, b, cut, u, eps, K, err, prior.cov_names)
        beta = torch.zeros(n)
        rho = torch.full((n,), cfg.rho0)
        logz = torch.zeros(n)
        temps = torch.zeros(n)
        acc_sum = torch.zeros(n)
        for _ in range(cfg.max_temps):
            if bool((beta >= 1).all()):
                break
            nb = _next_beta(ll, beta, cfg.cess_target * K)
            active = beta < 1
            inc = (nb - beta)[:, None] * ll
            logz = logz + torch.where(active, torch.logsumexp(inc, -1) - math.log(K), torch.zeros(n))
            # resample (multinomial, per row)
            p = torch.softmax(inc, -1)
            idx = torch.multinomial(p, K, replacement=True, generator=gen)
            base = (torch.arange(n) * K)[:, None]
            flat = (base + idx).reshape(-1)
            eps, ll, z = eps[flat], ll.reshape(-1)[flat].view(n, K), z[flat]
            beta = torch.where(active, nb, beta)
            temps = temps + active.float()
            # pCN moves targeting N(0, I) x L^beta
            for _m in range(cfg.n_moves):
                r = rho.repeat_interleave(K)[:, None]
                prop = torch.sqrt(1 - r * r) * eps + r * torch.randn(eps.shape, generator=gen)
                ll_p, z_p = _loglik_eps(prior, b, cut, u, prop, K, err, prior.cov_names)
                a = torch.rand(n, K, generator=gen).log() < beta[:, None] * (ll_p - ll)
                a = a & active[:, None]
                af = a.reshape(-1)
                eps = torch.where(af[:, None], prop, eps)
                z = torch.where(af[:, None], z_p, z)
                ll = torch.where(a, ll_p, ll)
                rate = a.float().mean(-1)
                acc_sum += rate
                rho = torch.where(active, (rho * torch.exp(rate - 0.3)).clamp(0.05, 0.99), rho)
        zz = z.view(n, K, -1)
        pick = torch.stack([torch.randperm(K, generator=gen)[:cfg.n_keep] for _ in range(n)])
        out_z[sel] = torch.gather(zz, 1, pick[..., None].expand(-1, -1, M.D_Z))
        out_logz[sel] = logz
        out_temps[sel] = temps
        out_acc[sel] = acc_sum / (temps * cfg.n_moves).clamp(min=1)
    return dict(z=out_z, ess=torch.full((R,), float(K)), k=out_temps * K * (1 + cfg.n_moves), logz=out_logz,
                temps=out_temps, acc=out_acc)
