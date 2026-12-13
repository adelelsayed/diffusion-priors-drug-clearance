"""Latent trajectory representation and the conditional flow-matching prior.

theta (absolute) = [31 cubic B-spline weights of log CL(t) over 0..336 h (knots every 12 h), log V1]
z (standardised) = (theta - ref(x_adm)) / scale
    ref: log CL_pop(Cockcroft-Gault from admission SCr, weight or 70 kg if missing) for every spline
         weight (B-splines sum to one, so a constant weight vector is a constant log CL),
         log V1_pop(weight or 70 kg) for the volume.
Prior: p_theta(z | prompt), prompt = admission covariates (+ masks) and the causal SCr series
up to a cut-off time. Conditional flow matching, linear path, Gaussian source N(0, I).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pk

KNOT_H = float(os.environ.get("SCOREPK_KNOT_H", "12"))   # 24 -> knot-spacing ablation
N_W = int(pk.HOURS / KNOT_H) + 3      # 31 cubic B-spline functions
D_Z = N_W + 1                          # + log V1
# Hyperparameters (fixed, not tuned): latent units for log CL weights and log V1, set by hand to be of the order of typical
# vancomycin between-patient variability (Goti 2018 reports 39.8% CV on CL). Note: B0's own variability (0.35 / 0.25) is our
# setting, not Goti's published values (39.8% / 81.6% CV, plus 57.1% on V2).
# They do not clip anything; they set the untrained prior's spread (first E-step proposal) and the CL-vs-V1 loss balance.
Z_SCALE = torch.tensor([0.5] * N_W + [0.3])


def bspline_basis(hours: int = pk.HOURS, knot: float = KNOT_H, degree: int = 3) -> torch.Tensor:
    """[hours, n_basis] cubic B-spline basis evaluated at hour midpoints, uniform clamped-free knots."""
    n_int = int(round(hours / knot))
    t = np.arange(-degree, n_int + degree + 1) * knot     # extended uniform knots
    x = np.arange(hours) + 0.5
    # Cox-de Boor
    B = np.array([[(t[i] <= xx < t[i + 1]) for i in range(len(t) - 1)] for xx in x], dtype=float)
    for k in range(1, degree + 1):
        Bn = np.zeros((len(x), len(t) - 1 - k))
        for i in range(len(t) - 1 - k):
            a = (x - t[i]) / (t[i + k] - t[i]) * B[:, i]
            b = (t[i + k + 1] - x) / (t[i + k + 1] - t[i + 1]) * B[:, i + 1]
            Bn[:, i] = a + b
        B = Bn
    assert B.shape[1] == n_int + degree, B.shape
    return torch.tensor(B, dtype=torch.float32)


BASIS = bspline_basis()                 # [336, 31]
BASIS_PINV = torch.linalg.pinv(BASIS)  # [31, 336]


def cg_crcl(age, female, wt, scr):
    return (140 - age) * wt * torch.where(female > 0, 0.85, 1.0) / (72 * scr.clamp(min=0.2))


def reference(X: torch.Tensor, M: torch.Tensor, cov_names) -> torch.Tensor:
    """[B, D_Z] reference theta from admission covariates only."""
    c = {n: X[:, i] for i, n in enumerate(cov_names)}
    m = {n: M[:, i] for i, n in enumerate(cov_names)}
    wt = torch.where(m["weight"] > 0, c["weight"], torch.full_like(c["weight"], 70.0))
    scr = torch.where(m["scr_adm"] > 0, c["scr_adm"], torch.full_like(c["scr_adm"], 1.0))
    crcl = cg_crcl(c["age"], c["female"], wt, scr).clamp(5, 250)
    log_cl = math.log(pk.POP["cl"]) + pk.POP["crcl_exp"] * torch.log(crcl / pk.POP["crcl_ref"])
    log_v1 = math.log(pk.POP["v1"]) + torch.log(wt / pk.POP["wt_ref"])
    return torch.cat([log_cl[:, None].expand(-1, N_W), log_v1[:, None]], 1)


def z_to_theta(z, ref):
    return ref + z * Z_SCALE


def theta_to_z(theta, ref):
    return (theta - ref) / Z_SCALE


def theta_to_cl_v1(theta):
    """theta [..., D_Z] -> CL hourly [..., 336], V1 [...]."""
    log_cl = theta[..., :N_W] @ BASIS.T
    return torch.exp(log_cl.clamp(-4, 4)), torch.exp(theta[..., N_W].clamp(math.log(5.0), math.log(500.0)))


def project_log_cl(log_cl_hourly):
    """Least-squares spline weights for a given hourly log CL trajectory."""
    return log_cl_hourly @ BASIS_PINV.T


# ---------------------------------------------------------------------------------------------
# Prompt encoder
# ---------------------------------------------------------------------------------------------
class TimeEmb(nn.Module):
    def __init__(self, d, max_period=1000.0):
        super().__init__()
        self.d = d
        self.max_period = max_period

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(self.max_period) * torch.arange(half, dtype=torch.float32) / half)
        a = t[..., None] * f
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class PromptEncoder(nn.Module):
    """Admission covariates (+ masks) and a causal SCr token set -> prompt embedding."""

    def __init__(self, n_cov, d=64, n_ts=0):
        super().__init__()
        self.n_ts = n_ts
        self.cov = nn.Sequential(nn.Linear(2 * n_cov, d), nn.SiLU(), nn.Linear(d, d))
        if n_ts:
            # extra time-stamped series (labs, ICU signals, co-medication): type embedding + time + value
            self.ts_type = nn.Embedding(n_ts, 16)
            self.ts_tok = nn.Sequential(nn.Linear(d + 16 + 2, d), nn.SiLU(), nn.Linear(d, d))
            self.ts_q = nn.Linear(d, d)
        self.temb = TimeEmb(d, 1000.0)
        self.tok = nn.Sequential(nn.Linear(d + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.att_q = nn.Linear(d, d)
        self.cut = TimeEmb(d, 1000.0)
        self.out = nn.Sequential(nn.Linear((4 if n_ts else 3) * d, d), nn.SiLU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(d))
        self.d = d

    def forward(self, Xn, M, scr_t, scr_v, scr_mask, cutoff, drop=None, ts=None):
        """Xn: normalised covariates [B, F]; M mask [B, F]; scr_* [B, S]; cutoff [B] hours.
        drop: optional bool [B] -> replace by the null (unconditional) embedding."""
        hc = self.cov(torch.cat([Xn * M, M], -1))
        dt = (cutoff[:, None] - scr_t).clamp(min=0)
        tok = self.tok(torch.cat([self.temb(scr_t), torch.log(scr_v.clamp(min=0.1))[..., None],
                                  torch.log1p(dt)[..., None] / 5], -1))
        q = self.att_q(hc)
        score = (tok * q[:, None]).sum(-1) / math.sqrt(self.d)
        score = score.masked_fill(~scr_mask, -1e9)
        w = torch.softmax(score, -1) * scr_mask.any(-1, keepdim=True)
        hs = (w[..., None] * tok).sum(1)
        last = torch.where(scr_mask, scr_t, torch.full_like(scr_t, -1e9)).argmax(-1)
        h_last = tok[torch.arange(len(last)), last] * scr_mask.any(-1, keepdim=True)
        parts = [hc, hs + h_last, self.cut(cutoff)]
        if self.n_ts:
            if ts is None:
                parts.append(torch.zeros_like(hc))
            else:
                ts_t, ts_ty, ts_v, ts_m = ts
                dtt = (cutoff[:, None] - ts_t).clamp(min=0)
                tok2 = self.ts_tok(torch.cat([self.temb(ts_t), self.ts_type(ts_ty.clamp(min=0)), ts_v[..., None],
                                              torch.log1p(dtt)[..., None] / 5], -1))
                sc2 = (tok2 * self.ts_q(hc)[:, None]).sum(-1) / math.sqrt(self.d)
                sc2 = sc2.masked_fill(~ts_m, -1e9)
                w2 = torch.softmax(sc2, -1) * ts_m.any(-1, keepdim=True)
                parts.append((w2[..., None] * tok2).sum(1))
        h = self.out(torch.cat(parts, -1))
        if drop is not None:
            h = torch.where(drop[:, None], self.null.expand_as(h), h)
        return h


class Velocity(nn.Module):
    """v(z_tau, tau | h): residual MLP with FiLM conditioning on (tau, prompt)."""

    def __init__(self, d_h=64, width=192, depth=3):
        super().__init__()
        self.inp = nn.Linear(D_Z, width)
        self.temb = TimeEmb(32, 100.0)
        self.cond = nn.Sequential(nn.Linear(d_h + 32, width), nn.SiLU())
        self.blocks = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.films = nn.ModuleList([nn.Linear(width, 2 * width) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(width, elementwise_affine=False) for _ in range(depth)])
        self.out = nn.Linear(width, D_Z)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, tau, h):
        """z [B*K, D]; tau [B] or [B*K]; h [B, d]. Conditioning is computed per row of h and
        broadcast to the K samples of that row (rows of z are grouped course-major)."""
        k = len(z) // len(h)
        tau_h = tau[::k] if len(tau) == len(z) else tau
        c = self.cond(torch.cat([h, self.temb(tau_h * 100)], -1))
        x = self.inp(z)
        n = len(h)
        for lin, film, nrm in zip(self.blocks, self.films, self.norms):
            s, b = film(c).chunk(2, -1)
            if k > 1:      # broadcast the per-course FiLM over its k candidates (same math, no copies)
                xn = nrm(x).view(n, k, -1) * (1 + s[:, None]) + b[:, None]
                x = x + lin(F.silu(xn.view(n * k, -1)))
            else:
                x = x + lin(F.silu(nrm(x) * (1 + s) + b))
        return self.out(F.silu(x))


class FlowPrior(nn.Module):
    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=192, depth=3, use_scr=True, n_ts=0):
        super().__init__()
        self.use_scr = use_scr
        self.n_ts = n_ts
        self.cov_names = list(cov_names)
        self.register_buffer("cov_mean", cov_mean)
        self.register_buffer("cov_std", cov_std)
        self.enc = PromptEncoder(len(cov_names), d_h, n_ts)
        self.vel = Velocity(d_h, width, depth)

    def embed(self, b, cutoff, drop=None):
        Xn = ((b["X"] - self.cov_mean) / self.cov_std).clamp(-8, 8)   # guard extreme real-data covariates
        mask = (b["scr_t"] > -900) & (b["scr_t"] <= cutoff[:, None])
        if not self.use_scr:          # ablation: admission covariates only, no SCr series
            mask = torch.zeros_like(mask)
        ts = None
        if self.n_ts and "ts_t" in b:
            ts_m = (b["ts_type"] >= 0) & (b["ts_t"] <= cutoff[:, None])      # causal: only events before the cut-off
            ts = (b["ts_t"].clamp(min=-48), b["ts_type"], b["ts_v"], ts_m)
        return self.enc(Xn, b["M"], b["scr_t"].clamp(min=-48), b["scr_v"], mask, cutoff, drop, ts)

    def loss(self, z1, h, z0=None):
        return self.cfm_loss(z1, h, z0=z0)

    def cfm_loss(self, z1, h, weight=None, z0=None):
        z0 = torch.randn_like(z1) if z0 is None else z0
        tau = torch.rand(len(z1))
        zt = (1 - tau[:, None]) * z0 + tau[:, None] * z1
        err = ((self.vel(zt, tau, h) - (z1 - z0)) ** 2).mean(-1)
        if weight is None:
            return err.mean()
        return (err * weight).sum() / weight.sum()

    @torch.no_grad()
    def sample(self, h, eps, steps=16, guidance=0.0, h_null=None):
        """Deterministic flow map eps -> z (midpoint rule).
        h: [B, d]; eps: [B*K, D_Z] grouped course-major (K samples per course)."""
        z = eps
        dt = 1.0 / steps
        for k in range(steps):
            tau = torch.full((len(h),), k * dt)
            v = self._v(z, tau, h, guidance, h_null)
            zm = z + 0.5 * dt * v
            v = self._v(zm, tau + 0.5 * dt, h, guidance, h_null)
            z = z + dt * v
        return z

    def _v(self, z, tau, h, guidance, h_null):
        v = self.vel(z, tau, h)
        if guidance and h_null is not None:
            v = (1 + guidance) * v - guidance * self.vel(z, tau, h_null)
        return v


class GaussNNPrior(FlowPrior):
    """B3, neural NLME: the same prompt encoder, but the prior over z is Gaussian with a patient-specific
    mean and full covariance, z = mu(h) + L(h) eps (L lower-triangular, positive diagonal).
    Classic PopPK (B0) is the special case with formula-based mu and one shared covariance."""

    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=128, depth=3, use_scr=True, n_ts=0):
        super().__init__(cov_names, cov_mean, cov_std, d_h=d_h, width=width, depth=depth, use_scr=use_scr, n_ts=n_ts)
        del self.vel
        n_tril = D_Z * (D_Z + 1) // 2
        self.head = nn.Sequential(nn.Linear(d_h, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, D_Z + n_tril))
        nn.init.zeros_(self.head[-1].weight)
        bias = torch.zeros(D_Z + n_tril)
        self.register_buffer("tril_idx", torch.tril_indices(D_Z, D_Z))
        diag = (self.tril_idx[0] == self.tril_idx[1])
        bias[D_Z:][diag] = math.log(math.e - 1)          # softplus^-1(1): start at L = I
        with torch.no_grad():
            self.head[-1].bias.copy_(bias)
        self.register_buffer("diag_mask", diag)

    def mu_L(self, h):
        out = self.head(h)
        mu, raw = out[:, :D_Z], out[:, D_Z:]
        raw = torch.where(self.diag_mask, F.softplus(raw) + 1e-3, raw)
        L = torch.zeros(len(h), D_Z, D_Z, dtype=h.dtype)
        L[:, self.tril_idx[0], self.tril_idx[1]] = raw
        return mu, L

    def loss(self, z1, h, z0=None):
        """Decoupled Gaussian fit: the mean by squared error, the covariance by the likelihood around the
        detached mean. Joint NLL training of mean + full covariance is ill-conditioned and under-fits the
        mean (heteroscedastic-NLL pitfall); decoupling gives the fairest Gaussian baseline."""
        mu, L = self.mu_L(h)
        mse = ((mu - z1) ** 2).mean()
        dist = torch.distributions.MultivariateNormal(mu.detach(), scale_tril=L)
        return mse - dist.log_prob(z1).mean() / D_Z

    @torch.no_grad()
    def sample(self, h, eps, steps=None, guidance=0.0, h_null=None):
        mu, L = self.mu_L(h)
        k = len(eps) // len(h)
        e = eps.view(len(h), k, D_Z)
        return (mu[:, None] + torch.einsum("bij,bkj->bki", L, e)).reshape(-1, D_Z)


def cov_stats(X, M):
    w = M.clamp(min=0)
    mean = (X * w).sum(0) / w.sum(0).clamp(min=1)
    var = (((X - mean) ** 2) * w).sum(0) / w.sum(0).clamp(min=1)
    return mean, var.sqrt().clamp(min=1e-3)


# ---------------------------------------------------------------------------------------------
# Prior-family comparison (ANALYSIS_PLAN.md section 4b). All share the PromptEncoder via FlowPrior.
# ---------------------------------------------------------------------------------------------
class MDNPrior(FlowPrior):
    """M1: mixture of K Gaussians per patient; covariance = diag + rank-r factor (per component).
    Trained by mixture NLL plus an MSE term on the mixture mean (guards the mean-underfit pitfall)."""

    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=128, depth=3, use_scr=True, n_ts=0, K=4, rank=4):
        super().__init__(cov_names, cov_mean, cov_std, d_h=d_h, width=width, depth=depth, use_scr=use_scr, n_ts=n_ts)
        del self.vel
        self.K, self.r = K, rank
        self.n_out = K * (2 * D_Z + D_Z * rank) + K
        self.head = nn.Sequential(nn.Linear(d_h, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, self.n_out))
        with torch.no_grad():
            self.head[-1].weight.mul_(0.01)
            self.head[-1].bias.zero_()
            # spread initial component means so components are distinguishable
            mu0 = torch.randn(K, D_Z) * 0.3
            self.head[-1].bias[:K * D_Z] = mu0.reshape(-1)

    def params(self, h):
        o = self.head(h)
        K, r = self.K, self.r
        i = 0
        mu = o[:, i:i + K * D_Z].view(-1, K, D_Z); i += K * D_Z
        ld = o[:, i:i + K * D_Z].view(-1, K, D_Z); i += K * D_Z
        U = o[:, i:i + K * D_Z * r].view(-1, K, D_Z, r) * 0.3; i += K * D_Z * r
        logit = o[:, i:i + K]
        diag = F.softplus(ld + math.log(math.e - 1)) * 0.7 + 1e-3
        return mu, diag, U, logit

    def dist(self, h):
        mu, diag, U, logit = self.params(h)
        comp = torch.distributions.LowRankMultivariateNormal(mu, U, diag ** 2)
        return torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=logit), comp)

    def loss(self, z1, h, z0=None):
        mu, diag, U, logit = self.params(h)
        d = self.dist(h)
        mean = (torch.softmax(logit, -1)[..., None] * mu).sum(1)
        return -d.log_prob(z1).mean() / D_Z + ((mean - z1) ** 2).mean()

    @torch.no_grad()
    def sample(self, h, eps, steps=None, guidance=0.0, h_null=None):
        mu, diag, U, logit = self.params(h)
        k = len(eps) // len(h)
        e = eps.view(len(h), k, D_Z)
        c = torch.distributions.Categorical(logits=logit).sample((k,)).T          # [B, k]
        bi = torch.arange(len(h))[:, None].expand(-1, k)
        w = torch.randn(len(h), k, self.r)
        z = mu[bi, c] + diag[bi, c] * e + torch.einsum("bkdr,bkr->bkd", U[bi, c], w)
        return z.reshape(-1, D_Z)


class DiffusionPrior(FlowPrior):
    """M2: score/diffusion model. VP cosine schedule z_t = cos(pi t/2) z + sin(pi t/2) eps; the network
    (same residual-FiLM MLP as the flow) predicts v (v-parameterisation); sampling = deterministic DDIM (probability-flow
    discretisation) from t = 1 (noise) to t = 0, so eps -> z is a deterministic map as for the flow."""

    T_MAX = 0.98          # cos(pi*0.98/2) = 0.031: avoids the 1/alpha blow-up at the noise end

    def loss(self, z1, h, z0=None):
        """v-prediction (Salimans & Ho 2022): target v = a*eps - s*z; better conditioned than eps-prediction."""
        e = torch.randn_like(z1)
        t = torch.rand(len(z1)) * self.T_MAX
        a, s = torch.cos(math.pi * t / 2)[:, None], torch.sin(math.pi * t / 2)[:, None]
        zt = a * z1 + s * e
        return ((self.vel(zt, t, h) - (a * e - s * z1)) ** 2).mean()

    @torch.no_grad()
    def sample(self, h, eps, steps=8, guidance=0.0, h_null=None):
        # equal compute with the flow: its midpoint rule uses 2 network evaluations per step, DDIM uses 1
        steps = 2 * steps
        ts = torch.linspace(self.T_MAX, 0.0, steps + 1)
        z = eps
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            a, s = math.cos(math.pi * t / 2), math.sin(math.pi * t / 2)
            an, sn = math.cos(math.pi * tn / 2), math.sin(math.pi * tn / 2)
            v = self.vel(z, torch.full((len(h),), float(t)), h)
            z0 = (a * z - s * v).clamp(-6.0, 6.0)               # x0 from v-prediction, clipped (z is standardised)
            e_hat = (z - a * z0) / s
            z = an * z0 + sn * e_hat
        return z


class _Coupling(nn.Module):
    def __init__(self, d_h, width, mask):
        super().__init__()
        self.register_buffer("mask", mask)
        n_in = int(mask.sum().item())
        n_out = D_Z - n_in
        self.net = nn.Sequential(nn.Linear(n_in + d_h, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2 * n_out))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def st(self, xa, h):
        s, t = self.net(torch.cat([xa, h], -1)).chunk(2, -1)
        return torch.tanh(s) * 2.0, t

    def forward(self, x, h):            # eps-side -> z-side
        m = self.mask.bool()
        xa, xb = x[:, m], x[:, ~m]
        s, t = self.st(xa, h)
        y = x.clone()
        y[:, ~m] = xb * torch.exp(s) + t
        return y

    def inverse(self, y, h):            # z-side -> eps-side, with log|det d eps / d z|
        m = self.mask.bool()
        ya, yb = y[:, m], y[:, ~m]
        s, t = self.st(ya, h)
        x = y.clone()
        x[:, ~m] = (yb - t) * torch.exp(-s)
        return x, -s.sum(-1)


class CouplingFlowPrior(FlowPrior):
    """M3: conditional affine-coupling normalizing flow (RealNVP-style), exact likelihood training."""

    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=96, depth=3, use_scr=True, n_ts=0, n_layers=6):
        super().__init__(cov_names, cov_mean, cov_std, d_h=d_h, width=width, depth=depth, use_scr=use_scr, n_ts=n_ts)
        del self.vel
        g = torch.Generator().manual_seed(123)
        layers = []
        for i in range(n_layers):
            perm = torch.randperm(D_Z, generator=g)
            mask = torch.zeros(D_Z)
            mask[perm[:D_Z // 2]] = 1
            layers.append(_Coupling(d_h, width, mask))
        self.layers = nn.ModuleList(layers)
        # final conditional affine (actnorm-style): z = mu(h) + exp(log_s(h)) * coupling_output
        self.affine = nn.Sequential(nn.Linear(d_h, width), nn.SiLU(), nn.Linear(width, 2 * D_Z))
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)

    def _aff(self, h):
        mu, ls = self.affine(h).chunk(2, -1)
        return mu, ls.clamp(-3, 2)

    def _h_rep(self, h, n):
        k = n // len(h)
        return h.repeat_interleave(k, 0) if k > 1 else h

    def loss(self, z1, h, z0=None):
        mu, ls = self._aff(h)
        x, logdet = (z1 - mu) * torch.exp(-ls), -ls.sum(-1)
        for layer in reversed(self.layers):
            x, ld = layer.inverse(x, h)
            logdet = logdet + ld
        logp = -0.5 * (x ** 2).sum(-1) - 0.5 * D_Z * math.log(2 * math.pi) + logdet
        return -logp.mean() / D_Z

    @torch.no_grad()
    def sample(self, h, eps, steps=None, guidance=0.0, h_null=None):
        hh = self._h_rep(h, len(eps))
        x = eps
        for layer in self.layers:
            x = layer(x, hh)
        mu, ls = self._aff(hh)
        return mu + torch.exp(ls) * x


class NeuralSDEPrior(FlowPrior):
    """E9: latent neural SDE in clock time (per-patient constant kappa and sigma).

    Log-CL spline weights w[j] (z-units, 12-h knot grid) = creatinine anchor + hidden patient offset + OU deviation:
        eta    = delta(h) + s0(h) * eps[0]                          hidden patient offset (never read from one knot)
        d[1]   = sd1(h) * eps[1]                                    initial deviation (first knot inside the window)
        w[1]   = m[1] + eta + d[1]
        w[j+1] = m[j+1] + eta + (1 - a) * d[j] + f(w[j] - m[j], t_j, m[j], m[j+1] - m[j], h) + sig * t4(eps[j+1])
        w[0]   = m[0] + (w[1] - m[1])                               boundary knot (centred at -12 h), copies knot 1
        logV1  = muV(h) + sV(h) * eps[31]
    d[j] = w[j] - m[j] - eta. The pull targets the anchor at the NEW time (Ornstein-Uhlenbeck on the deviation),
    a = 1 - exp(-12 kappa). m[j]: B0 PopPK log-CL knot weights (Cockcroft-Gault, causal SCr read 24 h ahead).
    The M-step likelihood integrates eta out exactly on a 121-point grid: f does not depend on eta, so every
    transition residual is affine in eta. Shocks are Student-t(4) from Gaussian eps (closed-form quantile), so
    eps -> z stays deterministic and the importance-sampling E-step is unchanged."""

    N_GRID = 121

    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=128, depth=3, use_scr=True, n_ts=0):
        super().__init__(cov_names, cov_mean, cov_std, d_h=d_h, width=width, depth=depth, use_scr=use_scr, n_ts=n_ts)
        del self.vel
        self.d_h = d_h
        width = width * 3 // 2           # parameter budget comparable to the zoo (130-260k)
        self.head = nn.Sequential(nn.Linear(d_h, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 7))
        nn.init.zeros_(self.head[-1].weight)
        sp_inv = lambda x: math.log(math.expm1(x))  # noqa: E731
        with torch.no_grad():   # start: s0 0.5, a 0.3, 12-h shock scale 0.2, V1 sd 0.8, initial deviation sd 0.3
            self.head[-1].bias.copy_(torch.tensor([0.0, sp_inv(0.5), math.log(0.3 / 0.7), sp_inv(0.2), 0.0,
                                                   sp_inv(0.8), sp_inv(0.3)]))
        self.temb = TimeEmb(16, 1000.0)
        self.f_h = nn.Linear(d_h, width)
        self.f_x = nn.Linear(1 + 16 + 2, width)     # deviation from anchor, time, anchor level, anchor slope
        self.f_out = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, 1))
        nn.init.zeros_(self.f_out[-1].weight)
        nn.init.zeros_(self.f_out[-1].bias)
        self.register_buffer("t_knot", 12.0 * (torch.arange(N_W, dtype=torch.float32) - 1))   # knot centres (h)
        self.register_buffer("grid", torch.linspace(-6.0, 6.0, self.N_GRID))
        self._b0 = None

    def embed(self, b, cutoff, drop=None):
        h = super().embed(b, cutoff, drop)
        if self._b0 is None:
            from .em import GaussPrior          # local import: em imports model
            self._b0 = GaussPrior(self.cov_names, time_varying=True)
            self._b0.scr_lead = 24          # creatinine lags GFR (~1 day)
        bf = dict(b, M=b["M_full"]) if "M_full" in b else b
        m = self._b0.mean_z(bf, cutoff)[:, :N_W]
        return torch.cat([h, m], -1)

    def params(self, h):
        """Per-patient parameters (z-units, 12-h step): delta, s0, a, sig (t4 scale), muV, sV, sd1."""
        o = self.head(h)
        sp = lambda x: F.softplus(x) + 1e-3  # noqa: E731
        a = torch.sigmoid(o[:, 2]).clamp(1e-3, 1 - 1e-3)
        return o[:, 0], sp(o[:, 1]), a, sp(o[:, 3]), o[:, 4], sp(o[:, 5]), sp(o[:, 6])

    def kappa_sigma(self, h_aug):
        """Interpretable per-course parameters: kappa (1/h) and the continuous-time OU volatility sigma
        (log-CL units per sqrt(h)), using the exact OU step variance and the t4(4) SD (= sqrt(2) x scale)."""
        _, _, a, sig, _, _, _ = self.params(h_aug[:, :self.d_h])
        kappa = -torch.log1p(-a) / 12.0
        sd_step = sig * math.sqrt(2.0) * Z_SCALE[0]                  # SD of one 12-h shock, log-CL units
        return kappa, sd_step * torch.sqrt(2 * kappa / (1 - (1 - a) ** 2))

    @torch.no_grad()
    def reversion_diag(self, h_aug, nk, n_draw=8, delta=1e-3):
        """Per course (v3 reviewer request): a (nominal 12-h reversion), the EFFECTIVE reversion a - mean df/dx (the correction
        network f can add or remove reversion), averaged over prior-sampled paths and the knots inside the course window
        (j <= nk), and for SDE2 the share of in-window transitions with creatinine-anchor instability u < 1e-3."""
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        a = self.params(h)[2]
        B = len(h)
        z = self.sample(h_aug, torch.randn(B * n_draw, D_Z))
        w = z[:, :N_W]
        mr, fh = self._rep(m, n_draw), self._rep(self.f_h(h), n_draw)
        sl = []
        for j in range(1, N_W - 1):
            x = w[:, j] - mr[:, j]
            sl.append((self._f(x + delta, j, fh, mr) - self._f(x - delta, j, fh, mr)) / (2 * delta))
        S = torch.stack(sl, 1).view(B, n_draw, -1).mean(1)                       # [B, 29]
        win = (torch.arange(1, N_W - 1)[None] <= nk[:, None]).float()
        a_eff = a - (S * win).sum(1) / win.sum(1)
        frac_u0 = None
        if hasattr(self, "_instability"):
            u = self._instability(m)[:, 1:]
            frac_u0 = ((u < 1e-3).float() * win).sum(1) / win.sum(1)
        return a, a_eff, frac_u0

    def _f(self, x, j, fh, m):
        tx = self.temb(self.t_knot[j].expand(len(x)))
        inp = torch.cat([x[:, None], tx, m[:, j:j + 1], m[:, j + 1:j + 2] - m[:, j:j + 1]], -1)
        return self.f_out(fh + self.f_x(inp))[:, 0]

    def _rep(self, x, k):
        return x.repeat_interleave(k, 0) if k > 1 else x

    @staticmethod
    def t4(e):
        """Student-t(4) shock from a standard-normal eps via the closed-form t4 quantile of Phi(eps)."""
        p = (0.5 * torch.erfc(-e / math.sqrt(2))).clamp(1e-7, 1 - 1e-7)
        q = torch.sqrt(4 * p * (1 - p))
        return torch.sign(p - 0.5) * 2 * torch.sqrt((torch.cos(torch.acos(q) / 3) / q - 1).clamp(min=0))

    @staticmethod
    def t4_nll(r):
        return 2.5 * torch.log1p(r * r / 4)          # -log t4 density up to a constant

    def sample(self, h_aug, eps, steps=None, guidance=0.0, h_null=None):
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        k = len(eps) // len(h)
        delta, s0, a, sig, muV, sV, sd1 = (self._rep(p, k) for p in self.params(h))
        m, fh = self._rep(m, k), self._rep(self.f_h(h), k)
        eta = delta + s0 * eps[:, 0]
        w = [None, m[:, 1] + eta + sd1 * eps[:, 1]]
        for j in range(1, N_W - 1):
            x = w[j] - m[:, j]
            w.append(m[:, j + 1] + eta + (1 - a) * (x - eta) + self._f(x, j, fh, m) + sig * self.t4(eps[:, j + 1]))
        w[0] = m[:, 0] + (w[1] - m[:, 1])
        return torch.stack(w + [muV + sV * eps[:, N_W]], 1)

    def loss(self, z1, h_aug, z0=None):
        """Exact negative log-likelihood of the particle path with eta integrated out on a grid (per dimension).
        Knot 0 is a deterministic copy of knot 1 and carries no likelihood term."""
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        delta, s0, a, sig, muV, sV, sd1 = self.params(h)
        fh = self.f_h(h)
        w = z1[:, :N_W]
        g = self.grid
        eta = delta[:, None] + s0[:, None] * g[None]                         # [B, G]
        ll = -0.5 * g[None] ** 2 + math.log(float(g[1] - g[0])) - 0.5 * math.log(2 * math.pi)
        r1 = (w[:, 1:2] - m[:, 1:2] - eta) / sd1[:, None]
        ll = ll - 0.5 * r1 ** 2 - torch.log(sd1)[:, None]
        for j in range(1, N_W - 1):
            x = w[:, j] - m[:, j]
            mean = m[:, j + 1:j + 2] + eta + (1 - a)[:, None] * (x[:, None] - eta) + self._f(x, j, fh, m)[:, None]
            ll = ll - self.t4_nll((w[:, j + 1:j + 2] - mean) / sig[:, None]) - torch.log(sig)[:, None]
        nll = -torch.logsumexp(ll, -1)
        nll = nll + 0.5 * ((z1[:, N_W] - muV) / sV) ** 2 + torch.log(sV)
        return nll.mean() / D_Z


class NeuralSDE2Prior(NeuralSDEPrior):
    """E10: the E9 SDE with volatility split into a STABLE and a VARIABLE physiological component.

    Same process as NeuralSDEPrior; only the 12-h shock scale changes from a per-patient constant sig to
        scale[j] = sqrt( sig_s(h)^2 + sig_v[j]^2 )
        sig_v[j] = u[j] * g(h, t_j, m[j], u[j]) >= 0,   u[j] = sum_{k<=j} |m[k+1] - m[k]| * exp(-12 (j - k) / TAU_U)
    sig_s: volatility from reasons that do not change over the course (constant per patient).
    sig_v: volatility from recent kidney instability: u is the creatinine-anchor movement up to the new knot, decayed with a
    48-h memory, so sig_v is exactly 0 while creatinine is stable and the split is identifiable (sig_v cannot absorb a constant).
    The anchor only uses creatinine measured before the forecast cut-off, so u is causal. The scale never depends on eta, so the
    grid marginalisation of eta stays exact."""

    TAU_U = 48.0

    def __init__(self, cov_names, cov_mean, cov_std, d_h=64, width=128, depth=3, use_scr=True, n_ts=0):
        super().__init__(cov_names, cov_mean, cov_std, d_h=d_h, width=width, depth=depth, use_scr=use_scr, n_ts=n_ts)
        w2 = (width * 3 // 2) // 2
        self.v_h = nn.Linear(d_h, w2)
        self.v_x = nn.Linear(16 + 2, w2)
        self.v_out = nn.Sequential(nn.SiLU(), nn.Linear(w2, w2), nn.SiLU(), nn.Linear(w2, 1))
        nn.init.zeros_(self.v_out[-1].weight)
        with torch.no_grad():
            self.v_out[-1].bias.fill_(math.log(math.expm1(0.3)))     # start: sig_v = 0.3 x instability

    def _instability(self, m):
        """u[:, j] for the step j -> j+1 (j = 0 .. N_W-2): decayed sum of anchor moves up to knot j+1."""
        dm = (m[:, 1:] - m[:, :-1]).abs()
        dec = math.exp(-12.0 / self.TAU_U)
        u, acc = [], torch.zeros_like(dm[:, 0])
        for j in range(dm.shape[1]):
            acc = acc * dec + dm[:, j]
            u.append(acc)
        return torch.stack(u, 1)

    def _sig_v(self, j, vh, m, u):
        tx = self.temb(self.t_knot[j].expand(len(m)))
        inp = torch.cat([tx, m[:, j:j + 1], u[:, j:j + 1]], -1)
        return u[:, j] * (F.softplus(self.v_out(vh + self.v_x(inp))[:, 0]) + 1e-4)

    def sample(self, h_aug, eps, steps=None, guidance=0.0, h_null=None):
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        k = len(eps) // len(h)
        delta, s0, a, sig, muV, sV, sd1 = (self._rep(p, k) for p in self.params(h))
        m, fh, vh = self._rep(m, k), self._rep(self.f_h(h), k), self._rep(self.v_h(h), k)
        u = self._instability(m)
        eta = delta + s0 * eps[:, 0]
        w = [None, m[:, 1] + eta + sd1 * eps[:, 1]]
        for j in range(1, N_W - 1):
            x = w[j] - m[:, j]
            sc = torch.sqrt(sig ** 2 + self._sig_v(j, vh, m, u) ** 2)
            w.append(m[:, j + 1] + eta + (1 - a) * (x - eta) + self._f(x, j, fh, m) + sc * self.t4(eps[:, j + 1]))
        w[0] = m[:, 0] + (w[1] - m[:, 1])
        return torch.stack(w + [muV + sV * eps[:, N_W]], 1)

    def loss(self, z1, h_aug, z0=None):
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        delta, s0, a, sig, muV, sV, sd1 = self.params(h)
        fh, vh = self.f_h(h), self.v_h(h)
        u = self._instability(m)
        w = z1[:, :N_W]
        g = self.grid
        eta = delta[:, None] + s0[:, None] * g[None]
        ll = -0.5 * g[None] ** 2 + math.log(float(g[1] - g[0])) - 0.5 * math.log(2 * math.pi)
        r1 = (w[:, 1:2] - m[:, 1:2] - eta) / sd1[:, None]
        ll = ll - 0.5 * r1 ** 2 - torch.log(sd1)[:, None]
        for j in range(1, N_W - 1):
            x = w[:, j] - m[:, j]
            sc = torch.sqrt(sig ** 2 + self._sig_v(j, vh, m, u) ** 2)
            mean = m[:, j + 1:j + 2] + eta + (1 - a)[:, None] * (x[:, None] - eta) + self._f(x, j, fh, m)[:, None]
            ll = ll - self.t4_nll((w[:, j + 1:j + 2] - mean) / sc[:, None]) - torch.log(sc)[:, None]
        nll = -torch.logsumexp(ll, -1)
        nll = nll + 0.5 * ((z1[:, N_W] - muV) / sV) ** 2 + torch.log(sV)
        return nll.mean() / D_Z

    def vol_parts(self, h_aug):
        """kappa (1/h); stable and variable volatility as continuous-time OU sigma (log-CL per sqrt(h)).
        sig_v is returned per transition knot j = 1..N_W-2 ([B, N_W-2])."""
        h, m = h_aug[:, :self.d_h], h_aug[:, self.d_h:]
        _, _, a, sig, _, _, _ = self.params(h)
        kappa = -torch.log1p(-a) / 12.0
        conv = math.sqrt(2.0) * Z_SCALE[0] * torch.sqrt(2 * kappa / (1 - (1 - a) ** 2))
        vh, u = self.v_h(h), self._instability(m)
        sv = torch.stack([self._sig_v(j, vh, m, u) for j in range(1, N_W - 1)], 1)
        return kappa, sig * conv, sv * conv[:, None]


PRIOR_CLASSES = {"flow": FlowPrior, "gauss_nn": GaussNNPrior, "mdn": MDNPrior,
                 "diffusion": DiffusionPrior, "coupling": CouplingFlowPrior, "sde": NeuralSDEPrior,
                 "sde2": NeuralSDE2Prior}
