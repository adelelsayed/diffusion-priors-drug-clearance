"""Two-compartment intravenous-infusion PK with time-varying clearance.

State: A1 (central, mg), A2 (peripheral, mg).
    dA1/dt = R(t) - (CL(t) + Q)/V1 * A1 + Q/V2 * A2
    dA2/dt = Q/V1 * A1 - Q/V2 * A2
CL(t) is piecewise constant per hour; R(t) is piecewise constant per grid step (DT hours).
Within a step the system is linear time-invariant, so it is propagated exactly with the 2x2
matrix exponential (closed form via its two real negative eigenvalues).

Units: mg, L, h, mg/L.
Population defaults follow Goti et al. 2018 (Ther Drug Monit 40:212), adult vancomycin:
CL = 4.5 L/h * (CrCl/120)^0.8, V1 = 58.4 L * (WT/70), Q = 6.5 L/h, V2 = 38.4 L.
"""
from __future__ import annotations

import math

import numpy as np
import torch

DT = 0.25            # grid step, hours. Fixed hyperparameter (not tuned): infusion rates averaged and draw times rounded to it
HOURS = 336          # 14-day window
STEPS_PER_HOUR = int(round(1 / DT))
T_STEPS = HOURS * STEPS_PER_HOUR

POP = dict(cl=4.5, v1=58.4, q=6.5, v2=38.4, crcl_ref=120.0, crcl_exp=0.8, wt_ref=70.0)


def infusion_rates(doses, t_steps: int = T_STEPS, dt: float = DT) -> np.ndarray:
    """doses: iterable of (start_h, duration_h, mg). Returns mean rate (mg/h) per grid step.

    Mass is conserved exactly: each step gets the infused mass overlapping it, divided by dt.
    """
    r = np.zeros(t_steps, dtype=np.float64)
    for start, dur, mg in doses:
        dur = max(float(dur), 1e-3)
        end = start + dur
        if end <= 0 or start >= t_steps * dt:
            continue
        k0 = max(int(math.floor(start / dt)), 0)
        k1 = min(int(math.ceil(end / dt)), t_steps)
        rate = mg / dur
        for k in range(k0, k1):
            lo, hi = k * dt, (k + 1) * dt
            ov = min(hi, end) - max(lo, start)
            if ov > 0:
                r[k] += rate * ov / dt
    return r


def _step_maps(cl, v1, q, v2, dt):
    """Exact one-step affine map for constant CL and unit-rate input.

    cl: [..., T] (L/h); v1, q, v2 broadcastable to [..., 1].
    Returns Phi [..., T, 2, 2] and gamma [..., T, 2] (response to 1 mg/h over dt).
    """
    k10 = cl / v1
    k12 = q / v1
    k21 = q / v2
    a = -(k10 + k12)          # K = [[a, b], [c, d]]
    b = k21.expand_as(a)
    c = k12.expand_as(a)
    d = (-k21).expand_as(a)
    tr = a + d
    det = a * d - b * c
    disc = torch.sqrt(torch.clamp(tr * tr / 4 - det, min=1e-12))
    l1 = tr / 2 + disc        # slower (less negative)
    l2 = tr / 2 - disc
    e1 = torch.exp(l1 * dt)
    e2 = torch.exp(l2 * dt)
    den = l1 - l2
    # expm(K dt) = [e1 (K - l2 I) - e2 (K - l1 I)] / (l1 - l2)
    p11 = (e1 * (a - l2) - e2 * (a - l1)) / den
    p12 = (e1 - e2) * b / den
    p21 = (e1 - e2) * c / den
    p22 = (e1 * (d - l2) - e2 * (d - l1)) / den
    # integral_0^dt expm(K s) ds e_1 = [f1 (K - l2 I) - f2 (K - l1 I)] e_1 / (l1 - l2), f = (e^{l dt}-1)/l
    f1 = torch.expm1(l1 * dt) / l1
    f2 = torch.expm1(l2 * dt) / l2
    g1 = (f1 * (a - l2) - f2 * (a - l1)) / den
    g2 = (f1 - f2) * c / den
    phi = torch.stack([torch.stack([p11, p12], -1), torch.stack([p21, p22], -1)], -2)
    gam = torch.stack([g1, g2], -1)
    return phi, gam


def simulate_ref(cl_hourly: torch.Tensor, v1: torch.Tensor, rates: torch.Tensor,
                 q: float = POP["q"], v2: float = POP["v2"], dt: float = DT,
                 obs_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Reference implementation (one sequential step per 15-min grid step). Kept for equivalence tests.

    Central concentration (mg/L).

    cl_hourly: [B, H] clearance per hour (L/h)
    v1:        [B] central volume (L)
    rates:     [B, T] infusion rate per step (mg/h), T = H * steps_per_hour (or shorter)
    obs_idx:   optional [B, M] long step indices (concentration at END of that step); -1 = padding.
    Returns [B, T] concentrations, or [B, M] if obs_idx is given (padding -> 0).
    B may be any flattened batch (patients x samples).
    """
    spm = int(round(1 / dt))
    B, T = rates.shape
    if obs_idx is not None:
        t_need = max(int(obs_idx.max().item()) + 1, 1)
    else:
        t_need = T
    h_need = -(-t_need // spm)
    v1c = v1.reshape(B, 1)
    dtype = cl_hourly.dtype
    qt = torch.as_tensor(q, dtype=dtype).reshape(1, 1)
    v2t = torch.as_tensor(v2, dtype=dtype).reshape(1, 1)
    # CL is constant within an hour -> step maps computed per hour, then repeated per sub-step
    phi, gam = _step_maps(cl_hourly[:, :h_need], v1c, qt, v2t, dt)

    def tm(x):  # [B, h] -> time-major [t_need, B]
        return x.T.repeat_interleave(spm, dim=0)[:t_need].contiguous()

    p11, p12, p21, p22 = (tm(phi[..., i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    rt = rates[:, :t_need].T
    u1 = tm(gam[..., 0]) * rt
    u2 = tm(gam[..., 1]) * rt
    a1 = torch.zeros(B, dtype=dtype)
    a2 = torch.zeros(B, dtype=dtype)
    out = torch.empty(t_need, B, dtype=dtype)
    for k in range(t_need):
        a1, a2 = p11[k] * a1 + p12[k] * a2 + u1[k], p21[k] * a1 + p22[k] * a2 + u2[k]
        out[k] = a1
    conc = out.T / v1c
    if obs_idx is None:
        return conc
    idx = obs_idx.clamp(min=0)
    vals = torch.gather(conc, 1, idx)
    return torch.where(obs_idx >= 0, vals, torch.zeros_like(vals))


def simulate_torch(cl_hourly: torch.Tensor, v1: torch.Tensor, rates: torch.Tensor,
                   q: float = POP["q"], v2: float = POP["v2"], dt: float = DT,
                   obs_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Pure-torch hourly implementation (differentiable fallback). Same model and 15-min grid as simulate_ref.

    CL is constant within each hour, so the 4 sub-steps of an hour share one exact step map (Phi, gamma). The hour's
    combined map is Phi^4 plus the accumulated infusion input; the only sequential loop runs over hours (336 instead
    of 1344 iterations), and the sub-step states are then filled in for all hours at once. Exact up to float rounding.

    cl_hourly: [B, H]; v1: [B]; rates: [B, T] (mg/h per step); obs_idx: optional [B, M] step indices (-1 = padding).
    Returns [B, T] concentrations, or [B, M] if obs_idx is given (padding -> 0).
    """
    spm = int(round(1 / dt))
    B, T = rates.shape
    t_need = max(int(obs_idx.max().item()) + 1, 1) if obs_idx is not None else T
    h_need = -(-t_need // spm)
    dtype = cl_hourly.dtype
    dev = cl_hourly.device
    v1c = v1.reshape(B, 1)
    qt = torch.as_tensor(q, dtype=dtype, device=dev).reshape(1, 1)
    v2t = torch.as_tensor(v2, dtype=dtype, device=dev).reshape(1, 1)
    phi, gam = _step_maps(cl_hourly[:, :h_need], v1c, qt, v2t, dt)          # [B, h, 2, 2], [B, h, 2]
    a, b, c, d = phi[..., 0, 0], phi[..., 0, 1], phi[..., 1, 0], phi[..., 1, 1]   # [B, h] each (element-wise math:
    g1, g2 = gam[..., 0], gam[..., 1]                                      #  tiny batched matmuls are slow)
    r = rates[:, :h_need * spm].to(dtype)
    if r.shape[1] < h_need * spm:
        r = torch.nn.functional.pad(r, (0, h_need * spm - r.shape[1]))
    r = r.view(B, h_need, spm)                                              # [B, h, 4]
    # hour map x_{h+1} = P[h] x_h + u[h]:  P = Phi^4 (two squarings), u = accumulated infusion input
    u1 = torch.zeros_like(a)
    u2 = torch.zeros_like(a)
    for j in range(spm):
        rj = r[..., j]
        u1, u2 = a * u1 + b * u2 + g1 * rj, c * u1 + d * u2 + g2 * rj
    s11, s12, s21, s22 = a * a + b * c, a * b + b * d, c * a + d * c, c * b + d * d       # Phi^2
    P11, P12, P21, P22 = (s11 * s11 + s12 * s21, s11 * s12 + s12 * s22,
                          s21 * s11 + s22 * s21, s21 * s12 + s22 * s22)                   # Phi^4
    # sequential pass over hours, time-major for contiguous rows
    P11, P12, P21, P22, U1, U2 = (t.T.contiguous() for t in (P11, P12, P21, P22, u1, u2))
    X1 = torch.empty(h_need, B, dtype=dtype, device=dev)                   # state at the START of each hour
    X2 = torch.empty(h_need, B, dtype=dtype, device=dev)
    x1 = torch.zeros(B, dtype=dtype, device=dev)
    x2 = torch.zeros(B, dtype=dtype, device=dev)
    for h in range(h_need):
        X1[h], X2[h] = x1, x2
        x1, x2 = P11[h] * x1 + P12[h] * x2 + U1[h], P21[h] * x1 + P22[h] * x2 + U2[h]
    # sub-step states for every hour at once
    y1, y2 = X1.T, X2.T                                                    # [B, h]
    conc = torch.empty(B, h_need, spm, dtype=dtype, device=dev)
    for j in range(spm):
        rj = r[..., j]
        y1, y2 = a * y1 + b * y2 + g1 * rj, c * y1 + d * y2 + g2 * rj
        conc[..., j] = y1
    conc = conc.view(B, h_need * spm)[:, :t_need] / v1c
    if obs_idx is None:
        return conc
    idx = obs_idx.clamp(min=0)
    vals = torch.gather(conc, 1, idx)
    return torch.where(obs_idx >= 0, vals, torch.zeros_like(vals))


# ---------------------------------------------------------------------------------------------
# Fused compiled kernel (numba): one loop per candidate, no [B, T] temporaries. Exact same model.
# ---------------------------------------------------------------------------------------------
try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)
    def _sim_kernel(cl, v1, rates, q, v2, dt, spm, t_need, obs, out_full, rep):
        """cl [B, H] f32, v1 [B], rates [B, T]; obs [B, M] int64 sorted-or-not (-1 pad) or empty;
        writes conc at obs into out [B, M] (obs mode) or every step into out_full [B, t_need]."""
        B = cl.shape[0]
        M = obs.shape[1]
        out_obs = np.zeros((B, M), dtype=np.float32)
        h_need = (t_need + spm - 1) // spm
        for i in _nb.prange(B):
            vv = float(v1[i])
            k12 = q / vv
            k21 = q / v2
            x1 = 0.0
            x2 = 0.0
            # observation order for this row (M is small)
            if M > 0:
                oi = obs[i // rep]
                order = np.argsort(oi)
                ptr = 0
                while ptr < M and oi[order[ptr]] < 0:
                    ptr += 1
            s = 0
            for h in range(h_need):
                k10 = float(cl[i, h]) / vv
                a = -(k10 + k12)
                b = k21
                c = k12
                d = -k21
                tr = a + d
                det = a * d - b * c
                disc = math.sqrt(max(tr * tr / 4.0 - det, 1e-12))
                l1 = tr / 2.0 + disc
                l2 = tr / 2.0 - disc
                e1 = math.exp(l1 * dt)
                e2 = math.exp(l2 * dt)
                den = l1 - l2
                p11 = (e1 * (a - l2) - e2 * (a - l1)) / den
                p12 = (e1 - e2) * b / den
                p21 = (e1 - e2) * c / den
                p22 = (e1 * (d - l2) - e2 * (d - l1)) / den
                f1 = math.expm1(l1 * dt) / l1
                f2 = math.expm1(l2 * dt) / l2
                g1 = (f1 * (a - l2) - f2 * (a - l1)) / den
                g2 = (f1 - f2) * c / den
                for j in range(spm):
                    if s >= t_need:
                        break
                    r = float(rates[i // rep, s]) if s < rates.shape[1] else 0.0
                    n1 = p11 * x1 + p12 * x2 + g1 * r
                    n2 = p21 * x1 + p22 * x2 + g2 * r
                    x1 = n1
                    x2 = n2
                    conc = x1 / vv
                    if M > 0:
                        while ptr < M and oi[order[ptr]] == s:
                            out_obs[i, order[ptr]] = conc
                            ptr += 1
                    else:
                        out_full[i, s] = conc
                    s += 1
        return out_obs

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False


def simulate(cl_hourly: torch.Tensor, v1: torch.Tensor, rates: torch.Tensor,
             q: float = POP["q"], v2: float = POP["v2"], dt: float = DT,
             obs_idx: torch.Tensor | None = None, rep: int = 1) -> torch.Tensor:
    """Central concentration (mg/L). Same signature and results as simulate_ref (float rounding aside).

    rep: rates and obs_idx are given once per course and shared by `rep` consecutive candidates
    (cl_hourly/v1 have rep x more rows). Avoids repeating the dosing record for every candidate.

    Uses the fused numba kernel when available and no gradient is needed (all our E-step / evaluation uses);
    otherwise falls back to the differentiable torch implementation.
    """
    need_grad = torch.is_grad_enabled() and (cl_hourly.requires_grad or v1.requires_grad)
    if not _HAVE_NUMBA or need_grad or cl_hourly.device.type != "cpu":
        if rep > 1:
            rates = rates.repeat_interleave(rep, 0)
            obs_idx = obs_idx.repeat_interleave(rep, 0) if obs_idx is not None else None
        return simulate_torch(cl_hourly, v1, rates, q, v2, dt, obs_idx)
    _nb.set_num_threads(max(1, min(torch.get_num_threads(), _nb.config.NUMBA_NUM_THREADS)))
    spm = int(round(1 / dt))
    B = cl_hourly.shape[0]
    T = rates.shape[1]
    cl = cl_hourly.detach().to(torch.float32).contiguous().numpy()
    vv = v1.detach().reshape(B).to(torch.float32).contiguous().numpy()
    rt = rates.detach().to(torch.float32).contiguous().numpy()
    if obs_idx is not None:
        t_need = max(int(obs_idx.max().item()) + 1, 1)
        ob = obs_idx.detach().to(torch.int64).contiguous().numpy()
        out = _sim_kernel(cl, vv, rt, float(q), float(v2), float(dt), spm, t_need, ob, np.zeros((1, 1), np.float32), rep)
        return torch.from_numpy(out).to(cl_hourly.dtype)
    full = np.zeros((B, T), np.float32)
    _sim_kernel(cl, vv, rt, float(q), float(v2), float(dt), spm, T, np.zeros((B, 0), np.int64), full, rep)
    return torch.from_numpy(full).to(cl_hourly.dtype)


def time_to_step(t_h):
    """Level drawn at time t (h) -> index of the step that ends closest to t."""
    return np.maximum(np.rint(np.asarray(t_h) / DT).astype(np.int64) - 1, 0)


def pop_cl(crcl, cl=POP["cl"], ref=POP["crcl_ref"], expo=POP["crcl_exp"]):
    return cl * (np.clip(crcl, 5, 250) / ref) ** expo


def pop_v1(wt, v1=POP["v1"], ref=POP["wt_ref"]):
    return v1 * (np.clip(wt, 30, 250) / ref)
