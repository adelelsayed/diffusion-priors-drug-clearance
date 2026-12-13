"""Semi-synthetic vancomycin courses with known clearance trajectories.

Each course has:
  hidden truth  : CL(t) hourly for 14 days, V1, AKI / ARC flags, true dose times
  observed data : admission covariates (with realistic missingness), causal SCr series,
                  recorded doses (time jitter), drug levels (error model, LLOQ censoring)
Clinician behaviour: nomogram dosing from the observed SCr, reaction to each level
(hold / reduce / increase, sooner re-check when abnormal), so level timing is informative,
as in real TDM data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import pk

H = pk.HOURS
T = pk.T_STEPS
COV_NAMES = ["age", "female", "weight", "height", "icu", "sepsis", "chf", "diabetes",
             "scr_prior", "scr_adm"]
LLOQ = 4.0
PAD_T = -999.0  # padding time for SCr series (valid times are >= -24 h)
MAX_LEVELS = 12
MAX_SCR = 40


@dataclass
class SimConfig:
    p_aki_base: float = 0.12
    p_recover: float = 0.6
    ou_sd: float = 0.08
    ou_tau: float = 24.0
    eta_crcl_sd: float = 0.35
    eta_nonrenal_sd: float = 0.15
    eta_v1_sd: float = 0.20
    prop_err: float = 0.12
    add_err: float = 1.5
    t_df: float = 4.0
    dose_time_jitter_h: float = 0.25
    p_weight_ward: float = 0.6
    p_scr_prior: float = 0.67
    p_scr_prior_sick: float = 0.15
    # record-quality errors (all off by default; drawn from a separate RNG stream, so default data are unchanged)
    rec_dose_bias_h: float = 0.0       # charted dose time - true time, mean (h)
    rec_dose_sd_h: float = 0.0         # extra charted-time scatter (h), on top of dose_time_jitter_h
    p_dose_unrecorded: float = 0.0     # dose given but not charted
    p_dose_phantom: float = 0.0        # dose charted but not given
    dur_mult_sd: float = 0.0           # true infusion duration = charted x exp(N(0, sd))
    lev_time_sd_h: float = 0.0         # charted draw time - true draw time (h)
    p_load_unrecorded: float = 0.0     # unrecorded loading dose (20 mg/kg, cap 2500 mg) 1-4 h before the first dose
    # structural mismatch (off by default; separate RNG stream): per-patient log-normal Q and V2 around the population values,
    # while every fitted model keeps Q and V2 fixed
    q_sd: float = 0.0
    v2_sd: float = 0.0
    extra: dict = field(default_factory=dict)


def _ou(rng, n, h, sd, tau):
    a = math.exp(-1.0 / tau)
    e = rng.normal(0, sd * math.sqrt(1 - a * a), (n, h))
    x = np.zeros((n, h))
    x[:, 0] = rng.normal(0, sd, n)
    for t in range(1, h):
        x[:, t] = a * x[:, t - 1] + e[:, t]
    # smooth hour-to-hour roughness (Gaussian kernel, sd 4 h), then restore marginal sd
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    k /= k.sum()
    xs = np.stack([np.convolve(np.pad(r, 12, mode="edge"), k, mode="valid") for r in x])
    return xs * (sd / max(xs.std(), 1e-9))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _cockcroft_gault(age, wt, female, scr):
    return (140 - age) * wt * np.where(female > 0, 0.85, 1.0) / (72 * np.maximum(scr, 0.2))


def generate(n: int, seed: int = 0, cfg: SimConfig | None = None) -> dict:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed)
    hrs = np.arange(H, dtype=np.float64)

    # ---- patients -------------------------------------------------------------------------
    age = np.clip(rng.normal(62, 17, n), 18, 95)
    female = (rng.random(n) < 0.45).astype(float)
    wt = np.clip(np.exp(rng.normal(np.log(80), 0.25, n)), 38, 220)
    height = np.clip(np.where(female > 0, rng.normal(162, 7, n), rng.normal(176, 7, n)), 140, 205)
    icu = (rng.random(n) < 0.55).astype(float)
    sepsis = (rng.random(n) < 0.30 + 0.20 * icu).astype(float)
    chf = (rng.random(n) < 0.15).astype(float)
    dm = (rng.random(n) < 0.30).astype(float)

    # hidden kidney state
    crcl_typ = _cockcroft_gault(age, wt, female, 1.0)
    crcl_base = np.clip(crcl_typ * np.exp(rng.normal(-0.15, cfg.eta_crcl_sd, n) - 0.15 * dm), 8, 220)
    muscle = np.exp(rng.normal(0, 0.15, n))
    scr_base = np.clip(_cockcroft_gault(age, wt, female, 1.0) * muscle / crcl_base, 0.3, 8)

    cl_base = pk.pop_cl(crcl_base) * np.exp(rng.normal(0, cfg.eta_nonrenal_sd, n)) * np.where(chf > 0, 0.85, 1.0)
    v1 = pk.pop_v1(wt) * np.exp(rng.normal(0, cfg.eta_v1_sd, n))

    # ARC: young, septic, ICU -> early augmented clearance decaying over ~3 days
    arc = (age < 55) & (sepsis > 0) & (icu > 0) & (rng.random(n) < 0.5)
    arc_amp = np.where(arc, rng.uniform(0.25, 0.6, n), 0.0)
    log_arc = np.log1p(arc_amp[:, None] * np.exp(-hrs[None] / rng.uniform(48, 96, n)[:, None]))

    # AKI episodes with optional recovery
    p_aki = cfg.p_aki_base + 0.15 * sepsis + 0.08 * icu + 0.05 * chf + 0.04 * (age > 75)
    aki = rng.random(n) < p_aki
    onset = rng.uniform(6, 120, n)
    width = rng.uniform(4, 16, n)
    depth = rng.uniform(0.3, 0.85, n)
    recover = rng.random(n) < cfg.p_recover
    rec_start = onset + rng.uniform(24, 96, n)
    rec_width = rng.uniform(8, 24, n)
    drop = _sigmoid((hrs[None] - onset[:, None]) / width[:, None])
    back = np.where(recover[:, None], 0.8 * _sigmoid((hrs[None] - rec_start[:, None]) / rec_width[:, None]), 0.0)
    frac = 1 - depth[:, None] * drop * (1 - back)
    log_aki = np.where(aki[:, None], np.log(frac), 0.0)

    log_cl = np.log(cl_base)[:, None] + log_arc + log_aki + _ou(rng, n, H, cfg.ou_sd, cfg.ou_tau)
    cl = np.exp(log_cl)

    # ---- SCr kinetics (lags GFR) -----------------------------------------------------------
    crcl_t = crcl_base[:, None] * np.exp((log_cl - np.log(cl_base)[:, None]) / pk.POP["crcl_exp"])
    tbw = 0.6 * wt
    pre = 24  # simulate 24 h before the first dose
    scr = np.empty((n, H + pre))
    s = scr_base.copy()
    gen = scr_base * crcl_base * 0.06  # mg/dL * L/h at steady state
    for k in range(H + pre):
        c = crcl_t[:, max(k - pre, 0)] * 0.06
        s = s + (gen - c * s) / tbw
        scr[:, k] = s
    scr_hours = np.arange(-pre, H, dtype=np.float64)

    # ---- observed covariates ---------------------------------------------------------------
    scr_adm = scr[:, pre - 6] * np.exp(rng.normal(0, 0.04, n))
    prior_avail = rng.random(n) < cfg.p_scr_prior
    sick_prior = rng.random(n) < cfg.p_scr_prior_sick
    scr_prior = scr_base * np.exp(rng.normal(0, 0.08, n)) * np.where(sick_prior, rng.uniform(1.3, 2.2, n), 1.0)
    wt_avail = (icu > 0) | (rng.random(n) < cfg.p_weight_ward)
    ht_avail = wt_avail & (rng.random(n) < 0.7)
    wt_obs = wt * np.exp(rng.normal(0, 0.03, n))
    X = np.stack([age, female, wt_obs, height, icu, sepsis, chf, dm, scr_prior, scr_adm], 1)
    M = np.ones_like(X)
    M[:, 2] = wt_avail
    M[:, 3] = ht_avail
    M[:, 8] = prior_avail
    X = X * M

    # causal SCr measurements: admission (-6 h), then ~daily (ICU sometimes twice daily)
    scr_t = np.full((n, MAX_SCR), PAD_T)
    scr_v = np.zeros((n, MAX_SCR))
    for i in range(n):
        ts = [-6.0]
        t = rng.uniform(2, 10)
        while t < H and len(ts) < MAX_SCR:
            if rng.random() < 0.9:
                ts.append(t)
            t += 12 if (icu[i] and rng.random() < 0.3) else 24
            t += rng.normal(0, 1.5)
        ts = np.array(ts[:MAX_SCR])
        k = np.clip(np.rint(ts).astype(int) + pre, 0, H + pre - 1)
        scr_t[i, :len(ts)] = ts
        scr_v[i, :len(ts)] = scr[i, k] * np.exp(rng.normal(0, 0.04, len(ts)))

    # ---- clinician dosing + levels (round by round) ----------------------------------------
    wt_dose = np.where(wt_avail, wt_obs, 80.0)
    crcl_est = _cockcroft_gault(age, wt_dose, female, scr_adm)
    daily = np.clip(500 * pk.pop_cl(crcl_est), 500, 4500)
    interval = np.select([crcl_est > 90, crcl_est > 50, crcl_est > 25], [np.where(rng.random(n) < 0.5, 8, 12), 12, 24], 48).astype(float)
    dose = np.clip(np.round(daily * interval / 24 / 250) * 250, 500, 2000)
    load = np.where(rng.random(n) < 0.5, np.clip(np.round(25 * wt_dose / 250) * 250, 1000, 3000), 0.0)

    # regimen per course: list of [start_time, dose, interval]; holds encoded as gaps
    regimens = [[(0.0, load[i] if load[i] > 0 else dose[i], interval[i] if load[i] == 0 else min(interval[i], 12.0))] for i in range(n)]
    for i in range(n):
        if load[i] > 0:
            regimens[i].append((min(interval[i], 12.0), dose[i], interval[i]))
    end = np.full(n, float(H))
    lev_t = np.full((n, MAX_LEVELS), -1.0)
    lev_true = np.zeros((n, MAX_LEVELS))
    jitter = rng.normal(0, cfg.dose_time_jitter_h, (n, 200))
    r2 = np.random.default_rng(seed + 7919)          # record-error stream (independent of the main stream)
    rec_shift = r2.normal(cfg.rec_dose_bias_h, cfg.rec_dose_sd_h, (n, 200)) if cfg.rec_dose_sd_h or cfg.rec_dose_bias_h else np.zeros((n, 200))
    unrec = r2.random((n, 200)) < cfg.p_dose_unrecorded
    phantom = (r2.random((n, 200)) < cfg.p_dose_phantom) & ~unrec
    durm = np.exp(r2.normal(0, cfg.dur_mult_sd, (n, 200))) if cfg.dur_mult_sd else np.ones((n, 200))
    load = r2.random(n) < cfg.p_load_unrecorded
    load_dt = r2.uniform(1, 4, n)
    lev_shift = r2.normal(0, cfg.lev_time_sd_h, (n, MAX_LEVELS)) if cfg.lev_time_sd_h else np.zeros((n, MAX_LEVELS))

    def dose_list(i, true_times=True):
        out = []
        reg = regimens[i]
        for j, (st, mg, iv) in enumerate(reg):
            stop = reg[j + 1][0] if j + 1 < len(reg) else end[i]
            t = st
            while t < stop - 1e-6 and t < end[i]:
                if mg > 0:
                    out.append((t, max(1.0, mg / 1000.0), mg))
                t += iv if iv > 0 else 1e9
        if true_times:
            tr = [(t, d * durm[i, k % 200], mg) for k, (t, d, mg) in enumerate(out) if not phantom[i, k % 200]]
            if load[i] and out:
                tr.append((max(out[0][0] - load_dt[i], 0.0), 1.5, float(min(2500.0, np.round(20 * wt[i] / 250) * 250))))
            return sorted(tr)
        return [(max(t + jitter[i, k % 200] + rec_shift[i, k % 200], 0.0), d, mg) for k, (t, d, mg) in enumerate(out)
                if not unrec[i, k % 200]]

    def next_trough(i, after):
        times = [t for t, _, _ in dose_list(i) if t > after + 1]
        return (times[0] - rng.uniform(0, 1)) if times else after + 24

    # first level: trough before ~4th dose (70%), otherwise a random time
    first = np.empty(n)
    for i in range(n):
        if rng.random() < 0.7:
            times = [t for t, _, _ in dose_list(i)]
            first[i] = times[min(3, len(times) - 1)] - rng.uniform(0, 1) if len(times) > 1 else 24.0
        else:
            first[i] = rng.uniform(6, 48)
    lev_t[:, 0] = np.clip(first, 2, H - 1)
    active = np.ones(n, bool)
    t_cl = torch.tensor(cl, dtype=torch.float32)
    t_v1 = torch.tensor(v1, dtype=torch.float32)
    r3 = np.random.default_rng(seed + 104729)        # structural-mismatch stream (independent of the main stream)
    q_i = pk.POP["q"] * np.exp(r3.normal(0, cfg.q_sd, n)) if cfg.q_sd else None
    v2_i = pk.POP["v2"] * np.exp(r3.normal(0, cfg.v2_sd, n)) if cfg.v2_sd else None

    def sim_true(idx, rates, oi):
        if q_i is None and v2_i is None:
            return pk.simulate(t_cl[idx], t_v1[idx], rates, obs_idx=oi)[:, 0].numpy()
        out = np.empty(len(idx), np.float32)
        for j, i in enumerate(idx):
            out[j] = pk.simulate(t_cl[i:i + 1], t_v1[i:i + 1], rates[j:j + 1],
                                 q=float(q_i[i]) if q_i is not None else pk.POP["q"],
                                 v2=float(v2_i[i]) if v2_i is not None else pk.POP["v2"], obs_idx=oi[j:j + 1])[0, 0]
        return out
    for r in range(MAX_LEVELS):
        idx = np.where(active)[0]
        if len(idx) == 0:
            break
        rates = torch.tensor(np.stack([pk.infusion_rates(dose_list(i)) for i in idx]), dtype=torch.float32)
        oi = torch.tensor(pk.time_to_step(lev_t[idx, r]))[:, None]
        c = sim_true(idx, rates, oi)
        lev_true[idx, r] = c
        for j, i in enumerate(idx):
            lv, t = c[j], lev_t[i, r]
            abnormal = lv > 20 or lv < 10
            cont = r + 1 < MAX_LEVELS and rng.random() < (0.62 + 0.15 * abnormal)
            reg = regimens[i]
            _, mg, iv = reg[-1]
            if lv > 20:
                hold = 24.0 if lv > 30 else 12.0
                new_iv = iv * 2 if (lv > 30 and iv < 48) else iv
                new_mg = max(500.0, np.round(mg * 0.75 / 250) * 250)
                reg.append((t + 0.5, 0.0, 0.0))
                reg.append((t + hold, new_mg, new_iv))
            elif lv < 10:
                reg.append((t + 0.5, min(2500.0, np.round(mg * 1.25 / 250) * 250), iv))
            if cont:
                nt = t + (rng.uniform(20, 30) if abnormal else rng.uniform(40, 80))
                nt = next_trough(i, nt - 12) if rng.random() < 0.7 else nt
                if nt >= H - 1:
                    cont = False
                else:
                    lev_t[i, r + 1] = nt
            if not cont:
                active[i] = False
                end[i] = min(float(H), t + rng.uniform(0, 48))
                regimens[i] = [x for x in reg if x[0] < end[i]]

    # ---- observed levels: error model + censoring -------------------------------------------
    has = lev_t >= 0
    eps_p = rng.standard_t(cfg.t_df, lev_true.shape) * cfg.prop_err
    eps_a = rng.standard_t(cfg.t_df, lev_true.shape) * cfg.add_err
    lev_obs = np.maximum(lev_true * (1 + eps_p) + eps_a, 0.1)
    cens = has & (lev_obs < LLOQ)
    lev_obs = np.where(cens, LLOQ, lev_obs) * has

    rates_true = np.stack([pk.infusion_rates(dose_list(i)) for i in range(n)]).astype(np.float32)
    rates_rec = np.stack([pk.infusion_rates(dose_list(i, False)) for i in range(n)]).astype(np.float32)
    lev_t = np.where(has, np.clip(lev_t + lev_shift, 0.25, H - 1), lev_t)    # charted draw times (truth simulated at true times)
    lev_idx = np.where(has, pk.time_to_step(np.maximum(lev_t, 0)), -1)

    return dict(
        X=torch.tensor(X, dtype=torch.float32), M=torch.tensor(M, dtype=torch.float32),
        scr_t=torch.tensor(scr_t, dtype=torch.float32), scr_v=torch.tensor(scr_v, dtype=torch.float32),
        rates=torch.tensor(rates_rec), rates_true=torch.tensor(rates_true),
        lev_t=torch.tensor(lev_t, dtype=torch.float32), lev_idx=torch.tensor(lev_idx),
        lev_v=torch.tensor(lev_obs, dtype=torch.float32), lev_cens=torch.tensor(cens),
        lev_true=torch.tensor(lev_true * has, dtype=torch.float32),
        end=torch.tensor(end, dtype=torch.float32),
        cl_true=torch.tensor(cl, dtype=torch.float32), v1_true=torch.tensor(v1, dtype=torch.float32),
        aki=torch.tensor(aki), arc=torch.tensor(arc), crcl_base=torch.tensor(crcl_base, dtype=torch.float32),
        cov_names=COV_NAMES,
        # record-error ground truth (synthetic diagnostics only)
        rec_load=torch.tensor(load), rec_lev_shift=torch.tensor(lev_shift * has, dtype=torch.float32),
    )


def summary(d: dict) -> dict:
    n_lev = (d["lev_idx"] >= 0).sum(1).float()
    lv = d["lev_v"][d["lev_idx"] >= 0]
    return {
        "n": len(n_lev),
        "levels/course mean": round(n_lev.mean().item(), 2),
        "courses with >=2 levels": round((n_lev >= 2).float().mean().item(), 3),
        "level median": round(lv.median().item(), 1),
        "level IQR": [round(x, 1) for x in torch.quantile(lv, torch.tensor([.25, .75])).tolist()],
        "level >20 frac": round((lv > 20).float().mean().item(), 3),
        "level <10 frac": round((lv < 10).float().mean().item(), 3),
        "censored frac": round(d["lev_cens"][d["lev_idx"] >= 0].float().mean().item(), 3),
        "course length h median": round(d["end"].median().item(), 1),
        "AKI frac": round(d["aki"].float().mean().item(), 3),
        "ARC frac": round(d["arc"].float().mean().item(), 3),
        "CL median L/h": round(d["cl_true"].median().item(), 2),
        "doses/course mean": round((d["rates"].sum(1) * pk.DT / 1000).mean().item(), 1),
    }
