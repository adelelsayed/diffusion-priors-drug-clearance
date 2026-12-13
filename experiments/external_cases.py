"""External (non-MIMIC) sanity check of the real-data-trained models on published vancomycin courses.

THE DATA CUSTODIAN RUNS THIS (it loads MIMIC-trained weights). Inputs: external_cases/cases.json (public cases only).
Outputs (predictions for the public cases only; no MIMIC data): external_cases/results/results.json and summary.md

For every case and every measured level k, each model forecasts level k from information strictly before its draw time:
  physics priors (B0 PopPK, FM, SDE, SDE2): E-step on levels < k -> posterior curves -> concentration at t_k under the doses
  actually given -> + level error model -> predictive samples;
  black box M4: event-history transformer -> 19 quantiles -> samples.
Scores: median, 80% interval, absolute error, APE, CRPS, 80% coverage. k = 0 is the a-priori forecast (no level yet).
Decision point (after the first level): posterior CL/V1, predicted AUC24 for the next 3 days under the clinicians' ACTUAL
regimen, and the planner's raw (unconstrained) fixed q12h and continuous suggestions, for clinical review.

    python experiments/external_cases.py [--seeds 0] [--n_curves 300]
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
sys.path.insert(0, str(ROOT))
from scorepk import em, metrics as mt, model as M, pk  # noqa: E402
from app import engine as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cases", default=str(ROOT / "external_cases/cases.json"))
ap.add_argument("--runs", default="<DATA_DIR>/runs_v3")
ap.add_argument("--seeds", default="0")
ap.add_argument("--n_curves", type=int, default=300)
ap.add_argument("--out", default=str(ROOT / "external_cases/results"))
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--models", default="B0,FM,SDE,SDE2,M4", help="subset, e.g. B0 for a dry run without real-data files")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in a.seeds.split(",")]

# ------------------------------------------------------------------ models
specs = [dict(id="B0", kind="b0", cov="real")]
for s in SEEDS:
    specs += [dict(id=f"FM_s{s}", kind="run", dir=f"{a.runs}/real_main_s{s}", cov="real"),
              dict(id=f"SDE_s{s}", kind="run", dir=f"{a.runs}/real_sde_s{s}", cov="real"),
              dict(id=f"SDE2_s{s}", kind="run", dir=f"{a.runs}/real_sde2_s{s}", cov="real")]
KEEP = set(a.models.split(','))
specs = [sp for sp in specs if sp['id'].split('_')[0] in KEEP]
for sp in specs:
    E._MODELS[sp["id"]] = E.LoadedModel(sp)
_orig_specs = E.model_specs
E.model_specs = lambda: _orig_specs() + specs            # let engine.get_model find them

# M4 black box (copied architecture from experiments/run_blackbox.py)
QS = torch.tensor([0.025, 0.05] + [0.1 * i for i in range(1, 10)] + [0.95, 0.975, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85]).sort().values
NQ, MAXEV = len(QS), 96


class BlackBox(nn.Module):
    def __init__(self, n_cov, d=64):
        super().__init__()
        self.register_buffer("cm", torch.zeros(n_cov))
        self.register_buffer("cs", torch.ones(n_cov))
        self.cov = nn.Sequential(nn.Linear(2 * n_cov, d), nn.SiLU(), nn.Linear(d, d))
        self.tok = nn.Sequential(nn.Linear(6 + 16, d), nn.SiLU(), nn.Linear(d, d))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True), 2)
        self.n_phys = 0
        self.head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, NQ))

    def forward(self, X, Mk, ev, evm):
        hc = self.cov(torch.cat([(X - self.cm) / self.cs * Mk, Mk], -1))
        f = torch.arange(8, dtype=torch.float32)
        te = ev[..., 3:4] * torch.exp(f)[None, None] / 10
        tok = self.tok(torch.cat([ev, torch.sin(te), torch.cos(te)], -1)) + hc[:, None]
        h = self.tr(tok, src_key_padding_mask=~evm)
        h = (h * evm[..., None]).sum(1) / evm.sum(1, keepdim=True).clamp(min=1)
        raw = self.head(torch.cat([h, hc], -1))
        q0 = raw[:, :1]
        return torch.cat([q0, q0 + torch.cumsum(F.softplus(raw[:, 1:]) + 1e-3, -1)], -1) * 10.0


M4 = {}
for s in (SEEDS if 'M4' in a.models.split(',') else []):
    p = Path(f"{a.runs}/real_m4_s{s}/model.pt")
    if p.exists():
        net = BlackBox(len(E.REAL_COV))
        net.load_state_dict(torch.load(p))
        net.eval()
        M4[f"M4_s{s}"] = net


def m4_quantiles(net, case_p, t_k, k):
    Ev = []
    for d in case_p["doses"]:
        if d["start"] < t_k:
            Ev.append((0, d["start"] - t_k, d["mg"] / 1000.0, d["dur"]))
    for j in range(k):
        t, v = case_p["levels"][j]
        Ev.append((1, t - t_k, v / 20.0, float(v < em.LLOQ)))
    for t, v in case_p["scr"]:
        if t <= t_k:
            Ev.append((2, t - t_k, math.log(max(v, 0.1)), 0.0))
    Ev = sorted(Ev, key=lambda e: e[1])[-MAXEV:]
    arr = np.zeros((1, MAXEV, 6), np.float32)
    msk = np.zeros((1, MAXEV), bool)
    for j, (ty, dt, v, x) in enumerate(Ev):
        arr[0, j, ty], arr[0, j, 3], arr[0, j, 4], arr[0, j, 5], msk[0, j] = 1, dt / 100.0, v, x, True
    X = torch.zeros(1, len(E.REAL_COV))
    Mk = torch.zeros(1, len(E.REAL_COV))
    for i, n in enumerate(E.REAL_COV):
        v = case_p["cov"].get(n)
        if v is not None:
            X[0, i], Mk[0, i] = float(v), 1.0
    with torch.no_grad():
        return net(X, Mk, torch.tensor(arr), torch.tensor(msk))[0]


def q_samples(q, S=2000):
    u = torch.rand(S)
    idx = torch.searchsorted(QS, u).clamp(1, NQ - 1)
    x = q[idx - 1] + (u - QS[idx - 1]) / (QS[idx] - QS[idx - 1]) * (q[idx] - q[idx - 1])
    return x.clamp(min=0.1)


# ------------------------------------------------------------------ cases -> app patient format
def to_patient(c):
    scr = sorted([[float(t), float(v)] for t, v in c["scr"]])
    adm = min(scr, key=lambda tv: abs(tv[0]))[1] if scr else None
    dx = c.get("dx") or {}
    cov = dict(age=c.get("age"), female=c.get("female"), weight=c.get("weight"), height=c.get("height"), icu=c.get("icu"),
               scr_prior=c.get("scr_prior"), scr_adm=adm, scr_prior_n=None, scr_prior_sd=None, egfr_omr=None,
               bmi_omr=(c["weight"] / (c["height"] / 100) ** 2) if c.get("weight") and c.get("height") else None,
               service_surgical=dx.get("surgical"), dx_chf=dx.get("chf"), dx_diabetes=dx.get("diabetes"), dx_ckd=dx.get("ckd"),
               dx_cirrhosis=dx.get("cirrhosis"))
    doses = [dict(start=float(s), dur=float(d), mg=float(m)) for s, d, m in c["doses"] if float(s) < E.HOURS]
    levels = [[float(t), float(v)] for t, v, *_ in sorted(c["levels"]) if 0 < float(t) < E.HOURS]
    return dict(pid=c["id"], cov_set="real", cov=cov, scr=scr, doses=doses, levels=levels, end=E.HOURS)


cases = json.loads(Path(a.cases).read_text())
res = dict(models=[s["id"] for s in specs] + list(M4), cases=[], started=time.strftime("%Y-%m-%d %H:%M"))
t0 = time.time()
for c in cases:
    p = to_patient(c)
    rec = dict(id=c["id"], n_levels=len(p["levels"]), forecasts=[], decision=None)
    for k, (t_k, y) in enumerate(p["levels"]):
        row = dict(k=k, t=t_k, observed=y, models={})
        for sp in specs:
            post = E.posterior(sp["id"], p, t_k - 0.01, n=a.n_curves)
            past = [d for d in p["doses"] if d["start"] < t_k]
            r = E.rates_from_doses(past)[None].expand(len(post["v1"]), -1).contiguous()
            oi = torch.full((len(post["v1"]), 1), max(int(t_k / E.DT) - 1, 0), dtype=torch.long)
            conc = pk.simulate(post["cl"], post["v1"], r, obs_idx=oi)[:, 0]
            smp = E.get_model(sp["id"]).err.sample(conc.repeat(7))
            row["models"][sp["id"]] = smp
        for mid, net in M4.items():
            row["models"][mid] = q_samples(m4_quantiles(net, p, t_k, k))
        for mid, smp in list(row["models"].items()):
            q = torch.quantile(smp, torch.tensor([0.1, 0.5, 0.9]))
            crps = float(mt.crps_samples(smp[None], torch.tensor([y]))[0])
            row["models"][mid] = dict(q10=round(float(q[0]), 2), q50=round(float(q[1]), 2), q90=round(float(q[2]), 2),
                                      abs_err=round(abs(float(q[1]) - y), 2), ape=round(100 * abs(float(q[1]) - y) / max(y, 0.1), 1),
                                      crps=round(crps, 3), covered80=bool(q[0] <= y <= q[2]))
        rec["forecasts"].append(row)
    # decision point: right after the first level
    nwin = int(max(0, min(3, (E.HOURS - (p["levels"][0][0] + 0.5)) // 24))) if p["levels"] else 0
    if nwin >= 1:
        now = p["levels"][0][0] + 0.5
        actual_future = [d for d in p["doses"] if d["start"] >= now]
        dec = dict(now=now, actual_future_regimen=actual_future, models={})
        for sp in specs:
            post = E.posterior(sp["id"], p, now, n=a.n_curves)
            sm = E.summarise(post, post["past"] + actual_future, now, 400, 600, nwin)
            plans = {}
            for mode, prm in (("fixed_q12h", dict(interval=12, dur=1.5, auto_loading=False)), ("continuous", dict(fix_loading=False))):
                reg, info = E.plan(post, now, "fixed" if mode.startswith("fixed") else "continuous", prm, 400, 600, nwin)
                s2 = E.summarise(post, post["past"] + reg, now, 400, 600, nwin)
                plans[mode] = dict(info=info, regimen=reg, windows=s2["windows"])
            t24 = min(int(now) + 24, E.HOURS - 1)
            dec["models"][sp["id"]] = dict(cl_q_at_now_plus_24=[sm["cl_q"][j][t24] for j in range(3)], v1_q=sm["v1_q"],
                                           actual_regimen_windows=sm["windows"], plans=plans)
        rec["decision"] = dec
    res["cases"].append(rec)
    print(f"{c['id']}: {len(p['levels'])} levels done ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ summary
L = ["# External cases: forecast accuracy of real-data-trained models (non-MIMIC published courses)", "",
     f"{len(res['cases'])} cases; every level forecast from information before its draw time.", "",
     "| model | part | n | median APE % | mean abs err (mg/L) | mean CRPS | 80% coverage |", "|---|---|---|---|---|---|---|"]
summ = {}
for mid in res["models"]:
    for part, sel in (("a priori (k=0)", lambda k: k == 0), ("after >=1 level", lambda k: k > 0)):
        rows = [f["models"][mid] for cc in res["cases"] for f in cc["forecasts"] if sel(f["k"]) and mid in f["models"]]
        if not rows:
            continue
        s = dict(n=len(rows), ape_med=float(np.median([r["ape"] for r in rows])), mae=float(np.mean([r["abs_err"] for r in rows])),
                 crps=float(np.mean([r["crps"] for r in rows])), cov80=float(np.mean([r["covered80"] for r in rows])))
        summ[f"{mid}|{part}"] = s
        L.append(f"| {mid} | {part} | {s['n']} | {s['ape_med']:.1f} | {s['mae']:.2f} | {s['crps']:.3f} | {s['cov80']:.2f} |")
res["summary"] = summ
(out / "results.json").write_text(json.dumps(res, indent=1))
(out / "summary.md").write_text("\n".join(L))
print("\n".join(L))
