"""Score-PK dosing explorer: a small local FastAPI app (research prototype for the paper; not a medical device).

    python -m uvicorn app.server:app --port 8765            (run from <REPO>; synthetic-trained models)
    set SCOREPK_APP_MODELS=app\\models_real.json  first to add the MIMIC-trained models (investigator only)
Open http://127.0.0.1:8765
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import engine as E

app = FastAPI(title="Score-PK dosing explorer", version="0.1")
STATIC = Path(__file__).parent / "static"


class Dose(BaseModel):
    start: float
    dur: float = 1.5
    mg: float


class Patient(BaseModel):
    pid: str = "custom"
    cov_set: str = "synthetic"
    cov: dict
    scr: list[list[float]] = []
    doses: list[Dose] = []
    levels: list[list[float]] = []
    end: float = 336
    true_cl: list[float] | None = None
    true_v1: float | None = None


class ForecastReq(BaseModel):
    model: str
    patient: Patient
    now: float
    regimen: list[Dose] = []              # future doses (start >= now); past doses come from the patient record
    target_lo: float = 400
    target_hi: float = 600
    n_windows: int = 3
    n_curves: int = Field(200, ge=32, le=1000)


class PlanReq(BaseModel):
    model: str
    patient: Patient
    now: float
    mode: str = "fixed"                   # fixed | variable | continuous
    params: dict = {}
    target_lo: float = 400
    target_hi: float = 600
    n_windows: int = 3
    n_curves: int = Field(200, ge=32, le=1000)


def _pd(p: Patient):
    d = p.model_dump()
    d["doses"] = [x for x in d["doses"]]
    return d


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/models")
def models():
    return [dict(id=s["id"], name=s["name"], cov=s.get("cov", "synthetic")) for s in E.model_specs()]


@app.get("/api/examples")
def examples(cov: str = "synthetic"):
    return E.example_list() if cov == "synthetic" else []


@app.get("/api/example/{pid}")
def example(pid: str):
    if not pid.startswith("syn"):
        raise HTTPException(404)
    return E.example_patient(pid)


@app.get("/api/blank")
def blank(cov: str = "synthetic"):
    return E.blank_patient(cov)


def _check(model_id, p: Patient):
    spec = next((s for s in E.model_specs() if s["id"] == model_id), None)
    if spec is None:
        raise HTTPException(404, "unknown model")
    if spec.get("cov", "synthetic") != p.cov_set:
        raise HTTPException(400, f"this model expects a '{spec.get('cov', 'synthetic')}' patient (covariate set)")


@app.post("/api/forecast")
def forecast(r: ForecastReq):
    _check(r.model, r.patient)
    t0 = time.time()
    p = _pd(r.patient)
    post = E.posterior(r.model, p, r.now, n=r.n_curves)
    future = [x.model_dump() for x in r.regimen if x.start >= r.now]
    doses = post["past"] + future
    out = E.summarise(post, doses, r.now, r.target_lo, r.target_hi, r.n_windows, p.get("true_cl"), p.get("true_v1"))
    out.update(regimen=future, past=post["past"], seconds=round(time.time() - t0, 2))
    return out


@app.post("/api/plan")
def plan(r: PlanReq):
    _check(r.model, r.patient)
    t0 = time.time()
    p = _pd(r.patient)
    post = E.posterior(r.model, p, r.now, n=r.n_curves)
    reg, info = E.plan(post, r.now, r.mode, r.params, r.target_lo, r.target_hi, r.n_windows)
    out = E.summarise(post, post["past"] + reg, r.now, r.target_lo, r.target_hi, r.n_windows, p.get("true_cl"), p.get("true_v1"))
    out.update(regimen=reg, past=post["past"], plan=info, seconds=round(time.time() - t0, 2))
    return out
