"""Stage A: extract vancomycin-course building blocks from MIMIC-IV-FHIR NDJSON.

Writes small TSV tables to OUT_DIR. Run locally; the output is credentialed
derived data and stays on the data custodian's machine.

    python -I cohort_extract.py <fhir_dir> <out_dir>
"""
import csv
import gzip
import json
import re
import sys
import time
from pathlib import Path

FHIR = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

VANC_LAB = "51009"
SCR_LAB = "50912"
ICU_VANC = "225798"
ICU_RRT = {"225802", "225803", "225805", "225809", "225441", "225436"}
HOSP_RRT_PREFIX = ("3995", "5498", "5A1D")
ESRD_DX = {"N186", "5856", "Z992", "V4511"}

RE_LAB = re.compile(r'"code":\s*"(51009|50912)"')
RE_ENC = re.compile(r'"Encounter/([0-9a-f-]{36})"')
RE_MEDREF = re.compile(r'"Medication/([0-9a-f-]{36})"')


def lines(name):
    path = FHIR / f"{name}.ndjson.gz"
    t0 = time.time()
    n = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            n += 1
            if n % 5_000_000 == 0:
                print(f"  {name}: {n:,} lines, {time.time() - t0:.0f}s", flush=True)
            yield line
    print(f"  {name}: done, {n:,} lines, {time.time() - t0:.0f}s", flush=True)


def ref_id(obj, key):
    return (obj.get(key) or {}).get("reference", "").split("/")[-1]


def codings(cc):
    return (cc or {}).get("coding", []) or []


def is_vanc_text(s):
    return "vanc" in s.lower()


class Table:
    def __init__(self, name, cols):
        self.f = open(OUT / f"{name}.tsv", "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f, delimiter="\t", lineterminator="\n")
        self.w.writerow(cols)
        self.n = 0

    def add(self, *row):
        self.w.writerow(["" if v is None else v for v in row])
        self.n += 1

    def close(self):
        self.f.close()
        return self.n


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- patients
print("Patients")
t = Table("patients", ["pid", "gender", "birth_date"])
for line in lines("MimicPatient"):
    r = json.loads(line)
    t.add(r["id"], r.get("gender"), r.get("birthDate"))
t.close()

# ---------------------------------------------------------------- medications (vanc ids)
print("Medication")
vanc_med = set()
for line in lines("MimicMedication"):
    if is_vanc_text(line):
        vanc_med.add(json.loads(line)["id"])
for name in ("MimicMedicationMix",):
    try:
        for line in lines(name):
            if is_vanc_text(line):
                vanc_med.add(json.loads(line)["id"])
    except FileNotFoundError:
        pass

# ---------------------------------------------------------------- medication requests
print("MedicationRequest")
t = Table("vanc_orders", ["rid", "pid", "enc", "authored", "valid_start", "valid_end",
                          "status", "route", "dose_value", "dose_unit", "freq", "med_code"])
for line in lines("MimicMedicationRequest"):
    m = RE_MEDREF.search(line)
    if not ((m and m.group(1) in vanc_med) or is_vanc_text(line)):
        continue
    r = json.loads(line)
    mref = ref_id(r, "medicationReference")
    mcc = codings(r.get("medicationCodeableConcept"))
    if not (mref in vanc_med or any(is_vanc_text(str(c.get("code", "")) + str(c.get("display", ""))) for c in mcc)):
        continue
    di = (r.get("dosageInstruction") or [{}])[0]
    route = ",".join(c.get("code", "") for c in codings(di.get("route")))
    dq = ((di.get("doseAndRate") or [{}])[0]).get("doseQuantity") or {}
    freq = ",".join(c.get("code", "") for c in codings((di.get("timing") or {}).get("code")))
    vp = (r.get("dispenseRequest") or {}).get("validityPeriod") or {}
    t.add(r["id"], ref_id(r, "subject"), ref_id(r, "encounter"), r.get("authoredOn"),
          vp.get("start"), vp.get("end"), r.get("status"), route,
          dq.get("value"), dq.get("unit"), freq, mcc[0].get("code") if mcc else "MedRef")
t.close()

# ---------------------------------------------------------------- eMAR
print("MedicationAdministration (eMAR)")
emar_enc = set()
t = Table("vanc_emar", ["pid", "enc", "t", "method", "status", "code", "dose_value",
                        "dose_unit", "rid"])
for line in lines("MimicMedicationAdministration"):
    m = RE_ENC.search(line)
    if m:
        emar_enc.add(m.group(1))
    if not is_vanc_text(line):
        continue
    r = json.loads(line)
    cc = codings(r.get("medicationCodeableConcept"))
    if not any(is_vanc_text(str(c.get("code", "")) + str(c.get("display", ""))) for c in cc):
        continue
    d = r.get("dosage") or {}
    meth = ",".join(c.get("code", "") for c in codings(d.get("method")))
    dose = d.get("dose") or {}
    t.add(ref_id(r, "subject"), ref_id(r, "context"),
          r.get("effectiveDateTime") or (r.get("effectivePeriod") or {}).get("start"),
          meth, r.get("status"), cc[0].get("code"), dose.get("value"), dose.get("unit"),
          ref_id(r, "request"))
t.close()
t = Table("emar_encounters", ["enc"])
for e in emar_enc:
    t.add(e)
t.close()

# ---------------------------------------------------------------- ICU administrations
print("MedicationAdministrationICU")
t = Table("vanc_icu", ["pid", "enc", "t_start", "t_end", "method", "dose_value", "dose_unit"])
for line in lines("MimicMedicationAdministrationICU"):
    if ICU_VANC not in line:
        continue
    r = json.loads(line)
    if not any(c.get("code") == ICU_VANC for c in codings(r.get("medicationCodeableConcept"))):
        continue
    d = r.get("dosage") or {}
    dose = d.get("dose") or {}
    ep = r.get("effectivePeriod") or {}
    t.add(ref_id(r, "subject"), ref_id(r, "context"),
          r.get("effectiveDateTime") or ep.get("start"), ep.get("end"),
          ",".join(c.get("code", "") for c in codings(d.get("method"))),
          dose.get("value"), dose.get("unit"))
t.close()

# ---------------------------------------------------------------- labs
print("ObservationLabevents (vanc + creatinine)")
t = Table("labs", ["pid", "enc", "item", "t_collect", "t_issued", "value", "unit", "value_str"])
for line in lines("MimicObservationLabevents"):
    m = RE_LAB.search(line)
    if not m:
        continue
    r = json.loads(line)
    code = next((c.get("code") for c in codings(r.get("code")) if c.get("code") in (VANC_LAB, SCR_LAB)), None)
    if code is None:
        continue
    vq = r.get("valueQuantity") or {}
    t.add(ref_id(r, "subject"), ref_id(r, "encounter"), code, r.get("effectiveDateTime"),
          r.get("issued"), vq.get("value"), vq.get("unit"), r.get("valueString"))
t.close()

# ---------------------------------------------------------------- RRT
print("Procedures (RRT)")
t = Table("rrt", ["pid", "t", "source", "code"])
for line in lines("MimicProcedureICU"):
    r = json.loads(line)
    for c in codings(r.get("code")):
        if c.get("code") in ICU_RRT:
            ep = r.get("performedPeriod") or {}
            t.add(ref_id(r, "subject"), r.get("performedDateTime") or ep.get("start"), "icu", c.get("code"))
for line in lines("MimicProcedure"):
    if not any(p in line for p in HOSP_RRT_PREFIX):
        continue
    r = json.loads(line)
    for c in codings(r.get("code")):
        code = str(c.get("code", ""))
        if code.startswith(HOSP_RRT_PREFIX):
            ep = r.get("performedPeriod") or {}
            t.add(ref_id(r, "subject"), r.get("performedDateTime") or ep.get("start"), "hosp", code)
t.close()

print("Conditions (ESRD / dialysis dependence)")
t = Table("esrd", ["pid", "enc", "code"])
for line in lines("MimicCondition"):
    if not any(k in line for k in ESRD_DX) and "N18.6" not in line and "Z99.2" not in line:
        continue
    r = json.loads(line)
    for c in codings(r.get("code")):
        code = str(c.get("code", "")).replace(".", "")
        if code in ESRD_DX:
            t.add(ref_id(r, "subject"), ref_id(r, "encounter"), code)
t.close()

print(f"Done. Tables in {OUT}")
