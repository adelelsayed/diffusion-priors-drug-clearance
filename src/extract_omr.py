"""Stage A3: outpatient measurements (omr) -> omr.tsv keyed by FHIR patient id.

MIMIC-IV-FHIR v2.1 is built from MIMIC-IV v2.2, so dates share the same shift. The FHIR Patient
identifier carries the MIMIC subject_id. Run locally only:

    python -I extract_omr.py <fhir_dir> <omr.csv.gz> <out_dir>

Keeps weight (lbs), height (inches), BMI and eGFR rows; chartdate is a date, stored as noon.
Prints only counts.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

FHIR, OMR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

sid2pid = {}
with gzip.open(FHIR / "MimicPatient.ndjson.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        for ident in r.get("identifier", []):
            if ident.get("system", "").endswith("/identifier/patient"):
                sid2pid[ident["value"]] = r["id"]
print(f"patients mapped: {len(sid2pid):,}")


def kind(name):
    n = name.lower()
    if n.startswith("weight"):
        return "weight_lbs"
    if n.startswith("height"):
        return "height_in"
    if n.startswith("bmi"):
        return "bmi"
    if n.startswith("egfr"):
        return "egfr"
    return None


counts = {}
unmapped = 0
with gzip.open(OMR, "rt", encoding="utf-8", newline="") as f, \
        open(OUT / "omr.tsv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo, delimiter="\t", lineterminator="\n")
    w.writerow(["pid", "t", "item", "value"])
    for row in csv.DictReader(f):
        k = kind(row["result_name"])
        if k is None:
            continue
        pid = sid2pid.get(row["subject_id"])
        if pid is None:
            unmapped += 1
            continue
        try:
            v = float(row["result_value"])
        except ValueError:
            continue
        w.writerow([pid, f"{row['chartdate']}T12:00:00", k, v])
        counts[k] = counts.get(k, 0) + 1
print("omr rows kept:", {k: f"{v:,}" for k, v in counts.items()}, f"| rows for unmapped subjects: {unmapped:,}")
print("Done.")
