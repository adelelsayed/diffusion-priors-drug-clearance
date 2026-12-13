"""Stage A2: weight/height (ICU chartevents) and ED vancomycin dispenses.

Adds weights.tsv and vanc_ed.tsv to OUT_DIR. Run locally only.

    python -I cohort_extract2.py <fhir_dir> <out_dir>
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

# 226512 admission weight kg, 226531 admission weight lbs, 224639 daily weight kg,
# 226730 height cm, 226707 height inch
ITEMS = ("226512", "226531", "224639", "226730", "226707")
RE_LINE = re.compile(r'^[^\n]*"code":\s*"(?:' + "|".join(ITEMS) + r')"[^\n]*$', re.M)
BLOCK = 64 * 1024 * 1024


def ref_id(obj, key):
    return (obj.get(key) or {}).get("reference", "").split("/")[-1]


def scan_blocks(path):
    """Yield matching lines from a gzip NDJSON file, scanning large decompressed blocks."""
    t0 = time.time()
    done = 0
    tail = ""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        while True:
            chunk = f.read(BLOCK)
            if not chunk:
                break
            buf = tail + chunk
            cut = buf.rfind("\n")
            tail = buf[cut + 1:]
            buf = buf[:cut]
            for m in RE_LINE.finditer(buf):
                yield m.group(0)
            done += len(chunk)
            if done // BLOCK % 40 == 0:
                print(f"  {path.name}: {done / 1e9:.0f} GB text scanned, {time.time() - t0:.0f}s", flush=True)
        for m in RE_LINE.finditer(tail):
            yield m.group(0)
    print(f"  {path.name}: done, {done / 1e9:.1f} GB text, {time.time() - t0:.0f}s", flush=True)


print("Chartevents (weight / height)")
n = 0
with open(OUT / "weights.tsv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo, delimiter="\t", lineterminator="\n")
    w.writerow(["pid", "t", "item", "value", "unit"])
    for line in scan_blocks(FHIR / "MimicObservationChartevents.ndjson.gz"):
        r = json.loads(line)
        code = r["code"]["coding"][0].get("code")
        if code not in ITEMS:
            continue
        vq = r.get("valueQuantity") or {}
        w.writerow([ref_id(r, "subject"), r.get("effectiveDateTime"), code, vq.get("value"), vq.get("unit") or ""])
        n += 1
print(f"  weight/height rows: {n:,}")

print("MedicationDispenseED (vancomycin)")
n = 0
with open(OUT / "vanc_ed.tsv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo, delimiter="\t", lineterminator="\n")
    w.writerow(["pid", "enc", "t", "name"])
    with gzip.open(FHIR / "MimicMedicationDispenseED.ndjson.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if "vanc" not in line.lower():
                continue
            r = json.loads(line)
            mcc = r.get("medicationCodeableConcept") or {}
            name = mcc.get("text") or ""
            if "vanc" not in name.lower():
                continue
            w.writerow([ref_id(r, "subject"), ref_id(r, "context"), r.get("whenHandedOver"), name])
            n += 1
print(f"  ED vancomycin dispenses: {n:,}")
print("MedicationRequest -> medication component codes (vancomycin orders)")
meds = {}
for name in ("MimicMedication", "MimicMedicationMix"):
    with gzip.open(FHIR / f"{name}.ndjson.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            codes = [i.get("value", "") for i in r.get("identifier", [])
                     if "formulary" in i.get("system", "") or "medication-mix" in i.get("system", "")]
            ings = [((g.get("itemReference") or {}).get("reference", "")).split("/")[-1]
                    for g in r.get("ingredient", [])]
            meds[r["id"]] = (codes, [x for x in ings if x])


def resolve(mid, depth=0):
    if mid not in meds or depth > 3:
        return []
    codes, ings = meds[mid]
    out = list(codes)
    for x in ings:
        out += resolve(x, depth + 1)
    return out


RE_MEDREF = re.compile(r'"Medication/([0-9a-f-]{36})"')
n = 0
with open(OUT / "order_meds.tsv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo, delimiter="\t", lineterminator="\n")
    w.writerow(["rid", "codes"])
    with gzip.open(FHIR / "MimicMedicationRequest.ndjson.gz", "rt", encoding="utf-8") as f:
        for line in f:
            m = RE_MEDREF.search(line)
            if not m:
                continue
            codes = resolve(m.group(1))
            if not any("vanc" in c.lower() for c in codes):
                continue
            rid = json.loads(line)["id"]
            w.writerow([rid, "|".join(c for c in codes if "--" not in c)])
            n += 1
print(f"  vancomycin orders with component codes: {n:,}")
print("Done.")
