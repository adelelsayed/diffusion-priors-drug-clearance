"""Stage A4: time-stamped prompt features from the raw MIMIC-IV v2.2 CSVs (no leakage by construction).

    python -I extract_features.py <mimiciv_dir> <fhir_dir> <out_dir>
<mimiciv_dir> holds hosp/ and icu/ (MIMIC-IV v2.2 CSVs). <fhir_dir> is needed only to map subject_id to the
FHIR patient id used by the cohort tables. Prints counts only.

Timeline: MIMIC-IV-FHIR stores MIMIC's naive (date-shifted) wall times localised to America/New_York
(verified on the open demo: 3,155/3,156 lab times identical, DST offsets identical), so raw times are
localised the same way here.

Output <out_dir>/features_ts.tsv: pid, t (ISO with offset), feature, value. The cohort builder only lets a
course see events with t <= the forecast cut-off; diagnoses carry t = discharge time of the admission they
were coded in, so only earlier admissions can ever be visible at a course's start.

Features (investigator-approved 2026-11-09; F22 acute ICD codes excluded by design):
  labs: bun, albumin, wbc, lactate, bicarb, hgb, crp, cystatin_c
  icu:  urine_ml_6h (sum per 6 h bin), map_4h (mean per 4 h), nee_4h (max norepinephrine-equivalent mcg/kg/min
        per 4 h), fluid_net_24h (inputs - outputs per 24 h, mL), vent (invasive ventilation on, per 4 h)
  meds (eMAR, given): piptazo, aminoglycoside, loop_diuretic
  context: service_surgical (1/0 at each service change)
  history: dx_chf, dx_diabetes, dx_ckd, dx_cirrhosis (one event per prior admission, at its discharge time)
"""
import gzip
import json
import sys
from pathlib import Path

import duckdb

RAW, FHIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

sid2pid = {}
with gzip.open(FHIR / "MimicPatient.ndjson.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        for ident in r.get("identifier", []):
            if ident.get("system", "").endswith("/identifier/patient"):
                sid2pid[ident["value"]] = r["id"]
print(f"patients mapped: {len(sid2pid):,}")

con = duckdb.connect()
con.execute("SET TimeZone='America/New_York'")
con.execute("CREATE TABLE pmap (subject_id BIGINT, pid VARCHAR)")
con.executemany("INSERT INTO pmap VALUES (?, ?)", [(int(k), v) for k, v in sid2pid.items()])


def csv(rel):
    return f"read_csv('{(RAW / rel).as_posix()}', header=true, all_varchar=true)"


def T(col):  # naive wall time -> timestamptz in New York (matches FHIR offsets)
    return f"(try_cast({col} AS TIMESTAMP) AT TIME ZONE 'America/New_York')"


parts = []
LABS = {"51006": "bun", "50862": "albumin", "51301": "wbc", "50813": "lactate", "50882": "bicarb",
        "51222": "hgb", "50889": "crp", "51106": "cystatin_c"}
lab_in = ",".join(f"'{k}'" for k in LABS)
case = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in LABS.items())
parts.append(f"""SELECT subject_id, {T('charttime')} AS t, CASE itemid {case} END AS feature, try_cast(valuenum AS DOUBLE) AS value
                 FROM {csv('hosp/labevents.csv.gz')} WHERE itemid IN ({lab_in}) AND valuenum IS NOT NULL AND valuenum <> ''""")

URINE = "226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489"
parts.append(f"""SELECT subject_id, time_bucket(INTERVAL 6 HOUR, {T('charttime')}) + INTERVAL 6 HOUR AS t, 'urine_ml_6h' AS feature,
                        sum(CASE WHEN itemid = '227488' THEN -try_cast(value AS DOUBLE) ELSE try_cast(value AS DOUBLE) END) AS value
                 FROM {csv('icu/outputevents.csv.gz')} WHERE itemid IN ({",".join(f"'{x}'" for x in URINE.split(','))}) GROUP BY ALL""")
parts.append(f"""SELECT subject_id, time_bucket(INTERVAL 4 HOUR, {T('charttime')}) + INTERVAL 4 HOUR AS t, 'map_4h' AS feature,
                        avg(try_cast(valuenum AS DOUBLE)) AS value
                 FROM {csv('icu/chartevents.csv.gz')} WHERE itemid IN ('220052','220181','225312')
                   AND try_cast(valuenum AS DOUBLE) BETWEEN 20 AND 200 GROUP BY ALL""")
# norepinephrine-equivalent (mcg/kg/min): NE x1, epinephrine x1, phenylephrine x0.1, dopamine x0.01, vasopressin (U/min) x2.5
parts.append(f"""SELECT subject_id, time_bucket(INTERVAL 4 HOUR, {T('starttime')}) + INTERVAL 4 HOUR AS t, 'nee_4h' AS feature,
                        max(try_cast(rate AS DOUBLE) * CASE itemid WHEN '221906' THEN 1 WHEN '221289' THEN 1 WHEN '221749' THEN 0.1
                                                       WHEN '221662' THEN 0.01 WHEN '222315' THEN 2.5 END) AS value
                 FROM {csv('icu/inputevents.csv.gz')} WHERE itemid IN ('221906','221289','221749','221662','222315')
                   AND rate IS NOT NULL AND rate <> '' GROUP BY ALL""")
parts.append(f"""SELECT subject_id, t, 'fluid_net_24h' AS feature, sum(v) AS value FROM (
                   SELECT subject_id, time_bucket(INTERVAL 24 HOUR, {T('starttime')}) + INTERVAL 24 HOUR AS t, try_cast(amount AS DOUBLE) AS v
                   FROM {csv('icu/inputevents.csv.gz')} WHERE lower(amountuom) = 'ml'
                   UNION ALL
                   SELECT subject_id, time_bucket(INTERVAL 24 HOUR, {T('charttime')}) + INTERVAL 24 HOUR, -try_cast(value AS DOUBLE)
                   FROM {csv('icu/outputevents.csv.gz')}) GROUP BY ALL""")
parts.append(f"""SELECT subject_id, b + INTERVAL 4 HOUR AS t, 'vent' AS feature, 1.0 AS value FROM (
                   SELECT subject_id, unnest(generate_series(time_bucket(INTERVAL 4 HOUR, {T('starttime')}),
                                                             time_bucket(INTERVAL 4 HOUR, {T('endtime')}), INTERVAL 4 HOUR)) AS b
                   FROM {csv('icu/procedureevents.csv.gz')} WHERE itemid IN ('225792') AND endtime IS NOT NULL) GROUP BY ALL""")
GIVEN = "('Administered','Delayed Administered','Started','Delayed Started','Partial Administered')"
parts.append(f"""SELECT subject_id, {T('charttime')} AS t,
                        CASE WHEN lower(medication) LIKE '%piperacillin%' THEN 'piptazo'
                             WHEN regexp_matches(lower(medication), 'gentamicin|tobramycin|amikacin') THEN 'aminoglycoside'
                             ELSE 'loop_diuretic' END AS feature, 1.0 AS value
                 FROM {csv('hosp/emar.csv.gz')} WHERE event_txt IN {GIVEN}
                   AND regexp_matches(lower(medication), 'piperacillin|gentamicin|tobramycin|amikacin|furosemide|bumetanide|torsemide')""")
SURG = "('SURG','CSURG','NSURG','TSURG','VSURG','ORTHO','PSURG','TRAUM','GU','ENT','DENT','EYE','PLASTIC','CMED_SURG')"
parts.append(f"""SELECT subject_id, {T('transfertime')} AS t, 'service_surgical' AS feature,
                        CASE WHEN curr_service IN {SURG} THEN 1.0 ELSE 0.0 END AS value FROM {csv('hosp/services.csv.gz')}""")
DX = {"dx_chf": "^(I50|428)", "dx_diabetes": "^(E0[89]|E1[0-3]|250)", "dx_ckd": "^(N18|585)",
      "dx_cirrhosis": "^(K703|K717|K74|5712|5715|5716)"}
for name, rx in DX.items():
    parts.append(f"""SELECT d.subject_id, {T('a.dischtime')} AS t, '{name}' AS feature, 1.0 AS value
                     FROM {csv('hosp/diagnoses_icd.csv.gz')} d JOIN {csv('hosp/admissions.csv.gz')} a USING (hadm_id)
                     WHERE regexp_matches(d.icd_code, '{rx}') GROUP BY ALL""")

con.execute("CREATE TABLE feat AS " + " UNION ALL ".join(f"({p})" for p in parts))
n = con.execute(f"""COPY (SELECT m.pid, strftime(f.t AT TIME ZONE 'UTC', '%Y-%m-%dT%H:%M:%S') || '+00:00' AS t, f.feature, f.value
                  FROM feat f JOIN pmap m ON m.subject_id = try_cast(f.subject_id AS BIGINT)
                  WHERE f.t IS NOT NULL AND f.value IS NOT NULL ORDER BY 1, 2)
                  TO '{(OUT / 'features_ts.tsv').as_posix()}' (HEADER, DELIMITER '\t')""").fetchone()
for feat, cnt, pts in con.execute("""SELECT feature, count(*)::INT, count(DISTINCT subject_id)::INT FROM feat
                                     WHERE t IS NOT NULL AND value IS NOT NULL GROUP BY 1 ORDER BY 1""").fetchall():
    print(f"  {feat:18s} events {cnt:>10,}  patients {pts if pts >= 11 or pts == 0 else '<11':>8}")
print("Done.")
