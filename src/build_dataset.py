"""Real-data builder: stage-A TSVs -> course tensors in the same format as the synthetic data.

Run locally by the data custodian (credentialed data never leaves the machine):

    python build_dataset.py <derived_dir> <out_dir> [--train_doses cf|strict] [--test_doses strict|cf]

Writes <out_dir>/real_{train,val,test}.pt and prints ONLY aggregate counts (cells 1-10 shown as "<11").

Cohort: adult; no level > 80 mg/L; no RRT from 7 d before to 3 d after the course; no ESRD
diagnosis ever. Train/val = courses with >= 1 level; test = courses with >= 2 levels. Patients (not
courses) are split 70/10/20 by a hash of the patient id, so no patient appears in two splits.
Doses: eMAR given-IV + de-duplicated ICU administrations, mg from the tiered resolution of stage B
(optionally + 48 h carry-forward); courses with any dose of unknown mg are excluded from that split.
Infusion duration: ICU end-start when charted (0.25-4 h), else 1 h per 1000 mg (min 1 h).
The course window is the first 14 days after the first dose (levels later than that are dropped).
"""
import argparse
import hashlib
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorepk import pk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("derived")
ap.add_argument("out")
ap.add_argument("--train_doses", choices=["cf", "strict"], default="cf")
ap.add_argument("--test_doses", choices=["cf", "strict"], default="strict")
ap.add_argument("--counts_json", default=None, help="write per-split course/patient counts (aggregate) to this JSON and do NOT write tensors")
a = ap.parse_args()
D = Path(a.derived)
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

GAP_H, LEVEL_TAIL_H, DEDUP_MIN = 72, 72, 60
MAX_SCR, MAX_LEVELS = 64, 12   # v3: 64 (v2 40) so late cut-offs keep recent creatinine
COV_NAMES = ["age", "female", "weight", "height", "icu", "scr_prior", "scr_adm",
             "scr_prior_n", "scr_prior_sd", "egfr_omr", "bmi_omr", "service_surgical",
             "dx_chf", "dx_diabetes", "dx_ckd", "dx_cirrhosis"]
# time-stamped prompt series (features_ts.tsv from extract_features.py) and their value transforms
TS_NAMES = ["bun", "albumin", "wbc", "lactate", "bicarb", "hgb", "crp", "cystatin_c", "urine_ml_6h", "map_4h",
            "nee_4h", "fluid_net_24h", "vent", "piptazo", "aminoglycoside", "loop_diuretic"]
TS_TF = {"bun": lambda v: np.log1p(max(v, 0)) / 4, "albumin": lambda v: v / 4, "wbc": lambda v: np.log1p(max(v, 0)) / 3,
         "lactate": lambda v: np.log1p(max(v, 0)), "bicarb": lambda v: v / 25, "hgb": lambda v: v / 10,
         "crp": lambda v: np.log1p(max(v, 0)) / 5, "cystatin_c": lambda v: np.log1p(max(v, 0)),
         "urine_ml_6h": lambda v: np.log1p(max(v, 0)) / 7, "map_4h": lambda v: v / 80,
         "nee_4h": lambda v: np.log1p(max(v, 0) * 10), "fluid_net_24h": lambda v: float(np.clip(v / 2000, -5, 5))}
MAX_TS = 512
TS_BIN_H = 6.0     # causal thinning: first event per series in each 6-h bin
GIVEN = "('Administered','Delayed Administered','Started','Delayed Started','Partial Administered')"

con = duckdb.connect()
for name in ["patients", "vanc_orders", "vanc_emar", "vanc_icu", "labs", "rrt", "esrd", "order_meds", "weights", "omr", "features_ts"]:
    f = D / f"{name}.tsv"
    if f.exists():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv('{f.as_posix()}', delim='\t', header=true, all_varchar=true)")
    else:
        print(f"note: {name}.tsv not found")
        if name in ("order_meds", "weights", "omr", "features_ts"):
            cols = {"order_meds": "rid VARCHAR, codes VARCHAR",
                    "weights": "pid VARCHAR, t VARCHAR, item VARCHAR, value VARCHAR, unit VARCHAR",
                    "omr": "pid VARCHAR, t VARCHAR, item VARCHAR, value VARCHAR",
                    "features_ts": "pid VARCHAR, t VARCHAR, feature VARCHAR, value VARCHAR"}[name]
            con.execute(f"CREATE TABLE {name} ({cols})")
        else:
            raise SystemExit(f"missing {f}")


def ts(c):
    return f"try_cast(regexp_replace({c}, '([+-]\\d\\d):(\\d\\d)$', '\\1\\2') AS TIMESTAMPTZ)"


# ---- doses: same logic as stage B (cohort_counts.py) -------------------------------------------
con.execute(f"""CREATE TABLE orders AS SELECT rid, pid, upper(coalesce(route,'')) AS route,
    {ts('valid_start')} AS vs, {ts('valid_end')} AS ve FROM vanc_orders""")
con.execute("""CREATE MACRO route_class(route, code) AS CASE
    WHEN route <> '' AND (route LIKE 'IV%' OR route IN ('PB','IVPB','IVS')) THEN 'IV'
    WHEN route <> '' THEN 'non-IV'
    WHEN upper(code) SIMILAR TO 'VANC.*(L|O|ORAL|ENE.*|LOCK.*|OPH.*)' OR lower(code) LIKE '%oral%' THEN 'non-IV (code)'
    WHEN upper(code) SIMILAR TO 'VANC.*(F|NS|D|IV|BAG|PB)' THEN 'IV (code)' ELSE 'unknown' END""")
con.execute(f"""CREATE TABLE emar_iv AS
SELECT e.pid, {ts('e.t')} AS t,
       CASE WHEN lower(e.dose_unit)='mg' THEN try_cast(e.dose_value AS DOUBLE)
            WHEN lower(e.dose_unit)='g' THEN try_cast(e.dose_value AS DOUBLE)*1000 END AS mg, e.rid
FROM vanc_emar e LEFT JOIN orders o ON o.rid = e.rid
WHERE e.method IN {GIVEN} AND route_class(coalesce(o.route,''), e.code) LIKE 'IV%' AND {ts('e.t')} IS NOT NULL""")
con.execute(f"""CREATE TABLE icu AS SELECT pid, {ts('t_start')} AS t, {ts('t_end')} AS t_end,
    CASE WHEN lower(dose_unit)='mg' THEN try_cast(dose_value AS DOUBLE)
         WHEN lower(dose_unit)='g' THEN try_cast(dose_value AS DOUBLE)*1000 END AS mg_charted FROM vanc_icu""")
con.execute("""CREATE TABLE oiv AS
SELECT *, CASE WHEN pm < 10 THEN pm * 1000 ELSE pm END AS premix_mg, CASE WHEN vial <> '' THEN vial || '+' || dil END AS vialkey
FROM (SELECT o.rid, o.pid, o.vs, o.ve, o.route, upper(coalesce(m.codes,'')) AS codes,
             try_cast(regexp_extract(upper(coalesce(m.codes,'')), 'VANC([0-9.]+)(F|NS|D)(\\||$)', 1) AS DOUBLE) AS pm,
             regexp_extract(upper(coalesce(m.codes,'')), '(VANC[0-9.]+I)(\\||$)', 1) AS vial,
             regexp_extract(upper(coalesce(m.codes,'')), '((NS|D5W|D5|SW|LR)[0-9]+)(\\||$)', 1) AS dil
      FROM orders o LEFT JOIN order_meds m ON m.rid = o.rid WHERE o.vs IS NOT NULL AND o.ve IS NOT NULL)
WHERE route_class(route, '') = 'IV' OR (route = '' AND (pm IS NOT NULL OR vial <> ''))""")
con.execute("CREATE TABLE ord_mg AS SELECT rid, mg, count(*) AS c FROM emar_iv WHERE mg > 0 AND coalesce(rid,'') <> '' GROUP BY ALL")
con.execute("CREATE TABLE ord_emar AS SELECT rid, sum(c) AS n, count(*) AS nd, min(mg) AS mn, max(mg) AS mx FROM ord_mg GROUP BY rid")
con.execute("""CREATE TABLE dil AS WITH x AS (SELECT o.vialkey, e.mg, count(*) AS n FROM emar_iv e JOIN oiv o ON o.rid = e.rid
           WHERE o.vialkey IS NOT NULL AND e.mg > 0 GROUP BY ALL)
SELECT vialkey, arg_max(mg, n) AS mg, max(n) / sum(n) AS purity, sum(n)::INT AS n FROM x GROUP BY vialkey""")
con.execute("""CREATE TABLE ev AS SELECT row_number() OVER () AS eid, * FROM (
  SELECT pid, t, NULL::TIMESTAMPTZ AS t_end, mg AS mg_true, rid AS own_rid, 'emar' AS src FROM emar_iv WHERE mg > 0
  UNION ALL SELECT pid, t, t_end, mg_charted, NULL, 'icu' FROM icu WHERE t IS NOT NULL)""")
con.execute("""CREATE TABLE cand AS
SELECT e.eid, o.rid, o.vs, e.t BETWEEN o.vs AND o.ve AS inside,
       CASE WHEN e.own_rid IS DISTINCT FROM o.rid THEN CASE WHEN oe.nd = 1 THEN oe.mn END
            ELSE CASE WHEN oe.n - 1 >= 1 AND oe.nd - CASE WHEN s.c = 1 THEN 1 ELSE 0 END = 1
                      THEN CASE WHEN s.c > 1 THEN e.mg_true WHEN oe.mn = e.mg_true THEN oe.mx ELSE oe.mn END END END AS mg_link,
       o.premix_mg, CASE WHEN d.purity >= 0.9 AND d.n >= 20 THEN d.mg END AS mg_dil
FROM ev e JOIN oiv o ON o.pid = e.pid AND e.t BETWEEN o.vs - INTERVAL 6 HOUR AND o.ve + INTERVAL 6 HOUR
LEFT JOIN ord_emar oe ON oe.rid = o.rid
LEFT JOIN ord_mg s ON s.rid = o.rid AND s.mg = e.mg_true AND e.own_rid = o.rid
LEFT JOIN dil d ON d.vialkey = o.vialkey""")
con.execute("""CREATE TABLE best AS SELECT * EXCLUDE (rk) FROM (
  SELECT *, coalesce(mg_link, premix_mg, mg_dil) AS pred,
         row_number() OVER (PARTITION BY eid ORDER BY inside DESC, (coalesce(mg_link, premix_mg, mg_dil) IS NOT NULL) DESC, vs DESC) AS rk
  FROM cand) WHERE rk = 1""")
con.execute("""CREATE TABLE mt AS SELECT e.eid, b.pred, coalesce(b.inside, false) AS inside,
  (SELECT count(DISTINCT coalesce(c.mg_link, c.premix_mg, c.mg_dil)) FROM cand c WHERE c.eid = e.eid AND c.inside) > 1 AS conflict
FROM ev e LEFT JOIN best b ON b.eid = e.eid""")
con.execute(f"""CREATE TABLE doses0 AS
SELECT pid, t, NULL::TIMESTAMPTZ AS t_end, mg, 'emar' AS src FROM emar_iv
UNION ALL
SELECT e.pid, e.t, e.t_end, coalesce(e.mg_true, CASE WHEN m.inside AND m.pred IS NOT NULL AND NOT m.conflict THEN m.pred END), 'icu'
FROM ev e JOIN mt m ON m.eid = e.eid
WHERE e.src = 'icu' AND NOT EXISTS (SELECT 1 FROM emar_iv x WHERE x.pid = e.pid AND abs(epoch(x.t) - epoch(e.t)) <= {DEDUP_MIN * 60})""")
con.execute("""CREATE TABLE doses AS
SELECT *, coalesce(mg, CASE WHEN epoch(t) - epoch(last_value(CASE WHEN mg IS NOT NULL THEN t END IGNORE NULLS) OVER w) <= 48 * 3600
                            THEN last_value(mg IGNORE NULLS) OVER w END) AS mg_cf
FROM doses0 WINDOW w AS (PARTITION BY pid ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)""")
con.execute(f"""CREATE TABLE doses_c AS
SELECT *, sum(new_course) OVER (PARTITION BY pid ORDER BY t ROWS UNBOUNDED PRECEDING) AS course
FROM (SELECT *, CASE WHEN lag(t) OVER (PARTITION BY pid ORDER BY t) IS NULL
                       OR epoch(t) - epoch(lag(t) OVER (PARTITION BY pid ORDER BY t)) > {GAP_H * 3600} THEN 1 ELSE 0 END AS new_course
      FROM doses)""")
con.execute("""CREATE TABLE courses0 AS SELECT pid, course, min(t) AS t0, max(t) AS t1 FROM doses_c GROUP BY ALL""")
# ICU at course start (causal): an ICU-charted vancomycin administration within 1 h of the first dose (raw ICU table, before
# de-duplication against eMAR). v2 used 'any ICU-charted dose during the course', which looks into the future.
con.execute("""CREATE TABLE courses AS SELECT c.*,
    (SELECT count(*) FROM icu i WHERE i.pid = c.pid AND i.t BETWEEN c.t0 - INTERVAL 1 HOUR AND c.t0 + INTERVAL 1 HOUR) AS n_icu
FROM courses0 c""")

# ---- levels, SCr, exclusions --------------------------------------------------------------------
con.execute(f"""CREATE TABLE vlev AS SELECT pid, {ts('t_collect')} AS t,
    coalesce(try_cast(value AS DOUBLE), try_cast(regexp_extract(value_str, '([0-9.]+)', 1) AS DOUBLE)) AS v,
    (value IS NULL OR value = '') AND value_str LIKE '%<%' AS censored,
    (value IS NULL OR value = '') AND try_cast(regexp_extract(value_str, '([0-9.]+)', 1) AS DOUBLE) IS NULL AS unparsable
FROM labs WHERE item = '51009'""")
con.execute(f"CREATE TABLE scr AS SELECT pid, {ts('t_collect')} AS t, try_cast(value AS DOUBLE) AS v FROM labs WHERE item = '50912' AND try_cast(value AS DOUBLE) > 0")
con.execute(f"""CREATE TABLE lev_c AS SELECT l.*, c.course FROM vlev l JOIN courses c
    ON c.pid = l.pid AND l.t > c.t0 AND l.t <= c.t1 + INTERVAL {LEVEL_TAIL_H} HOUR WHERE NOT l.unparsable""")
con.execute("""CREATE TABLE cf AS
SELECT c.*, year(c.t0) - try_cast(substr(p.birth_date,1,4) AS INT) AS age, (lower(p.gender) = 'female')::INT AS female,
  (SELECT count(*) FROM lev_c l WHERE l.pid=c.pid AND l.course=c.course AND epoch(l.t) - epoch(c.t0) < 336*3600) AS n_lev,
  (SELECT count(*) FROM lev_c l WHERE l.pid=c.pid AND l.course=c.course AND l.v > 80) AS n_gt80,
  EXISTS (SELECT 1 FROM rrt r WHERE r.pid=c.pid AND try_cast(regexp_replace(r.t, '([+-]\\d\\d):(\\d\\d)$', '\\1\\2') AS TIMESTAMPTZ)
          BETWEEN c.t0 - INTERVAL 7 DAY AND c.t1 + INTERVAL 3 DAY) AS rrt,
  EXISTS (SELECT 1 FROM esrd e WHERE e.pid=c.pid) AS esrd_ever
FROM courses c LEFT JOIN patients p ON p.pid = c.pid""")
con.execute("CREATE TABLE elig AS SELECT * FROM cf WHERE age >= 18 AND n_lev >= 1 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever")

# ---- covariates ---------------------------------------------------------------------------------
con.execute(f"""CREATE TABLE wts AS SELECT pid, {ts('t')} AS t,
    CASE WHEN item IN ('226512','224639') THEN try_cast(value AS DOUBLE)
         WHEN item = '226531' THEN try_cast(value AS DOUBLE) * 0.4536 END AS kg,
    CASE WHEN item = '226730' THEN try_cast(value AS DOUBLE)
         WHEN item = '226707' THEN try_cast(value AS DOUBLE) * 2.54 END AS cm
FROM weights
UNION ALL
SELECT pid, try_cast(t AS TIMESTAMP)::TIMESTAMPTZ AS t,
    CASE WHEN item = 'weight_lbs' THEN try_cast(value AS DOUBLE) * 0.4536 END AS kg,
    CASE WHEN item = 'height_in' THEN try_cast(value AS DOUBLE) * 2.54 END AS cm
FROM omr WHERE item IN ('weight_lbs', 'height_in')""")
con.execute("""CREATE TABLE cov AS
SELECT e.pid, e.course,
  coalesce((SELECT arg_max(w.kg, w.t) FROM wts w WHERE w.pid=e.pid AND w.kg BETWEEN 30 AND 300
                AND w.t BETWEEN e.t0 - INTERVAL 30 DAY AND e.t0 + INTERVAL 24 HOUR),
           (SELECT arg_max(w.kg, w.t) FROM wts w WHERE w.pid=e.pid AND w.kg BETWEEN 30 AND 300
                AND w.t BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0 + INTERVAL 24 HOUR)) AS weight,
  (SELECT arg_max(w.cm, w.t) FROM wts w WHERE w.pid=e.pid AND w.cm BETWEEN 120 AND 220
      AND w.t <= e.t0 + INTERVAL 24 HOUR) AS height,
  (SELECT median(s.v) FROM scr s WHERE s.pid=e.pid AND s.t BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0 - INTERVAL 7 DAY) AS scr_prior,
  coalesce((SELECT arg_max(s.v, s.t) FROM scr s WHERE s.pid=e.pid AND s.t BETWEEN e.t0 - INTERVAL 24 HOUR AND e.t0),
           (SELECT arg_min(s.v, s.t) FROM scr s WHERE s.pid=e.pid AND s.t > e.t0 AND s.t <= e.t0 + INTERVAL 6 HOUR)) AS scr_adm,
  (SELECT count(*) FROM scr s WHERE s.pid=e.pid AND s.t BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0 - INTERVAL 7 DAY) AS scr_prior_n,
  (SELECT stddev_samp(s.v) FROM scr s WHERE s.pid=e.pid AND s.t BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0 - INTERVAL 7 DAY) AS scr_prior_sd,
  (SELECT arg_max(try_cast(o.value AS DOUBLE), try_cast(o.t AS TIMESTAMP)) FROM omr o WHERE o.pid=e.pid AND o.item='egfr'
      AND try_cast(o.t AS TIMESTAMP)::TIMESTAMPTZ BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0) AS egfr_omr,
  (SELECT arg_max(try_cast(o.value AS DOUBLE), try_cast(o.t AS TIMESTAMP)) FROM omr o WHERE o.pid=e.pid AND o.item='bmi'
      AND try_cast(o.t AS TIMESTAMP)::TIMESTAMPTZ BETWEEN e.t0 - INTERVAL 365 DAY AND e.t0) AS bmi_omr,
  (SELECT arg_max(try_cast(f.value AS DOUBLE), try_cast(f.t AS TIMESTAMPTZ)) FROM features_ts f WHERE f.pid=e.pid
      AND f.feature='service_surgical' AND try_cast(f.t AS TIMESTAMPTZ) <= e.t0 + INTERVAL 1 HOUR) AS service_surgical,
  coalesce((SELECT max(1) FROM features_ts f WHERE f.pid=e.pid AND f.feature='dx_chf' AND try_cast(f.t AS TIMESTAMPTZ) < e.t0), 0) AS dx_chf,
  coalesce((SELECT max(1) FROM features_ts f WHERE f.pid=e.pid AND f.feature='dx_diabetes' AND try_cast(f.t AS TIMESTAMPTZ) < e.t0), 0) AS dx_diabetes,
  coalesce((SELECT max(1) FROM features_ts f WHERE f.pid=e.pid AND f.feature='dx_ckd' AND try_cast(f.t AS TIMESTAMPTZ) < e.t0), 0) AS dx_ckd,
  coalesce((SELECT max(1) FROM features_ts f WHERE f.pid=e.pid AND f.feature='dx_cirrhosis' AND try_cast(f.t AS TIMESTAMPTZ) < e.t0), 0) AS dx_cirrhosis
FROM elig e""")

el = con.execute("""SELECT e.pid, e.course, epoch(e.t0) AS t0, e.age, e.female, (e.n_icu > 0)::INT AS icu, e.n_lev,
       c.weight, c.height, c.scr_prior, c.scr_adm, c.scr_prior_n, c.scr_prior_sd, c.egfr_omr, c.bmi_omr, c.service_surgical,
       c.dx_chf, c.dx_diabetes, c.dx_ckd, c.dx_cirrhosis
FROM elig e JOIN cov c USING (pid, course) ORDER BY e.pid, e.course""").fetchall()
fz = con.execute("""SELECT e.pid, e.course, epoch(try_cast(f.t AS TIMESTAMPTZ)) AS t, f.feature, try_cast(f.value AS DOUBLE) AS v
FROM elig e JOIN features_ts f ON f.pid = e.pid
WHERE f.feature IN ('bun','albumin','wbc','lactate','bicarb','hgb','crp','cystatin_c','urine_ml_6h','map_4h','nee_4h','fluid_net_24h','vent','piptazo','aminoglycoside','loop_diuretic')
  AND try_cast(f.t AS TIMESTAMPTZ) BETWEEN e.t0 - INTERVAL 48 HOUR AND e.t0 + INTERVAL 336 HOUR
ORDER BY e.pid, e.course, 3""").fetchall()
dz = con.execute("""SELECT d.pid, d.course, epoch(d.t) AS t, epoch(d.t_end) AS te, d.mg, d.mg_cf
FROM doses_c d JOIN elig e USING (pid, course) ORDER BY d.pid, d.course, d.t""").fetchall()
lz = con.execute("""SELECT l.pid, l.course, epoch(l.t) AS t, l.v, l.censored
FROM lev_c l JOIN elig e USING (pid, course) ORDER BY l.pid, l.course, l.t""").fetchall()
sz = con.execute("""SELECT e.pid, e.course, epoch(s.t) AS t, s.v FROM elig e JOIN scr s ON s.pid = e.pid
WHERE s.t BETWEEN e.t0 - INTERVAL 48 HOUR AND e.t0 + INTERVAL 336 HOUR ORDER BY e.pid, e.course, s.t""").fetchall()


def group(rows):
    g = {}
    for r in rows:
        g.setdefault((r[0], r[1]), []).append(r[2:])
    return g


DZ, LZ, SZ, FZ = group(dz), group(lz), group(sz), group(fz)
TS_ID = {n: i for i, n in enumerate(TS_NAMES)}


def split_of(pid):
    h = int(hashlib.sha1(str(pid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < 0.7 else ("val" if h < 0.8 else "test")


KEPT_PIDS = []          # patients of kept courses (only used for --counts_json; never written per patient)
N_TS_EVENTS = [0, 0]    # [events after binning, events dropped by the MAX_TS cap] (aggregate diagnostic)


def build(rows, dose_mode, min_levels):
    X, Mk, ST, SV, R, LT, LI, LV, LC, END, LF, kept = [], [], [], [], [], [], [], [], [], [], [], 0
    TT, TTY, TV = [], [], []
    drop = {"unknown_mg": 0, "too_few_levels": 0}
    for (pid, course, t0, age, female, icu, n_lev, wt, ht, scr_p, scr_a, scr_n, scr_sd, egfr, bmi, surg,
         dchf, ddm, dckd, dcir) in rows:
        doses = []
        unknown = False
        for (t, te, mg, mg_cf) in DZ[(pid, course)]:
            h = (t - t0) / 3600
            if h >= pk.HOURS:
                break
            m = mg if dose_mode == "strict" else mg_cf
            if m is None:
                unknown = True
                break
            dur = (te - t) / 3600 if te else None
            dur = min(max(dur, 0.25), 4.0) if dur and dur > 0 else max(1.0, m / 1000.0)
            doses.append((h, dur, m))
        if unknown:
            drop["unknown_mg"] += 1
            continue
        levs = [((t - t0) / 3600, v, c) for (t, v, c) in LZ.get((pid, course), []) if 0 < (t - t0) / 3600 < pk.HOURS - 0.5]
        levs = levs[:MAX_LEVELS]
        if len(levs) < min_levels:
            drop["too_few_levels"] += 1
            continue
        scr = [((t - t0) / 3600, v) for (t, v) in SZ.get((pid, course), [])][:MAX_SCR]
        x = [age, female, wt, ht, icu, scr_p, scr_a, scr_n, scr_sd, egfr, bmi, surg, dchf, ddm, dckd, dcir]
        X.append([0.0 if v is None else float(v) for v in x])
        Mk.append([0.0 if v is None else 1.0 for v in x])
        st = np.full(MAX_SCR, -999.0)
        sv = np.zeros(MAX_SCR)
        for j, (t, v) in enumerate(scr):
            st[j], sv[j] = t, v
        ST.append(st)
        SV.append(sv)
        R.append(pk.infusion_rates(doses).astype(np.float32))
        ev = [((tt - t0) / 3600, f, v) for (tt, f, v) in FZ.get((pid, course), []) if v is not None]
        seen, ev2 = set(), []                      # causal thinning: first event per (series, 6-h bin), events in time order
        for e_ in ev:
            key = (e_[1], int((e_[0] + 48) // TS_BIN_H))
            if key not in seen:
                seen.add(key)
                ev2.append(e_)
        N_TS_EVENTS[0] += len(ev2)
        N_TS_EVENTS[1] += max(0, len(ev2) - MAX_TS)
        ev = ev2[:MAX_TS]                          # earliest events kept: truncation only ever drops LATER events
        tt_ = np.full(MAX_TS, -999.0)
        ty_ = np.full(MAX_TS, -1, np.int64)
        tv_ = np.zeros(MAX_TS)
        for j, (hh, f, v) in enumerate(ev):
            tt_[j], ty_[j], tv_[j] = hh, TS_ID[f], TS_TF.get(f, float)(v)
        TT.append(tt_)
        TTY.append(ty_)
        TV.append(tv_)
        lt = np.full(MAX_LEVELS, -1.0)
        lv = np.zeros(MAX_LEVELS)
        lc = np.zeros(MAX_LEVELS, bool)
        lf = np.zeros(MAX_LEVELS, bool)   # drawn during an infusion or < 30 min after its end
        for j, (t, v, c) in enumerate(levs):
            lt[j], lv[j], lc[j] = t, (4.0 if (c and v is None) else v), bool(c)
            lf[j] = any(s <= t <= s + du + 0.5 for (s, du, _) in doses)
        LT.append(lt)
        LV.append(lv)
        LC.append(lc)
        LF.append(lf)
        END.append(min(float(pk.HOURS), max(levs[-1][0] + 1, doses[-1][0] + 12 if doses else 0)))
        kept += 1
        KEPT_PIDS.append(pid)
    lt = np.array(LT)
    lidx = np.where(lt >= 0, pk.time_to_step(np.maximum(lt, 0)), -1)
    d = dict(X=torch.tensor(np.array(X), dtype=torch.float32), M=torch.tensor(np.array(Mk), dtype=torch.float32),
             scr_t=torch.tensor(np.array(ST), dtype=torch.float32), scr_v=torch.tensor(np.array(SV), dtype=torch.float32),
             rates=torch.tensor(np.array(R)), lev_t=torch.tensor(lt, dtype=torch.float32), lev_idx=torch.tensor(lidx),
             lev_v=torch.tensor(np.array(LV), dtype=torch.float32), lev_cens=torch.tensor(np.array(LC)), lev_inf=torch.tensor(np.array(LF)),
             end=torch.tensor(np.array(END), dtype=torch.float32), cov_names=COV_NAMES,
             ts_t=torch.tensor(np.array(TT), dtype=torch.float32), ts_type=torch.tensor(np.array(TTY)),
             ts_v=torch.tensor(np.array(TV), dtype=torch.float32), ts_names=TS_NAMES)
    # patient grouping for cluster bootstrap: integer index of the patient within this split (raw ids are never stored)
    pid_index = {}
    d["grp"] = torch.tensor([pid_index.setdefault(q, len(pid_index)) for q in KEPT_PIDS], dtype=torch.long)
    return d, kept, drop


def sup(v):
    return "<11" if isinstance(v, int) and 0 < v < 11 else str(v)


print("# Score-PK real-data build (aggregate only; cells 1-10 suppressed)")
print(f"eligible courses (adult, >=1 level, no >80, no RRT, no ESRD): {sup(len(el))}")
COUNTS = {"eligible_courses": len(el), "eligible_patients": len({r[0] for r in el})}
for split, mode, min_lev in (("train", a.train_doses, 1), ("val", a.train_doses, 1), ("test", a.test_doses, 2)):
    rows = [r for r in el if split_of(r[0]) == split]
    KEPT_PIDS.clear()
    N_TS_EVENTS[:] = [0, 0]
    d, kept, drop = build(rows, mode, min_lev)
    if a.counts_json:
        COUNTS[split] = dict(courses=kept, patients=len(set(KEPT_PIDS)), dropped_unknown_mg=drop["unknown_mg"],
                             dropped_too_few_levels=drop["too_few_levels"], levels=int((d["lev_idx"] >= 0).sum()) if kept else 0)
    else:
        torch.save(d, OUT / f"real_{split}.pt")
    nl = (d["lev_idx"] >= 0).sum(1).float() if kept else torch.zeros(1)
    miss = (1 - d["M"].mean(0)).tolist() if kept else []
    print(f"\n## {split}: doses={mode}, min levels={min_lev}")
    print(f"  courses kept {sup(kept)} | dropped unknown mg {sup(drop['unknown_mg'])} | dropped <{min_lev} levels {sup(drop['too_few_levels'])}"
          f" | patients kept {sup(len(set(KEPT_PIDS)))} (in split before filters {sup(len({r[0] for r in rows}))})")
    if kept >= 11:
        lv = d["lev_v"][d["lev_idx"] >= 0]
        print(f"  levels/course mean {nl.mean():.2f} | level median {lv.median():.1f} | censored frac {d['lev_cens'][d['lev_idx'] >= 0].float().mean():.3f}"
              f" | drawn during/<30 min after infusion frac {d['lev_inf'][d['lev_idx'] >= 0].float().mean():.3f}")
        print("  covariate missing fraction: " + ", ".join(f"{n} {m:.2f}" for n, m in zip(COV_NAMES, miss)))
        print(f"  SCr values per course mean {(d['scr_t'] > -900).sum(1).float().mean():.1f} | doses/course mean {(d['rates'].sum(1) * pk.DT / 1000).mean():.1f} g")
        ty = d["ts_type"]
        print(f"  time-series tokens per course mean {(ty >= 0).sum(1).float().mean():.1f} | events beyond the {MAX_TS} cap "
              f"{N_TS_EVENTS[1] / max(N_TS_EVENTS[0], 1):.3f} of binned events | ICU at start {float(d['X'][:, COV_NAMES.index('icu')].mean()):.3f}")
        print("  courses with >=1 value: " + ", ".join(f"{n} {float((ty == i).any(1).float().mean()):.2f}" for i, n in enumerate(TS_NAMES)))
if a.counts_json:
    import json as _json
    Path(a.counts_json).write_text(_json.dumps(COUNTS, indent=1))
    print(f"\ncounts written to {a.counts_json} (tensors not modified)")
else:
    print(f"\nwritten to {OUT}")
