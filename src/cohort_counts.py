"""Stage B: aggregate cohort counts from the stage-A tables.

Prints ONLY aggregate counts and quantiles. Any count between 1 and 10 is
shown as "<11". The printed report (also written to counts.txt) is the only
thing meant to leave the data custodian's machine.

    python -I cohort_counts.py <out_dir>
"""
import sys
from pathlib import Path

import duckdb

OUT = Path(sys.argv[1])
GAP_H = 72          # dose gap that starts a new course
LEVEL_TAIL_H = 72   # a level belongs to a course up to this long after the last dose
DEDUP_MIN = 60      # ICU and eMAR records this close are treated as the same dose

con = duckdb.connect()
for name in ["patients", "vanc_orders", "vanc_emar", "emar_encounters", "vanc_icu",
             "labs", "rrt", "esrd"]:
    con.execute(f"""CREATE VIEW {name} AS SELECT * FROM read_csv('{(OUT / (name + '.tsv')).as_posix()}',
                    delim='\t', header=true, all_varchar=true)""")

report = []


def sup(v):
    if v is None:
        return "NA"
    if isinstance(v, (int,)) and 0 < v < 11:
        return "<11"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def out(line=""):
    print(line)
    report.append(line)


def q(sql):
    return con.execute(sql).fetchall()


def table(title, sql, min_cell=True):
    out(f"\n## {title}")
    rows = q(sql)
    for r in rows:
        out("  " + " | ".join(sup(v) if (min_cell or not isinstance(v, int)) else str(v) for v in r))


TS = "try_cast(regexp_replace({c}, '([+-]\\d\\d):(\\d\\d)$', '\\1\\2') AS TIMESTAMPTZ)"


def ts(c):
    return TS.format(c=c)


GIVEN = "('Administered','Delayed Administered','Started','Delayed Started','Partial Administered')"

con.execute(f"""
CREATE TABLE orders AS
SELECT rid, pid, upper(coalesce(route,'')) AS route,
       {ts('valid_start')} AS vs, {ts('valid_end')} AS ve,
       try_cast(dose_value AS DOUBLE) AS dose, lower(coalesce(dose_unit,'')) AS unit, freq
FROM vanc_orders""")

con.execute("""
CREATE MACRO route_class(route, code) AS
  CASE
    WHEN route <> '' AND (route LIKE 'IV%' OR route IN ('PB','IVPB','IVS')) THEN 'IV'
    WHEN route <> '' THEN 'non-IV'
    WHEN upper(code) SIMILAR TO 'VANC.*(L|O|ORAL|ENE.*|LOCK.*|OPH.*)' OR lower(code) LIKE '%oral%' THEN 'non-IV (code)'
    WHEN upper(code) SIMILAR TO 'VANC.*(F|NS|D|IV|BAG|PB)' THEN 'IV (code)'
    ELSE 'unknown'
  END""")

con.execute(f"""
CREATE TABLE emar AS
SELECT e.pid, e.enc, e.rid, {ts('e.t')} AS t, e.method, e.code,
       try_cast(e.dose_value AS DOUBLE) AS dose_value, lower(coalesce(e.dose_unit,'')) AS unit,
       o.route AS order_route, route_class(coalesce(o.route,''), e.code) AS rclass
FROM vanc_emar e LEFT JOIN orders o ON o.rid = e.rid""")

out("# Score-PK cohort counts (aggregate only; cells 1-10 suppressed)")

table("eMAR vancomycin records: method x route class",
      "SELECT coalesce(method,'(none)'), rclass, count(*)::INT FROM emar GROUP BY ALL ORDER BY 3 DESC")
table("eMAR vancomycin order routes (all records)",
      "SELECT coalesce(order_route,'(no linked order)'), count(*)::INT FROM emar GROUP BY ALL ORDER BY 2 DESC LIMIT 25")
table("eMAR vancomycin top codes (route class)",
      "SELECT code, rclass, count(*)::INT FROM emar GROUP BY ALL ORDER BY 3 DESC LIMIT 30")
table("eMAR given-IV dose units",
      f"SELECT unit, count(*)::INT FROM emar WHERE method IN {GIVEN} AND rclass LIKE 'IV%' GROUP BY ALL ORDER BY 2 DESC")

con.execute(f"""
CREATE TABLE emar_iv AS
SELECT pid, enc, t,
       CASE WHEN unit='mg' THEN dose_value WHEN unit='g' THEN dose_value*1000 END AS mg,
       method, rid
FROM emar WHERE method IN {GIVEN} AND rclass LIKE 'IV%' AND t IS NOT NULL""")

# ICU administrations, dose from the active IV order where unambiguous
con.execute(f"""
CREATE TABLE icu AS
SELECT pid, enc, {ts('t_start')} AS t, {ts('t_end')} AS t_end,
       CASE WHEN lower(dose_unit)='mg' THEN try_cast(dose_value AS DOUBLE)
            WHEN lower(dose_unit)='g' THEN try_cast(dose_value AS DOUBLE)*1000 END AS mg_charted
FROM vanc_icu""")
table("ICU administrations with an eMAR IV dose within 60 min (duplicates)",
      f"""SELECT count(*)::INT FROM icu i WHERE i.t IS NOT NULL AND EXISTS (SELECT 1 FROM emar_iv e WHERE e.pid=i.pid
          AND abs(epoch(e.t) - epoch(i.t)) <= {DEDUP_MIN * 60})""")

# ---- Dose amount from orders. The order's doseQuantity is NOT the drug dose (for mixes it is the
# diluent volume), so the mg comes from, in priority order:
#   linked  : other eMAR administrations of the same order, if they all agree (leave-one-out for eMAR)
#   premix  : strength encoded in a premix formulary code (VANC1F = 1000, VANC750F = 750, VANC1500NS = 1500)
#   lookup  : vial+diluent combination (e.g. VANC500I+NS500) -> most common charted mg, if >= 90% pure
# Every tier is scored on eMAR doses, where the charted mg is the truth.
if (OUT / "order_meds.tsv").exists():
    con.execute(f"""CREATE TABLE om AS SELECT rid, codes FROM read_csv('{(OUT / 'order_meds.tsv').as_posix()}',
                    delim='\t', header=true, all_varchar=true)""")
else:
    con.execute("CREATE TABLE om (rid VARCHAR, codes VARCHAR)")
con.execute("""
CREATE TABLE oiv0 AS
SELECT o.rid, o.pid, o.vs, o.ve, o.route, upper(coalesce(m.codes, '')) AS codes
FROM orders o LEFT JOIN om m ON m.rid = o.rid WHERE o.vs IS NOT NULL AND o.ve IS NOT NULL""")
con.execute("""
CREATE TABLE oiv AS
SELECT *, CASE WHEN pm < 10 THEN pm * 1000 ELSE pm END AS premix_mg,
       CASE WHEN vial <> '' THEN vial || '+' || dil END AS vialkey
FROM (SELECT *, try_cast(regexp_extract(codes, 'VANC([0-9.]+)(F|NS|D)(\\||$)', 1) AS DOUBLE) AS pm,
             regexp_extract(codes, '(VANC[0-9.]+I)(\\||$)', 1) AS vial,
             regexp_extract(codes, '((NS|D5W|D5|SW|LR)[0-9]+)(\\||$)', 1) AS dil
      FROM oiv0)
WHERE route_class(route, '') = 'IV' OR (route = '' AND (pm IS NOT NULL OR vial <> ''))""")
table("IV vancomycin orders by dose source available: premix code | vial+diluent | neither",
      """SELECT count(*) FILTER (WHERE premix_mg IS NOT NULL)::INT,
                count(*) FILTER (WHERE premix_mg IS NULL AND vialkey IS NOT NULL)::INT,
                count(*) FILTER (WHERE premix_mg IS NULL AND vialkey IS NULL)::INT FROM oiv""")
con.execute("""
CREATE TABLE ord_mg AS SELECT rid, mg, count(*) AS c FROM emar_iv
WHERE mg > 0 AND coalesce(rid, '') <> '' GROUP BY ALL""")
con.execute("""
CREATE TABLE ord_emar AS SELECT rid, sum(c) AS n, count(*) AS nd, min(mg) AS mn, max(mg) AS mx
FROM ord_mg GROUP BY rid""")
con.execute("""
CREATE TABLE dil AS
WITH x AS (SELECT o.vialkey, e.mg, count(*) AS n FROM emar_iv e JOIN oiv o ON o.rid = e.rid
           WHERE o.vialkey IS NOT NULL AND e.mg > 0 GROUP BY ALL)
SELECT vialkey, arg_max(mg, n) AS mg, max(n) / sum(n) AS purity, sum(n)::INT AS n FROM x GROUP BY vialkey""")
table("Vial+diluent -> charted mg lookup (top 15 by n): key | mg | purity | n",
      "SELECT vialkey, mg, purity, n FROM dil ORDER BY n DESC LIMIT 15")

con.execute("""
CREATE TABLE ev AS
SELECT row_number() OVER () AS eid, * FROM (
  SELECT pid, t, mg AS mg_true, rid AS own_rid, 'emar' AS src FROM emar_iv WHERE mg > 0
  UNION ALL
  SELECT pid, t, mg_charted, NULL, 'icu' FROM icu WHERE t IS NOT NULL)""")
con.execute("""
CREATE TABLE cand AS
SELECT e.eid, o.rid, o.vs, e.t BETWEEN o.vs AND o.ve AS inside,
       CASE
         WHEN e.own_rid IS DISTINCT FROM o.rid THEN CASE WHEN oe.nd = 1 THEN oe.mn END
         ELSE -- leave-one-out on the dose's own order
           CASE WHEN oe.n - 1 >= 1 AND oe.nd - CASE WHEN s.c = 1 THEN 1 ELSE 0 END = 1
                THEN CASE WHEN s.c > 1 THEN e.mg_true WHEN oe.mn = e.mg_true THEN oe.mx ELSE oe.mn END END
       END AS mg_link,
       o.premix_mg,
       CASE WHEN d.purity >= 0.9 AND d.n >= 20 THEN d.mg END AS mg_dil
FROM ev e
JOIN oiv o ON o.pid = e.pid AND e.t BETWEEN o.vs - INTERVAL 6 HOUR AND o.ve + INTERVAL 6 HOUR
LEFT JOIN ord_emar oe ON oe.rid = o.rid
LEFT JOIN ord_mg s ON s.rid = o.rid AND s.mg = e.mg_true AND e.own_rid = o.rid
LEFT JOIN dil d ON d.vialkey = o.vialkey""")
con.execute("""
CREATE TABLE best AS
SELECT * EXCLUDE (rk) FROM (
  SELECT *, coalesce(mg_link, premix_mg, mg_dil) AS pred,
         row_number() OVER (PARTITION BY eid ORDER BY inside DESC,
             (coalesce(mg_link, premix_mg, mg_dil) IS NOT NULL) DESC, vs DESC) AS rk
  FROM cand) WHERE rk = 1""")
con.execute("""
CREATE TABLE mt AS
SELECT e.eid, e.src, e.mg_true, b.pred,
       CASE WHEN b.eid IS NULL THEN 'z no IV order within 6 h'
            ELSE (CASE WHEN b.inside THEN 'active order: ' ELSE 'order within 6 h: ' END) ||
                 (CASE WHEN b.mg_link IS NOT NULL THEN 'a linked eMAR mg'
                       WHEN b.premix_mg IS NOT NULL THEN 'b premix code'
                       WHEN b.mg_dil IS NOT NULL THEN 'c vial+diluent lookup'
                       ELSE 'd no dose source' END) END AS tier,
       (SELECT count(DISTINCT coalesce(c.mg_link, c.premix_mg, c.mg_dil)) FROM cand c
         WHERE c.eid = e.eid AND c.inside) > 1 AS conflict
FROM ev e LEFT JOIN best b ON b.eid = e.eid""")
table("Dose-source tiers | eMAR n | eMAR correct | ICU charted-mg n | ICU charted correct | ICU uncharted n",
      """SELECT tier, count(*) FILTER (WHERE src='emar')::INT,
                count(*) FILTER (WHERE src='emar' AND pred = mg_true)::INT,
                count(*) FILTER (WHERE src='icu' AND mg_true IS NOT NULL)::INT,
                count(*) FILTER (WHERE src='icu' AND mg_true IS NOT NULL AND abs(pred - mg_true) < 1)::INT,
                count(*) FILTER (WHERE src='icu' AND mg_true IS NULL)::INT
         FROM mt GROUP BY 1 ORDER BY 1""")
table("Doses with several active orders giving different mg (conflict): eMAR | ICU uncharted",
      """SELECT count(*) FILTER (WHERE conflict AND src='emar')::INT,
                count(*) FILTER (WHERE conflict AND src='icu' AND mg_true IS NULL)::INT FROM mt""")
con.execute("""
CREATE TABLE cf_prev AS
SELECT mg, lag(mg) OVER w AS prev_mg, epoch(t) - epoch(lag(t) OVER w) AS gap
FROM emar_iv WHERE mg > 0 WINDOW w AS (PARTITION BY pid ORDER BY t)""")
table("Carry-forward rule on eMAR doses (previous dose within 48 h): n | n same mg",
      "SELECT count(*)::INT, count(*) FILTER (WHERE mg = prev_mg)::INT FROM cf_prev WHERE gap <= 48 * 3600")

con.execute(f"""
CREATE TABLE doses0 AS
SELECT pid, t, mg, 'emar' AS src FROM emar_iv
UNION ALL
SELECT e.pid, e.t, coalesce(e.mg_true, CASE WHEN m.tier LIKE 'active order: %' AND m.pred IS NOT NULL
                                             AND NOT m.conflict THEN m.pred END), 'icu'
FROM ev e JOIN mt m ON m.eid = e.eid
WHERE e.src = 'icu' AND NOT EXISTS (SELECT 1 FROM emar_iv x WHERE x.pid = e.pid
      AND abs(epoch(x.t) - epoch(e.t)) <= {DEDUP_MIN * 60})""")
con.execute("""
CREATE TABLE doses AS
SELECT *, coalesce(mg, CASE WHEN epoch(t) - epoch(last_value(CASE WHEN mg IS NOT NULL THEN t END IGNORE NULLS) OVER w) <= 48 * 3600
                            THEN last_value(mg IGNORE NULLS) OVER w END) AS mg_cf
FROM doses0 WINDOW w AS (PARTITION BY pid ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)""")
table("ICU doses kept after de-duplication: n | mg known (charted or active-order tier, no conflict) | + carry-forward",
      "SELECT count(*)::INT, count(mg)::INT, count(mg_cf)::INT FROM doses WHERE src = 'icu'")

con.execute(f"""
CREATE TABLE doses_c AS
SELECT *, sum(new_course) OVER (PARTITION BY pid ORDER BY t ROWS UNBOUNDED PRECEDING) AS course
FROM (SELECT *, CASE WHEN lag(t) OVER (PARTITION BY pid ORDER BY t) IS NULL
                       OR epoch(t) - epoch(lag(t) OVER (PARTITION BY pid ORDER BY t)) > {GAP_H * 3600}
                     THEN 1 ELSE 0 END AS new_course FROM doses)""")
con.execute("""
CREATE TABLE courses AS
SELECT pid, course, min(t) AS t0, max(t) AS t1, count(*) AS n_doses,
       count(*) FILTER (WHERE src='icu') AS n_icu, count(*) FILTER (WHERE mg IS NULL) AS n_unknown_mg,
       count(*) FILTER (WHERE mg_cf IS NULL) AS n_unknown_cf
FROM doses_c GROUP BY ALL""")

con.execute(f"""
CREATE TABLE vlev AS
SELECT pid, enc, {ts('t_collect')} AS t, {ts('t_issued')} AS t_iss,
       coalesce(try_cast(value AS DOUBLE), try_cast(regexp_extract(value_str, '([0-9.]+)', 1) AS DOUBLE)) AS v,
       (value IS NULL OR value = '') AND value_str LIKE '%<%' AS censored,
       (value IS NULL OR value = '') AND try_cast(regexp_extract(value_str, '([0-9.]+)', 1) AS DOUBLE) IS NULL AS unparsable
FROM labs WHERE item = '51009'""")
con.execute(f"""
CREATE TABLE scr AS SELECT pid, {ts('t_collect')} AS t, try_cast(value AS DOUBLE) AS v
FROM labs WHERE item = '50912'""")

table("Vancomycin levels (item 51009): observations, patients, censored, unparsable, >80",
      """SELECT count(*)::INT, count(DISTINCT pid)::INT, count(*) FILTER (WHERE censored)::INT,
                count(*) FILTER (WHERE unparsable)::INT, count(*) FILTER (WHERE v > 80)::INT FROM vlev""")
table("Level value quantiles p5/p25/p50/p75/p95 (mg/L)",
      "SELECT quantile_cont(v, [0.05,0.25,0.5,0.75,0.95]) FROM vlev WHERE NOT unparsable")

con.execute(f"""
CREATE TABLE lev_c AS
SELECT l.*, c.course, c.t0
FROM vlev l LEFT JOIN courses c
  ON c.pid = l.pid AND l.t > c.t0 AND l.t <= c.t1 + INTERVAL {LEVEL_TAIL_H} HOUR""")
table("Levels: assigned to a course / orphan (no IV dose in window)",
      """SELECT CASE WHEN course IS NULL THEN 'orphan' ELSE 'in course' END, count(*)::INT, count(DISTINCT pid)::INT
         FROM lev_c GROUP BY ALL""")
table("Orphan levels: encounter has any eMAR record? (eMAR-coverage gap indicator)",
      """SELECT CASE WHEN l.enc IS NULL OR l.enc='' THEN 'no encounter on lab'
                     WHEN e.enc IS NULL THEN 'encounter without eMAR'
                     ELSE 'encounter with eMAR' END, count(*)::INT, count(DISTINCT l.pid)::INT
         FROM lev_c l LEFT JOIN emar_encounters e ON e.enc = l.enc WHERE l.course IS NULL GROUP BY ALL""")

con.execute("""
CREATE TABLE cf AS
SELECT c.*, p.birth_date,
       year(c.t0) - try_cast(substr(p.birth_date,1,4) AS INT) AS age,
       (SELECT count(*) FROM lev_c l WHERE l.pid=c.pid AND l.course=c.course AND NOT l.unparsable) AS n_lev,
       (SELECT count(*) FROM lev_c l WHERE l.pid=c.pid AND l.course=c.course AND l.v > 80) AS n_gt80,
       EXISTS (SELECT 1 FROM rrt r WHERE r.pid=c.pid AND
               try_cast(regexp_replace(r.t, '([+-]\\d\\d):(\\d\\d)$', '\\1\\2') AS TIMESTAMPTZ)
               BETWEEN c.t0 - INTERVAL 7 DAY AND c.t1 + INTERVAL 3 DAY) AS rrt,
       EXISTS (SELECT 1 FROM esrd e WHERE e.pid=c.pid) AS esrd_ever,
       EXISTS (SELECT 1 FROM scr s WHERE s.pid=c.pid AND s.t BETWEEN c.t0 - INTERVAL 24 HOUR AND c.t0) AS scr_24h,
       EXISTS (SELECT 1 FROM scr s WHERE s.pid=c.pid AND s.t BETWEEN c.t0 - INTERVAL 365 DAY AND c.t0 - INTERVAL 7 DAY) AS scr_prior_year
FROM courses c LEFT JOIN patients p ON p.pid = c.pid""")

out("\n## Cohort waterfall (patients | courses | levels)")
steps = [
    ("all IV vancomycin courses", "TRUE"),
    ("adult (age >= 18)", "age >= 18"),
    (">= 1 level in course", "age >= 18 AND n_lev >= 1"),
    (">= 2 levels in course", "age >= 18 AND n_lev >= 2"),
    ("no level > 80 mg/L", "age >= 18 AND n_lev >= 2 AND n_gt80 = 0"),
    ("no RRT (-7d..+3d)", "age >= 18 AND n_lev >= 2 AND n_gt80 = 0 AND NOT rrt"),
    ("no ESRD dx ever", "age >= 18 AND n_lev >= 2 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever"),
    ("all dose mg known (tiers)", "age >= 18 AND n_lev >= 2 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever AND n_unknown_mg = 0"),
    ("... or + carry-forward", "age >= 18 AND n_lev >= 2 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever AND n_unknown_cf = 0"),
    ("TRAINING POOL: >=1 level, no >80, no RRT, no ESRD", "age >= 18 AND n_lev >= 1 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever"),
]
for label, cond in steps:
    r = q(f"SELECT count(DISTINCT pid)::INT, count(*)::INT, coalesce(sum(n_lev),0)::INT FROM cf WHERE {cond}")[0]
    out(f"  {label:<28} | " + " | ".join(sup(v) for v in r))

MAIN = "age >= 18 AND n_lev >= 2 AND n_gt80 = 0 AND NOT rrt AND NOT esrd_ever"
table("Main cohort (adult, >=2 levels, no RRT, no ESRD): levels per course 2/3/4/5-9/10+",
      f"""SELECT CASE WHEN n_lev>=10 THEN '10+' WHEN n_lev>=5 THEN '5-9' ELSE n_lev::VARCHAR END AS b,
                 count(*)::INT FROM cf WHERE {MAIN} GROUP BY ALL ORDER BY b""")
table("Main cohort: course length (h) and doses per course, p5/p25/p50/p75/p95",
      f"""SELECT quantile_cont(epoch(t1)-epoch(t0), [0.05,0.25,0.5,0.75,0.95]).list_transform(x -> round(x/3600)),
                 quantile_cont(n_doses, [0.05,0.25,0.5,0.75,0.95]) FROM cf WHERE {MAIN}""")
table("Main cohort: courses with ICU doses / any unknown-mg dose / unknown after carry-forward",
      f"SELECT count(*) FILTER (WHERE n_icu>0)::INT, count(*) FILTER (WHERE n_unknown_mg>0)::INT, count(*) FILTER (WHERE n_unknown_cf>0)::INT FROM cf WHERE {MAIN}")
table("Main cohort: SCr within 24 h before start / prior-year baseline SCr / ESRD dx ever",
      f"""SELECT count(*) FILTER (WHERE scr_24h)::INT, count(*) FILTER (WHERE scr_prior_year)::INT,
                 count(*) FILTER (WHERE esrd_ever)::INT, count(*)::INT FROM cf WHERE {MAIN}""")
table("All adult >=2-level courses: RRT stratum size (courses, patients)",
      "SELECT count(*)::INT, count(DISTINCT pid)::INT FROM cf WHERE age>=18 AND n_lev>=2 AND rrt")
table("Main cohort: course start year buckets (shifted years; data-span sanity only)",
      f"SELECT (year(t0)//10*10)::INT AS dec, count(*)::INT FROM cf WHERE {MAIN} GROUP BY ALL ORDER BY 1")
table("eMAR Started/Stopped records among given-IV doses (infusion-duration source)",
      "SELECT method, count(*)::INT FROM emar WHERE rclass LIKE 'IV%' AND method IN ('Started','Stopped','Delayed Started') GROUP BY ALL")

# ===================================================================== v2 sections
# ---- A. prior-year creatinine: is it a usable (healthy, stable) baseline?
con.execute(f"""
CREATE TABLE scr2 AS SELECT pid, coalesce(enc,'') AS enc, {ts('t_collect')} AS t, try_cast(value AS DOUBLE) AS v
FROM labs WHERE item = '50912' AND try_cast(value AS DOUBLE) BETWEEN 0.1 AND 25""")
con.execute("""
CREATE MACRO egfr(scr, age, female) AS
  142 * pow(least(scr / CASE WHEN female THEN 0.7 ELSE 0.9 END, 1), CASE WHEN female THEN -0.241 ELSE -0.302 END)
      * pow(greatest(scr / CASE WHEN female THEN 0.7 ELSE 0.9 END, 1), -1.200)
      * pow(0.9938, age) * CASE WHEN female THEN 1.012 ELSE 1 END""")
con.execute("""
CREATE MACRO gcat(e) AS CASE WHEN e IS NULL THEN '(none)' WHEN e >= 90 THEN 'G1 >=90' WHEN e >= 60 THEN 'G2 60-89'
  WHEN e >= 45 THEN 'G3a 45-59' WHEN e >= 30 THEN 'G3b 30-44' WHEN e >= 15 THEN 'G4 15-29' ELSE 'G5 <15' END""")
con.execute(f"""
CREATE TABLE base AS
SELECT c.pid, c.course, c.age, p.gender = 'female' AS female,
       count(s.v) AS n, count(s.v) FILTER (WHERE s.enc = '') AS n_out,
       min(s.v) AS mn, median(s.v) AS med, max(s.v) AS mx,
       median(s.v) FILTER (WHERE s.enc = '') AS med_out,
       arg_max(s.v, s.t) AS last_v,
       (SELECT arg_max(a.v, a.t) FROM scr2 a WHERE a.pid = c.pid
          AND a.t BETWEEN c.t0 - INTERVAL 24 HOUR AND c.t0) AS adm_v
FROM cf c JOIN patients p ON p.pid = c.pid
LEFT JOIN scr2 s ON s.pid = c.pid AND s.t BETWEEN c.t0 - INTERVAL 365 DAY AND c.t0 - INTERVAL 7 DAY
WHERE {MAIN}
GROUP BY c.pid, c.course, c.age, p.gender, c.t0""")

table("Prior-year SCr (7-365 d before course): availability x stability x source",
      """SELECT CASE WHEN n = 0 THEN '0 values' WHEN n = 1 THEN '1 value'
                     WHEN mx / mn < 1.5 THEN '>=2 values, stable (max/min < 1.5)'
                     ELSE '>=2 values, unstable (max/min >= 1.5)' END AS avail,
                CASE WHEN n = 0 THEN '-' WHEN n_out > 0 THEN 'has outpatient value' ELSE 'inpatient only' END AS src,
                count(*)::INT
         FROM base GROUP BY ALL ORDER BY 1, 2""")
table("Prior-year SCr: number of values p25/p50/p75 (courses with >=1); max/min ratio p50/p75/p90 (>=2)",
      """SELECT (SELECT quantile_cont(n, [0.25,0.5,0.75]) FROM base WHERE n > 0),
                (SELECT quantile_cont(mx / mn, [0.5,0.75,0.9]) FROM base WHERE n > 1)""")
table("Prior-year 'improved' pattern: >=2 values and the last value is >=25% below the year's peak",
      "SELECT count(*) FILTER (WHERE n > 1 AND last_v <= 0.75 * mx)::INT, count(*) FILTER (WHERE n > 1)::INT FROM base")
table("Baseline CKD stage (CKD-EPI 2021) under candidate rules: median-all | min | outpatient-median",
      """WITH g AS (SELECT gcat(egfr(med, age, female)) AS a, gcat(egfr(mn, age, female)) AS b,
                           gcat(egfr(med_out, age, female)) AS c FROM base WHERE n > 0)
         SELECT k, count(*) FILTER (WHERE a = k)::INT, count(*) FILTER (WHERE b = k)::INT,
                count(*) FILTER (WHERE c = k)::INT
         FROM g, (SELECT unnest(['G1 >=90','G2 60-89','G3a 45-59','G3b 30-44','G4 15-29','G5 <15','(none)']) AS k) GROUP BY k ORDER BY k""")
table("AKI at course start (admission SCr / baseline >= 1.5) under each baseline rule: median | min | outpatient-median | n with adm SCr",
      """SELECT count(*) FILTER (WHERE adm_v / med >= 1.5)::INT, count(*) FILTER (WHERE adm_v / mn >= 1.5)::INT,
                count(*) FILTER (WHERE adm_v / med_out >= 1.5)::INT, count(*)::INT
         FROM base WHERE n > 0 AND adm_v IS NOT NULL""")
table("Admission SCr vs prior-year baseline: adm/min ratio p10/p25/p50/p75/p90",
      "SELECT quantile_cont(adm_v / mn, [0.1,0.25,0.5,0.75,0.9]) FROM base WHERE n > 0 AND adm_v IS NOT NULL")

# ---- B. weight / height coverage
if (OUT / "weights.tsv").exists():
    con.execute(f"""
    CREATE TABLE wt AS
    SELECT pid, {ts('t')} AS t, item,
           CASE WHEN item = '226531' THEN try_cast(value AS DOUBLE) * 0.45359
                WHEN item = '226707' THEN try_cast(value AS DOUBLE) * 2.54
                ELSE try_cast(value AS DOUBLE) END AS v
    FROM read_csv('{(OUT / 'weights.tsv').as_posix()}', delim='\t', header=true, all_varchar=true)""")
    table("Weight/height rows by item (plausible: weight 30-300 kg, height 120-220 cm)",
          """SELECT item, count(*)::INT, count(*) FILTER (WHERE (item IN ('226730','226707') AND v BETWEEN 120 AND 220)
                    OR (item NOT IN ('226730','226707') AND v BETWEEN 30 AND 300))::INT FROM wt GROUP BY 1 ORDER BY 1""")
    table("Main cohort weight coverage (plausible weight -7d..end): ICU-dose courses | non-ICU courses",
          f"""SELECT CASE WHEN n_icu > 0 THEN 'course with ICU doses' ELSE 'ward-only course' END,
                     count(*)::INT,
                     count(*) FILTER (WHERE EXISTS (SELECT 1 FROM wt w WHERE w.pid = c.pid AND w.item NOT IN ('226730','226707')
                        AND w.v BETWEEN 30 AND 300 AND w.t BETWEEN c.t0 - INTERVAL 7 DAY AND c.t1))::INT,
                     count(*) FILTER (WHERE EXISTS (SELECT 1 FROM wt w WHERE w.pid = c.pid AND w.item NOT IN ('226730','226707')
                        AND w.v BETWEEN 30 AND 300))::INT
              FROM cf c WHERE {MAIN} GROUP BY 1""")
    out("  (columns: courses | weight in window | any weight ever for patient)")

# ---- C. ED vancomycin dispenses
if (OUT / "vanc_ed.tsv").exists():
    con.execute(f"""
    CREATE TABLE ed AS SELECT pid, enc, {ts('t')} AS t, name
    FROM read_csv('{(OUT / 'vanc_ed.tsv').as_posix()}', delim='\t', header=true, all_varchar=true)
    WHERE NOT regexp_matches(lower(name), 'oral|po\\b|liquid|enema|cap')""")
    table("ED vancomycin dispense names (all, incl. excluded oral)",
          f"""SELECT name, count(*)::INT FROM read_csv('{(OUT / 'vanc_ed.tsv').as_posix()}', delim='\t', header=true,
              all_varchar=true) GROUP BY 1 ORDER BY 2 DESC LIMIT 15""")
    table("Orphan levels with a (non-oral) ED vancomycin dispense in the prior 72 h, by orphan type",
          """SELECT CASE WHEN l.enc IS NULL OR l.enc='' THEN 'no encounter on lab'
                         WHEN e.enc IS NULL THEN 'encounter without eMAR' ELSE 'encounter with eMAR' END,
                    count(*)::INT,
                    count(*) FILTER (WHERE EXISTS (SELECT 1 FROM ed d WHERE d.pid = l.pid
                        AND d.t BETWEEN l.t - INTERVAL 72 HOUR AND l.t))::INT
             FROM lev_c l LEFT JOIN emar_encounters e ON e.enc = l.enc WHERE l.course IS NULL GROUP BY 1""")
    out("  (columns: orphan levels | of which ED dispense in prior 72 h)")
    table("Main-cohort courses with an ED dispense in the 24 h before the first recorded dose (likely missing loading dose)",
          f"""SELECT count(*) FILTER (WHERE EXISTS (SELECT 1 FROM ed d WHERE d.pid = c.pid
                  AND d.t BETWEEN c.t0 - INTERVAL 24 HOUR AND c.t0 - INTERVAL 30 MINUTE))::INT, count(*)::INT
              FROM cf c WHERE {MAIN}""")

(OUT / "counts.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"\nWrote {OUT / 'counts.txt'}")
