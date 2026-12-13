"""Build cases.json for the external (non-MIMIC) vancomycin sanity-check set.

All numbers are transcribed from public, open-access sources (see SOURCES.md).
Every reconstruction choice (dose clock times, sampling times, unit
conversions) is written into each case's "assumptions" list.

Conventions
- hour 0 = start of the first IV vancomycin dose in the source.
- doses: [start_h, duration_h, mg]; if the source gives no infusion time we
  use 1 h per 1 g (500 mg = 0.5 h, 1.5 g = 1.5 h ...).
- levels: [hour, mg/L, "trough"|"peak"|"random"]; trough = drawn 0.1 h before
  the next dose, peak = 1 h after the END of infusion unless the source says
  otherwise.
- creatinine in mg/dL (umol/L / 88.4); vancomycin umol/L * 1.4493 = mg/L
  (MW 1449.3); urea mmol/L * 2.8 = BUN mg/dL.

Run:  python build_cases.py   (writes cases.json next to this file)
"""
import json
import os

UMOL_CR = 88.4
VANC_MW = 1.4493  # mg/L per umol/L
UREA_TO_BUN = 2.8


def cr(umol):
    return round(umol / UMOL_CR, 3)


def inf_h(mg):
    return round(mg / 1000.0, 3)


def q(start, interval, n, mg, dur=None):
    """n doses every `interval` h from `start`."""
    return [[round(start + i * interval, 2), dur if dur is not None else inf_h(mg), mg]
            for i in range(n)]


def until(start, interval, last, mg, dur=None):
    out, t = [], start
    while t <= last + 1e-9:
        out.append([round(t, 2), dur if dur is not None else inf_h(mg), mg])
        t += interval
    return out


cases = []

# ---------------------------------------------------------------- ext01
# Fransson et al. 2021, ARC, S. intermedius brain abscesses, neuro-ICU.
# Hospital day 8 = first vancomycin day (hour 0). Day d -> (d-8)*24.
d = []
d += [[0, 2.0, 2000]]                       # day 8 bolus
d += q(8, 8, 2, 1500, 2.0)                  # day 8 (rest of day) 1.5 g q8h
d += q(24, 8, 3, 1500, 2.0)                 # day 9 1.5 g x3
d += q(48, 8, 3, 2000, 2.0)                 # day 10 2 g x3
d += q(72, 8, 3, 2000, 2.0)                 # day 11 2 g x3
d += q(96, 6, 4, 2000, 2.0)                 # day 12 2 g x4
d += q(120, 8, 3, 2000, 2.0)                # day 13 2 g x3
d += until(144, 6, 330, 1500, 2.0)          # day 14-21 1.5 g x4
tr = {9: 6.5, 10: 9.8, 11: 9.0, 12: 22.3, 13: 11.7, 16: 12.0, 18: 15.1,
      19: 19.6, 20: 18.7, 21: 19.3}
lv = [[round((k - 8) * 24 - 0.1, 2), v, "trough"] for k, v in tr.items()]
lv += [[167.9, 14.6, "trough"], [173.9, 12.6, "trough"]]   # day 15 "14.6/12.6"
lv.sort()
scr_days = {1: 49, 2: 44, 3: 42, 4: 41, 9: 46, 10: 44, 11: 44, 12: 59, 13: 51, 14: 43}
cases.append({
    "id": "ext01",
    "source": "Fransson M, Hellden A, Ostholm Balkhed A, et al. Case Report: Subtherapeutic Vancomycin and Meropenem Concentrations due to Augmented Renal Clearance in a Patient With Intracranial Infection Caused by Streptococcus intermedius. Front Pharmacol. 2021;12:728075. doi:10.3389/fphar.2021.728075",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8527190/",
    "license_or_access": "CC BY 4.0 (open access, PMC)",
    "setting": "ICU",
    "age": 34, "female": 0, "weight": 120.0, "height": 197, "icu": 1,
    "scr_prior": cr(68.1),
    "scr": [[(k - 8) * 24, cr(v)] for k, v in scr_days.items()],
    "doses": d,
    "levels": lv,
    "labs": {
        "cystatin_c_mg_L": [[48, 0.79], [72, 0.61], [96, 0.79], [120, 0.64], [144, 0.70]],
        "bun": [[48, round(2.1 * UREA_TO_BUN, 1)], [72, round(2.6 * UREA_TO_BUN, 1)],
                [96, round(3.5 * UREA_TO_BUN, 1)], [120, round(2.5 * UREA_TO_BUN, 1)],
                [144, round(2.4 * UREA_TO_BUN, 1)]],
        "measured_crcl_ml_min": [[48, 305], [72, 272], [96, 170], [120, 139], [144, 294]],
        "iohexol_gfr_ml_min": [[24, 177], [144, 189]],
        "measured_vanc_cl_total_ml_min": [[24, 190], [72, 237], [144, 199]],
    },
    "dx": {"chf": None, "diabetes": None, "ckd": 0, "cirrhosis": None, "sepsis": None, "surgical": 1},
    "infection": "S. intermedius meningitis, multiple brain abscesses, ventriculitis, endophthalmitis (dental source); EVD, abscess drainage",
    "mrsa": False,
    "nephrotoxins": ["high-dose meropenem", "TMP-SMX day 11 (raises SCr by blocking tubular creatinine secretion)",
                     "rifampicin", "intrathecal vancomycin 10-20 mg on days 9-21 (not in doses)"],
    "outcome": "Persistently low troughs on standard doses (ARC: measured CrCl up to 305 mL/min while iohexol GFR normal); target 15-20 mg/L reached only on 1.5 g q6h from day 14. No AKI. Recovered, discharged after 6 weeks; left eye enucleated.",
    "clinician_actions": "Escalated 1.5 g x3 -> 2 g x3 (day 10) -> 2 g x4 (day 12) -> 2 g x3 (day 13, after trough 22.3) -> 1.5 g x4 (day 14 on) to reach troughs 15-20 mg/L.",
    "assumptions": [
        "Source gives doses as 'n x per day' per hospital day without clock times; doses placed evenly (q8h for x3, q6h for x4) from hour 0 = first dose on hospital day 8.",
        "Day 8 entry '2 g bolus + 1.5 g x3' read as 2 g loading dose then 1.5 g q8h (two doses on day 8); the source could also mean three 1.5 g doses on day 8.",
        "Infusion 2 h for every dose (the paper's clearance protocol sampled 'immediately after the two hour infusion').",
        "Each daily trough placed 0.1 h before the first dose of that day; actual draw times not reported (day-12 value 22.3 may have been drawn later in the day).",
        "Day 15 reports two troughs '14.6/12.6'; placed before the 1st and 2nd doses of day 15.",
        "SCr days 1-4 are pre-treatment admission values (negative hours); SCr/clearances assumed drawn at the start of each day.",
        "scr_prior = mean of 7 historical values (2012-2019, 68.1 umol/L).",
        "ICU stay assumed for the whole vancomycin window (transfer to neuro-ICU described, date not given).",
        "Urea mmol/L converted to BUN mg/dL by x2.8; creatinine umol/L / 88.4.",
    ],
})

# ---------------------------------------------------------------- ext02
# Miljkovic et al. 2022, ARC after TBI, Serbia.
d = until(0, 12, 324, 1000) + until(336, 8, 448, 1000)
cases.append({
    "id": "ext02",
    "source": "Miljkovic M, Dragojevic-Simic V, Kovacevic A, Stamenkovic D, Durasinovic T, Kostic D, Rancic N. The influence of augmented renal clearance on vancomycin blood concentrations in patients with traumatic brain injury: case report. Serbian Journal of Anesthesia and Intensive Therapy (SJAIT). 2022;44(1-2):21-26. doi:10.5937/sjait2202021M",
    "url": "https://scindeks-clanci.ceon.rs/data/pdf/2217-7744/2022/2217-77442201021M.pdf",
    "license_or_access": "Open access (DOAJ-indexed journal, free PDF); licence not stated in PDF - numbers only extracted",
    "setting": "ICU",
    "age": 19, "female": 0, "weight": 75.0, "height": None, "icu": 1,
    "scr_prior": None,
    "scr": [[312, cr(46)], [360, cr(34)], [432, cr(40)]],
    "doses": d,
    "levels": [[311.9, 1.33, "trough"], [359.9, 2.37, "trough"], [431.9, 2.32, "trough"]],
    "labs": {
        "bun": [[312, round(6.6 * UREA_TO_BUN, 1)], [360, round(6.1 * UREA_TO_BUN, 1)], [432, round(6.7 * UREA_TO_BUN, 1)]],
        "wbc": [[312, 8.59], [360, 7.02], [432, 6.53]],
        "hemoglobin": [[312, 8.8], [360, 7.9], [432, 8.5]],
        "crp_mg_L": [[312, 225.36], [360, 146.06], [432, 95.59]],
        "total_protein_g_L": [[312, 58], [360, 51], [432, 50]],
        "crcl_cockcroft_gault_ml_min": [[312, 242], [360, 328], [432, 279]],
    },
    "dx": {"chf": 0, "diabetes": 0, "ckd": 0, "cirrhosis": 0, "sepsis": 1, "surgical": 1},
    "infection": "Post-craniotomy secondary infection after polytrauma/TBI; gram-negative sepsis diagnosed day 8; vancomycin empirical",
    "mrsa": None,
    "nephrotoxins": ["colistimethate 3 MIU q8h", "meropenem", "tigecycline", "fluconazole"],
    "outcome": "Very low levels throughout (1.3-2.4 mg/L) with Cockcroft-Gault CrCl 242-328 mL/min and increased diuresis; no AKI. Vancomycin stopped after 19 days, switched per antibiogram.",
    "clinician_actions": "Day 14 trough 1.33 mg/L -> 1 g q12h increased to 1 g q8h; still subtherapeutic on days 16 and 19; stopped day 19.",
    "assumptions": [
        "Body weight not reported; 75 kg back-calculated from the paper's Cockcroft-Gault CrCl (242/328/279 mL/min) with age 19 and SCr 46/34/40 umol/L (all three give 74.9-75.1 kg).",
        "Dose clock times not reported; 1 g q12h from hour 0, switch to q8h assumed at hour 336 (start of day 15) after the day-14 trough.",
        "Infusion 1 h per 1 g assumed.",
        "'Day 14/16/19 of vancomycin therapy' mapped to hours 312/360/432 (day d starts at (d-1)*24); troughs 0.1 h before the dose at that time. Day 16/19 values described as 'plasma concentrations'; assumed troughs.",
        "No SCr before day 14 reported ('low serum creatinine from the beginning of hospitalization').",
        "Urea mmol/L x2.8 = BUN mg/dL; haemoglobin g/L /10 = g/dL.",
    ],
})

# ---------------------------------------------------------------- ext03
# Pata et al. 2021 Cureus, ARC with MRSA pneumonia/sepsis.
d = q(0, 12, 3, 1000) + until(36, 8, 68, 1000) + until(76, 6, 94, 1000)
cases.append({
    "id": "ext03",
    "source": "Pata RK, Bastola C, Nway N, Patel MJ, Adhikari S. Augmented Renal Clearance in a Case of Sepsis Leading to Vancomycin Failure Despite Increasing Dose As per the Estimated Glomerular Filtration Rate. Cureus. 2021;13(3):e14183. doi:10.7759/cureus.14183",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8082475/",
    "license_or_access": "CC BY (Cureus, open access, PMC)",
    "setting": "ICU",
    "age": 30, "female": 0, "weight": 72.5, "height": 190.5, "icu": 1,
    "scr_prior": None,
    "scr": [[0, 0.96]],
    "doses": d,
    "levels": [[35.9, 5.8, "trough"], [75.9, 9.6, "trough"]],
    "labs": {"bun": [[0, 12.9]], "lactate": [[0, 2.8]], "bicarbonate": [[0, 26]],
             "total_protein_g_dL": [[0, 5.6]], "egfr_ml_min_1_73": [[0, 96.5], [48, 134.08]]},
    "dx": {"chf": 0, "diabetes": 0, "ckd": 0, "cirrhosis": 0, "sepsis": 1, "surgical": 0},
    "infection": "MRSA necrotising/cavitating pneumonia with sepsis (BAL MRSA), IV drug use; progressed to severe ARDS",
    "mrsa": True,
    "nephrotoxins": ["meropenem days 1-4"],
    "outcome": "Persistently subtherapeutic levels despite 4.25 g/day; eGFR rose to 161.9 mL/min/1.73m2 by day 6 (ARC). Severe ARDS; died hospital day 8. Switched to ceftaroline + daptomycin.",
    "clinician_actions": "1 g q12h -> 1 g q8h after trough 5.8 -> 1 g q6h on day 4 after level 9.6 -> 4.25 g/day in 4 doses days 5-6 (not included: no further levels) -> switched to ceftaroline + daptomycin.",
    "assumptions": [
        "Levels reported in 'mg/dl'; interpreted as mg/L (ug/mL) - mg/dL is not plausible for vancomycin.",
        "First trough 'after 3 initial doses' placed before the 4th dose (hour 36). q8h assumed to start with that 4th dose.",
        "Day-4 level (type not stated) assumed to be a trough before a q8h dose at hour 76; q6h assumed to start at hour 76.",
        "Infusion 1 h per 1 g; no clock times reported. Doses after hour 94 (4.25 g/day) omitted because no later levels and the split was not given.",
        "Height 6 ft 3 in = 190.5 cm. ICU assumed (intubated for hypoxaemic respiratory failure).",
        "eGFR 134.08 placed at day 3 (hour 48) per text; other eGFR values not dated.",
    ],
})

# ---------------------------------------------------------------- ext04
# Sawada et al. 2018, AKI (biopsy ATN+AIN), Fournier gangrene, type 1 DM.
d = q(0, 12, 5, 1500) + until(56, 8, 112, 1500)
cases.append({
    "id": "ext04",
    "source": "Sawada A, Kawanishi K, Morikawa S, et al. Biopsy-proven vancomycin-induced acute kidney injury: a case report and literature review. BMC Nephrol. 2018;19:72. doi:10.1186/s12882-018-0845-1",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5872390/",
    "license_or_access": "CC BY 4.0 (BMC, PMC)",
    "setting": "ward",
    "age": 41, "female": 0, "weight": 90.0, "height": 168, "icu": 0,
    "scr_prior": cr(79.6),
    "scr": [[0, cr(91.1)], [48, cr(83.1)], [120, cr(416.4)]],
    "doses": d,
    "levels": [[47.9, 9.24, "trough"], [119.9, 80.48, "trough"]],
    "labs": {"bun": [[0, 22.0]], "albumin": [[0, 2.9]], "wbc": [[0, 25.7]], "hemoglobin": [[0, 13.6]],
             "crp_mg_dL": [[0, 28.8]]},
    "dx": {"chf": 0, "diabetes": 1, "ckd": 0, "cirrhosis": 0, "sepsis": None, "surgical": 1},
    "infection": "Fournier gangrene (E. coli, E. faecalis in wound), surgical debridement",
    "mrsa": False,
    "nephrotoxins": ["piperacillin-tazobactam 4.5 g q8h", "aldosterone-receptor blocker (antihypertensive)"],
    "outcome": "AKI: SCr 91 -> 416 umol/L by day 6 (peak 1020), oliguria 100 mL/day, +10 kg; trough 80.48. Haemodialysis days 6-17 (7 sessions). Biopsy day 18: ATN + focal AIN. Discharged day 49 off dialysis (SCr 145 umol/L).",
    "clinician_actions": "Day 3 trough 9.24 judged low (target 15-20) -> increased 1.5 g q12h to 1.5 g q8h. Day 6 AKI -> vancomycin and pip-tazo stopped, switched to ampicillin-sulbactam, haemodialysis.",
    "assumptions": [
        "Hour 0 = first dose on admission day (day 1); day d -> (d-1)*24. Clock times not reported.",
        "Day-3 trough placed before the hour-48 dose; that dose given as 1.5 g and q8h started 8 h later (hour 56).",
        "Day-6 trough placed at hour 119.9, before haemodialysis began on day 6 (order of HD vs sample not stated). Window ends there: HD from day 6.",
        "Infusion 1.5 h (1 h per 1 g).",
        "Weight 90 kg is the pre-admission weight (BMI 31.9); 10 kg gain occurred during AKI.",
        "Ward setting assumed (not stated). CRP reported as 28.8 in Table 1 as mg/dL (text says mg/L).",
    ],
})

# ---------------------------------------------------------------- ext05
# Barcelo-Vidal et al. 2018, extreme levels, ATIN+ATN.
d = until(0, 8, 120, 1000)
scr_fig = [[0, 1.4], [120, 3.05], [144, 5.35], [168, 5.75], [192, 6.8], [216, 7.7], [240, 8.65], [264, 9.35]]
cases.append({
    "id": "ext05",
    "source": "Barcelo-Vidal J, Rodriguez-Garcia E, Grau S. Extremely high levels of vancomycin can cause severe renal toxicity. Infect Drug Resist. 2018;11:1027-1030. doi:10.2147/IDR.S171669",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6071627/",
    "license_or_access": "CC BY-NC 3.0 (Dove Medical Press, PMC)",
    "setting": "ward",
    "age": 46, "female": 0, "weight": 85.0, "height": 182, "icu": 0,
    "scr_prior": 1.2,
    "scr": scr_fig,
    "doses": d,
    "levels": [[119.9, 63.60, "trough"], [122.0, 77.11, "peak"], [146.0, 61.53, "random"], [264.0, 40.5, "random"]],
    "labs": {},
    "dx": {"chf": 0, "diabetes": None, "ckd": 0, "cirrhosis": None, "sepsis": None, "surgical": 1},
    "infection": "Suspected post-neurosurgical meningitis/ventriculitis (culture-negative) after cerebellar haematoma evacuation and subdural collection surgery",
    "mrsa": None,
    "nephrotoxins": ["ceftazidime 2 g q8h", "earlier courses of piperacillin-tazobactam, meropenem, linezolid", "prior multifactorial AKI (SCr 1.96) on first admission"],
    "outcome": "AKIN-3 AKI after 5 days (SCr 1.2 -> 3.05 -> ~10 mg/dL). Peak 77.1 / trough 63.6 mg/L; t1/2 up to 94.7 h. Intermittent HD from day 12 for 17 days; biopsy ATIN + ATN; complete renal recovery; level undetectable day 34.",
    "clinician_actions": "Vancomycin stopped immediately after the first (day-5) peak/trough result; serial TDM thereafter.",
    "assumptions": [
        "Hour 0 = first 1 g dose; q8h, 1 h infusion assumed; 16 doses through hour 120 (the dose associated with the peak is assumed to be the last).",
        "Day-5 trough placed at 119.9 h (pre-dose) and peak 1 h after the end of that infusion (sampling times not reported).",
        "'26 hours after the last vancomycin dose' = 26 h after the start of the hour-120 dose.",
        "Level at hour 264 (~40.5 mg/L) and SCr values on days 0 and 6-11 were DIGITISED from Figure 1 (approx. +/-0.3 mg/dL, +/-2 mg/L); day-5 SCr 3.05 from text. Figure day 0 SCr ~1.4 vs text 'SCr 1.2' (used as scr_prior).",
        "Window ends before haemodialysis started (day 12, hour 288).",
        "Height 182 cm derived from weight 85 kg and BMI 25.66.",
        "Setting: neurosurgery ward at vancomycin start (ICU earlier in admission).",
    ],
})

# ---------------------------------------------------------------- ext06
# Jones et al. 2012, morbid obesity ~150 kg, 2 g q12h, minimal monitoring.
given = [0, 1, 2, 3, 4] + list(range(8, 20))
d = [[12 * s, 2.0, 2000] for s in given]
cases.append({
    "id": "ext06",
    "source": "Jones TE, Vasileff H, Hewton C. Should monitoring of vancomycin be delayed? A case of likely nephrotoxicity occasioned by morbid obesity and minimal monitoring. Br J Clin Pharmacol. 2012;74(6):1063-1065. doi:10.1111/j.1365-2125.2011.04006.x",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3522820/",
    "license_or_access": "Free full text in PMC (publisher copyright, British Pharmacological Society); numbers only extracted",
    "setting": "ward",
    "age": 54, "female": 1, "weight": 150.0, "height": None, "icu": 0,
    "scr_prior": cr(65),
    "scr": [[0, cr(65)], [216, cr(121)], [240, cr(173)], [360, cr(252)]],
    "doses": d,
    "levels": [[11.0, 14.2, "random"], [255.0, 54.8, "random"], [279.0, 46.2, "random"], [327.0, 29.6, "random"]],
    "labs": {"crp_mg_L": [[0, 200]], "hemoglobin": [[0, 10.3]]},
    "dx": {"chf": None, "diabetes": None, "ckd": 0, "cirrhosis": None, "sepsis": None, "surgical": 0},
    "infection": "Fever (38 C, CRP 200) with ulcerated leg and rectus sheath haematoma; history of MRSA; vancomycin sole antibiotic",
    "mrsa": None,
    "nephrotoxins": ["iodinated contrast (iopromide 100 mL) at presentation", "furosemide", "verapamil, digoxin, warfarin, prednisolone, hydroxychloroquine"],
    "outcome": "AKI: SCr 65 -> 121 (day 9) -> 173 (day 10) -> peak 252 umol/L (day 15); not back to baseline at 6 months. Levels 46-55 mg/L 1-2 days after the last dose.",
    "clinician_actions": "2 g q12h (15 mg/kg ABW protocol), only one early level; stopped on day 10 when creatinine rose. Hospital protocol later changed to monitor on day 3.",
    "assumptions": [
        "17 doses of 2 g over days 0-10 with 36 h missed (no IV access): modelled as a q12h grid of 20 slots (hours 0-228) with 3 consecutive slots omitted (hours 60, 72, 84). Which slots were missed was estimated from the dosing bar in Figure 1 (gap ~day 3-4.5); +/-12 h uncertainty.",
        "Infusion 2 h (1 h per 1 g). Weight 'approximately 150 kg'.",
        "Level '11 h after the first dose' = 11 h after start; post-treatment levels timed from the start of the last dose (hour 228).",
        "SCr taken from the text (day 0, 9, 10, 15); Figure 1 plots ~120 umol/L at day 10 and ~172 at day 12, i.e. the text and figure disagree by 1-2 days.",
        "Ward setting assumed (not stated).",
    ],
})

# ---------------------------------------------------------------- ext07
# Abuhasna & Al Jundi 2011, morbidly obese (158 kg) post sleeve gastrectomy leak, ICU, AKI.
d = until(0, 12, 120, 1500, 3.0) + until(144, 24, 312, 1500, 3.0)
cases.append({
    "id": "ext07",
    "source": "Abuhasna S, Al Jundi AH. Therapeutic drug monitoring of vancomycin in an obese patient with renal insufficiency. J Anaesthesiol Clin Pharmacol. 2011;27(4):531-533. doi:10.4103/0970-9185.86601",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3214562/",
    "license_or_access": "CC BY-NC-SA 3.0 (PMC)",
    "setting": "ICU",
    "age": 47, "female": 0, "weight": 158.0, "height": 173, "icu": 1,
    "scr_prior": cr(87),
    "scr": [[120, cr(187)]],
    "doses": d,
    "levels": [[119.9, 24.8, "trough"], [123.0, 32.4, "peak"], [315.0, 22.7, "peak"]],
    "labs": {},
    "dx": {"chf": None, "diabetes": 1, "ckd": 0, "cirrhosis": None, "sepsis": 1, "surgical": 1},
    "infection": "Anastomotic leak after laparoscopic sleeve gastrectomy -> peritonitis, sepsis; sputum coagulase-negative staphylococci",
    "mrsa": None,
    "nephrotoxins": ["meropenem", "tigecycline"],
    "outcome": "AKI (SCr 87 -> 187 umol/L). Day-6 peak 32.4 / trough 24.8 mg/L on 1.5 g q12h; peak 22.7 mg/L one week after change to q24h. Clinical outcome not reported.",
    "clinician_actions": "Sawchuk-Zaske calculation (k 0.0297/h, V 148 L) -> 1.5 g q12h reduced to 1.5 g q24h (2.5 g q36h was also calculated).",
    "assumptions": [
        "Hour 0 = first dose; 1.5 g q12h over 3 h (stated) to hour 120; regimen change assumed at hour 144 (first q24h dose), 3 h infusion assumed for q24h doses.",
        "Day-6 trough placed before the hour-120 dose and peak at end of that infusion (source: peak 'directly after the infusion ended').",
        "'7 days after the new regimen' peak placed at end of the hour-312 infusion.",
        "SCr 187 umol/L time not reported - placed at hour 120 (first TDM); this is a MAJOR assumption. Only baseline and one AKI value available.",
    ],
})

# ---------------------------------------------------------------- ext08
# Date et al. 2025, 89-year-old 36.5 kg man, Arthrobacter woluwensis CRBSI.
d = [[0, 1.0, 1000]] + q(12, 12, 6, 500, 1.0) + q(84, 24, 4, 1250)
cases.append({
    "id": "ext08",
    "source": "Date J, Takeno T, Watanabe S, Oda A. Antimicrobial therapy using vancomycin and therapeutic drug monitoring (TDM) in patient with bacteremia caused by Arthrobacter woluwensis: a case report. J Pharm Health Care Sci. 2025;11:23. doi:10.1186/s40780-025-00430-9",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11927355/",
    "license_or_access": "CC BY 4.0 (BMC, PMC)",
    "setting": "ward",
    "age": 89, "female": 0, "weight": 36.5, "height": None, "icu": 0,
    "scr_prior": None,
    "scr": [[0, 0.54]],
    "doses": d,
    "levels": [[71.9, 11.4, "trough"], [74.0, 18.4, "peak"], [155.9, 13.4, "trough"], [158.25, 32.7, "peak"]],
    "labs": {"wbc": [[-24, 10.28]], "crp_mg_L": [[-24, 16.1]]},
    "dx": {"chf": 0, "diabetes": 0, "ckd": 0, "cirrhosis": 0, "sepsis": 1, "surgical": 0},
    "infection": "Catheter-related bloodstream infection, Arthrobacter woluwensis (vancomycin MIC 2); advanced oesophageal cancer, malnutrition",
    "mrsa": False,
    "nephrotoxins": ["sulbactam-ampicillin before vancomycin"],
    "outcome": "Bayesian AUC 356 on 500 mg q12h, 472 on 1250 mg q24h; fever resolved; 14 days total; no renal dysfunction; cured.",
    "clinician_actions": "AUC 356 (<400 target) on day 22 -> increased to 1250 mg q24h (predicted AUC 445); day-25 AUC 472 -> continued.",
    "assumptions": [
        "Hour 0 = 1000 mg load on hospital day 19 (start time not reported); 500 mg q12h from hour 12, 1 h infusions (stated).",
        "Day-22 samples: trough before the hour-72 dose, peak 1 h after end of that infusion (sampling rule stated in paper).",
        "Switch to 1250 mg q24h assumed at the next q12h slot (hour 84); 1.25 h infusion assumed (not stated). If the switch was at hour 96 the day-25 samples would be 12 h earlier.",
        "Weight is an 'estimated weight'. Height not reported. Ward setting assumed.",
        "WBC and CRP from hospital day 18 (hour -24).",
    ],
})

# ---------------------------------------------------------------- ext09
# Nakazono et al. 2024, MRSA VP-shunt meningitis, ICU, 42 kg.
d = q(0, 12, 4, 1000) + until(44, 8, 164, 1000) + until(172, 8, 476, 1250) + until(484, 8, 692, 1000)
cases.append({
    "id": "ext09",
    "source": "Nakazono K, et al. A higher area under the concentration-time curve/minimum inhibitory concentration target as a potential prognostic factor for vancomycin treatment of methicillin-resistant Staphylococcus aureus meningitis: A case report. IDCases. 2024;37:e02035. doi:10.1016/j.idcr.2024.e02035",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11326916/",
    "license_or_access": "CC BY-NC-ND 4.0 (IDCases, PMC); numbers only extracted",
    "setting": "ICU",
    "age": 61, "female": 1, "weight": 42.0, "height": 145, "icu": 1,
    "scr_prior": None,
    "scr": [[0, 0.42]],
    "doses": d,
    "levels": [[147.9, 12.0, "trough"], [150.0, 23.7, "peak"], [243.9, 18.6, "trough"],
               [291.9, 16.4, "trough"], [483.9, 21.7, "trough"]],
    "labs": {},
    "dx": {"chf": None, "diabetes": None, "ckd": 0, "cirrhosis": None, "sepsis": 0, "surgical": 1},
    "infection": "MRSA ventriculoperitoneal-shunt meningitis after subarachnoid haemorrhage (MIC 1); EVDs",
    "mrsa": True,
    "nephrotoxins": [],
    "outcome": "CSF sterile from POD 30 once AUC/MIC ~600-700; no AKI throughout; vancomycin stopped POD 47 for drug eruption; no relapse at 12 months.",
    "clinician_actions": "1 g q12h -> 1 g q8h (before POD 24) -> 1.25 g q8h on POD 25 for persistent positive CSF (AUC/MIC 515) -> 1 g q8h on POD 38 for trough 21.7 / AUC/MIC 720.",
    "assumptions": [
        "Hour 0 = first dose on POD 18 (vancomycin started the day after the POD-17 culture, per text; Figure 1 bar starts ~POD 17.3).",
        "Date of switch from q12h to q8h not stated in text; Figure 1 bar suggests ~POD 19.7 -> modelled as 4 doses q12h then q8h from hour 44.",
        "1.25 g q8h from hour 172 (POD 25) and 1 g q8h from hour 484 (POD 38); stopped after hour 692 (POD 47).",
        "Infusion 1 h per 1 g. Sampling day POD d -> trough 0.1 h before the q8h dose at (d-18)*24+4 h; peak 1 h after end of infusion (paper's wording of sampling times is garbled).",
        "Only levels stated in the text are used; Figure 1 shows ~9 more troughs/peaks that were not digitised.",
        "SCr only reported once (0.42 mg/dL at start); 'no AKI' throughout.",
    ],
})

# ---------------------------------------------------------------- ext10
# rxkinetics.com 'vancomycin fiasco' case, 86-year-old woman, prosthetic knee infection.
d = (q(0, 12, 12, 1000) + q(144, 12, 4, 500) + q(192, 24, 9, 500)
     + q(408, 24, 5, 1000) + until(528, 18, 744, 1000))
pt = [  # (trough_h, trough, peak_h, peak)
    (119.9, 29.7, 122.0, 44.1),
    (191.9, 22.6, 193.5, 28.1),
    (287.9, 9.8, 289.5, 17.4),
    (383.9, 7.8, 385.5, 15.6),
    (503.9, 3.1, 506.0, 13.5),
    (635.9, 15.6, 638.0, 28.0),
    (743.9, 17.7, 746.0, 33.1),
]
lv = []
for a, b, c, e in pt:
    lv += [[a, b, "trough"], [c, e, "peak"]]
cases.append({
    "id": "ext10",
    "source": "RxKinetics. 'Vancomycin fiasco' (clinical case from the author's files). rxkinetics.com, undated web page.",
    "url": "https://www.rxkinetics.com/vanfiasco.html",
    "license_or_access": "Public web page, no licence or author stated; not peer reviewed; numbers only extracted",
    "setting": "ward",
    "age": 86, "female": 1, "weight": 64.3, "height": 165, "icu": 0,
    "scr_prior": None,
    "scr": [[0, 0.9]],
    "doses": d,
    "levels": lv,
    "labs": {},
    "dx": {"chf": None, "diabetes": None, "ckd": None, "cirrhosis": None, "sepsis": 0, "surgical": 0},
    "infection": "Staphylococcal prosthetic knee infection (nursing-home resident)",
    "mrsa": None,
    "nephrotoxins": [],
    "outcome": "Month-long course with 7 peak/trough pairs: initial accumulation (trough 29.7 on 1 g q12h), then over-correction (trough 3.1 on 1 g q24h), then 1 g q18h. Clinical outcome not stated.",
    "clinician_actions": "1 g q12h (11/24) -> 500 mg q12h (11/30) -> 500 mg q24h (12/2) -> 1 g q24h (12/10) -> 1 g q18h (12/16), each after a peak/trough pair.",
    "assumptions": [
        "Only date ranges for each regimen are given (11/24-12/25); hour 0 = 11/24 08:00, q12h doses 08:00/20:00, q24h doses 08:00; each new regimen starts at the next 08:00 dose on the change date; q18h starts 12/16 08:00 (24 h after the last q24h dose).",
        "12/10 morning dose assumed still 500 mg (peak-trough rise 7.8 mg/L matches the earlier 500 mg rise); 1 g q24h from 12/11 08:00.",
        "On each sampling date: trough 0.1 h before the dose falling on that date, peak 1 h after the end of infusion (sampling times not given). With q18h, the 12/20 dose falls at 20:00 (hour 636).",
        "Infusion 1 h per 1 g (500 mg = 0.5 h). Level units not stated; assumed mg/L.",
        "Single SCr 0.9 mg/dL (date not given) placed at hour 0. Ward/nursing-home setting.",
        "Source is an unauthored vendor web page described as a real patient; treat as lowest-confidence.",
    ],
})

# ---------------------------------------------------------------- ext11
# Alomair et al. 2025 IDCases, ICU septic shock with admission AKI, MRSA bacteraemia/osteomyelitis.
# Day d trough at (d-1)*24 - 0.5; regimen 'after the level' starts at (d-1)*24.
d = [[0, 1.0, 1000], [24, 1.0, 1000], [48, 1.0, 1000]]          # 1 g q24h days 1-3, held days 4-5
d += until(120, 12, 276, 500)        # 500 q12h from day 6 through day 12
d += until(288, 12, 324, 750)        # 750 q12h after day-13 level
d += until(336, 12, 348, 1000)       # 1000 q12h after day-15 level
d += until(360, 12, 492, 750)        # 750 q12h after day-16 level (through day 21)
d += until(504, 12, 636, 500)        # 500 q12h after day-22 level (through day 27)
lvl_umol = [(4, 20.0, "trough"), (7, 11.4, "trough"), (9, 10.1, "trough"), (10, 10.4, "trough"),
            (13, 7.0, "trough"), (15, 7.4, "trough"), (16, 14.3, "trough"), (18, 13.5, "trough"),
            (20, 13.0, "trough"), (22, 15.4, "trough"), (24, 10.2, "trough"), (28, 34.6, "trough")]
lv = [[(k - 1) * 24 - 0.5, round(v * VANC_MW, 1), t] for k, v, t in lvl_umol]
lv += [[96.0, round(13.7 * VANC_MW, 1), "random"], [120.0 - 0.5, round(7.8 * VANC_MW, 1), "random"]]
lv.sort()
scr_umol = {1: 299, 2: 147, 3: 93, 4: 73, 5: 59, 6: 45, 7: 35, 8: 34, 9: 29, 10: 29, 11: 28, 12: 28,
            13: 27, 14: 27, 15: 25, 16: 23, 17: 30, 18: 25, 19: 27, 21: 32, 23: 35, 25: 29, 27: 30}
wbc = {1: 25.2, 2: 25.4, 3: 26.4, 4: 22.7, 5: 25.7, 6: 28.4, 7: 29.1, 8: 25.7, 9: 21.5, 10: 32.0,
       11: 22.6, 12: 17.0, 13: 8.86, 14: 3.56, 15: 3.58, 16: 3.84, 17: 2.99, 19: 4.74, 21: 7.54,
       23: 6.88, 25: 7.85, 27: 10.1}
crp = {1: 243.2, 10: 162.5, 13: 140.1, 15: 108.7, 18: 88.7, 21: 190.6, 25: 137, 27: 144.4}
cases.append({
    "id": "ext11",
    "source": "Alomair SM, Al Sulaiman K, Khayyat T, Wali H, Bosaeed M. Successful treatment of methicillin-resistant Staphylococcus aureus osteomyelitis and persistent bacteremia using adjunctive ceftaroline fosamil to vancomycin: A case report. IDCases. 2025;42:e02437. doi:10.1016/j.idcr.2025.e02437",
    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12704323/",
    "license_or_access": "CC BY-NC-ND 4.0 (IDCases, PMC); numbers only extracted",
    "setting": "ICU",
    "age": 47, "female": 0, "weight": 53.2, "height": None, "icu": 1,
    "scr_prior": None,
    "scr": [[(k - 1) * 24, cr(v)] for k, v in scr_umol.items()],
    "doses": d,
    "levels": lv,
    "labs": {"wbc": [[(k - 1) * 24, v] for k, v in wbc.items()],
             "crp_mg_L": [[(k - 1) * 24, v] for k, v in crp.items()]},
    "dx": {"chf": 1, "diabetes": 1, "ckd": None, "cirrhosis": 0, "sepsis": 1, "surgical": 0},
    "infection": "Septic shock; MRSA bacteraemia (persistent to day 15) with pelvic osteomyelitis from infected pressure ulcers; Proteus bacteraemia, Pseudomonas UTI",
    "mrsa": True,
    "nephrotoxins": ["meropenem", "vasopressors", "tigecycline", "piperacillin-tazobactam from day 13", "ceftaroline days 18-33"],
    "outcome": "Admission AKI (SCr 299 umol/L) resolved within a week to very low SCr (23-35 umol/L; eGFR 250-400 by formula, bedbound/low muscle mass). Levels repeatedly sub-target; MRSA cleared within 24 h of adding ceftaroline (day 19). New Pseudomonas bacteraemia day 32; died day 42 of cardiovascular complications.",
    "clinician_actions": "1 g q24h (AKI) -> held days 4-5 after trough 29 mg/L -> 500 mg q12h -> 750 -> 1000 -> 750 -> 500 mg q12h titrated to troughs 15-20 mg/L by ICU pharmacists; 500 q24h after the day-28 level of 50 mg/L.",
    "assumptions": [
        "Weight not stated; 53.2 kg derived from the reported mg/kg (1000 mg = 18.8 mg/kg; 750 = 14.1; 500 = 9.4).",
        "Levels reported in umol/L; converted to mg/L x1.4493 (MW 1449.3; paper's own target 10-14 umol/L = 15-20 ug/mL).",
        "Serum creatinine labelled 'mmol/L' in the paper is clearly umol/L (ref 65.4-119.3); converted /88.4.",
        "Table gives the regimen 'before' and 'after' each level by day only. Hour 0 = first dose day 1 09:00; q24h at 09:00, q12h at 09:00/21:00; correct-time levels drawn 30 min before the 09:00 dose; each new regimen starts at the 09:00 dose on the level day.",
        "Day 1 1 g dose assumed at hour 0 (no loading dose reported). Days 4-5 held per table.",
        "Random levels on days 5 and 6 (no drug being given) placed at ~09:00; random levels on days 2 and 23 (during dosing, time unknown) EXCLUDED.",
        "Day-28 level 34.6 umol/L (50 mg/L) followed by 4.2 umol/L two days later is pharmacokinetically implausible on 500 mg q12h - possibly a mistimed/contaminated sample; kept because clinicians acted on it. Window truncated at day 28 (later dosing in the table is internally inconsistent).",
        "Infusion 1 h per 1 g. SCr/WBC/CRP placed at the start of each day.",
    ],
})

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(cases, f, indent=1)
print(f"wrote {len(cases)} cases -> {out}")
for c in cases:
    print(c["id"], c["setting"], c["age"], c["weight"], "doses", len(c["doses"]),
          "levels", len(c["levels"]), "scr", len(c["scr"]),
          "window_h", c["levels"][-1][0])
