# External vancomycin cases (non-MIMIC): sources

Built 2026-11-19. 11 adult IV vancomycin courses, all taken from public, open-access sources. No MIMIC, eICU or MIMIC-derived data was used.
- `cases.json` holds the data.
- `build_cases.py` regenerates it and records every number and unit conversion in code.
- Each case has its own `assumptions` list.

Time convention: hour 0 = start of the first IV vancomycin dose.

Unit conversions:
- creatinine: umol/L / 88.4 = mg/dL
- vancomycin: umol/L x 1.4493 = mg/L
- urea: mmol/L x 2.8 = BUN mg/dL

Quality ratings:
- **A**: complete, timed data
- **B**: minor assumptions
- **C**: major assumptions, such as dose clock times reconstructed from "x per day" or day-level tables, or values digitised from a figure

No case reached A. Case reports almost never give dose or sample clock times.

## Per-case sources

| id | citation | URL | extracted | rating |
|---|---|---|---|---|
| ext01 | Fransson M et al. *Front Pharmacol* 2021;12:728075 (CC BY) | https://pmc.ncbi.nlm.nih.gov/articles/PMC8527190/ | 34 M, 120 kg / 197 cm, neuro-ICU, ARC (measured CrCl 139-305 mL/min, iohexol normal). Daily regimen days 8-21, 12 troughs, 10 SCr, cystatin C, urea, measured CrCl / iohexol / vancomycin CL. | C: "n x per day" turned into even intervals; 2 h infusions; day-8 loading dose wording is ambiguous; trough times assumed |
| ext02 | Miljkovic M et al. *Serb J Anesth Intensive Ther* 2022;44(1-2):21-26 | https://scindeks-clanci.ceon.rs/data/pdf/2217-7744/2022/2217-77442201021M.pdf | 19 M polytrauma/TBI, ICU, ARC (CG CrCl 242-328). 1 g q12h then q8h for 19 days. 3 troughs (1.3-2.4 mg/L), SCr, urea, CBC, CRP. | C: weight back-calculated (75 kg) from the paper's Cockcroft-Gault values; switch time assumed |
| ext03 | Pata RK et al. *Cureus* 2021;13:e14183 (CC BY) | https://pmc.ncbi.nlm.nih.gov/articles/PMC8082475/ | 30 M, 72.5 kg, intubated, MRSA pneumonia/sepsis, ARC (eGFR up to 162). Escalation q12h, then q8h, then q6h. 2 levels, admission labs. Died day 8. | C: second level's type and time assumed; levels printed as "mg/dl" (read as mg/L) |
| ext04 | Sawada A et al. *BMC Nephrol* 2018;19:72 (CC BY) | https://pmc.ncbi.nlm.nih.gov/articles/PMC5872390/ | 41 M, 90 kg, type 1 DM, Fournier gangrene, with pip-tazo. 1.5 g q12h, then q8h. Troughs 9.2, then 80.5 with AKI (SCr 91 to 416 umol/L). Biopsy ATN+AIN; HD from day 6 (window ends there). | C: clock times and switch time assumed; only 2 levels |
| ext05 | Barcelo-Vidal J et al. *Infect Drug Resist* 2018;11:1027 (CC BY-NC) | https://pmc.ncbi.nlm.nih.gov/articles/PMC6071627/ | 46 M, 85 kg, post-neurosurgical meningitis. 1 g q8h for 5 days. Peak 77.1 / trough 63.6, plus 61.5 at 26 h post-dose. SCr 1.2 to 3.05 to ~9.4 before HD on day 12. | C: one level and most SCr points digitised from Fig. 1; sample times assumed |
| ext06 | Jones TE et al. *Br J Clin Pharmacol* 2012;74:1063 (free PMC, publisher copyright) | https://pmc.ncbi.nlm.nih.gov/articles/PMC3522820/ | 54 F, ~150 kg. 2 g q12h; 17 doses over 10 days with 36 h missed. 4 levels (14.2 at 11 h; 54.8/46.2/29.6 after stopping). AKI SCr 65 to 252 umol/L. Contrast given at presentation. | C: missed-dose slots estimated from the figure (±12 h); text and figure SCr days disagree |
| ext07 | Abuhasna S, Al Jundi AH. *J Anaesthesiol Clin Pharmacol* 2011;27:531 (CC BY-NC-SA) | https://pmc.ncbi.nlm.nih.gov/articles/PMC3214562/ | 47 M, 158 kg / 173 cm, ICU, sleeve-gastrectomy leak, sepsis. 1.5 g q12h over 3 h, then q24h. Day-6 peak 32.4 / trough 24.8; peak 22.7 one week later. SCr 87 to 187 umol/L. | C: time of the AKI SCr unknown (placed at 120 h); start of q24h assumed |
| ext08 | Date J et al. *J Pharm Health Care Sci* 2025;11:23 (CC BY) | https://pmc.ncbi.nlm.nih.gov/articles/PMC11927355/ | 89 M, 36.5 kg (estimated). 1 g load, then 500 mg q12h, then 1250 mg q24h; 1 h infusions stated. 2 peak/trough pairs with a stated sampling rule. SCr 0.54. Bayesian AUC 356 then 472. | B: start clock time and switch hour (84 vs 96 h) assumed; 1250 mg infusion time assumed |
| ext09 | Nakazono K et al. *IDCases* 2024;37:e02035 (CC BY-NC-ND) | https://pmc.ncbi.nlm.nih.gov/articles/PMC11326916/ | 61 F, 42 kg / 145 cm, ICU, MRSA shunt meningitis. 1 g q12h, 1 g q8h, 1.25 g q8h, then 1 g q8h over 30 days. 4 troughs + 1 peak (text values). AUC/MIC. No AKI. | C: q12h-to-q8h switch date taken from the figure; sample clock times assumed; ~9 more levels in Fig. 1 not digitised |
| ext10 | RxKinetics, "Vancomycin fiasco" web case (undated, no author) | https://www.rxkinetics.com/vanfiasco.html | 86 F, 64.3 kg / 165 cm, prosthetic knee infection. 5 regimens over 31 days. 7 peak/trough pairs. Single SCr 0.9. | C: only date ranges given, so the whole dosing grid and sample times were reconstructed. Not peer reviewed; lowest confidence |
| ext11 | Alomair SM et al. *IDCases* 2025;42:e02437 (CC BY-NC-ND) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12704323/ | 47 M, 53.2 kg (from mg/kg), ICU septic shock, HFrEF, DM, MRSA bacteraemia/osteomyelitis. Admission AKI (SCr 299 umol/L) recovered to 23-35 umol/L. 12 timed + 2 random levels (umol/L converted to mg/L), daily SCr/WBC/CRP for days 1-28. Pharmacist titration. | C: day-level before/after table turned into a q12h/q24h clock grid; 2 random levels dropped; a day-28 level looks spurious |

## Summary of the set

| attribute | count | cases |
|---|---|---|
| total | 11 | |
| ICU | 6 | ext01, ext02, ext03, ext07, ext09, ext11 |
| ward | 5 | ext04, ext05, ext06, ext08, ext10 (ward setting assumed for ext04/06/08/10, not stated) |
| obese (BMI ≥30 or ≥120 kg) | 4 | ext01 (BMI 30.9), ext04 (31.9), ext06 (~150 kg), ext07 (158 kg, BMI 52.8) |
| ARC (CrCl/eGFR >130) | 3 (+1) | ext01, ext02, ext03 documented; ext11 has eGFR >250 only because of very low SCr in a bed-bound patient, so it is formula-ARC, not measured |
| AKI developing during therapy | 3 (+1) | ext04, ext05, ext06; ext07 has AKI but its timing is unknown. ext11 had AKI at admission that resolved |
| continuous infusion | 0 | none found with usable data |
| loading dose | 2 | ext01 (2 g), ext08 (1 g = 27 mg/kg) |
| elderly ≥80 y | 2 | ext08 (89 y, 36.5 kg), ext10 (86 y) |
| low weight <55 kg | 3 | ext08 (36.5), ext09 (42), ext11 (53.2) |
| ≥4 measured levels | 7 | ext01, ext05, ext06, ext08, ext09, ext10, ext11 |
| ≥3 SCr values | 5 | ext01, ext02, ext04, ext05, ext06 (ext11 has 23) |
| MRSA | 3 | ext03, ext09, ext11 |
| quality B / C | 1 / 10 | B: ext08 |

## Sources found but not used

**Data with confounding issues**
- Pokhriyal 2024, *Cureus* (PMC11230609). The persistently "high" levels were assay interference (HPLC undetectable). Using them would be wrong.

**Fewer than 2 timed levels, or no weight**
- Shah-Khan 2011, *Int J Nephrol* (PMC3118644): one level, and HD from day 4.
- Luque 2017, *JASN* (PMC5461798): continuous-infusion index case, but one level and no weight.
- Xu 2022, *WJCC* (PMC9254177): 240 kg patient with only one timed level before CRRT.
- Sakai 2024, *Case Rep Infect Dis* (PMC11211007): one trough per episode.
- Nakatani 2022, *Clin Case Rep* (PMC9347319): 5 troughs, but no weight and daily dose given only as "2-3 g/day".
- Majeed 2025, *Cureus* (PMC12019768): 5 levels and daily SCr, but no weight, and vancomycin was started at another hospital.
- Kannan 2022, *Front Med* (PMC9193386): one trough.
- Fu 2021, *IDR* (PMC8257023): one trough, no weight.
- Zeng 2026, *IDCases* (PMC13324494): ARC case, but troughs undated.
- Vora 2016 (PMC5023302), Kim 2021 (PMC7840321), Grabie 2023 (PMC10711348), Lin 2023 (PMC10291012), Wu 2024 (PMC11149228), Ganaja 2024 (PMC10893518), Tulic 2025 (PMC12295436), Alfayoumi 2025 (PMC12789986): no doses, or no or untimed levels.

**Dialysis or CRRT during the window (excluded by rule)**
- Frontiers 2021 CVVH (PMC8695924)
- JPHCS 2023 CHDF (PMC10150540)
- Clin Kidney J 2024 (PMC11181855)
- PLoS One 2019 online-HDF dataset (S1 Data)

**Aggregate or parameter-only data**
- Onor 2020, *Drugs R D* (PMC7221031)
- Taheri 2018, *Iran J Pharm Res* (PMC6447877): continuous vs intermittent infusion. Gives per-patient PK parameters only, no concentrations or times.
- Zukaitiene 2025, *Medicina* (PMC12654646): per-patient data is in supplements; no weights or dose times in the text.
- Large TDM cohorts: Leiden/InsightRx, DALI, Pharmaceutics 2022.

**Not open access, or paediatric**
- Udy 2010 and Lonsdale 2013 (ARC continuous-infusion case reports): not open access.
- Goboova 2015: patient was 16 years old.
- Paediatric ARC continuous-infusion case, *EJHP* 2024.

**Teaching material**
- University of Iowa "Vancomycin Cases.pdf": HTTP 401, needs login.
- Stony Brook continuous-infusion pharmacist handout: no patient example.
- Renal Fellow Network case 16: no weight or dose times.

**Open datasets**
- No openly licensed individual-patient vancomycin TDM dataset was found on Zenodo, Figshare, Dryad or GitHub.
- eICU and MIMIC-derived sets were excluded by rule.
