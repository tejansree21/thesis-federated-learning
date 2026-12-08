"""Turn the CMS 'Medicare Inpatient Hospitals - by Provider and Service' CSVs into model-ready arrays (cms_data/prepared/).

Shared-preprocessing rule (a federated-averaging requirement): everything agreed across sites is fitted from a PUBLIC REFERENCE YEAR
(DY2019) that is never used for training or testing: the DRG vocabulary (top 200 DRGs by number of hospital rows), the scalers for
log discharges / log charge / log payment, the state and RUCA vocabularies. DY2023 is the training/validation year; DY2024 is the
temporal test year. Unknown DRGs map to one 'other' bucket. Rows are (hospital, DRG) averages and are not weighted by discharges.
Downloaded CSVs are only read as text, never executed.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "cms_data", "raw")
OUT = os.path.join(HERE, "..", "cms_data", "prepared")
N_DRG = 200
os.makedirs(OUT, exist_ok=True)


def load(year):
    d = pd.read_csv(os.path.join(RAW, f"inpatient_{year}.csv"), dtype=str, encoding="latin-1")
    for c in ["Tot_Dschrgs", "Avg_Submtd_Cvrd_Chrg", "Avg_Tot_Pymt_Amt", "Avg_Mdcr_Pymt_Amt"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["DRG_Cd"] = d["DRG_Cd"].str.strip()
    d["ruca"] = pd.to_numeric(d["Rndrng_Prvdr_RUCA"], errors="coerce").fillna(0).astype(float).astype(int)  # primary code; 0 = unknown
    n0 = len(d)
    d = d.dropna(subset=["Tot_Dschrgs", "Avg_Submtd_Cvrd_Chrg", "Avg_Tot_Pymt_Amt", "DRG_Cd", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_CCN"])
    d = d[(d.Tot_Dschrgs > 0) & (d.Avg_Submtd_Cvrd_Chrg > 0) & (d.Avg_Tot_Pymt_Amt > 0)]
    return d.reset_index(drop=True), n0 - len(d)


ref, _ = load(2019)
drgs = list(ref.DRG_Cd.value_counts().head(N_DRG).index)
states = sorted(ref.Rndrng_Prvdr_State_Abrvtn.unique())
rucas = sorted(set(ref.ruca))
stats = {"log_dschrgs": [float(np.log(ref.Tot_Dschrgs).mean()), float(np.log(ref.Tot_Dschrgs).std())],
         "log_charge": [float(np.log(ref.Avg_Submtd_Cvrd_Chrg).mean()), float(np.log(ref.Avg_Submtd_Cvrd_Chrg).std())],
         "log_payment": [float(np.log(ref.Avg_Tot_Pymt_Amt).mean()), float(np.log(ref.Avg_Tot_Pymt_Amt).std())]}
card = dict(reference_year=2019, n_drg_vocab=N_DRG, drg_vocab=drgs, states=states, ruca_values=rucas, scalers=stats, years={})
drg_ix = {c: i for i, c in enumerate(drgs)}
st_ix = {s: i for i, s in enumerate(states)}
ru_ix = {r: i for i, r in enumerate(rucas)}

for year in (2023, 2024):
    d, dropped = load(year)
    hosp_codes, hosp_ix = np.unique(d.Rndrng_Prvdr_CCN.to_numpy(), return_inverse=True)
    arr = dict(
        drg=d.DRG_Cd.map(lambda c: drg_ix.get(c, N_DRG)).to_numpy(np.int16),          # N_DRG = 'other'
        state=d.Rndrng_Prvdr_State_Abrvtn.map(lambda s: st_ix.get(s, -1)).to_numpy(np.int16),
        ruca=d.ruca.map(lambda r: ru_ix.get(r, 0)).to_numpy(np.int16),
        log_dschrgs=((np.log(d.Tot_Dschrgs) - stats["log_dschrgs"][0]) / stats["log_dschrgs"][1]).to_numpy(np.float32),
        log_charge=((np.log(d.Avg_Submtd_Cvrd_Chrg) - stats["log_charge"][0]) / stats["log_charge"][1]).to_numpy(np.float32),
        y=((np.log(d.Avg_Tot_Pymt_Amt) - stats["log_payment"][0]) / stats["log_payment"][1]).to_numpy(np.float32),
        hospital=hosp_ix.astype(np.int32),
    )
    assert (arr["state"] >= 0).all(), "a state absent from the 2019 reference vocabulary"
    hosp_state = np.zeros(len(hosp_codes), np.int16)
    hosp_state[arr["hospital"]] = arr["state"]
    np.savez_compressed(os.path.join(OUT, f"cms_{year}.npz"), hospital_codes=hosp_codes.astype("U12"), hospital_state=hosp_state, **arr)
    card["years"][str(year)] = dict(rows=len(d), dropped_rows=int(dropped), hospitals=int(len(hosp_codes)),
                                    other_drg_share=float((arr["drg"] == N_DRG).mean()))
    print(year, card["years"][str(year)], flush=True)
json.dump(card, open(os.path.join(OUT, "data_card.json"), "w"), indent=1)
print("n_features: A =", N_DRG + 1 + 1 + len(rucas), "| A_state =", N_DRG + 1 + 1 + len(rucas) + len(states), "| B = A + 1 | RUCA values", rucas)
