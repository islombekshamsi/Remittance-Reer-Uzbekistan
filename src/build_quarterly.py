"""build_quarterly.py - quarterly panel for the paper (2008Q1-2026Q2), official sources only.

Remittances = compensation of employees (credit) + personal transfers (credit), from the
Central Bank of Uzbekistan's standard presentation, 29 September 2026. This is the World Bank
definition of personal remittances. Nothing is interpolated.
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "official"
START, END = "2008Q1", "2026Q2"

def q(path):
    d = pd.read_csv(RAW / path, index_col=0); d.index = pd.PeriodIndex(d.index, freq="Q"); return d

def build():
    b, p = q("cbu_bop_standard_2026-09-29.csv"), q("prices_quarterly.csv")
    r = pd.read_csv(RAW / "bruegel_uz_reer_monthly.csv", index_col=0, parse_dates=True)
    r = r.groupby(r.index.to_period("Q")).mean()
    d = pd.DataFrame({"reer": r.reer_120, "neer": r.neer_120, "gold": p.gold_usd, "brent": p.brent_usd, "rub": p.rub_per_usd, "uscpi": p.us_cpi,
                      "comp": b.compensation_of_employees_credit, "trans_pers": b.personal_transfers_credit, "supp": b.personal_remittances_credit}).loc[START:END]
    d["rem"] = d.comp + d.trans_pers
    defl = d.uscpi / d.uscpi.loc["2017Q1":"2017Q4"].mean()
    d["lreer"], d["lneer"] = np.log(d.reer), np.log(d.neer); d["lrp"] = d.lreer - d.lneer
    d["lrem"], d["lsup"], d["ltr"] = np.log(d.rem / defl), np.log(d.supp / defl), np.log(d.trans_pers / defl)
    d["lgold"], d["lbrent"], d["lrub"] = np.log(d.gold / defl), np.log(d.brent / defl), np.log(d.rub)
    d["post"] = (d.index >= "2017Q4").astype(float); d["trans"] = (d.index == "2017Q3").astype(float)
    return d

if __name__ == "__main__":
    d = build(); assert d.notna().all().all() and len(d) == 74
    (ROOT / "data" / "processed").mkdir(exist_ok=True)
    d.to_csv(ROOT / "data" / "processed" / "panel_quarterly.csv", index_label="quarter"); print(d.shape)
