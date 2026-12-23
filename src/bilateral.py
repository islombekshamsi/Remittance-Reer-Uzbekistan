"""bilateral.py - is the post-unification link in the dollar rate, the ruble rate, or only the trade-weighted REER?
Bilateral real rates (up = som appreciation) from CBU exchange rates (first-of-month, averaged by quarter), IMF CPI for Uzbekistan
and the US, BIS CPI for Russia. Kazakhstan is left out: its IMF price index has an unspliced base change in January 2020. Same sample for every outcome. Also: denomination of remittances. Writes results/bilateral.csv."""
from ecm_sensitivity import *
rng = np.random.default_rng(515); OFF = ROOT / "data/official"
def qm(p, **k):
    x = pd.read_csv(p, index_col=0, **k); x.index = pd.to_datetime(x.index).to_period("M"); g = x.groupby(x.index.asfreq("Q")); return g.mean()[g.count() == 3]
if __name__ == "__main__":
    d = load(); c = qm(OFF / "imf_cpi_monthly.csv"); ru = qm(OFF / "bis_cpi_russia_monthly.csv").RU; fx = qm(ROOT / "data/raw/cbu_fx_MS_2010-01-01_2026-03-01.csv")
    d["lusd"] = np.log(c.UZ / c.US / fx.USD); d["lrubr"] = np.log(c.UZ / ru / fx.RUB)
    pf = qm(OFF / "imf_fx_monthly.csv")
    for k, v in (("CN", "lcny"), ("TR", "ltry")): d[v] = np.log(c.UZ / c[k] * pf[k] / fx.USD)
    d["lrem_rub"] = d.lrem + np.log(d.rub) + np.log(d.uscpi) - np.log(ru.reindex(d.index)); print("last quarter usable", d[["lusd", "lrubr"]].dropna().index[-1])
    s = d["2017Q4":"2025Q1"].copy(); print(s[["lreer", "lusd", "lrubr", "lcny", "ltry"]].isna().sum().to_dict(), len(s)); print("log change x100, 2017Q4-2025Q1", (100 * (s.iloc[-1] - s.iloc[0])[["lreer", "lusd", "lrubr", "lcny", "ltry", "lneer", "lrp"]]).round(1).to_dict()); B = ["lusd", "lrubr", "lcny", "ltry"]; D = s[["lreer"] + B].diff().dropna(); m = sm.OLS(D.lreer, sm.add_constant(D[B])).fit(); print("implied weights", m.params.round(3).to_dict(), "R2", round(m.rsquared, 3)); R = []
    for tr in (0, 1):
        for y, l in (("lreer", "REER, 120 partners"), ("lusd", "real rate vs US dollar"), ("lrubr", "real rate vs ruble"), ("lcny", "real rate vs yuan"), ("ltry", "real rate vs lira")):
            x = spec(l, s, y=y, trend=tr); x["trend"] = tr; R.append(x)
        x = spec("REER, dollar and ruble rates held fixed", s, trend=tr, ctrl=("lusd", "lrubr"), lctrl=("lusd", "lrubr")); x["trend"] = tr; R.append(x)
        x = spec("REER, remittances in real rubles", s, v="lrem_rub", trend=tr); x["trend"] = tr; R.append(x)
    R = pd.DataFrame(R); R.to_csv(OUT / "bilateral.csv", index=False); print(R[["spec", "trend", "n", "ect", "lx", "t", "crit", "longrun", "p", "ac1"]].round(3).to_string())
