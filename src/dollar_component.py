"""dollar_component.py - splits the REER into the som against the dollar and the dollar against the other partners. Remittances to Uzbekistan cannot
move the second part, so a link there is a coincidence. Also: alternative weights for the rebuilt REER.
2017Q4-2025Q1. Writes results/dollar_component.csv, weights.csv."""
from basket import *
from scipy.optimize import nnls
if __name__ == "__main__":
    d = load(); q, w, world = rates(d); W = w / w.sum(); s = d["2017Q4":"2025Q1"].copy(); ix = s.index; b = s.lreer; Q0 = q.loc[ix]; rng2 = np.random.default_rng(4)
    F = np.array([fake2(s, "lrem").values for _ in range(1999)]); K = {tr: Fast(s, F, tr) for tr in (0, 1)}
    t = pd.read_csv(OFF / "uz_trade_by_partner.csv"); g = lambda y0, y1, cols: (lambda z: z / z.sum())(t[t.year.between(y0, y1)].groupby("partner")[cols].sum().sum(axis=1)[q.columns])
    D, Db = Q0.diff().dropna(), b.diff().dropna(); A = np.vstack([D.values, 10 * np.ones(D.shape[1])]); nn = pd.Series(nnls(A, np.r_[Db.values, 10])[0], D.columns); print("weights that best reproduce Bruegel:", nn[nn > .01].sort_values(ascending=False).round(3).to_dict(), "sum", nn.sum().round(3), "corr", np.corrcoef(D @ nn, Db)[0, 1].round(3))
    wt = {"total trade 2018-2023": W, "imports 2018-2023": g(2018, 2023, ["imports_musd"]), "exports 2018-2023": g(2018, 2023, ["exports_musd"]), "total trade 2018-2019": g(2018, 2019, ["exports_musd", "imports_musd"]), "total trade 2022-2023": g(2022, 2023, ["exports_musd", "imports_musd"]), "fitted to Bruegel": nn / nn.sum()}
    R = []
    for tr in (0, 1):
        for n, v in wt.items(): x = Q0 @ v; R.append(dict(weights=n, trend=tr, russia=v.get("RU", 0), china=v.get("CN", 0), corr_changes=np.corrcoef(x.diff().dropna(), Db)[0, 1], **K[tr].test(x.values)))
    R = pd.DataFrame(R); R.to_csv(OUT / "weights.csv", index=False); print(R.round(3).to_string())
    own = Q0 @ W; exR = W.drop("RU"); exR = exR / exR.sum(); ob = {"Bruegel REER": b, "som against the dollar": Q0.US, "dollar against partners (Bruegel)": b - Q0.US, "Rebuilt REER": own, "dollar against partners (rebuilt)": own - Q0.US, "Rebuilt REER without Russia": Q0[exR.index] @ exR, "dollar against partners without Russia": Q0[exR.index] @ exR - Q0.US,
          "dollar against yuan": Q0.CN - Q0.US, "dollar against euro": Q0.DE - Q0.US, "dollar against won": Q0.KR - Q0.US, "dollar against ruble": Q0.RU - Q0.US, "euro against yuan": Q0.CN - Q0.DE}
    R = [dict(outcome=n, trend=tr, change=100 * (x.iloc[-4:].mean() - x.iloc[1:5].mean()), sd=100 * x.diff().std(), **K[tr].test(x.values)) for tr in (0, 1) for n, x in ob.items()]
    R = pd.DataFrame(R); R.to_csv(OUT / "dollar_component.csv", index=False); print(R.round(3).to_string())
    c = pd.concat({"REER": Db, "som/dollar": Q0.US.diff(), "dollar/partners": (b - Q0.US).diff()}, axis=1).dropna(); print("share of REER variance (changes): som/dollar %.2f, dollar/partners %.2f" % tuple(np.cov(c["REER"], c[k])[0, 1] / c["REER"].var() for k in ("som/dollar", "dollar/partners")))
    print("REER with the dollar-against-partners part held fixed"); s2 = s.copy(); s2["usd_p"] = b - Q0.US
    for tr in (0, 1): print(tr, {k: round(v, 3) for k, v in spec("x", s2, trend=tr, ctrl=("usd_p",), lctrl=("usd_p",)).items() if k in ("lx", "longrun", "t", "p", "ect")})
