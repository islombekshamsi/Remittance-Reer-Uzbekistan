"""basket.py - why does the link show up in the trade-weighted rate only? Rebuilds Uzbekistan's REER from raw data and tests
every partner, random baskets of partners, and the chance of detecting the same effect in a single rate. 2017Q4-2025Q1, 28 usable quarters.
Bilateral real rates (up = som appreciation): IMF CPI and period-average exchange rates (DBnomics), BIS CPI for Russia, FRED ruble rate; weights: total trade
2018-2023, IMF Direction of Trade. The Kazakh CPI jumps in January 2020 (change of base): that month's change is set to the mean of the two
neighbouring months. Writes results/basket_*.csv."""
from ecm_sensitivity import *

rng = np.random.default_rng(606); OFF = ROOT / "data/official"; EU = ["DE", "FR", "IT", "LT", "LV", "NL", "AT", "ES", "BE"]
def qm(x):
    x = x.copy(); x.index = pd.to_datetime(x.index).to_period("M"); g = x.groupby(x.index.asfreq("Q")); return g.mean()[g.count() == 3]
def rates(d):
    c = pd.read_csv(OFF / "partners_cpi_monthly.csv", index_col=0); f = pd.read_csv(OFF / "partners_fx_monthly.csv", index_col=0)
    k = np.log(c.KZ).diff(); print("Kazakh CPI jump", round(k["2020-01"], 3)); k["2020-01"] = (k["2019-12"] + k["2020-02"]) / 2; c["KZ"] = np.exp(k.fillna(0).cumsum())
    c["RU"] = pd.read_csv(OFF / "bis_cpi_russia_monthly.csv", index_col=0).RU.reindex(c.index)
    uz = qm(pd.read_csv(OFF / "imf_cpi_monthly.csv", index_col=0)[["UZ"]]).UZ; som = qm(pd.read_csv(OFF / "imf_fx_monthly.csv", index_col=0)[["UZ"]]).UZ
    c, f = qm(c), qm(f); f["US"] = 1.; f["RU"] = d.rub
    for e in EU: f[e] = 1 / f.U2 if f.U2.mean() > 1 else f.U2
    q = pd.DataFrame({j: np.log(uz / som) - np.log(c[j] / f[j]) for j in c.columns if j in f}); q = q.loc["2017Q1":"2025Q1"]; bad = q.columns[q.loc["2017Q3":].isna().any()]; print("dropped, incomplete:", list(bad)); q = q.drop(columns=bad)
    t = pd.read_csv(OFF / "uz_trade_by_partner.csv"); t["v"] = t.exports_musd + t.imports_musd; w = t.groupby("partner").v.sum(); return q, w[q.columns], w["W00"]
class Fast:
    """error-correction model of ecm_sensitivity.fit for one outcome and many artificial remittance series at once"""
    def __init__(s, d, F, tr): s.d, s.tr, s.F = d, tr, F; s.det = np.column_stack([d[c].values for c in Q] + [np.ones(len(d))] + ([d.trend.values] if tr else []))
    def t(s, y, R):
        R = np.atleast_2d(R); T = len(y); i = np.arange(2, T); dy = np.diff(y); dR = np.diff(R, axis=1); D = np.column_stack([y[i - 1], dy[i - 2], s.det[i]])
        X = np.concatenate([R[:, i - 1, None], dR[:, i - 1, None], dR[:, i - 2, None], np.repeat(D[None], len(R), 0)], 2); Y = dy[i - 1]
        A = np.linalg.inv(X.transpose(0, 2, 1) @ X); b = np.einsum("kij,kj->ki", A, X.transpose(0, 2, 1) @ Y); u = Y - np.einsum("kij,kj->ki", X, b); s2 = (u ** 2).sum(1) / (len(Y) - X.shape[2])
        return b[:, 0], b[:, 0] / np.sqrt(s2 * A[:, 0, 0]), b[:, 3]
    def test(s, y):
        b, t, e = s.t(y, s.d.lrem.values); z = np.abs(s.t(y, s.F)[1]); return dict(theta=b[0], ect=e[0], longrun=-b[0] / e[0], t=t[0], crit=np.quantile(z, .95), p=(1 + (z >= abs(t[0])).sum()) / (len(z) + 1))
if __name__ == "__main__":
    d = load(); q, w, world = rates(d); print(q.shape[1], "partners, share of trade", round(w.sum() / world, 3)); print((w / w.sum()).sort_values(ascending=False).head(12).round(3).to_dict())
    W = w / w.sum(); own = q @ W; s = d["2017Q4":"2025Q1"].copy(); a = own.loc[s.index]; b = s.lreer
    print("own vs Bruegel: corr of levels %.3f, of quarterly changes %.3f, sd of gap %.4f" % (np.corrcoef(a, b)[0, 1], np.corrcoef(a.diff().dropna(), b.diff().dropna())[0, 1], (a - b).std()))
    y = lambda x: np.exp(x).groupby(x.index.year).mean(); z = pd.DataFrame({"own": y(own.loc["2018Q1":"2024Q4"]), "bruegel": y(d.lreer["2018Q1":"2024Q4"]), "dollar": y(q.US.loc["2018Q1":"2024Q4"]), "imf_staff": pd.Series({2020: 65.5, 2021: 65.3, 2022: 62.3, 2023: 59.9, 2024: 56.9})}); print((100 * z / z.loc[2020]).round(1).to_string()); z.to_csv(OUT / "basket_annual.csv")
    print("som per dollar and prices", (100 * (q.loc["2024Q4", ["US", "RU", "KZ", "CN", "TR", "DE"]] - q.loc["2020Q1", ["US", "RU", "KZ", "CN", "TR", "DE"]])).round(1).to_dict())
    F = np.array([fake2(s, "lrem").values for _ in range(1999)]); R = []; K = {tr: Fast(s, F, tr) for tr in (0, 1)}
    print("check against ecm_sensitivity", spec("x", s, trend=0, reps=200)["t"], K[0].test(b.values)["t"])
    S = {"Bruegel REER": b, "Rebuilt REER, trade weights": a, "Rebuilt REER, equal weights": q.loc[s.index].mean(axis=1), "Euro area": q.loc[s.index, "DE"]}
    for lab, dr in (("without China", ["CN"]), ("without Russia", ["RU"]), ("without Kazakhstan", ["KZ"]), ("without Turkey", ["TR"]), ("without the euro area", EU), ("without Russia and Kazakhstan", ["RU", "KZ"])):
        v = W.drop([x for x in dr if x in W]); S["Rebuilt, " + lab] = q.loc[s.index, v.index] @ (v / v.sum())
    for tr in (0, 1):
        for n, x in S.items(): R.append(dict(outcome=n, trend=tr, **K[tr].test(x.values)))
        for j in q: R.append(dict(outcome="partner " + j, trend=tr, weight=W[j], sd_change=q[j].loc[s.index].diff().std(), **K[tr].test(q[j].loc[s.index].values)))
    R = pd.DataFrame(R); R.to_csv(OUT / "basket_outcomes.csv", index=False); print(R[~R.outcome.str.startswith("partner")].round(3).to_string())
    P = R[R.outcome.str.startswith("partner")]; print(P.groupby("trend").apply(lambda g: pd.Series(dict(n=len(g), positive=(g.theta > 0).sum(), sig=(g.p < .05).sum(), sig_pos=((g.p < .05) & (g.theta > 0)).sum(), median_theta=g.theta.median(), median_p=g.p.median())))); print(P.sort_values("weight", ascending=False).groupby("trend").head(10)[["outcome", "trend", "weight", "sd_change", "theta", "ect", "p"]].round(3).to_string())
    B = []
    for k in (1, 2, 3, 5, 10, 20, 30):
        for r in range(300):
            j = rng.choice(q.columns, k, replace=False, p=W.values if k <= 10 else None); v = W[j] / W[j].sum(); x = (q.loc[s.index, j] @ v).values
            for tr in (0, 1): B.append(dict(k=k, trend=tr, sd=np.diff(x).std(), **K[tr].test(x)))
    B = pd.DataFrame(B); B.to_csv(OUT / "basket_random.csv", index=False); print(B.assign(sig=(B.p < .05) & (B.theta > 0), pos=B.theta > 0).groupby(["trend", "k"])[["sig", "pos", "theta", "p", "sd"]].agg("mean").round(3).to_string())
    # the same true effect, seen through each exchange rate
    O = []
    for tr in (0, 1):
        k = K[tr]; y0, r0 = b.values, s.lrem.values; T = len(y0); i = np.arange(2, T); dy, dr = np.diff(y0), np.diff(r0); X = np.column_stack([y0[i - 1], r0[i - 1], dy[i - 2], dr[i - 1], dr[i - 2], k.det[i]]); c = np.linalg.lstsq(X, dy[i - 1], rcond=None)[0]; u = dy[i - 1] - X @ c; sg = np.sqrt(u @ u / (len(i) - X.shape[1])); G = F[:499]; hit = {}
        for m in range(400):
            v = [y0[0], y0[1]]; r = r0
            for h in range(2, T): v.append(v[-1] + c @ np.r_[v[-1], r[h - 1], v[-1] - v[-2], r[h] - r[h - 1], r[h - 1] - r[h - 2], k.det[h]] + sg * rng.standard_normal())
            v = np.array(v)
            for n, wd in [("Bruegel REER", 0 * b)] + [(j, q[j].loc[s.index] - b) for j in ("US", "RU", "CN", "KZ", "TR", "DE")] + [("Rebuilt REER", a - b)]:
                x = v + wd.values; t = abs(k.t(x, r)[1][0]); hit.setdefault(n, []).append(t > np.quantile(np.abs(k.t(x, G)[1]), .95))
        for n, h in hit.items(): O.append(dict(trend=tr, outcome=n, detect=np.mean(h)))
    O = pd.DataFrame(O); O.to_csv(OUT / "basket_power.csv", index=False); print(O.pivot(index="outcome", columns="trend", values="detect").round(3).to_string())
