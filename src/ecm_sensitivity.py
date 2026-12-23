"""ecm_sensitivity.py - specification curve for the post-2017 error-correction model. Seeded; writes results/ecm_sensitivity.csv."""
from placebo_inference import *
rng = np.random.default_rng(31)
def ols(y, X):
    XX = np.linalg.inv(X.T @ X); b = XX @ X.T @ y; u = y - X @ b; return b, np.sqrt(np.diag(XX) * (u @ u) / (len(y) - X.shape[1])), u
def fit(s, y, rem, trend, ctrl=(), lctrl=(), drop=()):
    dy = s[y].diff(); dx = rem.diff()
    X = {"ly": s[y].shift(1), "lx": rem.shift(1), "dy1": dy.shift(1), "dx0": dx, "dx1": dx.shift(1), **{c: s[c] for c in Q}, "c": pd.Series(1., s.index)}
    for c in ctrl: X["d" + c] = s[c].diff()
    for c in lctrl: X["l" + c] = s[c].shift(1)
    if trend: X["trend"] = s.trend
    X = pd.DataFrame(X); Z = pd.concat([dy.rename("y"), X], axis=1); Z = Z[~Z.index.isin(pd.PeriodIndex(list(drop), freq="Q"))].dropna()
    b, se, u = ols(Z.y.values, Z.drop(columns="y").values); return b, se, len(Z), X.shape[1], u
def fake2(s, v):
    t = s.copy(); t["lrem"] = s[v]; return fake(t)
def spec(nm, s, y="lreer", v="lrem", reps=1999, **k):
    b, se, n, kk, u = fit(s, y, s[v], **k); t = b[1] / se[1]
    ts = np.array([(lambda r: r[0][1] / r[1][1])(fit(s, y, fake2(s, v), **k)) for _ in range(reps)])
    c = np.quantile(np.abs(ts), .95)
    return dict(spec=nm, n=n, k=kk, ect=b[0], ect_t=b[0] / se[0], lx=b[1], t=t, longrun=-b[1] / b[0], p=(1 + (np.abs(ts) >= abs(t)).sum()) / (reps + 1), crit=c, ac1=np.corrcoef(u[1:], u[:-1])[0, 1])
if __name__ == "__main__":
    d = load(); s = d["2017Q4":]; R = []; x22 = [f"2022Q{i}" for i in (1, 2, 3, 4)] + ["2023Q1"]
    for tr in (0, 1):
        T = " + trend" if tr else ""
        R += [spec("Baseline" + T, s, trend=tr), spec("Short-run gold and ruble" + T, s, trend=tr, ctrl=("lgold", "lrub")),
              spec("Long-run ruble" + T, s, trend=tr, ctrl=("lrub",), lctrl=("lrub",)), spec("Long-run gold" + T, s, trend=tr, ctrl=("lgold",), lctrl=("lgold",)),
              spec("Long-run gold and ruble" + T, s, trend=tr, ctrl=("lgold", "lrub"), lctrl=("lgold", "lrub")),
              spec("Personal transfers only" + T, s, v="ltr", trend=tr), spec("CBU supplementary line" + T, s, v="lsup", trend=tr), spec("Drop 2022Q1-2023Q1" + T, s, trend=tr, drop=x22),
              spec("From 2018Q4" + T, d["2018Q4":], trend=tr), spec("To 2024Q4" + T, d["2017Q4":"2024Q4"], trend=tr), spec("To 2021Q4" + T, d["2017Q4":"2021Q4"], trend=tr),
              spec("NEER as outcome" + T, s, y="lneer", trend=tr), spec("Relative prices as outcome" + T, s, y="lrp", trend=tr),
              spec("Pre-2017 sample" + T, d[:"2017Q2"], trend=tr)]
    R = pd.DataFrame(R); R.to_csv(OUT / "ecm_sensitivity.csv", index=False); print(R.round(3).to_string())
    # reverse direction: do remittances respond to the lagged REER gap?
    m = sm.OLS.from_formula if False else None
    y = s.lrem.diff(); X = pd.DataFrame({"lx": s.lrem.shift(1), "ly": s.lreer.shift(1), "dy1": s.lreer.diff().shift(1), "dx1": y.shift(1), **{c: s[c] for c in Q}, "trend": s.trend, "c": 1.}); Z = pd.concat([y.rename("y"), X], axis=1).dropna(); m = sm.OLS(Z.y, Z.drop(columns="y")).fit(); print("reverse", m.params[["lx", "ly", "dy1"]].round(3).to_dict(), m.pvalues[["ly", "dy1"]].round(3).to_dict(), "joint p", float(m.f_test("ly=0,dy1=0").pvalue))
    a, b = s.loc["2018Q1":"2018Q4"], s.loc["2025Q1":"2025Q4"]; print("2018->2025 log change x100", {v: round(100 * (b[v].mean() - a[v].mean()), 1) for v in ("lrem", "lsup", "lreer", "lneer", "lrp", "lgold")})
