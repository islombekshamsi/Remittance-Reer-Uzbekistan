"""robustness.py - stress tests of the post-2017 association. Seeded; writes results/*.csv."""
from analysis import *
rng = np.random.default_rng(777)
X3 = ["lrem", "lgold", "lrub"]

def eg_det(s, xs, trend, drift, reps=5000):
    T = len(s); D = np.column_stack([np.ones(T)] + [s[c].values for c in Q] + ([s.trend.values] if trend else []))
    st = lambda Y, XX: adf_t(resid(Y, np.column_stack([D, XX])))
    t = st(s.lreer.values, s[xs].values)
    mu = [(s[v].iloc[-1] - s[v].iloc[0]) / (T - 1) if drift else 0. for v in ["lreer"] + xs]
    sd = [s[v].diff().std() for v in ["lreer"] + xs]
    sim = []
    for _ in range(reps):
        W = np.cumsum(np.array(mu) + rng.standard_normal((T, len(mu))) * np.array(sd), 0); sim.append(st(W[:, 0], W[:, 1:]))
    return t, (np.array(sim) <= t).mean()

def gh_trans(d, xs, reps=1000):
    """Gregory-Hansen again, with the transition quarter 2017Q3 dummied out."""
    T = len(d); S = np.column_stack([np.ones(T)] + [d[c].values for c in Q] + [d.trans.values]); lo, hi = int(.15 * T), int(.85 * T)
    def st(Y, XX):
        o = []
        for b in range(lo, hi):
            p = (np.arange(T) >= b).astype(float)[:, None]; o.append(adf_t(resid(Y, np.column_stack([S, XX, p, p * XX])), 2))
        i = int(np.argmin(o)); return o[i], lo + i
    t, b = st(d.lreer.values, d[xs].values)
    sim = np.array([st(rng.standard_normal(T).cumsum(), rng.standard_normal((T, len(xs))).cumsum(0))[0] for _ in range(reps)])
    return t, str(d.index[b]), (sim <= t).mean()

def static_t(s, xs, trend, rem):
    X = np.column_stack([rem, np.ones(len(s))] + [s[c].values for c in xs[1:] + Q] + ([s.trend.values] if trend else []))
    m = sm.OLS(s.lreer.values, X).fit(cov_type="HAC", cov_kwds=dict(maxlags=4, use_correction=True), use_t=True); return m.params[0], m.tvalues[0], m.pvalues[0]

def placebo(s, xs, trend, reps=4999):
    """How often does a fake remittance series (random walk with the actual drift
    and volatility, unrelated to the REER) give a |t| as large as the real one?"""
    r = desea(s.lrem, s).values; dr = np.diff(r); b, t, p = static_t(s, xs, trend, s.lrem.values)
    ts = np.array([static_t(s, xs, trend, np.r_[r[0], r[0] + np.cumsum(dr.mean() + dr.std() * rng.standard_normal(len(dr)))])[1] for _ in range(reps)])
    return b, t, p, (np.abs(ts) >= abs(t)).mean(), (np.abs(ts) > stats.t.ppf(.975, len(s) - 5)).mean()

def diffs(d, y, lags=2, ctrl=("lgold", "lrub")):
    X = pd.DataFrame(index=d.index); dr = d.lrem.diff(); po = (d.index >= "2018Q1").astype(float)
    for j in range(lags + 1): X[f"pre{j}"] = dr.shift(j) * (1 - po); X[f"post{j}"] = dr.shift(j) * po
    for c in ctrl: X["d" + c] = d[c].diff()
    for c in Q: X[c] = d[c]
    X["po"] = po
    for e in ("2017Q2", "2017Q3", "2017Q4"): X["i" + e] = (d.index == e).astype(float)
    X = sm.add_constant(X); Z = pd.concat([d[y].diff().rename("y"), X], axis=1).dropna()
    m = sm.OLS(Z.y, Z.drop(columns="y")).fit(cov_type="HAC", cov_kwds=dict(maxlags=4, use_correction=True), use_t=True); out = dict(y=y, n=int(m.nobs))
    for g in ("pre", "post"):
        w = m.t_test(np.array([float(c.startswith(g)) for c in m.params.index])); ci = np.ravel(w.conf_int())
        out.update({g + "_sum": float(w.effect[0]), g + "_p": float(w.pvalue), g + "_lo": ci[0], g + "_hi": ci[1]})
    return out

if __name__ == "__main__":
    d = load(); pre, post = d[:"2017Q2"], d["2017Q4":]
    r = []
    for nm, s in [("pre", pre), ("post", post)]:
        for lab, xs in [("bivariate", ["lrem"]), ("controls", X3)]:
            for tr in (0, 1):
                t, p = eg_det(s, xs, tr, 1); r.append(dict(sample=nm, model=lab, trend=tr, adf=t, p_drift_null=p))
    r = pd.DataFrame(r); r.to_csv(OUT / "eg_drift.csv", index=False); print(r.round(3).to_string())
    g = pd.DataFrame([dict(model=l, **dict(zip(("stat", "brk", "p"), gh_trans(d, xs)))) for l, xs in [("bivariate", ["lrem"]), ("controls", X3)]])
    g.to_csv(OUT / "gh_transition.csv", index=False); print(g.round(3).to_string())
    p = pd.DataFrame([dict(sample=n, model=l, trend=tr, **dict(zip(("b", "t", "p_hac", "p_placebo", "size_at_5pct"), placebo(s, xs, tr))))
                      for n, s in [("pre", pre), ("post", post)] for l, xs in [("bivariate", ["lrem"]), ("controls", X3)] for tr in (0, 1)])
    p.to_csv(OUT / "placebo.csv", index=False); print(p.round(3).to_string())
    f = pd.DataFrame([diffs(d, y) for y in ("lreer", "lneer", "lrp")]); f.to_csv(OUT / "differences.csv", index=False); print(f.round(3).to_string())
    R = []
    for nm, s, xs, det in [("post, bivariate + trend", post, ["lrem"], ["trend"]), ("post, supplementary line + trend", post, ["lsup"], ["trend"]), ("post, bivariate + trend + 2022 dummy", post, ["lrem"], ["trend", "w22"]), ("post, trend, to 2024Q4", d["2017Q4":"2024Q4"], ["lrem"], ["trend"]), ("post from 2018Q4, bivariate + trend", d["2018Q4":], ["lrem"], ["trend"]), ("pre, bivariate + trend", pre, ["lrem"], ["trend"]), ("pre, bivariate", pre, ["lrem"], [])]:
        m, sp = dols(s, "lreer", xs, det=det); a = report(m, nm, xs[0], sp); a["k"] = len(m.params); a["trend_b"] = m.params.get("trend", np.nan); a["trend_p"] = m.pvalues.get("trend", np.nan); R.append(a)
    R = pd.DataFrame(R); R.to_csv(OUT / "dols_trend.csv", index=False); print(R.round(3).to_string())
    B = []
    for nm, s in [("pre", pre), ("post", post)]:
        for case, tr in [(3, "c"), (5, "ct")]:
            y = s.lreer.copy(); X = s[["lrem"]].copy(); y.index = y.index.to_timestamp(); X.index = y.index; F = s[Q].copy(); F.index = y.index
            best = min((UECM(y, p, X, {"lrem": qx}, trend=tr, fixed=F).fit() for p in (1, 2) for qx in (1, 2)), key=lambda m: m.aic)
            bt = best.bounds_test(case=case); o = best.model; u = best
            B.append(dict(sample=nm, case=case, order=str((max(o.ar_lags), max(o.dl_lags["lrem"]))), F=float(bt.statistic), p_lower=bt.pvalue["lower"], p_upper=bt.pvalue["upper"], n=int(u.nobs)))
    B = pd.DataFrame(B); B.to_csv(OUT / "bounds.csv", index=False); print(B.round(3).to_string())
    print("post corr with trend: broad", np.corrcoef(desea(post.lrem, post), post.trend)[0, 1], "reer", np.corrcoef(post.lreer, post.trend)[0, 1])
    s = post; res = lambda v: sm.OLS(s[v], sm.add_constant(s[Q + ["trend"]])).fit().resid
    print("post detrended corr", np.corrcoef(res("lreer"), res("lrem"))[0, 1], "pre", end=" "); s = pre; print(np.corrcoef(res("lreer"), res("lrem"))[0, 1])
    yr = lambda v, a, b: (d[v][b] - d[v][a]) * 100
    for a, b in [("2008Q1", "2017Q2"), ("2017Q2", "2017Q4"), ("2017Q4", "2026Q2"), ("2017Q4", "2018Q4"), ("2018Q4", "2026Q2"), ("2021Q4","2022Q4")]: print(a, b, {v: round(yr(v, a, b), 1) for v in ["lreer", "lneer", "lrp"]})
