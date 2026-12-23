"""placebo_inference.py - finite-sample p-values: replace remittances by artificial series
unrelated to the REER and re-run the same regression. Seeded; writes results/*.csv."""
from robustness import *
rng = np.random.default_rng(4242)

def fake(d):
    """random walk with each regime's own drift and volatility, plus the actual seasonal pattern"""
    out = pd.Series(np.nan, index=d.index); lev = None
    for m in ([d.index < "2017Q4", d.index >= "2017Q4"] if d.post.nunique() > 1 else [np.ones(len(d), bool)]):
        s = d[m]; r = desea(s.lrem, s); seas = s.lrem - r; dr = r.diff().dropna().values
        e = dr.mean() + dr.std(ddof=1) * rng.standard_normal(len(s)); e[0] = r.iloc[0] if lev is None else lev + e[0]
        w = np.cumsum(np.r_[e[0], e[1:]]); lev = w[-1]; out[m] = w + seas.values
    return out

def fastfit(y, X, L=4):
    XX = np.linalg.pinv(X.T @ X); b = XX @ X.T @ y; u = (y - X @ b)[:, None] * X; S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    n, k = X.shape; return b, XX @ S @ XX * n / (n - k)

def design_dols(d, xs, det, k=1):
    X = {"rem": d[xs[0]]}
    for v in xs[1:]: X[v] = d[v]
    for v in xs:
        for j in range(-k, k + 1): X[f"{v}{j}"] = d[v].diff().shift(-j)
    for c in Q + list(det): X[c] = d[c]
    X = pd.DataFrame(X); X["c"] = 1.; return X, np.array([c == "rem" for c in X.columns], float)

def design_diff(d, lags, ctrl, post_only=None):
    dr = d.lrem.diff(); X = {f"r{j}": dr.shift(j) for j in range(lags + 1)}
    for c in ctrl: X["d" + c] = d[c].diff()
    for c in Q: X[c] = d[c]
    X = pd.DataFrame(X); X["c"] = 1.; return X, np.array([c[0] == "r" and c[1:].isdigit() for c in X.columns], float)

def run(full, a, b, y, build, reps=4999, drop=()):
    """build on the full panel (so lags reach back), then restrict to a..b"""
    def one(d):
        X, R = build(d); Z = pd.concat([y.rename("y"), X], axis=1).loc[a:b]; Z = Z[~Z.index.isin(pd.PeriodIndex(list(drop), freq="Q"))].dropna()
        B, V = fastfit(Z.y.values, Z.drop(columns="y").values); return R @ B, np.sqrt(R @ V @ R), len(Z), X.shape[1]
    est, se, n, k = one(full); t = est / se; ts = np.empty(reps); es = np.empty(reps)
    for i in range(reps):
        f = full.copy(); f["lrem"] = fake(full); e, s, *_ = one(f); ts[i] = e / s; es[i] = e
    c = np.quantile(np.abs(ts), .95)
    return dict(b=est, se=se, n=n, k=k, t=t, p_hac=2 * stats.t.sf(abs(t), n - k), p_placebo=(1 + (np.abs(ts) >= abs(t)).sum()) / (reps + 1), crit95=c, lo=est - c * se, hi=est + c * se)

if __name__ == "__main__":
    d = load(); post = d["2017Q4":]; pre = d[:"2017Q2"]; C = ("lgold", "lrub"); X3 = ["lrem", "lgold", "lrub"]; rows = []
    for nm, s in [("pre", pre), ("post", post)]:
        for lab, xs in [("bivariate", ["lrem"]), ("controls", X3)]:
            for det in ([], ["trend"]):
                rows.append(dict(kind="level", sample=nm, model=lab + ("+trend" if det else ""), **run(s, s.index[0], s.index[-1], s.lreer, lambda q, xs=xs, det=det: design_dols(q, xs, det))))
    dy = {v: d[v].diff() for v in ("lreer", "lneer", "lrp")}
    for nm, a, b in [("pre", "2008Q2", "2017Q1"), ("post", "2018Q1", "2026Q2")]:
        for L in (0, 2):
            rows.append(dict(kind="diff", sample=nm, model=f"REER, lags 0-{L}", **run(d, a, b, dy["lreer"], lambda q, L=L: design_diff(q, L, C))))
        for v, l in (("lneer", "NEER"), ("lrp", "relative prices")): rows.append(dict(kind="diff", sample=nm, model=f"{l}, lags 0-2", **run(d, a, b, dy[v], lambda q: design_diff(q, 2, C))))
    ex22 = [f"2022Q{i}" for i in (1, 2, 3, 4)] + ["2023Q1"]
    rows.append(dict(kind="diff", sample="post", model="REER, lags 0-2, no 2022", **run(d, "2018Q1", "2026Q2", dy["lreer"], lambda q: design_diff(q, 2, C), drop=ex22)))
    rows.append(dict(kind="diff", sample="post", model="REER, lags 0-2, from 2019", **run(d, "2019Q1", "2026Q2", dy["lreer"], lambda q: design_diff(q, 2, C))))
    rows.append(dict(kind="diff", sample="post", model="REER, lags 0-2, no controls", **run(d, "2018Q1", "2026Q2", dy["lreer"], lambda q: design_diff(q, 2, ()))))
    r = pd.DataFrame(rows); r.to_csv(OUT / "placebo_inference.csv", index=False); print(r.round(3).to_string())
