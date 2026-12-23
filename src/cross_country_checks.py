"""cross_country_checks.py - (1) wrong-country placebo: each REER against every other country's actual remittances;
(2) power of the placebo test when a true long-run effect exists; (3) other error-lag lengths and an AR(1)-growth placebo.
Writes results/swap.csv, cross_country_power.csv, cross_country_alt.csv."""
from cross_country import *
rng = np.random.default_rng(77)
def load():
    d = pd.read_csv(ROOT / "data/official/wb_panel_annual.csv"); m = pd.read_csv(ROOT / "data/raw/us_cpi.csv", index_col=0, parse_dates=True).iloc[:, 0]
    m = pd.to_numeric(m, errors="coerce"); d["r"] = np.log(d.remit_musd / d.year.map(m.groupby(m.index.year).mean())); d["q"] = np.log(d.reer)
    g = {c: longest(x).set_index("year") for c, x in d.groupby("iso")}; return {c: x for c, x in g.items() if len(x) >= 25}
if __name__ == "__main__":
    G = load(); C = list(G); M = [("DOLS", dols, 0), ("DOLS", dols, 1), ("ECM", ecm, 0), ("ECM", ecm, 1)]; S = []
    for a in C:
        for b in C:
            ix = G[a].index.intersection(G[b].index)
            if len(ix) < 25: continue
            q, r = G[a].q.loc[ix].values, G[b].r.loc[ix].values
            for nm, f, tr in M:
                e, t, k = f(q, r, tr); S.append(dict(reer=a, rem=b, own=a == b, n=len(ix), model=nm, trend=tr, t=t, p=2 * stats.t.sf(abs(t), k)))
    S = pd.DataFrame(S); S.to_csv(OUT / "swap.csv", index=False); o = []
    for (nm, tr), g in S.groupby(["model", "trend"]):
        w = g[~g.own]; own = g[g.own].set_index("reer").t; rk = [(1 + (x.t.abs() >= abs(own[c])).sum()) / (1 + len(x)) for c, x in w.groupby("reer")]
        o.append(dict(model=nm, trend=tr, own_sig=(g[g.own].p < .05).mean(), n_own=g.own.sum(), wrong_sig=(w.p < .05).mean(), n_wrong=len(w), rank_p05=(np.array(rk) < .05).sum(), n=len(rk)))
    print("wrong-country placebo"); print(pd.DataFrame(o).round(3).to_string())
    # power
    R = []
    for c in C:
        q, r = G[c].q.values, G[c].r.values; T = len(q); mu, sd = np.diff(r).mean(), np.diff(r).std(ddof=1); F = r[0] + np.concatenate([np.zeros((400, 1)), np.cumsum(mu + sd * rng.standard_normal((400, T - 1)), 1)], 1)
        dq, dr = np.diff(q), np.diff(r); i = np.arange(1, T - 1); X = np.column_stack([q[i], r[i], dq[i - 1], dr[i], np.ones(len(i))]); b, s, k = ols(dq[i], X); u = dq[i] - X @ b; sig = np.sqrt(u @ u / k); lam = min(max(b[0], -.6), -.15)
        for el in (.1, .2, .4):
            hit = {(m[0], m[2]): [] for m in M}
            for _ in range(20):
                y = [q[0], q[1]]
                for t in range(1, T - 1): y.append(y[-1] + lam * (y[-1] - q.mean() - el * (r[t] - r.mean())) + sig * rng.standard_normal())
                y = np.array(y)
                for nm, f, tr in M:
                    e, t, k2 = f(y, r, tr); z = np.array([abs(f(y, x, tr)[1]) for x in F[:199]]); hit[(nm, tr)].append((abs(t) > np.quantile(z, .95), 2 * stats.t.sf(abs(t), k2) < .05))
            for (nm, tr), h in hit.items(): R.append(dict(iso=c, el=el, model=nm, trend=tr, plac=np.mean([x[0] for x in h]), conv=np.mean([x[1] for x in h]), gdp=G[c].remit_gdp.mean()))
    R = pd.DataFrame(R); R.to_csv(OUT / "cross_country_power.csv", index=False); print("power"); print(R.groupby(["model", "trend", "el"])[["plac", "conv"]].mean().round(3).to_string())
    # alternatives for DOLS no trend: longer Newey-West lag; placebo with AR(1) growth
    A = []
    for c in C:
        q, r = G[c].q.values, G[c].r.values; T = len(q); g = np.diff(r); m0 = g.mean(); ph = np.corrcoef(g[1:], g[:-1])[0, 1]; s0 = g.std(ddof=1) * np.sqrt(1 - ph ** 2); Z = np.zeros((999, T - 1)); Z[:, 0] = g.std(ddof=1) * rng.standard_normal(999)
        for t in range(1, T - 1): Z[:, t] = ph * Z[:, t - 1] + s0 * rng.standard_normal(999)
        F = r[0] + np.concatenate([np.zeros((999, 1)), np.cumsum(m0 + Z, 1)], 1)
        for tr in (0, 1):
            t = dols(q, r, tr)[1]; ft = np.array([dols(q, x, tr)[1] for x in F]); A.append(dict(iso=c, trend=tr, p_ar=(1 + (abs(ft) >= abs(t)).sum()) / 1000, gdp=G[c].remit_gdp.mean()))
    A = pd.DataFrame(A); A.to_csv(OUT / "cross_country_alt.csv", index=False); print("AR(1)-growth placebo, significant:", A[A.p_ar < .05].groupby("trend").size().to_dict(), "of", len(C))
