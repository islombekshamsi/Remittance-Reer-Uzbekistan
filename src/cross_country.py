"""cross_country.py - does the remittance-REER link survive placebo inference elsewhere?
World Bank annual data (PX.REX.REER, BX.TRF.PWKR.CD.DT, 16 Dec 2026 release), every country with >= 25 overlapping years
in one unbroken run, 1980-2025. Rules fixed before estimation: DOLS(1,1) with Newey-West(2) errors and an
error-correction model, each without and with a trend; 1,999 placebo draws per country and model; 5% level.
Placebo series: random walk with the country's own remittance drift and volatility. Writes results/cross_country.csv, cross_country_summary.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "results"; rng = np.random.default_rng(2026); REPS = 1999
def nw(y, X, L=2):
    XX = np.linalg.pinv(X.T @ X); b = XX @ X.T @ y; u = (y - X @ b)[:, None] * X; S = u.T @ u
    for l in range(1, L + 1): G = u[l:].T @ u[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    n, k = X.shape; V = XX @ S @ XX * n / (n - k); return b, np.sqrt(np.diag(V)), n - k
def ols(y, X):
    XX = np.linalg.pinv(X.T @ X); b = XX @ X.T @ y; u = y - X @ b; k = len(y) - X.shape[1]; return b, np.sqrt(np.diag(XX) * (u @ u) / k), k
def dols(q, r, tr):
    d = np.diff(r); T = len(r); i = np.arange(2, T - 1)            # lead, current and lag of the difference
    X = np.column_stack([r[i], d[i], d[i - 1], d[i - 2], np.ones(len(i))] + ([i] if tr else [])); b, s, k = nw(q[i], X); return b[0], b[0] / s[0], k
def ecm(q, r, tr):
    dq, dr = np.diff(q), np.diff(r); i = np.arange(1, len(dq))
    X = np.column_stack([q[i], r[i], dq[i - 1], dr[i], np.ones(len(i))] + ([i] if tr else [])); b, s, k = ols(dq[i], X); return -b[1] / b[0], b[1] / s[1], k
def longest(g):
    g = g.sort_values("year"); return max((x for _, x in g.groupby((g.year.diff() != 1).cumsum())), key=len)
if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data/official/wb_panel_annual.csv"); m = pd.read_csv(ROOT / "data/raw/us_cpi.csv", index_col=0, parse_dates=True).iloc[:, 0]
    m = pd.to_numeric(m, errors="coerce"); cpi = m.groupby(m.index.year).mean(); d["r"] = np.log(d.remit_musd / d.year.map(cpi)); d["q"] = np.log(d.reer); R = []
    for c, g in d.groupby("iso"):
        g = longest(g)
        if len(g) < 25: continue
        q, r = g.q.values, g.r.values; mu, sd = np.diff(r).mean(), np.diff(r).std(ddof=1); T = len(r)
        F = r[0] + np.concatenate([np.zeros((REPS, 1)), np.cumsum(mu + sd * rng.standard_normal((REPS, T - 1)), 1)], 1)
        for nm, f in (("DOLS", dols), ("ECM", ecm)):
            for tr in (0, 1):
                e, t, k = f(q, r, tr); ft = np.array([f(q, x, tr)[1] for x in F])
                R.append(dict(iso=c, start=g.year.iloc[0], end=g.year.iloc[-1], n=T, gdp=g.remit_gdp.mean(), model=nm, trend=tr, el=e, t=t, p_conv=2 * stats.t.sf(abs(t), k), p_plac=(1 + (abs(ft) >= abs(t)).sum()) / (REPS + 1), fp=(2 * stats.t.sf(abs(ft), k) < .05).mean(), med_null=np.median(ft)))
    R = pd.DataFrame(R); R.to_csv(OUT / "cross_country.csv", index=False); S = []
    for lab, sub in (("all", R), (">=1% of GDP", R[R.gdp >= 1])):
        for (nm, tr), g in sub.groupby(["model", "trend"]):
            sc, sp = g.p_conv < .05, g.p_plac < .05; p = np.sort(g.p_plac.values); N = len(g); bh = max([i + 1 for i in range(N) if p[i] <= .05 * (i + 1) / N], default=0)
            S.append(dict(sample=lab, model=nm, trend=tr, N=N, conv_sig=sc.sum(), conv_pos=(sc & (g.t > 0)).sum(), conv_neg=(sc & (g.t < 0)).sum(), plac_sig=sp.sum(), plac_pos=(sp & (g.t > 0)).sum(), plac_neg=(sp & (g.t < 0)).sum(), expected=.05 * N,
                          binom_p=stats.binom.sf(sp.sum() - 1, N, .05), false_pos_rate=g.fp.mean(), bh=bh, median_el=g.el.median(), share_pos=(g.t > 0).mean()))
    S = pd.DataFrame(S); S.to_csv(OUT / "cross_country_summary.csv", index=False); print(R.iso.nunique()); print(S.round(3).to_string())
    print(R[(R.p_plac < .05)].sort_values(["model", "trend", "iso"])[["iso", "n", "gdp", "model", "trend", "el", "t", "p_conv", "p_plac"]].round(3).to_string())
