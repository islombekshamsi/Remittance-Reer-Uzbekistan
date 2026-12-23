"""analysis.py - all estimates reported in the paper. Seeded; writes results/*.csv."""
from pathlib import Path
import warnings, json
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from statsmodels.tsa.ardl import UECM, ardl_select_order
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261223)

def load():
    d = pd.read_csv(ROOT / "data/processed/panel_quarterly.csv", index_col=0)
    d.index = pd.PeriodIndex(d.index, freq="Q")
    for k in (2, 3, 4): d[f"q{k}"] = (d.index.quarter == k).astype(float)
    d["trend"] = np.arange(len(d)) / 4.0
    d["w22"] = ((d.index >= "2022Q2") & (d.index <= "2022Q4")).astype(float)
    return d
Q = ["q2", "q3", "q4"]

def desea(s, d):   # remove quarterly means of growth-neutral seasonal dummies
    X = sm.add_constant(d.loc[s.index, Q + ["trend"]]); b = sm.OLS(s, X).fit().params
    return s - d.loc[s.index, Q] @ b[Q]

# ---- unit roots ------------------------------------------------------------
def unit_roots(d):
    rows = []
    for v in ["lreer", "lneer", "lrp", "lrem", "lsup", "lgold", "lrub", "lbrent"]:
        for lab, s in [("level", desea(d[v], d)), ("diff", desea(d[v], d).diff().dropna())]:
            det = "ct" if lab == "level" else "c"
            a = adfuller(s, regression=det, maxlag=4, autolag="AIC"); k = kpss(s, regression=det, nlags="auto")
            r = dict(var=v, form=lab, adf=a[0], adf_p=a[1], kpss=k[0], kpss_p=k[1])
            if lab == "level":
                z = zivot_andrews(s, regression="c", maxlag=4, autolag="AIC")
                r.update(za=z[0], za_p=z[1], za_break=str(s.index[z[4]]))
            rows.append(r)
    return pd.DataFrame(rows)

# ---- residual ADF with simulated critical values -----------------------------
def adf_t(e, maxlag=4):
    e = np.asarray(e); de = np.diff(e); best = None
    n = len(de) - maxlag; y = de[maxlag:]
    cols = [e[maxlag:-1]] + [de[maxlag - j:len(de) - j] for j in range(1, maxlag + 1)]
    for p in range(maxlag + 1):
        X = np.column_stack(cols[:p + 1]); XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y
        s = y - X @ b; ssr = s @ s; aic = n * np.log(ssr / n) + 2 * (p + 1)
        t = b[0] / np.sqrt(ssr / (n - p - 1) * XtX[0, 0])
        if best is None or aic < best[0]: best = (aic, t)
    return best[1]
def resid(y, X): return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

def eg(d, y, xs, brk, interact, reps=5000):
    """Engle-Granger ADF; brk adds the known 2017 step and transition dummies,
    interact also lets the first regressor's slope change. p-value: independent
    random walks with the same deterministics and sample size."""
    T = len(d); D = [np.ones(T)] + [d[c].values for c in Q]
    if brk: D += [d.post.values, d.trans.values]
    D = np.column_stack(D)
    def stat(Y, XX):
        M = [D, XX] + ([(XX[:, 0] * d.post.values)[:, None]] if interact else [])
        return adf_t(resid(Y, np.column_stack(M)))
    t = stat(d[y].values, d[xs].values)
    sim = np.array([stat(rng.standard_normal(T).cumsum(), rng.standard_normal((T, len(xs))).cumsum(0)) for _ in range(reps)])
    return t, (sim <= t).mean(), np.quantile(sim, [.01, .05, .10])

def gh(d, y, xs, reps=1000, trim=.15):
    """Gregory-Hansen type test: level + slope shift at an unknown date."""
    T = len(d); S = np.column_stack([np.ones(T)] + [d[c].values for c in Q]); lo, hi = int(trim * T), int((1 - trim) * T)
    def stat(Y, XX):
        o = []
        for b in range(lo, hi):
            p = (np.arange(T) >= b).astype(float)[:, None]
            o.append(adf_t(resid(Y, np.column_stack([S, XX, p, p * XX])), 2))
        i = int(np.argmin(o)); return o[i], lo + i
    t, b = stat(d[y].values, d[xs].values)
    sim = np.array([stat(rng.standard_normal(T).cumsum(), rng.standard_normal((T, len(xs))).cumsum(0))[0] for _ in range(reps)])
    return t, str(d.index[b]), (sim <= t).mean(), np.quantile(sim, [.01, .05, .10])

# ---- DOLS ----------------------------------------------------------------------
def dols(d, y, xs, interact=True, det=(), k=1, sample=None, hac=4):
    X = d[xs].copy()
    split = d.post.nunique() > 1 and interact
    if split:
        X[xs[0] + ":pre"] = d[xs[0]] * (1 - d.post); X[xs[0] + ":post"] = d[xs[0]] * d.post; X = X.drop(columns=xs[0])
    for v in xs:
        dv = d[v].diff()
        for j in range(-k, k + 1): X[f"d_{v}_{j}"] = dv.shift(-j)
    for c in Q + list(det): X[c] = d[c]
    if d.post.nunique() > 1: X["post"] = d.post
    if d.trans.sum() > 0: X["trans"] = d.trans
    X = sm.add_constant(X); Z = pd.concat([d[y].rename("y"), X], axis=1).dropna()
    m = sm.OLS(Z.y, Z.drop(columns="y")).fit(cov_type="HAC", cov_kwds=dict(maxlags=hac, use_correction=True), use_t=True)
    return m, split
def report(m, name, x, split):
    r = dict(spec=name, n=int(m.nobs), r2=m.rsquared, dw=sm.stats.durbin_watson(m.resid))
    if split:
        for s in ("pre", "post"):
            c = f"{x}:{s}"; ci = m.conf_int().loc[c]
            r.update({s: m.params[c], s + "_se": m.bse[c], s + "_p": m.pvalues[c], s + "_lo": ci[0], s + "_hi": ci[1]})
        w = m.t_test(f"{x}:post - {x}:pre = 0" if False else np.array([(1. if c == f"{x}:post" else -1. if c == f"{x}:pre" else 0.) for c in m.params.index]))
        r.update(diff=float(w.effect[0]), diff_p=float(w.pvalue))
    else:
        ci = m.conf_int().loc[x]; r.update(b=m.params[x], se=m.bse[x], p=m.pvalues[x], lo=ci[0], hi=ci[1])
    return r

if __name__ == "__main__":
    d = load(); res = {}
    ur = unit_roots(d); ur.to_csv(OUT / "unit_roots.csv", index=False); print(ur.round(3).to_string())
    X3 = ["lrem", "lgold", "lrub"]; rows = []
    for nm, s, xs, brk, it in [("no break, bivariate", d, ["lrem"], 0, 0), ("no break, controls", d, X3, 0, 0),
            ("2017 step, bivariate", d, ["lrem"], 1, 0), ("2017 step, controls", d, X3, 1, 0),
            ("2017 step + slope, bivariate", d, ["lrem"], 1, 1), ("2017 step + slope, controls", d, X3, 1, 1)]:
        t, p, cv = eg(s, "lreer", xs, brk, it); rows.append(dict(test="EG " + nm, stat=t, p=p, cv1=cv[0], cv5=cv[1], cv10=cv[2]))
    for nm, xs in [("bivariate", ["lrem"]), ("controls", X3)]:
        t, b, p, cv = gh(d, "lreer", xs); rows.append(dict(test="GH " + nm, stat=t, p=p, cv1=cv[0], cv5=cv[1], cv10=cv[2], brk=b))
    pre, post = d[:"2017Q2"], d["2017Q4":]
    for nm, s in [("pre", pre), ("post", post)]:
        for lab, xs in [("bivariate", ["lrem"]), ("controls", X3)]:
            t, p, cv = eg(s, "lreer", xs, 0, 0); rows.append(dict(test=f"EG {nm}-2017 only, {lab}", stat=t, p=p, cv1=cv[0], cv5=cv[1], cv10=cv[2]))
    ct = pd.DataFrame(rows); ct.to_csv(OUT / "cointegration.csv", index=False); print(ct.round(3).to_string())
    R = []
    def go(nm, dd, y="lreer", xs=X3, **k):
        m, s = dols(dd, y, xs, **k); R.append(report(m, nm, xs[0], s)); return m
    go("pooled slope, bivariate", d, xs=["lrem"], interact=False); go("pooled slope, controls", d, interact=False)
    go("split, bivariate", d, xs=["lrem"]); M = go("split, controls (baseline)", d)
    go("split, controls + trend", d, det=["trend"]); go("split, controls + 2022 dummy", d, det=["w22"])
    go("split, sample to 2021Q4", d[:"2021Q4"]); go("split, supplementary remittances line", d, xs=["lsup", "lgold", "lrub"])
    go("split, Brent for gold", d, xs=["lrem", "lbrent", "lrub"]); go("split, no ruble", d, xs=["lrem", "lgold"])
    go("split, HAC 8", d, hac=8); go("split, 2 leads/lags", d, k=2)
    go("split, NEER", d, y="lneer"); go("split, relative prices", d, y="lrp")
    go("pre only", pre); go("post only", post); go("post only + trend", post, det=["trend"]); go("post only, bivariate", post, xs=["lrem"])
    go("pre only + trend", pre, det=["trend"]); go("post only from 2018Q4", d["2018Q4":])
    R = pd.DataFrame(R); R.to_csv(OUT / "dols.csv", index=False); print(R.round(3).to_string())
    print(M.summary().tables[1])
