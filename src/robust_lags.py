"""robust_lags.py - (1) post-2017 model with longer lags chosen to remove residual autocorrelation,
(2) HAC version, (3) does a pure devaluation make the Gregory-Hansen test reject? Seeded; writes results/robust_lags.csv, gh_size.csv."""
from ecm_sensitivity import *
from robustness import gh_trans
from analysis import gh
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
rng = np.random.default_rng(606)
def design(s, rem, trend, p, r, full):
    """p lags of dq, r lags of dr beyond the current one; lags may reach back before the sample only for differences inside it"""
    dy = s.lreer.diff(); dx = rem.diff()
    X = {"ly": s.lreer.shift(1), "lx": rem.shift(1), "dx0": dx, **{f"dy{j}": dy.shift(j) for j in range(1, p + 1)}, **{f"dx{j}": dx.shift(j) for j in range(1, r + 1)}, **{c: s[c] for c in Q}, "const": pd.Series(1., s.index)}
    if trend: X["trend"] = s.trend
    return pd.concat([dy.rename("y"), pd.DataFrame(X)], axis=1).dropna()
def tstat(Z, hac=0):
    y, X = Z.y.values, Z.drop(columns="y").values
    if hac: b, V = fastfit(y, X, hac); return b, b[1] / np.sqrt(V[1, 1])
    b, se, u = ols(y, X); return b, b[1] / se[1]
if __name__ == "__main__":
    d = load(); s = d["2017Q4":]; R = []
    for tr in (0, 1):
        for p, r, h in [(1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 1, 0), (4, 4, 0), (1, 1, 4)]:
            Z = design(s, s.lrem, tr, p, r, d); b, t = tstat(Z, h); m = sm.OLS(Z.y, Z.drop(columns="y")).fit()
            ts = np.array([tstat(design(s, fake(s), tr, p, r, d), h)[1] for _ in range(1999)])
            R.append(dict(trend=tr, dq_lags=p, dr_lags=r, hac=h, n=len(Z), k=Z.shape[1] - 1, ect=b[0], theta=b[1], longrun=-b[1] / b[0], t=t, placebo_p=(1 + (np.abs(ts) >= abs(t)).sum()) / 2000,
                          bg1=acorr_breusch_godfrey(m, 1)[3], bg4=acorr_breusch_godfrey(m, 4)[3], aic=m.aic, bic=m.bic)); print(R[-1], flush=True)
    R = pd.DataFrame(R); R.to_csv(OUT / "robust_lags.csv", index=False); print(R.round(3).to_string())
    # size of Gregory-Hansen when the REER is a random walk with the actual 2017 devaluation and remittances are unrelated
    T = len(d); S = np.column_stack([np.ones(T)] + [d[c].values for c in Q]); lo, hi = int(.15 * T), int(.85 * T); cal = d.lreer.diff().drop(pd.PeriodIndex(["2017Q2", "2017Q3", "2017Q4"], freq="Q")).std(); sr = desea(d.lrem, d).diff().std()
    shock = np.zeros(T); shock[list(d.index).index(pd.Period("2017Q3", "Q"))] = d.lreer.diff()["2017Q3"]; shock[list(d.index).index(pd.Period("2017Q4", "Q"))] = d.lreer.diff()["2017Q4"]
    def st(Y, X):
        o = []
        for b in range(lo, hi):
            p = (np.arange(T) >= b).astype(float)[:, None]; o.append(adf_t(resid(Y, np.column_stack([S, X, p, p * X])), 2))
        return min(o)
    nul = np.array([st(np.cumsum(cal * rng.standard_normal(T)), np.cumsum(sr * rng.standard_normal(T))[:, None]) for _ in range(1000)]); c5 = np.quantile(nul, .05)
    brk = np.array([st(np.cumsum(cal * rng.standard_normal(T) + shock), np.cumsum(sr * rng.standard_normal(T))[:, None]) for _ in range(1000)])
    act = st(d.lreer.values, d.lrem.values[:, None])
    g = pd.DataFrame([dict(crit5=c5, size_no_break=(nul <= c5).mean(), reject_with_devaluation=(brk <= c5).mean(), sd_quiet=cal, actual_stat=act, p_no_break=(1 + (nul <= act).sum()) / 1001, p_with_devaluation=(1 + (brk <= act).sum()) / 1001, median_with_devaluation=np.median(brk))]); g.to_csv(OUT / "gh_size.csv", index=False); print(g.round(3).to_string())
