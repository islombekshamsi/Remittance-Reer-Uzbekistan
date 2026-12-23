"""diagnostics.py - residual and stability checks for the four Table 2 models. Writes results/diagnostics.csv."""
from ecm_sensitivity import *
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, breaks_cusumolsresid, linear_reset
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.outliers_influence import OLSInfluence
def frame(s, trend):
    dy = s.lreer.diff(); dx = s.lrem.diff()
    X = {"ly": s.lreer.shift(1), "lx": s.lrem.shift(1), "dy1": dy.shift(1), "dx0": dx, "dx1": dx.shift(1), **{c: s[c] for c in Q}, "const": pd.Series(1., s.index)}
    if trend: X["trend"] = s.trend
    return pd.concat([dy.rename("y"), pd.DataFrame(X)], axis=1).dropna()
if __name__ == "__main__":
    d = load(); R = []
    for nm, s in [("pre", d[:"2017Q2"]), ("post", d["2017Q4":])]:
        for tr in (0, 1):
            Z = frame(s, tr); m = sm.OLS(Z.y, Z.drop(columns="y")).fit()
            loo = [(str(q), sm.OLS(Z.y.drop(q), Z.drop(columns="y").drop(q)).fit()) for q in Z.index]
            th = [(a.params["lx"], q) for q, a in loo]; el = [(-a.params["lx"] / a.params["ly"], q) for q, a in loo]
            R.append(dict(sample=nm, trend=tr, n=int(m.nobs), r2=m.rsquared, bg1=acorr_breusch_godfrey(m, 1)[3], bg4=acorr_breusch_godfrey(m, 4)[3], bp=het_breuschpagan(m.resid, m.model.exog)[1],
                          jb=jarque_bera(m.resid)[1], reset=float(linear_reset(m, power=2, use_f=True).pvalue), cusum=breaks_cusumolsresid(m.resid, ddof=len(m.params))[1],
                          theta=m.params["lx"], th_min=min(th)[0], th_min_q=min(th)[1], th_max=max(th)[0], th_max_q=max(th)[1], el_min=min(el)[0], el_max=max(el)[0],
                          hc3_p=m.get_robustcov_results("HC3").pvalues[list(m.params.index).index("lx")]))
    R = pd.DataFrame(R); R.to_csv(OUT / "diagnostics.csv", index=False); print(R.round(3).T.to_string())
