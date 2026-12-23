"""namozov_spec.py - Namozov (2026)-style compact level regression on the REER: q on q(-1), r, r(-1), quarter dummies,
post-unification; combined coefficient on r; Newey-West(4) and placebo p-values. Writes results/namozov_spec.csv."""
from ecm_sensitivity import *
rng = np.random.default_rng(707)
def est(y, r, s, diff=False):
    X = pd.DataFrame({"ly": y.shift(1), "r0": r, "r1": r.shift(1), **{c: s[c] for c in Q}, "const": 1.}, index=s.index)
    Z = pd.concat([y.rename("y"), X], axis=1).dropna()
    m = sm.OLS(Z.y, Z.drop(columns="y")).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True})
    t = m.t_test("r0 + r1 = 0"); return float(np.squeeze(t.effect)), float(np.squeeze(t.pvalue)), float(np.squeeze(t.tvalue)), int(m.nobs), m.params["ly"]
if __name__ == "__main__":
    d = load(); print(list(d.columns)); R = []
    for end in ("2026Q2", "2025Q4"):
        s = d["2017Q4":end]
        for nm, y in [("REER level", s.lreer), ("REER change", s.lreer.diff()), ("NEER level", s.lneer), ("relative prices level", s.lrp)]:
            b, p, t, n, rho = est(y, s.lrem, s)
            pl = np.array([est(y, fake(s), s)[2] for _ in range(499)])
            R.append(dict(end=end, outcome=nm, coef=b, hac_p=p, placebo_p=(1 + (abs(pl) >= abs(t)).sum()) / 500, rho=rho, n=n))
    R = pd.DataFrame(R); R.to_csv(OUT / "namozov_spec.csv", index=False); print(R.round(3).to_string())
