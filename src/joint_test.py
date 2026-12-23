"""joint_test.py - (1) one p-value for the whole specification curve; (2) power and exaggeration of the baseline test.
Each placebo draw gives all three remittance measures artificial paths (innovations correlated as in the data), runs all 22
post-unification models on them, and records summary statistics. Writes results/joint_test.csv, joint_draws.csv, power.csv."""
from ecm_sensitivity import *
rng = np.random.default_rng(909); REPS = 4999
V = ["lrem", "ltr", "lsup"]
def specs(d):
    s = d["2017Q4":]; x22 = [f"2022Q{i}" for i in (1, 2, 3, 4)] + ["2023Q1"]; out = []
    for tr in (0, 1):
        out += [("Baseline", None, "lrem", dict(trend=tr)), ("SR gold+ruble", None, "lrem", dict(trend=tr, ctrl=("lgold", "lrub"))), ("LR ruble", None, "lrem", dict(trend=tr, ctrl=("lrub",), lctrl=("lrub",))),
                ("LR gold", None, "lrem", dict(trend=tr, ctrl=("lgold",), lctrl=("lgold",))), ("LR both", None, "lrem", dict(trend=tr, ctrl=("lgold", "lrub"), lctrl=("lgold", "lrub"))),
                ("Transfers", None, "ltr", dict(trend=tr)), ("CBU line", None, "lsup", dict(trend=tr)), ("Drop 2022", None, "lrem", dict(trend=tr, drop=x22)),
                ("From 2018Q4", ("2018Q4", None), "lrem", dict(trend=tr)), ("To 2024Q4", (None, "2024Q4"), "lrem", dict(trend=tr)), ("To 2021Q4", (None, "2021Q4"), "lrem", dict(trend=tr))]
    return s, out
def curve(s, S):
    t = []
    for _, w, v, k in S:
        q = s if w is None else s[w[0]:w[1]]; b, se, *_ = fit(q, "lreer", q[v], **k); t.append(b[1] / se[1])
    return np.array(t)
def fakes(s):
    """one draw: random walks with drift and seasonality, innovations correlated across the three measures"""
    r = {v: desea(s[v], s) for v in V}; D = pd.DataFrame({v: r[v].diff() for v in V}).dropna(); L = np.linalg.cholesky(D.cov().values + 1e-12 * np.eye(3))
    e = D.mean().values + rng.standard_normal((len(s), 3)) @ L.T; e[0] = [r[v].iloc[0] for v in V]; w = np.cumsum(e, 0); f = s.copy()
    for j, v in enumerate(V): f[v] = w[:, j] + (s[v] - r[v]).values
    return f
def summ(t, crit): z = t / crit; return dict(median_z=np.median(z), mean_z=z.mean(), n_pos=(t > 0).sum(), n_sig_pos=(z >= 1).sum())
if __name__ == "__main__":
    d = load(); s, S = specs(d); act = curve(s, S)
    T = np.array([curve(f, S) for f in (fakes(s) for _ in range(REPS))]); crit = np.quantile(np.abs(T), .95, axis=0)
    a = summ(act, crit); B = pd.DataFrame([summ(t, crit) for t in T]); neg = pd.DataFrame([summ(-t, crit) for t in T])
    p = lambda x: (1 + x.sum()) / (REPS + 1)
    out = [dict(stat="median t / 5% critical value", actual=a["median_z"], p_two=p(B.median_z.abs() >= abs(a["median_z"])), p_one=p(B.median_z >= a["median_z"])),
           dict(stat="mean t / 5% critical value", actual=a["mean_z"], p_two=p(B.mean_z.abs() >= abs(a["mean_z"])), p_one=p(B.mean_z >= a["mean_z"])),
           dict(stat="significant with same sign", actual=a["n_sig_pos"], p_two=p(np.maximum(B.n_sig_pos, neg.n_sig_pos) >= a["n_sig_pos"]), p_one=p(B.n_sig_pos >= a["n_sig_pos"])),
           dict(stat="all same sign", actual=a["n_pos"], p_two=p(np.maximum(B.n_pos, 22 - B.n_pos) >= a["n_pos"]), p_one=p(B.n_pos >= a["n_pos"]))]
    for lab, ix in (("no trend", range(0, 11)), ("trend", range(11, 22))):
        ix = list(ix); m = np.median(act[ix] / crit[ix]); q = np.median(T[:, ix] / crit[ix], axis=1); out.append(dict(stat=f"median, {lab} only", actual=m, p_two=p(np.abs(q) >= abs(m)), p_one=p(q >= m)))
    out = pd.DataFrame(out); out.to_csv(OUT / "joint_test.csv", index=False); B.to_csv(OUT / "joint_draws.csv", index=False); print(out.round(4).to_string()); print("actual", a)
    # power: simulate the REER from the estimated model with the ACTUAL remittances and a chosen true elasticity
    R = []
    for tr in (0, 1):
        b, se, n, kk, u = fit(s, "lreer", s.lrem, tr); sig = np.sqrt((u @ u) / (n - kk)); lam = b[0]; c5 = crit[0 if tr == 0 else 11]
        names = ["ly", "lx", "dy1", "dx0", "dx1", *Q, "c"] + (["trend"] if tr else []); par = dict(zip(names, b)); rem = s.lrem.values; dr = np.diff(rem, prepend=np.nan); q0 = s.lreer.values[:2]
        for el in (0., .05, .10, .15, .20):
            th = -el * lam; base = par["c"] + (par["lx"] - th) * np.nanmean(rem); hit = est = 0; E = []
            for _ in range(2000):
                y = list(q0)
                for t in range(2, len(s)):
                    y.append(y[-1] + lam * y[-1] + th * rem[t - 1] + par["dy1"] * (y[-1] - y[-2]) + par["dx0"] * dr[t] + par["dx1"] * dr[t - 1] + sum(par[c] * s[c].iloc[t] for c in Q) + base + (par["trend"] * s.trend.iloc[t] if tr else 0) + sig * rng.standard_normal())
                f = s.copy(); f["lreer"] = y; B2, SE2, *_ = fit(f, "lreer", f.lrem, tr); tt = B2[1] / SE2[1]; E.append((abs(tt) >= c5, abs(tt) >= stats.t.ppf(.975, n - kk), -B2[1] / B2[0], tt))
            E = np.array(E, float); g = E[E[:, 0] == 1]
            R.append(dict(trend=tr, true_elasticity=el, power_placebo=E[:, 0].mean(), power_conventional=E[:, 1].mean(), median_est=np.median(E[:, 2]), median_est_if_sig=np.median(g[:, 2]) if len(g) else np.nan, crit=c5))
    R = pd.DataFrame(R); R.to_csv(OUT / "power.csv", index=False); print(R.round(3).to_string())
