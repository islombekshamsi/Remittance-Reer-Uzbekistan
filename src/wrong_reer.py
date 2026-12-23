"""wrong_reer.py - Uzbekistan's remittances against other countries' real exchange rates, 2017Q4-2025Q1. A credible link should be stronger for
Uzbekistan than for countries whose currencies Uzbek remittances cannot move. One rate per currency (Germany stands for the euro).
Also the joint test of the 22 models for the rebuilt REER. Writes results/wrong_reer.csv, joint_by_outcome.csv."""
from basket import *
import joint_test as J
def joint(s, y, reps=1999):
    z = s.copy(); z["lreer"] = y; _, S = J.specs(z); J.rng = np.random.default_rng(909); act = J.curve(z, S); T = np.array([J.curve(J.fakes(z), S) for _ in range(reps)]); c = np.quantile(np.abs(T), .95, axis=0)
    m = np.median(T / c, 1); a = np.median(act / c); g = np.maximum((T / c >= 1).sum(1), (-T / c >= 1).sum(1)); return dict(median_z=a, p_joint=(1 + (abs(m) >= abs(a)).sum()) / (reps + 1), n_sig=int((act / c >= 1).sum()), n_pos=int((act > 0).sum()), p_nsig=(1 + (g >= (act / c >= 1).sum()).sum()) / (reps + 1), n_pos_no_trend=int((act[:11] > 0).sum()))
if __name__ == "__main__":
    d = load(); q, w, world = rates(d); s = d["2017Q4":"2025Q1"].copy(); ix = s.index; Q0 = q.loc[ix].drop(columns=[e for e in EU if e != "DE"]); w = w.copy(); w["DE"] = w[EU].sum(); w = w[Q0.columns]
    a = -Q0; a["UZ"] = 0.                                                     # log price level in a common currency, relative to Uzbekistan
    F = np.array([fake2(s, "lrem").values for _ in range(1999)]); K = {tr: Fast(s, F, tr) for tr in (0, 1)}; R = []
    for lab, v in (("equal weights", pd.Series(1., Q0.columns)), ("Uzbek trade weights", w)):
        for h in a:
            v2 = v.drop(h, errors="ignore"); y = a[h] - a[v2.index] @ (v2 / v2.sum())
            for tr in (0, 1): R.append(dict(weights=lab, country=h, trend=tr, **K[tr].test(y.values)))
    R = pd.DataFrame(R); R["z"] = R.t / R.crit; R.to_csv(OUT / "wrong_reer.csv", index=False)
    for (lab, tr), g in R.groupby(["weights", "trend"]): u = g[g.country == "UZ"].iloc[0]; o = g[g.country != "UZ"]; print(lab, "trend", tr, "| UZ p %.3f |t|/crit %.2f | others: n %d, share p<.05 %.2f, share |t|/crit above UZ %.2f, conventional |t|>2.09 %.2f | rank p %.3f" % (u.p, abs(u.z), len(o), (o.p < .05).mean(), (o.z.abs() >= abs(u.z)).mean(), (o.t.abs() > 2.09).mean(), (1 + (o.z.abs() >= abs(u.z)).sum()) / (1 + len(o)))); print("   ", o[o.p < .05].sort_values("p")[["country", "theta", "p"]].round(3).values.tolist())
    W = q.loc[ix]; v = pd.read_csv(OUT / "basket_annual.csv", index_col=0); wt = rates(d)[1]; own = W @ (wt / wt.sum()); x = wt.drop("RU"); nr = W[x.index] @ (x / x.sum())
    J2 = pd.DataFrame([dict(outcome=n, **joint(s, y)) for n, y in (("Bruegel REER, same quarters", s.lreer), ("Rebuilt REER", own), ("Rebuilt REER without Russia", nr), ("som against the dollar", W.US), ("dollar against partners (Bruegel)", s.lreer - W.US))]); J2.to_csv(OUT / "joint_by_outcome.csv", index=False); print(J2.round(4).to_string())
