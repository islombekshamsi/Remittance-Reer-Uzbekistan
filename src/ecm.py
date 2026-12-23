"""ecm.py - what drives the post-2017 bounds-test rejection? Seeded; writes results/ecm.csv."""
from placebo_inference import *
rng = np.random.default_rng(99)
def ecm(s, rem, trend):
    dy = s.lreer.diff(); dx = rem.diff()
    X = pd.DataFrame({"ly": s.lreer.shift(1), "lx": rem.shift(1), "dy1": dy.shift(1), "dx0": dx, "dx1": dx.shift(1), **{c: s[c] for c in Q}, "c": 1.})
    if trend: X["trend"] = s.trend
    Z = pd.concat([dy.rename("y"), X], axis=1).dropna(); return sm.OLS(Z.y, Z.drop(columns="y")).fit()
if __name__ == "__main__":
    d = load(); rows = []
    for nm, s in [("pre", d[:"2017Q2"]), ("post", d["2017Q4":]), ("post from 2018Q4", d["2018Q4":])]:
        for tr in (0, 1):
            m = ecm(s, s.lrem, tr); F = float(m.f_test("ly = 0, lx = 0").fvalue); sr = m.t_test("dx0 + dx1 = 0")
            fs, tx, tsr = [], [], []
            for _ in range(999):
                g = ecm(s, fake(s), tr); fs.append(float(g.f_test("ly = 0, lx = 0").fvalue)); tx.append(abs(g.tvalues["lx"])); tsr.append(abs(float(np.ravel(g.t_test("dx0 + dx1 = 0").tvalue)[0])))
            rows.append(dict(sample=nm, trend=tr, n=int(m.nobs), k=len(m.params), ect=m.params["ly"], ect_t=m.tvalues["ly"], F=F, F_placebo_p=(1+(np.array(fs) >= F).sum())/1000, lx=m.params["lx"], lx_t=m.tvalues["lx"], lx_placebo_p=(1+(np.array(tx) >= abs(m.tvalues["lx"])).sum())/1000, longrun=-m.params["lx"]/m.params["ly"], short=float(sr.effect[0]), short_t=float(np.ravel(sr.tvalue)[0]), short_placebo_p=(1+(np.array(tsr) >= abs(float(np.ravel(sr.tvalue)[0]))).sum())/1000))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows); r.to_csv(OUT / "ecm.csv", index=False)
