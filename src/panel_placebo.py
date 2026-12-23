"""panel_placebo.py - do false alarms also affect regressions that pool many countries? World Bank annual data, the 82 countries of
cross_country.py. Rules fixed before estimation: log REER on log real remittances; the estimators below; 5% level; two placebos:
(A) shuffle: every country is given another country's whole remittance history (no country keeps its own), calendar years kept;
(B) artificial: independent random walks with each country's own drift and volatility. 999 draws each. Also small panels, remittances over GDP,
power, and one-step system GMM on 12-year windows. Writes results/panel_*.csv."""
from cross_country_checks import load, ROOT, OUT
import numpy as np, pandas as pd
from scipy import stats
rng = np.random.default_rng(8282)
def within(M, V, year, trend=False, it=60):
    """partial out country effects (and country trends) and year effects by alternating projections; V is (k, N, T), M the mask"""
    W = M.astype(float); n = W.sum(1); V = np.where(M, V, 0.); T = V.shape[2]; tt = np.arange(T) - (W * np.arange(T)).sum(1, keepdims=True) / np.maximum(n[:, None], 1); tt = tt * W; tv = (tt ** 2).sum(1)
    for a in range(it if year else 1):
        old = V; V = (V - (V.sum(2) / np.maximum(n, 1))[:, :, None]) * W
        if trend: V = V - ((V * tt).sum(2) / np.maximum(tv, 1e-12))[:, :, None] * tt
        if year: V = (V - (V.sum(1) / np.maximum(W.sum(0), 1))[:, None, :]) * W
        if np.abs(V - old).max() < 1e-7: break
    return V
def pooled(y, Xs, M, year, trend=False):
    """slope on the first regressor, with classical, country-clustered and Driscoll-Kraay t-statistics"""
    M = M & (M.sum(1) >= 5)[:, None]; V = within(M, np.stack([y] + Xs), year, trend); y, X = V[0], V[1:]; k = len(X); A = np.linalg.inv(np.einsum("ait,bit->ab", X, X)); b = A @ np.einsum("ait,it->a", X, y); u = y - np.einsum("a,ait->it", b, X)
    n = M.sum(); N = (M.sum(1) > 0).sum(); df = n - N - k - (M.any(0).sum() - 1 if year else 0) - (N if trend else 0); v0 = (u ** 2).sum() / df * A
    g = np.einsum("ait,it->ai", X, u); v1 = A @ (g @ g.T) @ A * N / (N - 1) * (n - 1) / (n - k); h = np.einsum("ait,it->at", X, u); S = h @ h.T
    for l in range(1, 4): G = h[:, l:] @ h[:, :-l].T; S = S + (1 - l / 4) * (G + G.T)
    v2 = A @ S @ A; return b[0], {"classical": b[0] / np.sqrt(v0[0, 0]), "clustered": b[0] / np.sqrt(v1[0, 0]), "DK": b[0] / np.sqrt(abs(v2[0, 0]))}, N
def lag(Z, j):
    o = np.full_like(Z, np.nan)
    if j > 0: o[:, j:] = Z[:, :-j]
    elif j < 0: o[:, :j] = Z[:, -j:]
    else: o = Z.copy()
    return o
def group(y, x, demean, kind):
    """country-by-country DOLS or error-correction slopes: Pedroni's group-mean t and the mean-group t"""
    M = ~np.isnan(y) & ~np.isnan(x)
    if demean: y = np.where(M, y - np.nanmean(np.where(M, y, np.nan), 0), np.nan); x = np.where(M, x - np.nanmean(np.where(M, x, np.nan), 0), np.nan)
    B, t = [], []
    for i in range(len(y)):
        j = np.where(M[i])[0]
        if len(j) < 20: continue
        q, r = y[i, j], x[i, j]; d = np.diff(r)
        if kind == "DOLS": s = np.arange(2, len(r) - 1); X = np.column_stack([r[s], d[s], d[s - 1], d[s - 2], np.ones(len(s))]); Y = q[s]
        else: dq = np.diff(q); s = np.arange(1, len(dq)); X = np.column_stack([r[s], q[s], dq[s - 1], d[s], np.ones(len(s))]); Y = dq[s]
        A = np.linalg.pinv(X.T @ X); b = A @ X.T @ Y; u = Y - X @ b; e = u[:, None] * X; S = e.T @ e
        if kind == "DOLS":
            for l in (1, 2): G = e[l:].T @ e[:-l]; S = S + (1 - l / 3) * (G + G.T)
            v = (A @ S @ A)[0, 0] * len(s) / (len(s) - 5)
        else: v = A[0, 0] * (u @ u) / (len(s) - 5)
        B.append(b[0]); t.append(b[0] / np.sqrt(v))
    B, t = np.array(B), np.array(t); return B.mean(), {"group-mean t": t.sum() / np.sqrt(len(t)), "mean-group": B.mean() / (B.std(ddof=1) / np.sqrt(len(B)))}, len(B)
def panel_dols(y, x, year):
    """Mark and Sul (2003): common slope, country-specific leads and lags; clustered errors"""
    d = x - lag(x, 1); L = [lag(d, -1), d, lag(d, 1)]; M = ~np.isnan(y) & ~np.isnan(x) & ~np.isnan(L[0]) & ~np.isnan(L[1]) & ~np.isnan(L[2]); M &= (M.sum(1) >= 12)[:, None]; V = np.where(M, np.stack([y, x]), 0.)
    P = {}
    for i in np.where(M.any(1))[0]: Z = np.column_stack([np.ones(M[i].sum())] + [l[i, M[i]] for l in L]); P[i] = np.eye(len(Z)) - Z @ np.linalg.pinv(Z)
    for a in range(40 if year else 1):
        old = V.copy()
        for i in P: V[:, i, M[i]] = V[:, i, M[i]] @ P[i]
        if year: V = (V - (V.sum(1) / np.maximum(M.sum(0), 1))[:, None, :]) * M
        if np.abs(V - old).max() < 1e-6: break
    y, x = V; b = (x * y).sum() / (x * x).sum(); u = y - b * x; g = (x * u).sum(1); N = len(P); D = (x * x).sum(); n = M.sum()
    return b, {"classical": b / np.sqrt((u ** 2).sum() / (n - 5 * N) / D), "clustered": b / np.sqrt((g @ g) * N / (N - 1)) * D}, N
def every(y, x, slow=True):
    M = ~np.isnan(y) & ~np.isnan(x); y1, x1 = lag(y, 1), lag(x, 1); dy, dx = y - y1, x - x1; ok = lambda *a: ~np.isnan(np.stack(a)).any(0); R = {}
    R["FE"] = pooled(y, [x], M, 0); R["FE+year"] = pooled(y, [x], M, 1); R["FE+year+trends"] = pooled(y, [x], M, 1, True)
    R["dynamic FE+year"] = pooled(y, [x, y1], ok(y, x, y1), 1); R["differences+year"] = pooled(dy, [dx], ok(dy, dx), 1)
    R["ECM FE+year"] = pooled(dy, [x1, y1, dx, lag(dy, 1)], ok(dy, x1, dx, lag(dy, 1)), 1)
    if slow: R["panel DOLS"] = panel_dols(y, x, 0); R["panel DOLS+year"] = panel_dols(y, x, 1); R["group DOLS"] = group(y, x, 0, "DOLS"); R["group DOLS, demeaned"] = group(y, x, 1, "DOLS"); R["group ECM, demeaned"] = group(y, x, 1, "ECM")
    return {(m, s): (b, t, N) for m, (b, T, N) in R.items() for s, t in T.items()}
def pv(s, t, N): return 2 * (stats.t.sf(abs(t), N - 1) if s in ("clustered", "mean-group") else stats.norm.sf(abs(t)))
def derange(n):
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all(): return p
def walks(X):
    F = np.full_like(X, np.nan)
    for i, r in enumerate(X):
        j = np.where(~np.isnan(r))[0]; g = np.diff(r[j]); F[i, j] = r[j[0]] + np.r_[0, np.cumsum(g.mean() + g.std(ddof=1) * rng.standard_normal(len(g)))]
    return F
def gmm(q, r, L=(2, 3, 4)):
    """one-step system GMM, collapsed instruments, year effects, errors clustered by country; q, r balanced (N, T)"""
    N, T = q.shape; D = np.eye(T); ZX = 0; ZY = 0; ZHZ = 0; keep = []
    for i in range(N):
        a, b = q[i], r[i]; X, Y, Z = [], [], []
        for t in range(2, T): X.append(np.r_[a[t - 1] - a[t - 2], b[t] - b[t - 1], (D[t] - D[t - 1])[1:]]); Y.append(a[t] - a[t - 1]); Z.append(np.r_[[a[t - l] if t >= l else 0 for l in L], [b[t - l] if t >= l else 0 for l in L], 0, 0, (D[t] - D[t - 1])[1:]])
        for t in range(2, T): X.append(np.r_[a[t - 1], b[t], D[t][1:]]); Y.append(a[t]); Z.append(np.r_[np.zeros(2 * len(L)), a[t - 1] - a[t - 2], b[t - 1] - b[t - 2], D[t][1:]])
        X, Y, Z = map(np.array, (X, Y, Z)); m = T - 2; H = np.eye(2 * m); H[:m, :m] = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1); ZX = ZX + Z.T @ X; ZY = ZY + Z.T @ Y; ZHZ = ZHZ + Z.T @ H @ Z; keep.append((X, Y, Z))
    A = np.linalg.pinv(ZHZ); G = np.linalg.pinv(ZX.T @ A @ ZX); B = G @ ZX.T @ A @ ZY; S = sum(np.outer(z, z) for z in (Z.T @ (Y - X @ B) for X, Y, Z in keep)); V = G @ ZX.T @ A @ S @ A @ ZX @ G; return B[1], B[1] / np.sqrt(V[1, 1]), B[0]
if __name__ == "__main__":
    G = load(); C = list(G); yrs = range(1980, 2026); q = np.array([G[c].q.reindex(yrs).values for c in C]); r = np.array([G[c].r.reindex(yrs).values for c in C]); sh = np.array([np.log(G[c].remit_gdp.where(G[c].remit_gdp > 0)).reindex(yrs).values for c in C]); big = np.array([G[c].remit_gdp.mean() >= 1 for c in C]); n = len(C); print(n, "countries", (~np.isnan(q)).sum(), "obs; big", big.sum())
    SM = []
    for lab, y, x, reps, slow in (("all, log real remittances", q, r, 999, True), ("remittances >= 1% of GDP", q[big], r[big], 499, False), ("all, log share of GDP", q, sh, 499, False)):
        own = every(y, x, slow); D = {}
        for pl in ("shuffle", "artificial"): D[pl] = [every(y, x[derange(len(x))] if pl == "shuffle" else walks(x), slow) for _ in range(reps)]
        for key, (b, t, N) in own.items():
            o = dict(sample=lab, model=key[0], se=key[1], N=N, b=b, t=t, p_conv=pv(key[1], t, N))
            for pl in D: a = np.array([z[key][1] for z in D[pl]]); o["false_" + pl] = np.mean([pv(key[1], z[key][1], z[key][2]) < .05 for z in D[pl]]); o["p_" + pl] = (1 + (abs(a) >= abs(t)).sum()) / (len(a) + 1); o["b95_" + pl] = np.quantile(np.abs([z[key][0] for z in D[pl]]), .95)
            SM.append(o)
        print(pd.DataFrame(SM)[lambda z: z["sample"] == lab].round(3).to_string(), flush=True)
    pd.DataFrame(SM).to_csv(OUT / "panel_placebo.csv", index=False)
    # smaller panels: k REERs drawn at random, each with a different country's remittances, last 20 or all years
    S = []
    for k in (10, 15, 25, 40):
        for span in (20, 46):
            H = {}
            for _ in range(500):
                a = rng.choice(n, k, replace=False); b = a[derange(k)]; y, x = q[a][:, -span:], r[b][:, -span:]
                for key, z in every(y, x, False).items(): H.setdefault(key, []).append(pv(key[1], z[1], z[2]) < .05)
            for key, h in H.items(): S.append(dict(countries=k, years=span, model=key[0], se=key[1], false=np.mean(h)))
    S = pd.DataFrame(S); S.to_csv(OUT / "panel_small.csv", index=False); print(S.pivot_table(index=["model", "se"], columns=["years", "countries"], values="false").round(3).to_string(), flush=True)
    # power: a true long-run elasticity added to the REER, judged against the shuffle placebo
    P = []
    for el in (.05, .1, .2):
        H = {}
        for _ in range(200):
            x = r[derange(n)]; g = np.nan_to_num(np.diff(x, axis=1)); y = q.copy(); e = np.zeros(n)
            m = np.isnan(x) | np.isnan(q)
            for t in range(1, 46): e = e + .25 * (el * (np.where(np.isnan(x[:, t]), 0, x[:, t] - np.nanmean(x, 1))) - e); y[:, t] = q[:, t] + e
            for key, z in every(y, x, False).items(): H.setdefault(key, []).append(z[1])
        for key, h in H.items(): c = [z for z in SM if z["sample"].startswith("all, log real") and (z["model"], z["se"]) == key][0]; P.append(dict(el=el, model=key[0], se=key[1], conv=np.mean([pv(key[1], t, 80) < .05 for t in h]), h=h))
    crit = {}
    for _ in range(499):
        for key, z in every(q, r[derange(n)], False).items(): crit.setdefault(key, []).append(abs(z[1]))
    for o in P: o["placebo"] = np.mean(np.abs(o.pop("h")) > np.quantile(crit[(o["model"], o["se"])], .95))
    P = pd.DataFrame(P); P.to_csv(OUT / "panel_power.csv", index=False); print(P[P.se == "clustered"].pivot(index="model", columns="el", values="placebo").round(2).to_string(), flush=True)
    # system GMM: check on simulated data first, then 12-year windows
    Z = []
    for _ in range(200):
        N, T = 60, 12; f = rng.standard_normal(N); x = np.cumsum(rng.standard_normal((N, T + 30)) * .3, 1) * .3 + rng.standard_normal((N, T + 30)) * .3 + .3 * f[:, None]; y = np.zeros((N, T + 30))
        for t in range(1, T + 30): y[:, t] = .5 * y[:, t - 1] + .4 * x[:, t] + .5 * f + .3 * rng.standard_normal(N)
        Z.append(gmm(y[:, 30:], x[:, 30:]))
    Z = np.array(Z); print("GMM check, truth .4 and .5:", Z[:, 0].mean().round(3), Z[:, 2].mean().round(3)); W = []
    for y0 in (1992, 2000, 2008, 2014):
        j = slice(y0 - 1980, y0 - 1980 + 12); ok = ~np.isnan(q[:, j]).any(1) & ~np.isnan(r[:, j]).any(1); y, x = q[ok][:, j], r[ok][:, j]; b, t, rho = gmm(y, x); a = {}
        for pl in ("shuffle", "artificial"): a[pl] = np.array([gmm(y, x[derange(len(x))] if pl == "shuffle" else walks(x))[1] for _ in range(499)])
        W.append(dict(window=f"{y0}-{y0 + 11}", N=ok.sum(), b=b, rho=rho, t=t, p_conv=2 * stats.norm.sf(abs(t)), **{"false_" + k: (2 * stats.norm.sf(abs(v)) < .05).mean() for k, v in a.items()}, **{"p_" + k: (1 + (abs(v) >= abs(t)).sum()) / 500 for k, v in a.items()})); print(W[-1], flush=True)
    pd.DataFrame(W).to_csv(OUT / "panel_gmm.csv", index=False)
