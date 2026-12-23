"""panel_longrun.py - long-run elasticity implied by the two dynamic pooled models, with a country bootstrap (999) and the shuffle placebo (499). Writes results/panel_longrun.csv."""
from panel_placebo import *
def lr(q, r, kind):
    y1, x1 = lag(q, 1), lag(r, 1); dy, dx = q - y1, r - x1; Xs, y = ([r, y1], q) if kind == "dyn" else ([x1, y1, dx, lag(dy, 1)], dy)
    M = ~np.isnan(np.stack([y] + Xs)).any(0); M &= (M.sum(1) >= 5)[:, None]; V = within(M, np.stack([y] + Xs), 1); y, X = V[0], V[1:]
    b = np.linalg.solve(np.einsum("ait,bit->ab", X, X), np.einsum("ait,it->a", X, y)); a = (1 - b[1]) if kind == "dyn" else -b[1]; return b[0] / a, a
if __name__ == "__main__":
    G = load(); C = list(G); yrs = range(1980, 2026); q = np.array([G[c].q.reindex(yrs).values for c in C]); r = np.array([G[c].r.reindex(yrs).values for c in C]); rg = np.random.default_rng(1); rows = []; n = len(C)
    for k in ("dyn", "ecm"):
        e = lr(q, r, k); B = [lr(q[j], r[j], k)[0] for j in (rg.integers(0, n, n) for _ in range(999))]; S = [abs(lr(q, r[derange(n)], k)[0]) for _ in range(499)]
        rows.append(dict(model=k, longrun=e[0], speed=e[1], lo=np.quantile(B, .025), hi=np.quantile(B, .975), shuffle_p=np.mean(np.array(S) >= abs(e[0])), shuffle95=np.quantile(S, .95)))
    rows = pd.DataFrame(rows); rows.to_csv(OUT / "panel_longrun.csv", index=False); print(rows.round(3).to_string())
