"""figures.py - Figures 1 and 2 of the paper, plain matplotlib. Writes figures/*.png."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
B, O, G = "#0B4F8A", "#C25E00", "#5B5B5B"
d = pd.read_csv(ROOT / "data/processed/panel_quarterly.csv", index_col=0)
t = np.array([int(q[:4]) + (int(q[5]) - 1) / 4 + .125 for q in d.index])
fig, ax = plt.subplots(2, 1, figsize=(6.9, 5.6), sharex=True, layout="constrained")
for v, c, l, ls in [("lreer", B, "Real (REER)", "-"), ("lneer", O, "Nominal (NEER)", "--"), ("lrp", G, "Relative consumer prices", ":")]:
    ax[0].plot(t, 100 * np.exp(d[v] - d[v].iloc[:4].mean()), color=c, ls=ls, lw=2, label=l)
ax[0].set(ylabel="Index (2008 average = 100)", ylim=(0, 270)); ax[0].legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.16), borderaxespad=0)
ax[1].plot(t, d.rem.rolling(4).sum() / 1000, color=B, lw=2, label="Total remittances (used here)")
ax[1].plot(t, d.trans_pers.rolling(4).sum() / 1000, color=O, lw=2, ls="--", label="of which personal transfers")
ax[1].plot(t, d["comp"].rolling(4).sum() / 1000, color=G, lw=2, ls=":", label="of which compensation of employees")
wb = [3.630, 2.178, 3.435, 4.907, 6.088, 6.442, 6.814, 4.843, 5.795, 7.130, 7.610, 8.546, 7.165, 9.516, 15.772, 14.595, 17.169, 21.944]  # World Bank BX.TRF.PWKR.CD.DT, 2008-2025
ax[1].plot(np.arange(2008, 2026) + .875, wb, "o", mfc="white", mec="black", ms=5, label="World Bank, annual")
ax[1].set(ylabel="Four-quarter sum (US$ billion)", ylim=(0, 25), xlim=(2007.7, 2026.9), xticks=range(2008, 2027, 2)); ax[1].legend(loc="upper left")
for a, l in zip(ax, "ab"): a.axvspan(2017.5, 2017.75, color="#D9D9D9", zorder=0); a.text(-.09, 1.04, l, transform=a.transAxes, weight="bold", size=11)
ax[0].text(2017.9, 235, "Currency unification\n(September 2017)", fontsize=8, va="center"); fig.savefig(OUT / "fig1_series.png"); plt.close(fig)
r = pd.read_csv(ROOT / "results/ecm_sensitivity.csv"); r["h"] = r.crit * r.lx / r.t; r = r[~r.spec.str.contains("outcome")]
fig, ax = plt.subplots(1, 2, figsize=(6.8, 4.3), sharey=True, sharex=True, layout="constrained")
for a, l, tt, x in zip(ax, "ab", ["Without a trend", "With a linear trend"], [r[~r.spec.str.contains("trend")], r[r.spec.str.contains("trend")]]):
    n = len(x); y = np.r_[np.arange(n - 1), n]
    for i, s in enumerate(x.itertuples()):
        pre = i == n - 1; c = "#6B6B6B" if pre else B; a.errorbar(s.lx, y[i], xerr=s.h, fmt="s" if pre else "o", color=c, mfc=c if s.p < .05 else "white", ms=6, lw=1.5, zorder=3)
    a.axvline(0, color="black", lw=.8); a.axhline(n - .5, color="#BBBBBB", lw=.8); a.grid(axis="x", color="#E5E5E5", lw=.6); a.set_title(tt); a.text(0, 1.025, l, transform=a.transAxes, weight="bold", size=11)
    if l == "a": a.set_yticks(y, [s.replace("Pre-2017 sample", "Before unification (2008Q1\u20132017Q2)").replace("From ", "Start in ").replace("To ", "End in ").replace("Drop 2022Q1-", "Drop 2022Q1\u2013") for s in x.spec])
ax[0].invert_yaxis(); ax[0].set_xlim(-.2, .26); ax[0].set_xticks([-.2, -.1, 0, .1, .2]); fig.supxlabel("Coefficient on lagged log remittances (placebo-based 95% interval)", fontsize=10); fig.savefig(OUT / "fig2_specifications.png")
