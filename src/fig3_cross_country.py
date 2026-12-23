"""fig3_cross_country.py - Figure 3: how often do unrelated remittances look significant? Writes figures/fig3_cross_country.png."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 8.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
B, O, G = "#0B4F8A", "#C25E00", "#5B5B5B"
r = pd.read_csv(ROOT / "results/cross_country.csv"); w = pd.read_csv(ROOT / "results/swap.csv"); w = w[~w.own]
M = [("DOLS", 0, "DOLS"), ("DOLS", 1, "DOLS with trend"), ("ECM", 0, "Error correction"), ("ECM", 1, "Error correction\nwith trend")]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.7), layout="constrained", width_ratios=[1, 1.05])
for i, (m, tr, l) in enumerate(M):
    g = r[(r.model == m) & (r.trend == tr)]; h = w[(w.model == m) & (w.trend == tr)]
    for v, c, k, dy, lab in [((g.p_conv < .05).mean(), B, "o", -.2, "Own remittances"), ((h.p < .05).mean(), O, "D", 0, "Another country's remittances"), (g.fp.mean(), G, "s", .2, "Artificial remittances")]:
        ax[0].plot([0, 100 * v], [i + dy] * 2, color=c, lw=1.2, alpha=.6); ax[0].plot(100 * v, i + dy, k, color=c, ms=6, label=lab if i == 0 else None); ax[0].text(100 * v + 2, i + dy, f"{100 * v:.0f}", va="center", fontsize=8, color=c)
ax[0].axvline(5, color="black", lw=.9, ls="--"); ax[0].text(6, -.52, "5%: what a valid test would give", fontsize=8, va="center")
ax[0].set(yticks=range(4), yticklabels=[m[2] for m in M], xlim=(0, 72), ylim=(3.5, -.75), xlabel="Significant at 5% level (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
g = r[(r.model == "DOLS") & (r.trend == 0)]; s = g.p_plac < .05; c = g.p_conv < .05
ax[1].scatter(g.t.abs()[~c], g.p_plac[~c], s=22, facecolor="white", edgecolor=G, lw=1); ax[1].scatter(g.t.abs()[c & ~s], g.p_plac[c & ~s], s=22, color="#8DB3D3", edgecolor=B, lw=.6); ax[1].scatter(g.t.abs()[s], g.p_plac[s], s=34, color=B, marker="^")
ax[1].axhline(.05, color="black", lw=.9, ls="--"); ax[1].axvline(2.03, color="black", lw=.9, ls="--"); ax[1].set(xscale="log", xlim=(.03, 60), ylim=(-.03, 1.03), xlabel="Absolute t-statistic (log scale)", ylabel="Placebo p-value"); ax[1].set_xticks([.1, 1, 10], ["0.1", "1", "10"])
n1, n2, n3 = (~c).sum(), (c & ~s).sum(), s.sum(); ax[1].text(.035, .25, f"Not significant:\n{n1} countries", fontsize=8.5, color=G); ax[1].text(5.2, .80, f"Only by the\nstandard test:\n{n2} countries", fontsize=8.5, color=B, va="center"); ax[1].text(.035, .0, f"Survive placebo test: {n3}", fontsize=8.5, color=B, va="center")
for a, l in zip(ax, "ab"): a.text(-.02 if l == "b" else -.32, 1.03, l, transform=a.transAxes, weight="bold", size=11)
print(n1, n2, n3, "survivors", list(g.iso[s])); fig.savefig(ROOT / "figures/fig3_cross_country.png"); plt.close(fig)
