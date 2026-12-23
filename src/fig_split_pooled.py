"""fig_split_pooled.py - Figure 3 (the split of Uzbekistan's REER) and Figure 5 (false alarms in pooled regressions).
Reads results/reer_split.csv and panel_placebo.csv (written by reer_split.py and panel_placebo.py)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
RC = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}
def split(path):
    d = pd.read_csv(ROOT / "results/reer_split.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="Q"); x = d.index.year + (d.index.quarter - .5) / 4; z = 100 * (d - d.loc["2018Q1":"2018Q4"].mean())
    fig, b = plt.subplots(figsize=(5.4, 3.2)); fig.subplots_adjust(left=.12, right=.72, bottom=.12, top=.96)
    for k, c, ls, l, dy in (("reer", "k", "-", "REER", 1.1), ("usd_partners", "#B45309", "--", "Dollar against\npartners", -1.6), ("som_usd", "#0B4F8A", "-.", "Som against\ndollar", 0)): b.plot(x, z[k], ls, color=c, lw=1.7); b.text(x[-1] + .12, z[k].iloc[-1] + dy, l, color=c, va="center", fontsize=9)
    b.axhline(0, color="#999999", lw=.6, zorder=0); b.set_xticks(range(2018, 2026)); b.set_xlim(2017.8, 2025.2); b.set_ylabel("Real change since 2018 (log points)"); fig.savefig(path, dpi=400); return fig
def pooled(path):
    p = pd.read_csv(ROOT / "results/panel_placebo.csv"); p = p[p["sample"] == "all, log real remittances"].set_index(["model", "se"]).false_shuffle * 100
    M = [("FE", "Country effects"), ("FE+year", "Country and year effects"), ("FE+year+trends", "Country, year effects and trends"), ("panel DOLS", "Panel DOLS"), ("panel DOLS+year", "Panel DOLS, year effects"), ("dynamic FE+year", "Lagged REER, year effects"), ("ECM FE+year", "Error correction, year effects"), ("differences+year", "First differences, year effects")]
    fig, a = plt.subplots(figsize=(5.8, 3.3)); fig.subplots_adjust(left=.37, right=.97, bottom=.15, top=.88); y = np.arange(len(M))[::-1]
    for k, h in zip([k for k, _ in M], y): a.plot([p[k, "clustered"], p[k, "classical"]], [h, h], "-", color="#BBBBBB", lw=1, zorder=1)
    for se, c, m, l in (("clustered", "#0B4F8A", "o", "Errors clustered by country"), ("classical", "#B45309", "D", "Classical errors")): a.plot([p[k, se] for k, _ in M], y, m, color=c, ms=5.5, ls="", label=l, zorder=3)
    a.axvline(5, color="k", lw=.8, ls="--", zorder=0); a.set_yticks(y, [n for _, n in M]); a.set_xlim(0, 95); a.set_ylim(-.6, len(M) - .4); a.set_xticks([5, 20, 40, 60, 80]); a.set_xlabel("Significant with another country's remittances (%)"); fig.legend(loc="upper right", bbox_to_anchor=(.98, 1), ncol=2, handletextpad=.2, columnspacing=1.2); fig.savefig(path, dpi=400); return fig
if __name__ == "__main__": plt.rcParams.update(RC); split(ROOT / "figures/fig_reer_split.png"); pooled(ROOT / "figures/fig_pooled.png")
