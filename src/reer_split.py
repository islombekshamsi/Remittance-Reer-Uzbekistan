"""reer_split.py - quarterly REER of Uzbekistan and its two parts: the som against the dollar, the dollar against the partners. Writes results/reer_split.csv."""
from basket import *
if __name__ == "__main__":
    d = load(); q, w, _ = rates(d); s = d["2017Q4":"2025Q1"]; u = q.US.loc[s.index]; o = pd.DataFrame({"reer": s.lreer, "som_usd": u, "usd_partners": s.lreer - u, "rebuilt": (q @ (w / w.sum())).loc[s.index], "lrem": s.lrem}); o.to_csv(OUT / "reer_split.csv", index_label="quarter")
    print((100 * (o.loc["2024Q2":"2025Q1"].mean() - o.loc["2018Q1":"2018Q4"].mean())).round(1).to_dict())
