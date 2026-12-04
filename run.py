"""Rebuild everything: python run.py   (data/passes.csv.gz from prepare.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from net.core import association, documents, hits, network, pagerank, tfidf_by_team

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN, PITCH = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e", "#13324a"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def main():
    d = pd.read_csv(ROOT / "data" / "passes.csv.gz")
    name = {**dict(zip(d.passer, d.passer_name)), **dict(zip(d.receiver, d.receiver_name))}
    res = {"passes": len(d), "matches": int(d.match.nunique()), "teams": int(d.team.nunique()), "by_team": {}}
    rows = []
    for team, g in d.groupby("team"):
        players, W = network(g)
        pr, it = pagerank(W)
        h, a, it_h = hits(W)
        G = nx.DiGraph()
        for i, p in enumerate(players):
            for j, q in enumerate(players):
                if W[i, j]:
                    G.add_edge(p, q, weight=W[i, j])
        nxpr = nx.pagerank(G, alpha=.85, weight="weight")
        diff = max(abs(pr[i] - nxpr.get(p, 0)) for i, p in enumerate(players))
        for i, p in enumerate(players):
            rows.append({"team": team, "player": name[p], "pagerank": pr[i], "hub": h[i], "authority": a[i],
                         "passes_made": int(W[i].sum()), "passes_received": int(W[:, i].sum()), "matches": int(g[(g.passer == p) | (g.receiver == p)].match.nunique())})
        res["by_team"][team] = {"players": len(players), "iterations": it, "max_diff_vs_networkx": diff, "passes": int(W.sum())}
    P = pd.DataFrame(rows)
    P["pr_share"] = P.pagerank * P.groupby("team").player.transform("count")      # 1 = an average teammate
    res["top_pagerank"] = P.sort_values("pr_share", ascending=False).head(12)[["team", "player", "pr_share", "passes_received", "matches"]].round(3).to_dict("records")
    res["team_hubs"] = {t: g.sort_values("pagerank", ascending=False).iloc[0][["player", "pr_share"]].to_dict() for t, g in P.groupby("team")}
    res["hub_not_authority"] = P.assign(gap=P.hub - P.authority).sort_values("gap", ascending=False).head(5)[["team", "player", "hub", "authority"]].round(3).to_dict("records")
    res["authority_not_hub"] = P.assign(gap=P.authority - P.hub).sort_values("gap", ascending=False).head(5)[["team", "player", "hub", "authority"]].round(3).to_dict("records")
    # concentration: how much one player dominates (Gini of PageRank) vs how far a team went
    stage_rank = {"Group Stage": 0, "Round of 16": 1, "Quarter-finals": 2, "Semi-finals": 3, "Final": 4}
    far = d.groupby("team").stage.agg(lambda s: max(stage_rank.get(x, 0) for x in s))
    gini = P.groupby("team").pagerank.apply(lambda x: float(np.abs(np.subtract.outer(x.to_numpy(), x.to_numpy())).sum() / (2 * len(x) ** 2 * x.mean())))
    res["concentration"] = pd.DataFrame({"pagerank_gini": gini, "furthest_round": far}).sort_values("pagerank_gini").round(3).reset_index().to_dict("records")
    res["gini_vs_round_corr"] = float(np.corrcoef(gini.reindex(far.index), far)[0, 1])

    # text mining
    docs = documents(d, name)
    tf = tfidf_by_team(docs)
    res["signature_combos"] = {t: [k for k, _ in sorted(v.items(), key=lambda kv: -kv[1])[:3]] for t, v in tf.items()}
    rules, n = association(docs, "Spain")
    res["spain_rules"] = {"possessions": n, "rules": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rules[:6]]}
    # the January window angle: high PageRank for players who weren't the obvious stars (few passes made per match)
    P["per_match_received"] = P.passes_received / P.matches
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    P.round(4).to_csv(ROOT / "data" / "player_ranks.csv", index=False)
    figure(d, name, "Spain", P)
    print(json.dumps({k: res[k] for k in ("top_pagerank", "gini_vs_round_corr", "spain_rules", "hub_not_authority")}, indent=1, default=float)[:3500])
    print({t: res["signature_combos"][t] for t in ("Spain", "England", "Germany", "Netherlands")})


def figure(d, name, team, P):
    g = d[d.team == team]
    players, W = network(g)
    pr, _ = pagerank(W)
    loc = g.groupby("passer")[["x", "y"]].mean()
    mins = g.groupby("passer").match.nunique()
    keep = [i for i, p in enumerate(players) if mins.get(p, 0) >= 4 and p in loc.index]
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=NAVY); ax.set_facecolor(PITCH)
    ax.plot([0, 120, 120, 0, 0], [0, 0, 80, 80, 0], color=GREY, lw=1); ax.plot([60, 60], [0, 80], color=GREY, lw=1)
    ax.add_patch(plt.Circle((60, 40), 10, fill=False, color=GREY, lw=1))
    ax.plot([0, 18, 18, 0], [18, 18, 62, 62], color=GREY, lw=1); ax.plot([120, 102, 102, 120], [18, 18, 62, 62], color=GREY, lw=1)
    thr = np.quantile(W[np.ix_(keep, keep)][W[np.ix_(keep, keep)] > 0], .6)
    for i in keep:
        for j in keep:
            if W[i, j] >= thr and i != j:
                a, b = loc.loc[players[i]], loc.loc[players[j]]
                ax.plot([a.x, b.x], [a.y, b.y], color=BLUE, lw=.4 + W[i, j] / W.max() * 7, alpha=.45, zorder=1)
    for i in keep:
        p = players[i]; x, y = loc.loc[p]
        s = 300 + 9000 * pr[i]
        ax.scatter(x, y, s=s, color=ORANGE if pr[i] == max(pr[k] for k in keep) else INK, edgecolors=NAVY, lw=1.5, zorder=3)
        ax.text(x, y - 4.5, name[p], color=INK, fontsize=9, ha="center", va="top", zorder=4)
    ax.set_xlim(-2, 122); ax.set_ylim(82, -2); ax.axis("off")
    ax.set_title(f"{team} at Euro 2024: the passing network, sized by PageRank (attacking →)", color=INK, loc="left", fontsize=15)
    fig.tight_layout(); fig.savefig(FIG / "spain_network.png", dpi=150, facecolor=NAVY); plt.close(fig)


if __name__ == "__main__":
    main()
