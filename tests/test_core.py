import networkx as nx
import numpy as np
import pandas as pd

from net.core import association, hits, pagerank


def test_pagerank_matches_networkx_and_sums_to_one():
    rng = np.random.default_rng(0)
    W = rng.integers(0, 5, (8, 8)).astype(float); np.fill_diagonal(W, 0); W[3] = 0          # player 3 never passes
    pr, _ = pagerank(W)
    G = nx.DiGraph(); G.add_nodes_from(range(8))
    G.add_weighted_edges_from((i, j, W[i, j]) for i in range(8) for j in range(8) if W[i, j])
    ref = nx.pagerank(G, alpha=.85, weight="weight", tol=1e-12)
    assert abs(pr.sum() - 1) < 1e-9 and max(abs(pr[i] - ref[i]) for i in range(8)) < 1e-6


def test_hits_star():
    W = np.zeros((4, 4)); W[1:, 0] = 1                     # everyone passes to 0
    h, a, _ = hits(W)
    assert a.argmax() == 0 and h[0] < 1e-9


def test_rule_lift():
    docs = {("T", 1, i): (["A>B", "B>A"] if i < 10 else ["C>D", "E>F"]) for i in range(40)}
    rules, n = association(docs, "T", min_support=.1, min_conf=.5)
    r = next(r for r in rules if r["if"] == "A>B")
    assert r["confidence"] == 1 and abs(r["lift"] - 4) < 1e-9
