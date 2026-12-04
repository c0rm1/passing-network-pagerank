"""Passing networks, PageRank and HITS by power iteration, and TF-IDF / association rules on passing combinations.

A completed pass i → j is a hyperlink from page i to page j: PageRank asks whose 'page' the ball keeps arriving at;
HITS splits that into hubs (who passes to good receivers) and authorities (who receives from good passers).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def network(passes: pd.DataFrame):
    """Weighted adjacency (counts) for one team's passes. Returns (players, W) with W[i, j] = passes i → j."""
    players = sorted(set(passes.passer) | set(passes.receiver))
    ix = {p: k for k, p in enumerate(players)}
    W = np.zeros((len(players), len(players)))
    for a, b in zip(passes.passer, passes.receiver):
        W[ix[a], ix[b]] += 1
    return players, W


def pagerank(W, d=0.85, tol=1e-12, max_iter=1000):
    """PR = (1-d)/n + d · Σ_in PR(j) · w(j→i) / out(j). Dangling players (no passes) share their rank equally."""
    n = len(W)
    out = W.sum(1)
    M = np.divide(W, out[:, None], out=np.zeros_like(W), where=out[:, None] > 0)
    r = np.full(n, 1 / n)
    for it in range(max_iter):
        dangling = r[out == 0].sum() / n
        new = (1 - d) / n + d * (r @ M + dangling)
        if np.abs(new - r).sum() < tol:
            return new, it + 1
        r = new
    return r, max_iter


def hits(W, tol=1e-12, max_iter=1000):
    """Authorities a = Wᵀh, hubs h = Wa, normalised each step."""
    n = len(W)
    h = np.ones(n); a = np.ones(n)
    for it in range(max_iter):
        a_new = W.T @ h; a_new /= np.linalg.norm(a_new)
        h_new = W @ a_new; h_new /= np.linalg.norm(h_new)
        if np.abs(a_new - a).sum() + np.abs(h_new - h).sum() < tol:
            return h_new, a_new, it + 1
        a, h = a_new, h_new
    return h, a, max_iter


# ---------------------------------------------------------------- text mining on passing 'documents'
def documents(passes: pd.DataFrame, name: dict):
    """One document per team possession; each term is a pass combination 'A>B'."""
    docs = defaultdict(list)
    for r in passes.itertuples():
        docs[(r.team, r.match, r.possession)].append(f"{name[r.passer]}>{name[r.receiver]}")
    return docs


def tfidf_by_team(docs):
    """Treat each team's possessions concatenated as one document; IDF across the 24 team-documents."""
    team_terms = defaultdict(Counter)
    for (team, _, _), terms in docs.items():
        team_terms[team].update(terms)
    N = len(team_terms)
    df = Counter(t for c in team_terms.values() for t in c)
    out = {}
    for team, c in team_terms.items():
        tot = sum(c.values())
        out[team] = {t: (n / tot) * math.log(N / df[t]) for t, n in c.items()}
    return out


def association(docs, team, min_support=0.02, min_conf=0.3):
    """Rules {combo A} → {combo B} within a team's possessions (sets of combos), with support, confidence and lift."""
    tx = [set(v) for k, v in docs.items() if k[0] == team and len(v) >= 2]
    n = len(tx)
    single = Counter(t for s in tx for t in s)
    freq = {t for t, c in single.items() if c / n >= min_support}
    pair = Counter()
    for s in tx:
        f = sorted(s & freq)
        for i in range(len(f)):
            for j in range(i + 1, len(f)):
                pair[(f[i], f[j])] += 1
    rules = []
    for (a, b), c in pair.items():
        if c / n < min_support:
            continue
        for x, y in ((a, b), (b, a)):
            conf = c / single[x]
            if conf >= min_conf:
                rules.append({"if": x, "then": y, "support": c / n, "confidence": conf, "lift": conf / (single[y] / n)})
    return sorted(rules, key=lambda r: -r["lift"]), n
