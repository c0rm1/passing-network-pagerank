# Google's algorithm, run on a football team

**What a recruitment team would do with this:** in January everyone looks at goals and assists. PageRank looks at the ball. Treat every completed pass as a hyperlink, and a player's PageRank says how often the ball ends up at his feet when it moves through good teammates. It's the network version of "the team plays through him". HITS splits that into **hubs**, who feed the good receivers, and **authorities**, who the good passers look for. Text mining on the same passes finds each team's signature combinations.

## Data

[StatsBomb open data](https://github.com/statsbomb/open-data), Euro 2024: all 51 matches and **45,374 completed passes** by 24 teams. `prepare.py` reduces the event files to `data/passes.csv.gz` (passer, receiver, team, possession, locations).

## Method (`net/core.py`, all by hand)

- **The network:** one directed, weighted graph per team over the whole tournament, with W[i, j] = completed passes i → j.
- **PageRank:**
  - power iteration of PR = (1 − d)/n + d · Σ PR(j) · w(j→i) / out(j), with d = 0.85;
  - a player who never passes shares his rank equally;
  - it converges in about 20–30 iterations and matches networkx to within 2 × 10⁻⁶.
  - Reported as **PR share**, which is PageRank × squad size, so 1.0 = an average teammate.
- **HITS:** a = Wᵀh, h = Wa, normalised each step.
- **TF-IDF:**
  - each team's possessions are a document, and each pass combination "A>B" is a term;
  - TF-IDF across the 24 teams finds the combinations that are characteristic of one side.
- **Keyword association:**
  - each possession is a transaction of combinations;
  - rules A → B come with support, confidence and lift.

## Results (`python run.py`)

![Spain's network](figures/spain_network.png)

**The players the ball flows to (PR share):**

| Player | PR share |
| --- | ---: |
| Toni Kroos, Germany | **3.09** |
| Mykola Matvienko, Ukraine | 2.94 |
| Granit Xhaka, Switzerland | 2.91 |
| Kristjan Asllani, Albania | 2.84 |
| Piotr Zieliński, Poland | 2.70 |

- Spain's top player is **Fabián Ruiz (2.33)**, not Rodri. The winners spread the ball more evenly than most.
- England's is Kyle Walker (2.31): the ball went through the right-back.

**Hubs vs authorities:**
- **Pure hubs** (feed others, rarely sought out): goalkeepers and centre-backs, e.g. Mamardashvili, Bednarek and Matvienko.
- **Pure authorities** (the target, not the creator): Zinchenko, Sudakov, Dennis Man and Mikautadze.

**Concentration doesn't win tournaments:**
- The Gini coefficient of PageRank (how much one player dominates) correlates only **+0.15** with how far a team went.
- The most even teams were Austria, Scotland and Belgium. The most concentrated were Germany (Kroos), England (Walker/Stones) and Ukraine.

**Signature combinations (TF-IDF):**
- Spain: Cucurella → Laporte, Le Normand → Carvajal, Rodri → Fabián Ruiz.
- England: Walker ↔ Stones.
- Germany: Kimmich ↔ Rüdiger.

**Spain's patterns (431 possessions):**
- Cucurella → Olmo makes **Olmo → Cucurella** 12 times likelier in the same possession: lift 12.2, a one-two down the left.
- Fabián Ruiz ↔ Nico Williams has lift 6.9.

## Limitations

- Completed passes only. A failed pass is a broken link, and PageRank ignores it.
- The network is aggregated over the whole tournament: no adjustment for minutes or opponents, and substitutes with a few games score low.
- **Transfer rumours:** the plan included mining transfer-rumour text. There's no openly licensed rumour corpus, so the text mining here is done on the passes themselves.

## Exam corner

- **PageRank vs HITS:** PageRank gives each page one score from the random-surfer model. HITS gives two, hub and authority, which reinforce each other.
- **Dangling nodes and the damping factor:** both are in `pagerank()`, and `test_pagerank_matches_networkx_and_sums_to_one` checks them against networkx.

## Rebuild

```
git clone --filter=blob:none --sparse https://github.com/statsbomb/open-data   # then add data/matches/55, events, lineups
python prepare.py path/to/open-data
python run.py && pytest
```

Data: StatsBomb open data (free, with attribution). Code: MIT.
