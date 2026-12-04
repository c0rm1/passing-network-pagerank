"""StatsBomb open data (Euro 2024) → data/passes.csv: every completed pass with passer, receiver, team, match, possession.
Run with the path to a clone of github.com/statsbomb/open-data (only data/matches/55/282.json, its events and lineups needed)."""
import json, sys
from pathlib import Path
import pandas as pd
SB = Path(sys.argv[1] if len(sys.argv) > 1 else "../open-data") / "data"
matches = json.load(open(SB / "matches/55/282.json"))
nick, rows = {}, []
for m in matches:
    mid = m["match_id"]
    for t in json.load(open(SB / f"lineups/{mid}.json")):
        for p in t["lineup"]:
            nick[p["player_id"]] = p.get("player_nickname") or p["player_name"]
    for e in json.load(open(SB / f"events/{mid}.json")):
        if e["type"]["name"] != "Pass" or "recipient" not in e["pass"] or "outcome" in e["pass"]:
            continue                                        # completed passes only (no outcome = complete)
        rows.append({"match": mid, "stage": m["competition_stage"]["name"], "team": e["team"]["name"], "possession": e["possession"],
                     "minute": e["minute"], "passer": e["player"]["id"], "receiver": e["pass"]["recipient"]["id"],
                     "x": e["location"][0], "y": e["location"][1], "end_x": e["pass"]["end_location"][0], "end_y": e["pass"]["end_location"][1]})
d = pd.DataFrame(rows)
d["passer_name"] = d.passer.map(nick); d["receiver_name"] = d.receiver.map(nick)
d.to_csv(Path(__file__).parent / "data" / "passes.csv.gz", index=False, compression="gzip")
print(len(d), "completed passes in", d.match.nunique(), "matches")
