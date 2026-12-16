"""Lövések letöltése a StatsBomb Open Data-ból és jellemzők előállítása."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
# (competition_id, season_id, halmaz)
COMPETITIONS = [(2, 27, "train"), (11, 27, "train"), (12, 27, "train"),
                (9, 27, "train"), (7, 27, "train"),
                (43, 106, "test"), (55, 282, "test")]
GOAL_Y, POST_LOW, POST_HIGH = 40.0, 36.0, 44.0  # pálya: 120 x 80 yard

def get_json(path):
    for attempt in range(4):
        try:
            r = requests.get(f"{BASE}/{path}", timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 3:
                raise

def in_triangle(p, a, b, c):
    cross = lambda u, v, w: (u[0]-w[0])*(v[1]-w[1]) - (v[0]-w[0])*(u[1]-w[1])
    d = cross(p, a, b), cross(p, b, c), cross(p, c, a)
    return not (min(d) < 0 and max(d) > 0)

def parse_match(job):
    match_id, split = job
    rows = []
    for e in get_json(f"events/{match_id}.json"):
        # büntetők kimaradnak
        if e["type"]["name"] != "Shot" or e["period"] == 5:
            continue
        s = e["shot"]
        if s["type"]["name"] == "Penalty":
            continue
        x, y = e["location"][:2]
        dx, dy = 120 - x, y - GOAL_Y
        a = np.arctan2(POST_LOW - y, dx)
        b = np.arctan2(POST_HIGH - y, dx)
        defenders, gk_dist = 0, np.nan
        for pl in s.get("freeze_frame", []):
            if pl["teammate"]:
                continue
            if pl["position"]["name"] == "Goalkeeper":
                gk_dist = float(np.hypot(120 - pl["location"][0], pl["location"][1] - GOAL_Y))
            elif in_triangle(pl["location"], (x, y), (120, POST_LOW), (120, POST_HIGH)):
                defenders += 1
        rows.append(dict(
            match_id=match_id, split=split,
            player=e["player"]["name"], team=e["team"]["name"],
            x=x, y=y, distance=np.hypot(dx, dy), angle=abs(b - a),
            header=int(s["body_part"]["name"] == "Head"),
            first_time=int(s.get("first_time", False)),
            under_pressure=int(e.get("under_pressure", False)),
            free_kick=int(s["type"]["name"] == "Free Kick"),
            counter=int(e["play_pattern"]["name"] == "From Counter"),
            defenders=defenders, gk_distance=gk_dist,
            goal=int(s["outcome"]["name"] == "Goal"),
            statsbomb_xg=s["statsbomb_xg"]))
    return rows

def load_shots(cache="data/shots.csv"):
    cache = Path(cache)
    if cache.exists():
        return pd.read_csv(cache)
    jobs = [(m["match_id"], split) for c, s, split in COMPETITIONS
            for m in get_json(f"matches/{c}/{s}.json")]
    print(f"{len(jobs)} meccs letöltése...")
    with ThreadPoolExecutor(32) as pool:
        rows = [r for match in pool.map(parse_match, jobs) for r in match]
    df = pd.DataFrame(rows)
    cache.parent.mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
    return df
