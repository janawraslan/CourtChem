"""Rebuild data.json from events.csv:  python export_data.py"""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

IDS = {'B. Podziemski': 1641764, 'D. Green': 203110, 'Stephen Curry': 201939, 'G. Payton II': 1627780, 'G. Santos': 1630611, 'M. Moody': 1630541, 'D. Melton': 1629001, 'Q. Post': 1642366, 'J. Butler III': 202710, 'W. Richard': 1642954, 'P. Spencer': 1630311, 'A. Horford': 201143, 'B. Hield': 1627741, 'J. Kuminga': 1630228, 'K. Porziņģis': 204001, 'T. Jackson-Davis': 1631218, 'L. Cryer': 1643018, 'M. Leons': 1642502, 'N. Williams': 1631466, 'Seth Curry': 203552, 'O. Yurtseven': 1630209, 'C. Bassey': 1629646, 'St. Curry': 201939}
RENAME = {"S. Curry": "Stephen Curry", "S. Curry (2)": "Seth Curry"}
METRICS = {"assist": ("Ball movement", True), "three": ("3PT volume", True), "rim": ("Rim pressure", True),
           "scoring": ("Scoring", True), "turnover": ("Ball security", False), "allowed": ("Defense", False)}
JOBS = {"turnover": "Ball keepers", "allowed": "Stoppers", "rim": "Rim pressure",
        "three": "Floor spacers", "assist": "Ball movers", "scoring": "Scorers"}


def load():
    ev = pd.read_csv("events.csv")
    lists = ev["players"].str.split("|", regex=False).apply(lambda l: [RENAME.get(p.strip(), p.strip()) for p in l])
    counts = lists.explode().value_counts()
    roster = list(counts[counts >= 300].index)
    on = np.array([[p in l for p in roster] for l in lists])
    ev["chance"] = 1
    cols = ["chance", "shot", "made", "rim", "three", "assisted", "turnover", "points"]
    off = ev[cols].to_numpy(float) * (ev["warriors"] == 1).to_numpy()[:, None]
    dfn = ev[["chance", "points"]].to_numpy(float) * (ev["warriors"] == 0).to_numpy()[:, None]
    fives = lists[lists.str.len() == 5].apply(lambda l: tuple(sorted(l))).value_counts()
    return roster, on, off, dfn, [f for f in fives.index if set(f) <= set(roster)]


def measure(mask):
    n, shot, made, rim, three, ast, tov, pts = OFF[mask].sum(0)
    dn, dpts = DFN[mask].sum(0)
    return {"n": int(n), "rim": 100 * rim / max(shot, 1), "three": 100 * three / max(shot, 1),
            "assist": 100 * ast / max(made, 1), "turnover": 100 * tov / max(n, 1),
            "scoring": 100 * pts / max(n, 1), "allowed": 100 * dpts / max(dn, 1)}


def has(players):
    return ON[:, [ROSTER.index(p) for p in players]].all(axis=1)


def shrink(raw, prior, k):
    """Pull small samples toward a prior so a few lucky plays do not dominate."""
    w = raw["n"] / (raw["n"] + k)
    return {m: w * raw[m] + (1 - w) * prior[m] for m in METRICS} | {"n": raw["n"]}


def pair_table():
    team = measure(np.ones(len(OFF), bool))
    return team, {frozenset(p): shrink(measure(has(p)), team, 300) for p in combinations(ROSTER, 2)}


def synergy(a, b):
    """Pair net points per 100 chances, compared with the team."""
    p = PAIRS[frozenset((a, b))]
    return (p["scoring"] - p["allowed"]) - (TEAM["scoring"] - TEAM["allowed"])


def edge(vals, m):
    """Standard deviations better than the team, using the spread across pairs."""
    sd = np.std([p[m] for p in PAIRS.values()]) or 1
    return (vals[m] - TEAM[m]) / sd * (1 if METRICS[m][1] else -1)


def validate():
    """Learn pair chemistry on the first 55 games, test it on the last 27."""
    games = pd.read_csv("events.csv", usecols=["game"])["game"].to_numpy()
    early = np.isin(games, np.sort(np.unique(games))[:55])

    def net(mask):
        o, d = OFF[mask].sum(0), DFN[mask].sum(0)
        return 100 * o[7] / max(o[0], 1) - 100 * d[1] / max(d[0], 1), o[0]

    team = net(early)[0]
    pair = {}
    for p in combinations(ROSTER, 2):
        v, n = net(early & has(p))
        pair[frozenset(p)] = (v - team) * n / (n + 300)
    rows = []
    for f in FIVES:
        actual, n = net(~early & has(f))
        if n >= 20:
            rows.append({"predicted": np.mean([pair[frozenset(p)] for p in combinations(f, 2)]),
                         "actual": actual, "chances": n})
    return pd.DataFrame(rows)


def sub_check():
    """In the last 27 games, did each substitution move the style the way earlier games suggested?"""
    ev = pd.read_csv("events.csv")
    games = ev["game"].to_numpy()
    early = np.isin(games, np.sort(np.unique(games))[:55])
    cols = {"Three-point share": "three", "Turnover rate": "turnover", "Rim share": "rim"}

    def rates(mask):
        n, shot, _, rim, three, _, tov, _ = OFF[mask].sum(0)
        return {"three": three / max(shot, 1), "turnover": tov / max(n, 1), "rim": rim / max(shot, 1)}, n

    pair = {frozenset(p): rates(early & has(p)) for p in combinations(ROSTER, 2)}
    base = rates(early)[0]

    def expected(five, m):
        vals = [pair[frozenset(p)] for p in combinations(five, 2)]
        return np.mean([(v[m] * n + base[m] * 300) / (n + 300) for v, n in vals])

    mine = ev[(ev["warriors"] == 1) & ~early].copy()
    mine["five"] = mine["players"].apply(lambda s: tuple(sorted(RENAME.get(p, p) for p in s.split("|"))))
    mine["stint"] = ((mine["five"] != mine["five"].shift()) | (mine["game"] != mine["game"].shift())).cumsum()
    st_ = mine.groupby("stint").agg(game=("game", "first"), five=("five", "first"), n=("chance" if "chance" in mine else "shot", "size"),
                                    shot=("shot", "sum"), three=("three", "sum"), rim=("rim", "sum"), turnover=("turnover", "sum"))
    st_ = st_[(st_.n >= 5) & st_.five.apply(lambda f: len(f) == 5 and set(f) <= set(ROSTER))]
    out = []
    for label, m in cols.items():
        hit = total = 0
        for a, b in zip(st_.itertuples(), st_.iloc[1:].itertuples()):
            if a.game != b.game or a.five == b.five:
                continue
            guess = expected(b.five, m) - expected(a.five, m)
            den = "n" if m == "turnover" else "shot"
            real = getattr(b, m) / max(getattr(b, den), 1) - getattr(a, m) / max(getattr(a, den), 1)
            if abs(guess) >= .01 and real != 0:
                total += 1
                hit += (guess > 0) == (real > 0)
        out.append((label, hit, total))
    return out


def tag(p):
    v = measure(has([p]))
    top = max(METRICS, key=lambda m: edge(v, m))
    return JOBS[top] if edge(v, top) > .25 else "Balanced"


ROSTER, ON, OFF, DFN, FIVES = load()
TEAM, PAIRS = pair_table()
ev = pd.read_csv("events.csv")
FB = (ev["fastbreak"] * (ev["warriors"] == 1)).to_numpy()
SHOT = (ev["shot"] * (ev["warriors"] == 1)).to_numpy()
def lean():
    """Each pair's turnover, three and rim tendency vs the team, computed exactly as in validate.py."""
    cols = ev[["chance" if "chance" in ev else "shot", "shot", "three", "rim", "turnover"]].copy()
    cols.iloc[:, 0] = 1
    x = cols.to_numpy(float) * (ev["warriors"] == 1).to_numpy()[:, None]
    def rates(v):
        return np.array([v[4] / max(v[0], 1), v[2] / max(v[1], 1), v[3] / max(v[1], 1)]) * 100, np.array([v[0], v[1], v[1]])
    base = rates(x.sum(0))[0]
    out = {}
    for p in combinations(ROSTER, 2):
        r, n = rates(x[has(p)].sum(0))
        out["|".join(sorted(p))] = dict(zip(("turnover", "three", "rim"), (n / (n + 300) * (r - base)).tolist()))
    return out


t = validate()
w = t.chances / t.chances.sum()
dx, dy = t.predicted - (w * t.predicted).sum(), t.actual - (w * t.actual).sum()
r = (w * dx * dy).sum() / np.sqrt((w * dx**2).sum() * (w * dy**2).sum())
local = {p: f"headshots/{p}.png" for p in ROSTER if Path(f"headshots/{p}.png").exists()}
data = {
    "roster": ROSTER, "team": TEAM, "metrics": {m: v[0] for m, v in METRICS.items()},
    "sign": {m: 1 if v[1] else -1 for m, v in METRICS.items()}, "jobs": JOBS,
    "sd": {m: float(np.std([p[m] for p in PAIRS.values()])) or 1 for m in METRICS},
    "pairs": {"|".join(sorted(p)): v | {"syn": synergy(*p)} for p, v in PAIRS.items()},
    "fives": {"|".join(f): measure(has(f)) for f in FIVES},
    "tags": {p: tag(p) for p in ROSTER},
    "img": {p: f"https://cdn.nba.com/headshots/nba/latest/1040x760/{IDS[p]}.png" for p in ROSTER if p in IDS} | local,
    "validation": {"r": float(r), "n": len(t),
                   "miss": float((w * (t.predicted - t.actual + (w * t.actual).sum()).abs()).sum()),
                   "flat": float((w * dy.abs()).sum())},
    "subs": sub_check(),
    "lean": lean(),
    "multi": json.loads(Path("validation.json").read_text()),  # from validate.py
    "fast": {"|".join(sorted(p)): float(100 * FB[has(p)].sum() / max(SHOT[has(p)].sum(), 1)) for p in combinations(ROSTER, 2)},
    "fastTeam": float(100 * FB.sum() / SHOT.sum()),
}
Path("data.json").write_text(json.dumps(data, default=float))
print("data.json written:", len(ROSTER), "players, r =", round(float(r), 2), data["subs"])
