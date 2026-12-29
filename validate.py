"""Out-of-sample tests on every NBA team, 2023-24 to 2025-26.  python validate.py  ->  validation.json
Learn on each team's first two thirds of games, test five-man lineups on its last third."""
import json, tarfile, urllib.request
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ACT = {"2pt", "3pt", "rebound", "turnover", "foul", "freethrow", "steal", "block", "violation", "jumpball"}
# columns: chances, shots, threes, rim, turnovers, points, opp chances, opp points
ZERO = lambda: np.zeros(8)

def season(year):
    csv = Path(f"cdnnba_{year}.csv")
    if not csv.exists():
        urllib.request.urlretrieve(f"https://github.com/shufinskiy/nba_data/raw/main/datasets/cdnnba_{year}.tar.xz", "dl.tar.xz")
        with tarfile.open("dl.tar.xz") as f:
            f.extractall()
    cols = ["gameId", "period", "orderNumber", "teamTricode", "personId", "actionType", "subType", "shotResult", "shotDistance"]
    return pd.read_csv(csv, usecols=cols, low_memory=False).sort_values(["gameId", "period", "orderNumber"])

def games_with_lineups(d):
    """Yield (game, {team: stats by five}, {player: points})."""
    for game, g in d.groupby("gameId", sort=True):
        rows = list(g.itertuples(index=False))
        teams = sorted({r.teamTricode for r in rows if isinstance(r.teamTricode, str)})
        stats = {t: defaultdict(ZERO) for t in teams}
        points, last = defaultdict(float), {t: [] for t in teams}
        for period in sorted({r.period for r in rows}):
            plays = [r for r in rows if r.period == period]
            on = {}
            for t in teams:
                start, came = [], set()
                for r in plays:
                    if r.teamTricode != t or not r.personId > 0:
                        continue
                    if r.actionType == "substitution" and r.subType == "in":
                        came.add(r.personId)
                    elif r.actionType == "substitution" or (r.actionType in ACT and r.subType != "technical"):
                        if r.personId not in came and r.personId not in start:
                            start.append(r.personId)
                start += [p for p in last[t] if p not in start and p not in came][: max(0, 5 - len(start))]
                on[t] = set(start)
            for r in plays:
                t = r.teamTricode
                if t not in on:
                    continue
                if r.actionType == "substitution":
                    (on[t].add if r.subType == "in" else on[t].discard)(r.personId)
                    continue
                made = r.shotResult == "Made"
                if r.actionType == "freethrow" and made:
                    points[t, r.personId] += 1
                if r.actionType not in ("2pt", "3pt", "turnover"):
                    continue
                shot = r.actionType != "turnover"
                pts = made * (3 if r.actionType == "3pt" else 2) if shot else 0
                if r.personId > 0:
                    points[t, r.personId] += pts
                for side in teams:
                    five = frozenset(on[side])
                    if len(five) != 5:
                        continue
                    v = stats[side][five]
                    if side == t:
                        v[:6] += (1, shot, r.actionType == "3pt", shot and r.shotDistance <= 4, not shot, pts)
                    else:
                        v[6:] += (1, pts)
            last = {t: list(on[t]) for t in teams}
        yield game, stats, points

def rates(v):
    return {"net": 100 * (v[5] / max(v[0], 1) - v[7] / max(v[6], 1)), "three": 100 * v[2] / max(v[1], 1),
            "rim": 100 * v[3] / max(v[1], 1), "turnover": 100 * v[4] / max(v[0], 1)}

def weight(m, v):
    return v[1] if m in ("three", "rim") else v[0]

rows = []
for year in (2023, 2024, 2025):
    by_team = defaultdict(list)
    for game, stats, points in games_with_lineups(season(year)):
        for t in stats:
            by_team[t].append((stats[t], {p: n for (tm, p), n in points.items() if tm == t}))
    for team, games in by_team.items():
        cut = len(games) * 2 // 3
        train, test = defaultdict(ZERO), defaultdict(ZERO)
        scored = defaultdict(float)
        for i, (st, pts) in enumerate(games):
            for five, v in st.items():
                (train if i < cut else test)[five] += v
            if i < cut:
                for p, n in pts.items():
                    scored[p] += n
        total = sum(train.values(), ZERO())
        one, two = defaultdict(ZERO), defaultdict(ZERO)
        for five, v in train.items():
            for p in five:
                one[p] += v
            for p in combinations(sorted(five), 2):
                two[p] += v
        base = rates(total)

        def shrunk(v, m, k=300):
            w = weight(m, v) / (weight(m, v) + k)
            return w * (rates(v)[m] - base[m])

        for five, v in test.items():
            if v[0] < 30 or v[6] < 30:
                continue
            f = sorted(five)
            row = {"team": f"{team}{year}", "n": v[0]}
            for m in base:
                row[f"actual_{m}"] = rates(v)[m] - base[m]
                row[f"pairs_{m}"] = np.mean([shrunk(two.get(p, ZERO()), m) for p in combinations(f, 2)])
                row[f"players_{m}"] = np.mean([shrunk(one.get(p, ZERO()), m) for p in f])
                row[f"same five_{m}"] = shrunk(train.get(five, ZERO()), m, 150)
            row["scorers_net"] = sum(scored.get(p, 0) for p in f) / cut
            rows.append(row)
    print(year, "done:", len(rows), "test lineups so far", flush=True)

t = pd.DataFrame(rows)

def corr(x, y, w):
    w = w / w.sum()
    x, y = x - (w * x).sum(), y - (w * y).sum()
    d = np.sqrt((w * x * x).sum() * (w * y * y).sum())
    return float((w * x * y).sum() / d) if d else 0.0

groups = [g for _, g in t.groupby("team")]
rng = np.random.default_rng(0)
boots = [pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(300)]

def test(col, actual):
    lo, hi = np.percentile([corr(b[col].to_numpy(), b[actual].to_numpy(), b.n.to_numpy()) for b in boots], [2.5, 97.5])
    return {"r": corr(t[col].to_numpy(), t[actual].to_numpy(), t.n.to_numpy()), "low": float(lo), "high": float(hi)}

out = {"lineups": len(t), "team_seasons": len(groups), "net": {}, "style": {}}
for name, col in [("Pair chemistry (ours)", "pairs_net"), ("Individual on-court ratings", "players_net"),
                  ("That exact five's past", "same five_net"), ("Five top scorers", "scorers_net")]:
    out["net"][name] = test(col, "actual_net")
for m, label in [("three", "Three-point share"), ("rim", "Rim share"), ("turnover", "Turnover rate")]:
    out["style"][label] = {k: test(f"{k}_{m}", f"actual_{m}") for k in ("pairs", "players", "same five")}
Path("validation.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))

# Are we really better than each baseline? Also: top third minus bottom third, in actual points per 100.
for name, col in [("Pair chemistry (ours)", "pairs_net"), ("Individual on-court ratings", "players_net"),
                  ("That exact five's past", "same five_net"), ("Five top scorers", "scorers_net")]:
    q = t.groupby("team")[col].rank(pct=True)
    mean = lambda m: np.average(t.actual_net[m], weights=t.n[m])
    out["net"][name]["gap"] = float(mean(q > 2 / 3) - mean(q <= 1 / 3))
    d = [corr(b.pairs_net.to_numpy(), b.actual_net.to_numpy(), b.n.to_numpy())
         - corr(b[col].to_numpy(), b.actual_net.to_numpy(), b.n.to_numpy()) for b in boots]
    out["net"][name]["ours_minus"] = [float(x) for x in np.percentile(d, [2.5, 97.5])]
Path("validation.json").write_text(json.dumps(out, indent=1))
print({k: (round(v["gap"], 1), [round(x, 3) for x in v["ours_minus"]]) for k, v in out["net"].items()})

# Game forecast: a five is rated "lower" or "higher" if its pair estimate is in the bottom or top 20%.
# Hit = its later games really landed on that side of the team's average. Baseline = how often ANY lineup did.
def rate(frame, m, cut, sign):
    pick = frame[sign * frame[f"pairs_{m}"] >= sign * cut]
    hit = np.average(sign * pick[f"actual_{m}"] > 0, weights=pick.n)
    return float(hit), float(np.average(sign * frame[f"actual_{m}"] > 0, weights=frame.n)), len(pick)

out["forecast"] = {}
for m in ("turnover", "three", "rim"):
    out["forecast"][m] = {}
    for side, q, sign in (("lower", 0.2, -1), ("higher", 0.8, 1)):
        cut = float(t[f"pairs_{m}"].quantile(q))
        hit, base, n = rate(t, m, cut, sign)
        lifts = [np.subtract(*rate(b, m, cut, sign)[:2]) for b in boots]
        low = float(np.percentile(lifts, 2.5))
        out["forecast"][m][side] = {"cut": cut, "hit": hit, "base": base, "n": n, "holds": bool(low > 0)}
Path("validation.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["forecast"]))
