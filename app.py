from itertools import combinations
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lineup Chemistry", page_icon="🏀", layout="wide")
BLUE, GOLD = "#1D428A", "#FFC72C"


@st.cache_data
def load():
    ev = pd.read_csv("events.csv")
    ev["chance"] = 1
    lineups = ev["players"].str.split("|", regex=False)
    everyone = lineups.explode().value_counts()
    names = list(everyone[everyone >= 300].index)
    on = pd.DataFrame({n: lineups.apply(lambda l: n in l) for n in names})
    return ev, on


ev, on = load()


def measure(mask):
    o = ev[mask & (ev["warriors"] == 1)][["shot", "made", "rim", "three", "assisted", "turnover", "points", "dunk", "fastbreak", "chance"]].sum()
    d = ev[mask & (ev["warriors"] == 0)][["points", "chance"]].sum()
    return {"n": int(o.chance),
            "rim": 100 * o.rim / max(o.shot, 1), "three": 100 * o.three / max(o.shot, 1),
            "assist": 100 * o.assisted / max(o.made, 1), "turnover": 100 * o.turnover / max(o.chance, 1),
            "scoring": 100 * o.points / max(o.chance, 1), "allowed": 100 * d.points / max(d.chance, 1),
            "dunk": 100 * o.dunk / max(o.shot, 1), "fast": 100 * o.fastbreak / max(o.shot, 1)}


@st.cache_data
def all_trios():
    rows = []
    for trio in combinations(on.columns, 3):
        mask = on[list(trio)].all(axis=1).values
        if mask.sum() >= 400:  # both teams' chances
            row = measure(mask)
            if row["n"] >= 200:
                rows.append({"trio": trio, **row})
    return pd.DataFrame(rows)


# label, column, True if higher is better
NEEDS = {
    "Get to the rim": ("rim", True),
    "Hit threes": ("three", True),
    "Move the ball": ("assist", True),
    "Protect the ball": ("turnover", False),
    "Score points": ("scoring", True),
    "Get stops": ("allowed", False),
}
DEFENSES = {
    "Not sure": [],
    "Zone (2-3, 1-3-1)": ["Move the ball", "Hit threes"],
    "Packing the paint": ["Hit threes", "Move the ball"],
    "Running us off the three-point line": ["Get to the rim"],
    "Pressing or trapping": ["Protect the ball", "Move the ball"],
}

st.markdown(f"""<div style="background:{BLUE};padding:22px;border-radius:14px;border-bottom:8px solid {GOLD}">
<h1 style="color:white;margin:0">🏀 Lineup Chemistry</h1>
<p style="color:{GOLD};margin:0">Who should be on the floor right now? (Warriors, 2025-26)</p></div>""",
            unsafe_allow_html=True)

coach, explore = st.tabs(["Coach Mode", "Explore players"])

with coach:
    a, b, c = st.columns(3)
    margin = a.slider("Score (minus means we are behind)", -30, 30, -10)
    minutes = b.slider("Minutes left in the game", 0, 48, 5)
    defense = c.selectbox("What is their defense doing?", list(DEFENSES))
    out = st.multiselect("Who is unavailable? (injured, fouled out, resting)", list(on.columns))

    suggested = list(DEFENSES[defense])
    if margin < 0 and minutes <= 8:
        suggested += ["Score points", "Get stops"]
        plan = f"Down {-margin} with {minutes} minutes left: we need points and stops."
    elif margin > 0 and minutes <= 8:
        suggested += ["Protect the ball", "Get stops"]
        plan = f"Up {margin} with {minutes} minutes left: protect the ball and get stops."
    else:
        suggested += ["Score points"]
        plan = "Plenty of game left, or tied: play to the matchup."
    st.info(plan)
    needs = st.multiselect("What we need (change these if you disagree)", list(NEEDS),
                           default=list(dict.fromkeys(suggested)), key=f"needs-{'-'.join(suggested)}")

    trios = all_trios()
    trios = trios[trios["trio"].apply(lambda t: not set(t) & set(out))].copy()
    if not needs or trios.empty:
        st.warning("Pick at least one need, or make more players available.")
    else:
        team = measure(np.ones(len(ev), bool))
        trios["score"] = 0.0
        for need in needs:
            col, high = NEEDS[need]
            # pull small samples toward the team average
            fair = (trios[col] * trios["n"] + team[col] * 300) / (trios["n"] + 300)
            z = (fair - fair.mean()) / (fair.std() or 1)
            trios["score"] += z if high else -z

        picks = []
        for _, row in trios.sort_values("score", ascending=False).iterrows():
            if all(len(set(row.trio) & set(p.trio)) <= 1 for p in picks):
                picks.append(row)
            if len(picks) == 3:
                break

        for i, (col, p) in enumerate(zip(st.columns(3), picks)):
            with col.container(border=True):
                st.subheader(["Best fit", "Second option", "Third option"][i])
                for name in p.trio:
                    st.markdown(f"#### {name}")
                base = on[list(p.trio)].all(axis=1)
                others = [n for n in on.columns if n not in p.trio and n not in out]
                extra = sorted(others, key=lambda n: -(base & on[n]).sum())[:2]
                st.write("Usually alongside: " + ", ".join(extra))
                for need in needs:
                    key, high = NEEDS[need]
                    diff = p[key] - team[key]
                    good = (diff > 0) == high
                    st.write(f"{'✅' if good else '⚠️'} {need}: **{p[key]:.0f}** (team {team[key]:.0f})")
                st.caption(f"{'More data' if p['n'] >= 600 else 'Limited data, be careful'}: {p['n']} chances together")

    st.caption("The link between a defense and what you need is a coaching rule of thumb, not something measured here. "
               "These groups were picked as the best of many, so their numbers probably look better than they would next game.")

with explore:
    picked = st.multiselect("Pick 1 to 3 players", list(on.columns), max_selections=3)
    if picked:
        mask = on[picked].all(axis=1).values
        yes, no = measure(mask), measure(~mask)
        if min(yes["n"], no["n"]) < 150:
            st.warning("Not enough data for this group.")
        else:
            labels = {"rim": "Shots at the rim %", "three": "Threes %", "dunk": "Dunks %", "fast": "Fast break shots %",
                      "assist": "Assisted baskets %", "turnover": "Turnovers %",
                      "scoring": "Points per 100 chances", "allowed": "Opponent points per 100 chances"}
            st.write(f"{yes['n']} chances together. A chance is a shot or a turnover.")
            left, right = st.columns(2)
            for i, (k, label) in enumerate(labels.items()):
                (left if i % 2 == 0 else right).metric(
                    label, f"{yes[k]:.1f}", f"{yes[k] - no[k]:+.1f} vs otherwise",
                    delta_color="inverse" if k in ("turnover", "allowed") else "normal" if k == "scoring" else "off")
            st.caption("Some of these gaps may be luck.")
