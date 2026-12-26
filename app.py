"""CourtChem: context-aware lineup and synergy explorer (Warriors, 2025-26)."""
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CourtChem", page_icon="🏀", layout="wide")

GOLD, BLUE, BG, CARD, LINE = "#FFC72C", "#1D428A", "#0F172A", "#1E293B", "#334155"
TEXT, MUTED, GOOD, BAD = "#F8FAFC", "#94A3B8", "#4ADE80", "#FB7185"
# data name -> display name. These are two different players.
RENAME = {"S. Curry": "Stephen Curry", "S. Curry (2)": "Seth Curry"}
# key: (label, higher is better)
METRICS = {"assist": ("Ball movement", True), "three": ("3PT volume", True), "rim": ("Rim pressure", True),
           "scoring": ("Scoring", True), "turnover": ("Ball security", False), "allowed": ("Defense", False)}


def style():
    st.markdown(f"""<style>
    .stApp, header[data-testid="stHeader"] {{background:{BG}; color:{TEXT}}}
    section[data-testid="stSidebar"] {{background:{CARD}; border-right:1px solid {LINE}}}
    h1,h2,h3,h4,p,label,li {{color:{TEXT} !important}}
    [data-testid="stCaptionContainer"] p {{color:{MUTED} !important}}
    div[data-baseweb="select"] > div {{background:{BG}; border-color:{LINE}; color:{TEXT}}}
    span[data-baseweb="tag"] {{background:{BLUE} !important; border:1px solid {GOLD}}}
    .card {{background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:16px; margin-bottom:8px}}
    .card.on {{border:2px solid {GOLD}}}
    .big {{font-size:2rem; font-weight:800; color:{GOLD}}}
    .badge {{display:inline-block; background:{BLUE}; border:1px solid {GOLD}; border-radius:20px; padding:5px 14px; font-weight:700}}
    .stButton button {{background:{BLUE}; color:{TEXT}; border:1px solid {LINE}; width:100%}}
    </style>""", unsafe_allow_html=True)


# ---------- data and filtering ----------
@st.cache_data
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


@st.cache_data
def pair_table():
    team = measure(np.ones(len(OFF), bool))
    return team, {frozenset(p): shrink(measure(has(p)), team, 300) for p in combinations(ROSTER, 2)}


def synergy(a, b):
    """Pair net points per 100 chances, compared with the team."""
    p = PAIRS[frozenset((a, b))]
    return (p["scoring"] - p["allowed"]) - (TEAM["scoring"] - TEAM["allowed"])


@st.cache_data
def lineup(five):
    """Estimate from the 10 pairs, then add what this exact five did."""
    prior = {m: np.mean([PAIRS[frozenset(p)][m] for p in combinations(five, 2)]) for m in METRICS}
    return shrink(measure(has(five)), prior, 150)


def edge(vals, m):
    """Standard deviations better than the team, using the spread across pairs."""
    sd = np.std([p[m] for p in PAIRS.values()]) or 1
    return (vals[m] - TEAM[m]) / sd * (1 if METRICS[m][1] else -1)


def fit(vals, needs):
    return float(np.clip(50 + 15 * np.mean([edge(vals, m) for m in needs]), 0, 100))


def chemistry(five):
    return float(np.mean([synergy(a, b) for a, b in combinations(five, 2)]))


def game_state(margin, minutes):
    if minutes <= 5 and abs(margin) <= 8:
        return "High-leverage clutch", ["scoring", "turnover", "allowed"]
    if margin <= -10:
        return "Deficit: high-variance three-point push", ["three", "scoring"]
    if margin >= 8 and minutes <= 12:
        return "Protect the lead: low-turnover control", ["turnover", "allowed"]
    return "Standard rotation / matchup play", ["scoring", "allowed"]


def recommend(available, needs):
    """Best three fives, sharing at most three players with each other."""
    pool = [f for f in FIVES if set(f) <= set(available) and has(f)[OFF[:, 0] > 0].sum() >= 30]
    ranked = sorted(pool, key=lambda f: -fit(lineup(f), needs))
    picks = []
    # fallback: combinations of the most-used available players
    extra = sorted(combinations(available[:10], 5), key=lambda f: -fit(lineup(tuple(sorted(f))), needs))
    for f in ranked + [tuple(sorted(f)) for f in extra]:
        if all(len(set(f) & set(p)) <= 3 for p in picks):
            picks.append(f)
        if len(picks) == 3:
            break
    return picks


# ---------- charts ----------
def dark(fig, height):
    fig.update_layout(height=height, paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
                      margin=dict(l=30, r=30, t=30, b=30))
    return fig


def court(five):
    fig = go.Figure()
    chalk = dict(color=MUTED, width=1.5)
    for kind, x0, y0, x1, y1 in [("rect", -25, 0, 25, 47), ("rect", -8, 0, 8, 19), ("circle", -6, 13, 6, 25),
                                 ("circle", -.75, 4.5, .75, 6)]:
        fig.add_shape(type=kind, x0=x0, y0=y0, x1=x1, y1=y1, line=chalk)
    fig.add_shape(type="path", path="M -22 0 L -22 14 Q 0 44 22 14 L 22 0", line=chalk)
    # highest rim share goes nearest the basket
    solo = {p: measure(has([p])) for p in five}
    order = sorted(five, key=lambda p: -solo[p]["rim"])
    spot = dict(zip(order, [(-6, 9), (13, 11), (-18, 20), (18, 25), (0, 34)]))
    for a, b in combinations(five, 2):
        s = synergy(a, b)
        strength = float(np.clip((s + 8) / 16, 0, 1))
        (x0, y0), (x1, y1) = spot[a], spot[b]
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, opacity=.15 + .8 * strength,
                      line=dict(color=GOLD, width=1 + 8 * strength))
    tips = [f"<b>{p}</b><br>Team with him on court:<br>Scoring {solo[p]['scoring']:.0f} | Allowed {solo[p]['allowed']:.0f}"
            f"<br>Rim {solo[p]['rim']:.0f}% | Threes {solo[p]['three']:.0f}%" for p in five]
    fig.add_trace(go.Scatter(x=[spot[p][0] for p in five], y=[spot[p][1] for p in five], mode="markers+text",
                             text=list(five), textposition="bottom center", hovertext=tips, hoverinfo="text",
                             marker=dict(size=30, color=BLUE, line=dict(color=GOLD, width=3))))
    fig.update_xaxes(visible=False, range=[-27, 27])
    fig.update_yaxes(visible=False, range=[-1, 48], scaleanchor="x")
    return dark(fig, 500).update_layout(showlegend=False)


def radar(five):
    vals = lineup(five)
    names = [METRICS[m][0] for m in METRICS]
    r = [float(np.clip(50 + 15 * edge(vals, m), 0, 100)) for m in METRICS]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[50] * 7, theta=names + names[:1], name="Team average",
                                  line=dict(color=MUTED, dash="dash")))
    raw = [f"{vals[m]:.1f} (team {TEAM[m]:.1f})" for m in METRICS]
    fig.add_trace(go.Scatterpolar(r=r + r[:1], theta=names + names[:1], fill="toself", name="This lineup",
                                  text=raw + raw[:1], hovertemplate="%{theta}: %{text}",
                                  line=dict(color=GOLD), fillcolor="rgba(255,199,44,.35)"))
    fig.update_layout(polar=dict(bgcolor=CARD, radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor=LINE),
                                 angularaxis=dict(gridcolor=LINE)), legend=dict(orientation="h"))
    return dark(fig, 500)


# ---------- page ----------
style()
ROSTER, ON, OFF, DFN, FIVES = load()
TEAM, PAIRS = pair_table()

with st.sidebar:
    st.header("Game situation")
    margin = st.slider("Score difference (negative = behind)", -30, 30, -10)
    minutes = st.slider("Minutes left", 0, 48, 5)
    defenses = {"Not sure": [], "Zone (2-3, 1-3-1)": ["assist", "three"], "Packing the paint": ["three", "assist"],
                "Running us off the line": ["rim"], "Pressing or trapping": ["turnover", "assist"]}
    defense = st.selectbox("Opponent defense", list(defenses))
    out = st.multiselect("Unavailable players", ROSTER)
    state, base = game_state(margin, minutes)
    auto = list(dict.fromkeys(base + defenses[defense]))
    needs = st.multiselect("Priority skills", list(METRICS), default=auto, format_func=lambda m: METRICS[m][0],
                           key=f"needs-{'-'.join(auto)}")

st.title("CourtChem")
st.write("Context-aware 5-man lineup and synergy engine. Golden State Warriors, 2025-26.")
coach, explore = st.tabs(["Coach Mode", "Explore Players"])

with coach:
    st.markdown(f'<span class="badge">{state}</span>', unsafe_allow_html=True)
    available = [p for p in ROSTER if p not in out]
    needs = needs or ["scoring"]
    if len(available) < 5:
        st.warning("Fewer than five players are available. Remove someone from the unavailable list.")
    else:
        picks = recommend(available, needs)
        if st.session_state.get("chosen", 0) >= len(picks):
            st.session_state["chosen"] = 0
        chosen = st.session_state.get("chosen", 0)
        for i, (col, five) in enumerate(zip(st.columns(3), picks)):
            vals, score = lineup(five), fit(lineup(five), needs)
            strengths = sorted(METRICS, key=lambda m: -edge(vals, m))[:2]
            col.markdown(f'<div class="card {"on" if i == chosen else ""}"><b>Option {i + 1}</b><br>'
                         f'<span class="big">{score:.0f}</span> fit ({score - 50:+.1f} vs team)<br><br>'
                         + "<br>".join(five) +
                         f'<br><br><span style="color:{MUTED}">Best at: {", ".join(METRICS[m][0] for m in strengths)}<br>'
                         f'{vals["n"]} chances as this exact five</span></div>', unsafe_allow_html=True)
            col.button(f"Inspect option {i + 1}", key=f"b{i}", on_click=st.session_state.update, kwargs={"chosen": i})
        five = picks[chosen]
        left, right = st.columns(2)
        left.plotly_chart(court(five), width="stretch")
        right.plotly_chart(radar(five), width="stretch")
        st.caption("Thicker gold lines = better pair net rating. Court spots are ordered by rim share and are not "
                   "official positions. Fit 50 = team average.")

        st.subheader("What-if swap")
        bench = [p for p in available if p not in five]
        if bench:
            a, b = st.columns(2)
            leaving = a.selectbox("Take out", five)
            coming = b.selectbox("Bring in", bench)
            new = tuple(sorted([p for p in five if p != leaving] + [coming]))
            old_v, new_v = lineup(five), lineup(new)
            rows = [("Fit score", fit(old_v, needs), fit(new_v, needs), True),
                    ("Chemistry", chemistry(five), chemistry(new), True)]
            rows += [(METRICS[m][0], old_v[m], new_v[m], METRICS[m][1]) for m in METRICS]
            for i, col in enumerate(st.columns(4) + st.columns(4)):
                label, x, y, high = rows[i]
                label = {"Defense": "Opponent points", "Ball security": "Turnovers"}.get(label, label)
                color = MUTED if abs(y - x) < .05 else GOOD if (y > x) == high else BAD
                col.markdown(f'<div class="card">{label}<br><span class="big">{y:.1f}</span> '
                             f'<b style="color:{color}">{y - x:+.1f}</b></div>', unsafe_allow_html=True)
        st.caption("Lineup numbers are estimates: the average of its 10 pairs, adjusted by what that exact five did. "
                   "Samples are small, and the defense-to-skill links are coaching rules of thumb.")

with explore:
    st.subheader("Pairwise chemistry")
    z = [[None if a == b else round(synergy(a, b), 1) for b in ROSTER] for a in ROSTER]
    heat = go.Figure(go.Heatmap(z=z, x=ROSTER, y=ROSTER, text=z, texttemplate="%{text}",
                                colorscale=[[0, BG], [.5, BLUE], [1, GOLD]],
                                hovertemplate="%{y} + %{x}: %{z}<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    st.plotly_chart(dark(heat, 750), width="stretch")
    st.caption("Net points per 100 chances compared with the team. Small samples are pulled toward zero. "
               "This includes the effect of whoever else was on the floor.")

    st.subheader("Player table (team numbers while he is on court)")
    rows = []
    for p in ROSTER:
        v = measure(has([p]))
        top = max(METRICS, key=lambda m: edge(v, m))
        mates = sorted((q for q in ROSTER if q != p), key=lambda q: synergy(p, q))
        rows.append({"Player": p, "Chances": v["n"], "On-court profile": METRICS[top][0] if edge(v, top) > .25 else "Balanced",
                     **{("Opp. points" if m == "allowed" else "Turnover %" if m == "turnover" else METRICS[m][0]): round(v[m], 1) for m in METRICS},
                     "Best duo": mates[-1], "Worst duo": mates[0]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
