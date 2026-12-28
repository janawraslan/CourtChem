"""CourtChem: context-aware lineup and synergy explorer (Warriors, 2025-26)."""
import base64
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="CourtChem", page_icon="🏀", layout="wide")

GOLD, BLUE, BG, CARD, LINE = "#FFC72C", "#1D428A", "#0F172A", "#1E293B", "#334155"
TEXT, MUTED, GOOD, BAD = "#F8FAFC", "#94A3B8", "#4ADE80", "#FB7185"
# data name -> display name. These are two different players.
IDS = {'B. Podziemski': 1641764, 'D. Green': 203110, 'Stephen Curry': 201939, 'G. Payton II': 1627780, 'G. Santos': 1630611, 'M. Moody': 1630541, 'D. Melton': 1629001, 'Q. Post': 1642366, 'J. Butler III': 202710, 'W. Richard': 1642954, 'P. Spencer': 1630311, 'A. Horford': 201143, 'B. Hield': 1627741, 'J. Kuminga': 1630228, 'K. Porziņģis': 204001, 'T. Jackson-Davis': 1631218, 'L. Cryer': 1643018, 'M. Leons': 1642502, 'N. Williams': 1631466, 'Seth Curry': 203552, 'O. Yurtseven': 1630209, 'C. Bassey': 1629646, 'St. Curry': 201939}
RENAME = {"S. Curry": "Stephen Curry", "S. Curry (2)": "Seth Curry"}
# key: (label, higher is better)
METRICS = {"assist": ("Ball movement", True), "three": ("3PT volume", True), "rim": ("Rim pressure", True),
           "scoring": ("Scoring", True), "turnover": ("Ball security", False), "allowed": ("Defense", False)}


def style():
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;800&family=Oswald:wght@500;600&family=Space+Grotesk:wght@400;600&display=swap');
.stApp,.stApp p,.stApp label,.stApp button,.stApp input{font-family:'Space Grotesk',sans-serif;font-variant-numeric:tabular-nums}
.stApp,header[data-testid="stHeader"]{background:#0B1326;color:#F8FAFC}
section[data-testid="stSidebar"]{background:#111C34}
.stApp h1,.stApp h2,.stApp h3,.num,.name{font-family:'Barlow Condensed',sans-serif!important}
.stApp h1{font-size:4.2rem;line-height:1;padding:0}
.strip{display:flex;gap:4px;overflow-x:auto;margin:8px 0}
.pl{flex:1;min-width:130px;height:250px;position:relative;background:linear-gradient(#1D428A,#0B1326);overflow:hidden}
.pl img{width:100%;height:190px;object-fit:cover;object-position:top}
.ini{font:800 5rem 'Barlow Condensed';color:#FFC72C;text-align:center;padding-top:45px}
.name{position:absolute;bottom:8px;left:10px;font-size:1.5rem;font-weight:800;line-height:1.05}
.name small{display:block;font:400 .8rem 'Space Grotesk';color:#94A3B8}
.stats{display:flex;flex-wrap:wrap;border-top:1px solid #334155;border-bottom:1px solid #334155;margin:10px 0}
.stats div{flex:1;min-width:110px;padding:10px 4px;color:#94A3B8}
.num{display:block;font-size:2.8rem;font-weight:800;color:#FFC72C;line-height:1.1}
.st-key-topbar{background:radial-gradient(circle at 8% 0,#FFC72C26,transparent 35%),radial-gradient(circle at 90% 100%,#1D428A55,transparent 45%),linear-gradient(110deg,#111C34,#171B24);border-bottom:1px solid #334155;padding:10px 18px;border-radius:12px}
.brand{display:flex;align-items:center;gap:12px;font:600 2.2rem 'Oswald',sans-serif;color:#F8FAFC}
.st-key-page div[role=radiogroup]{justify-content:flex-end;gap:6px}
.st-key-page label{padding:7px 14px;border-bottom:2px solid transparent}
.st-key-page label>div:first-child{display:none}
.st-key-page label:has(input:checked){border-color:#FFC72C;background:#FFC72C14}
.st-key-controls{background:linear-gradient(160deg,#152241,#10182B);box-shadow:inset 0 1px 0 #ffffff14}
.stApp h3{border-top:1px solid #334155;padding-top:14px}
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
    fig.update_layout(height=height, paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(color=TEXT, family="Space Grotesk"),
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


# ---------- validation ----------
@st.cache_data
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


# ---------- words ----------
JOBS = {"turnover": "Ball keepers", "allowed": "Stoppers", "rim": "Rim pressure",
        "three": "Floor spacers", "assist": "Ball movers", "scoring": "Scorers"}
DEF = {"Not sure": [], "Man-to-man": ["assist", "rim"], "2-3 zone": ["three", "assist"], "1-3-1 zone": ["assist", "three"],
       "Full-court press / traps": ["turnover", "assist"], "Switch-everything": ["rim", "assist"], "Drop coverage": ["three"]}
TRADE = {"Not sure": "Start with the score and clock, then adjust once you see their coverage.",
         "Man-to-man": "Cutting and passing can open the rim, but forcing it risks turnovers.",
         "2-3 zone": "Quick passing and threes can stretch it, but threes swing more from night to night.",
         "1-3-1 zone": "Move it to the corners; careless skip passes get picked off.",
         "Full-court press / traps": "Protect the ball first, even if that means fewer quick shots.",
         "Switch-everything": "Attack the mismatch at the rim without letting the ball stop.",
         "Drop coverage": "Pull-up and pick-and-pop threes are usually there."}
PRESETS = {"Trailing: need 3s": (-12, 6, "Not sure"), "Up late: protect the ball": (9, 4, "Not sure"),
           "Close and late: half-court": (0, 3, "Man-to-man"), "Beat the press": (-4, 8, "Full-court press / traps"),
           "Beat the zone": (0, 20, "2-3 zone"), "Balanced rotation": (0, 30, "Not sure")}
SWING = {"Scorers": "it leans on getting points now, which helps close a gap.",
         "Floor spacers": "more threes pull defenders out, with bigger hot and cold swings.",
         "Ball keepers": "fewer giveaways means fewer easy points for them.",
         "Stoppers": "holding them down keeps a lead or starts a comeback.",
         "Rim pressure": "attacking the basket can collapse their defense.",
         "Ball movers": "extra passes can pull a set defense apart."}


def apply(name):
    st.session_state.update(margin=PRESETS[name][0], minutes=PRESETS[name][1], defense=PRESETS[name][2])


def jobs_for(picks, needs):
    """One distinct label per option: its strongest priority skill not already taken."""
    used = []
    for f in picks:
        v = lineup(f)
        order = sorted(METRICS, key=lambda m: (m not in needs, -edge(v, m)))
        used.append(next(m for m in order if m not in used))
    return [JOBS[m] for m in used]


def stats(items):
    st.markdown('<div class="stats">' + "".join(f'<div><span class="num">{v}</span>{k}</div>' for k, v in items)
                + "</div>", unsafe_allow_html=True)


# ---------- live swap board ----------
@st.cache_data
def five_data():
    return {"|".join(f): measure(has(f)) for f in FIVES}


def headshot(p):
    local = Path("headshots") / f"{p}.png"
    if local.exists():
        return "data:image/png;base64," + base64.b64encode(local.read_bytes()).decode()
    return f"https://cdn.nba.com/headshots/nba/latest/1040x760/{IDS[p]}.png" if p in IDS else ""


def tag(p):
    v = measure(has([p]))
    top = max(METRICS, key=lambda m: edge(v, m))
    return JOBS[top] if edge(v, top) > .25 else "Balanced"


def board(five, needs, available):
    data = {"five": list(five), "needs": needs, "avail": available, "team": TEAM,
            "sd": {m: float(np.std([p[m] for p in PAIRS.values()])) or 1 for m in METRICS},
            "sign": {m: 1 if METRICS[m][1] else -1 for m in METRICS},
            "pairs": {"|".join(sorted(p)): PAIRS[p] | {"syn": synergy(*p)} for p in PAIRS},
            "fives": five_data(), "img": {p: headshot(p) for p in available}, "tags": {p: tag(p) for p in available}}
    html = Path("board.html").read_text().replace("__DATA__", json.dumps(data, default=float))
    if hasattr(st, "iframe"):
        st.iframe(html, height=1150)
    else:
        components.html(html, height=1150, scrolling=True)


# ---------- substitution check ----------
@st.cache_data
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


# ---------- page ----------
style()
ROSTER, ON, OFF, DFN, FIVES = load()
TEAM, PAIRS = pair_table()
for key, value in dict(margin=-10, minutes=5, defense="Not sure").items():
    st.session_state.setdefault(key, value)

LOGO = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none" stroke="#FFC72C" stroke-width="3"><rect x="3" y="3" width="42" height="42" rx="4" stroke="#4C6FBF"/><path d="M10 45V32a14 14 0 0 1 28 0v13M18 45V30h12v15"/><circle cx="24" cy="18" r="8"/></svg>').decode()
for key in ("margin", "minutes", "defense", "out"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]  # keep settings when switching pages
with st.container(key="topbar"):
    left, right = st.columns([2, 3], vertical_alignment="center")
    left.markdown(f'<div class="brand"><img src="data:image/svg+xml;base64,{LOGO}" width="42">CourtChem</div>', unsafe_allow_html=True)
    page = right.radio("Page", ["Coach Mode", "Explore Players", "Does it hold up?"], horizontal=True, label_visibility="collapsed", key="page")

if page == "Coach Mode":
    st.write("Set the game state to see which five-man Warriors groups fit right now. Talent alone isn't the whole story: "
             "different combinations go with different spacing, ball security and defense.")
    with st.container(border=True, key="controls"):
        names = list(PRESETS)
        for row in (names[:3], names[3:]):
            for col, name in zip(st.columns(3), row):
                col.button(name, on_click=apply, args=(name,), width="stretch")
        a, b, c, d = st.columns(4)
        margin = a.slider("Score (negative = behind)", -30, 30, key="margin")
        minutes = b.slider("Minutes left", 0, 48, key="minutes")
        defense = c.selectbox("Their defense", list(DEF), key="defense")
        out = d.multiselect("Unavailable (Warriors: out, injured, benched)", ROSTER, key="out")
        state, base = game_state(margin, minutes)
        auto = list(dict.fromkeys(base + DEF[defense]))
        with st.expander(f"{state}. Change what we need"):
            needs = st.multiselect("Priority skills", list(METRICS), default=auto, format_func=lambda m: METRICS[m][0],
                                   key=f"needs-{'-'.join(auto)}") or ["scoring"]
    if st.toggle("Coach readout", value=True):
        lead = f"down {-margin}" if margin < 0 else f"up {margin}" if margin > 0 else "tied"
        st.info(f"You're {lead} with {minutes} minutes left. {TRADE[defense]}")
    available = [p for p in ROSTER if p not in out]
    if len(available) < 5:
        st.warning("Fewer than five players are available. Remove someone from the unavailable list.")
    else:
        picks = recommend(available, needs)
        labels = jobs_for(picks, needs)
        if st.session_state.get("pick", 0) >= len(picks):
            st.session_state["pick"] = 0
        st.write("Three different five-man answers to the same situation. Each tends to play a different kind of game.")
        for j, (col, f) in enumerate(zip(st.columns(3), picks)):
            v = lineup(f)
            duo = max(combinations(f, 2), key=lambda p: synergy(*p))
            top = max(needs, key=lambda m: edge(v, m))
            col.subheader(labels[j])
            col.write(f"{duo[0]} and {duo[1]} are its best duo ({synergy(*duo):+.1f}), and among your needs it is "
                      f"strongest in {METRICS[top][0].lower()}.")
            col.caption(f"How it can swing the game: {SWING[labels[j]]}")
            col.button(f"Show {labels[j].lower()}", key=f"p{j}", type="primary" if j == st.session_state.get("pick", 0) else "secondary",
                       on_click=st.session_state.update, kwargs={"pick": j})
        board(picks[st.session_state.get("pick", 0)], needs, available)
        st.caption("Green and red show the change from the suggested five. Lineup numbers are estimates from small "
                   "samples. Court spots are not positions, and defense-to-skill links are coaching rules of thumb.")

if page == "Explore Players":
    duos = sorted((p for p in PAIRS if PAIRS[p]["n"] >= 150), key=lambda p: synergy(*p))
    best, worst = sorted(duos[-1]), sorted(duos[0])
    st.write(f"Best duo: **{' and '.join(best)}** ({synergy(*best):+.1f}). "
             f"Toughest duo: **{' and '.join(worst)}** ({synergy(*worst):+.1f}). Gold squares played better together.")
    z, text, tips = [], [], []
    for p in ROSTER:
        row = []
        for q in ROSTER:
            n = 0 if p == q else PAIRS[frozenset((p, q))]["n"]
            val = None if n < 50 else round(synergy(p, q), 1)
            why = "same player" if p == q else "never shared the floor" if n == 0 else f"only {n} chances" if n < 50 else f"{val:+.1f} on {n} chances"
            row.append((val, "—" if val is None else f"{val}", f"{p} + {q}: {why}"))
        z.append([r[0] for r in row]); text.append([r[1] for r in row]); tips.append([r[2] for r in row])
    heat = go.Figure(go.Heatmap(z=z, x=ROSTER, y=ROSTER, hoverongaps=True, customdata=tips, hovertemplate="%{customdata}<extra></extra>",
                                colorscale=[[0, BG], [.5, BLUE], [1, GOLD]], zmid=0))
    for i, p in enumerate(ROSTER):
        for j, q in enumerate(ROSTER):
            heat.add_annotation(x=q, y=p, text=text[i][j], showarrow=False, font=dict(size=10))
    heat.update_yaxes(autorange="reversed")
    st.plotly_chart(dark(heat, 750), width="stretch")
    rows = []
    for p in ROSTER:
        v = measure(has([p]))
        top = max(METRICS, key=lambda m: edge(v, m))
        mates = sorted((q for q in ROSTER if q != p and PAIRS[frozenset((p, q))]["n"] >= 150), key=lambda q: synergy(p, q)) or ["—"]
        rows.append({"Player": p, "Team profile with him on": JOBS[top] if edge(v, top) > .25 else "Balanced",
                     "Best duo": mates[-1], "Worst duo": mates[0], "Chances": v["n"]})
    st.markdown("**Team profile with him on:** what the team is most above average at while he plays. It is not his own role.  \n"
                "**Chances:** team shots and turnovers while he is on court. Treat low counts as a direction only.  \n"
                "**—** in the chart: same player, or fewer than 50 chances together. Best and worst duos need 150.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

if page == "Does it hold up?":
    t = validate()
    w = t["chances"] / t["chances"].sum()
    dx, dy = t.predicted - (w * t.predicted).sum(), t.actual - (w * t.actual).sum()
    r = (w * dx * dy).sum() / np.sqrt((w * dx**2).sum() * (w * dy**2).sum())
    mae = (w * (t.predicted - t.actual + (w * t.actual).sum()).abs()).sum()
    flat = (w * dy.abs()).sum()
    st.write("Pair chemistry was learned from the first 55 games, then checked against five-man net rating in the last 27. "
             "This tests the chemistry behind the score, not every priority setting.")
    stats([("Correlation (r)", f"{r:+.2f}"), ("R²", f"{r * r:.2f}"), ("Typical miss, chemistry", f"{mae:.0f}"),
           ("Typical miss, guessing average", f"{flat:.0f}"), ("Lineups tested", len(t))])
    verdict = ("Chemistry did not predict later results in a useful way. Treat recommendations as a summary of past play."
               if r < .2 or mae >= flat else "There is some signal, but it is weak and needs more seasons to confirm.")
    st.markdown(f"**{verdict}**")
    fig = go.Figure(go.Scatter(x=t.predicted, y=t.actual, mode="markers",
                               marker=dict(size=np.sqrt(t.chances) * 2, color=GOLD, opacity=.7)))
    fig.update_layout(xaxis_title="Predicted from early games", yaxis_title="Actual net per 100, later games")
    st.plotly_chart(dark(fig, 450), width="stretch")
    st.caption("Each dot is a five-man lineup with at least 20 later chances; bigger dots have more. "
               "Net excludes free throws. Samples are very small.")

    st.subheader("Substitution dynamic check")
    st.write("When the Warriors changed lineups in the last 27 games, did the style move the way the first 55 games suggested? "
             "A coin flip would get about 50%.")
    stats([(f"{label}: {hit} of {total} changes", f"{hit / max(total, 1):.0%}") for label, hit, total in sub_check()])
    st.caption("Compares back-to-back stints of at least 5 chances. Stints are short, so single results are noisy, "
               "and this says nothing about winning.")
