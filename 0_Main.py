import nflreadpy as nfl
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(layout="wide")

CURRENT_SEASON = nfl.get_current_season()
MIN_ATTEMPTS = 50
CACHE_TTL = 6 * 60 * 60  # refresh data every 6 hours
SCALE = "ylgnbu"


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

@st.cache_data(ttl=CACHE_TTL, show_spinner="Loading play-by-play...")
def load_pbp(season):
    return nfl.load_pbp(season).to_pandas()


@st.cache_data(ttl=CACHE_TTL)
def load_rb_ids(season):
    rosters = nfl.load_rosters(season).to_pandas()
    return set(rosters.loc[rosters["position"].isin(["RB", "FB"]), "gsis_id"].dropna())


@st.cache_data(ttl=CACHE_TTL)
def load_pfr_rushing(season):
    return nfl.load_pfr_advstats(
        seasons=season, stat_type="rush", summary_level="season"
    ).to_pandas()


@st.cache_data(ttl=CACHE_TTL)
def calculate_rushing(pbp, rb_ids, min_attempts=MIN_ATTEMPTS):
    """RYOE and efficiency stats for running backs.

    The expected-yards model is fit on every qualifying run (all positions);
    only the summary table is limited to running backs.
    """
    needed = ["rushing_yards", "down", "ydstogo", "yardline_100",
              "score_differential", "run_location", "rusher_id", "rusher"]
    runs = pbp[(pbp["play_type"] == "run") & (pbp["two_point_attempt"] != 1)]
    runs = runs.dropna(subset=needed).copy()

    model = smf.ols(
        "rushing_yards ~ C(down) * ydstogo + I(ydstogo**2) + yardline_100"
        " + C(run_location) + score_differential",
        data=runs,
    ).fit()

    runs["expected_yards"] = model.predict(runs)
    runs["ryoe"] = runs["rushing_yards"] - runs["expected_yards"]
    runs["explosive"] = runs["rushing_yards"] >= 10
    needed_share = runs["down"].map({1: 0.4, 2: 0.6, 3: 1.0, 4: 1.0})
    runs["success"] = runs["rushing_yards"] >= needed_share * runs["ydstogo"]

    stats = (
        runs[runs["rusher_id"].isin(rb_ids)]
        .groupby(["season", "rusher_id"], as_index=False)
        .agg(
            rusher=("rusher", "first"),
            team=("posteam", lambda t: "/".join(t.unique())),
            attempts=("ryoe", "size"),
            rushing_yards=("rushing_yards", "sum"),
            yards_per_carry=("rushing_yards", "mean"),
            expected_yards=("expected_yards", "sum"),
            ryoe_total=("ryoe", "sum"),
            ryoe_per=("ryoe", "mean"),
            explosive_rate=("explosive", "mean"),
            success_rate=("success", "mean"),
            first_downs=("first_down_rush", "sum"),
            rushing_tds=("rush_touchdown", "sum"),
        )
    )
    stats["first_down_rate"] = stats["first_downs"] / stats["attempts"]
    return stats[stats["attempts"] >= min_attempts]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def show(fig, height=650):
    fig.update_layout(height=height, template="plotly_white")
    st.plotly_chart(fig, width="stretch")


def add_reference_lines(fig, x=None, y=None, x_label=None, y_label=None):
    style = dict(line_dash="dash", line_color="gray")
    if x is not None:
        fig.add_vline(x=x, annotation_text=x_label, **style)
    if y is not None:
        fig.add_hline(y=y, annotation_text=y_label, **style)


def display_header(pbp):
    updated = str(pbp["game_date"].max())
    st.markdown(f"""
        <style>
            .block-container {{ padding-top: 5rem; }}
            .custom-header {{
                background-color: #1E293B; color: white; padding: 1rem 2rem;
                border-radius: 8px; display: flex; justify-content: space-between;
                align-items: center; margin-bottom: 1.5rem;
            }}
            .custom-header h1 {{ margin: 0; font-size: 1.5rem; color: white; }}
        </style>
        <div class="custom-header">
            <h1>📊 NFL Analytics</h1>
            <span>{CURRENT_SEASON} season · games through {updated}</span>
        </div>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Teams: offensive vs defensive EPA
# ------------------------------------------------------------------

# Playoff status is not in the play-by-play data, so it is entered by hand.
# Source: nfl.com/standings/playoff-picture. Update after each week's games.
STATUS_SEASON, STATUS_WEEK = 2026, 16
CLINCHED = {"BUF", "DEN", "JAX", "SF", "CHI", "CAR", "DET"}
ELIMINATED = {"HOU", "LV", "NYJ", "BAL", "IND", "LAC", "TEN", "MIA",
              "TB", "DAL", "NO", "ARI", "ATL", "PHI"}


@st.cache_data(ttl=CACHE_TTL)
def load_team_info():
    columns = ["team_abbr", "team_name", "team_conf", "team_division", "team_logo_espn"]
    return nfl.load_teams().to_pandas()[columns]


def team_epa(pbp):
    """Regular-season EPA per play on offense and allowed on defense."""
    plays = pbp[
        (pbp["season_type"] == "REG") & pbp["play_type"].isin(["pass", "run"])
        & (pbp["two_point_attempt"] != 1) & pbp["epa"].notna()
    ]
    offense = plays.groupby("posteam")["epa"].mean().rename("off_epa")
    defense = plays.groupby("defteam")["epa"].mean().rename("def_epa")
    return (
        pd.concat([offense, defense], axis=1)
        .rename_axis("team_abbr").reset_index()
        .merge(load_team_info(), on="team_abbr")
    )


def padded_range(values, pad=0.15):
    margin = (values.max() - values.min()) * pad or 0.05
    return [values.min() - margin, values.max() + margin]


def team_epa_tab(pbp):
    st.subheader("Offensive vs. Defensive EPA per Play")
    teams = team_epa(pbp)
    has_status = CURRENT_SEASON == STATUS_SEASON
    teams["status"] = "Unknown"
    if has_status:
        teams["status"] = "In contention"
        teams.loc[teams["team_abbr"].isin(CLINCHED), "status"] = "Clinched"
        teams.loc[teams["team_abbr"].isin(ELIMINATED), "status"] = "Eliminated"

    col1, col2, col3 = st.columns(3)
    statuses = col1.multiselect(
        "Playoff Status", ["Clinched", "In contention", "Eliminated"],
        placeholder="All teams", disabled=not has_status,
    )
    conference = col2.selectbox("Conference", ["All", "AFC", "NFC"])
    divisions = sorted(
        d for d in teams["team_division"].unique()
        if conference == "All" or d.startswith(conference)
    )
    division = col3.selectbox("Division", ["All", *divisions])

    shown = teams
    if statuses:
        shown = shown[shown["status"].isin(statuses)]
    if conference != "All":
        shown = shown[shown["team_conf"] == conference]
    if division != "All":
        shown = shown[shown["team_division"] == division]
    if shown.empty:
        st.warning("No teams match these filters.")
        return

    fig = px.scatter(
        shown, x="off_epa", y="def_epa", hover_name="team_name",
        hover_data={"off_epa": ":.3f", "def_epa": ":.3f",
                    "team_division": True, "status": True},
        labels={"off_epa": "Offensive EPA per Play (higher is better)",
                "def_epa": "Defensive EPA Allowed per Play (lower is better)",
                "team_division": "Division", "status": "Playoff Status"},
    )
    fig.update_traces(marker=dict(size=34, opacity=0))  # hover targets under logos

    # Ranges and averages use all 32 teams, so filtering doesn't move anything
    x_range = padded_range(teams["off_epa"], 0.08)
    y_range = padded_range(teams["def_epa"], 0.08)
    for team in shown.itertuples():
        fig.add_layout_image(
            source=team.team_logo_espn.replace("500-dark", "500"),
            x=team.off_epa, y=team.def_epa, xref="x", yref="y",
            sizex=(x_range[1] - x_range[0]) * 0.07,
            sizey=(y_range[1] - y_range[0]) * 0.09,
            xanchor="center", yanchor="middle", sizing="contain", layer="above",
        )
    fig.update_xaxes(range=x_range)
    fig.update_yaxes(range=y_range[::-1])  # reversed: good defenses at the top
    add_reference_lines(
        fig, x=teams["off_epa"].mean(), y=teams["def_epa"].mean(),
        x_label="League Average", y_label="League Average",
    )
    show(fig, height=750)

    note = "Top right is good on both sides. Regular season only; passes and runs."
    if has_status:
        note += f" Playoff status as of Week {STATUS_WEEK} (entered by hand)."
        latest = pbp.loc[pbp["season_type"] == "REG", "week"].max()
        if latest > STATUS_WEEK:
            st.warning(
                f"Games through Week {latest} are loaded, but playoff status is from "
                f"Week {STATUS_WEEK}. Update CLINCHED and ELIMINATED in the code."
            )
    st.caption(note)


# ------------------------------------------------------------------
# Teams: next week's win probabilities
# ------------------------------------------------------------------

TRAIN_START = 2018
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


@st.cache_data(ttl=CACHE_TTL, show_spinner="Building matchup model (first run is slow)...")
def load_model_games(season):
    """Every game from week 5 on, with the EPA gaps known before kickoff.

    Runs through the next unplayed week of `season`.
    """
    schedule = nfl.load_schedules(list(range(TRAIN_START, season + 1))).to_pandas()
    schedule = schedule[schedule["game_type"] == "REG"].replace(
        {"home_team": MOVED, "away_team": MOVED}
    )
    upcoming = schedule[(schedule["season"] == season) & schedule["result"].isna()]
    last_week = upcoming["week"].min() if not upcoming.empty else schedule["week"].max()

    rows = []
    columns = ["season_type", "play_type", "two_point_attempt", "epa",
               "posteam", "defteam", "week"]
    for year in range(TRAIN_START, season + 1):
        plays = nfl.load_pbp(year).select(columns).to_pandas()
        plays = plays[
            (plays["season_type"] == "REG") & plays["play_type"].isin(["pass", "run"])
            & (plays["two_point_attempt"] != 1) & plays["epa"].notna()
        ]
        games = schedule[(schedule["season"] == year) & (schedule["week"] >= 5)]
        if year == season:
            games = games[games["week"] <= last_week]
        for week, slate in games.groupby("week"):
            past = plays[plays["week"] < week]  # only what was known beforehand
            off = past.groupby("posteam")["epa"].mean()
            dfn = past.groupby("defteam")["epa"].mean()
            rows.append(slate.assign(
                off=slate["home_team"].map(off) - slate["away_team"].map(off),
                dfn=slate["home_team"].map(dfn) - slate["away_team"].map(dfn),
                home_field=(slate["location"] != "Neutral").astype(int),
            ))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def fit_win_model(games):
    train = games[games["result"].notna() & (games["result"] != 0)]
    return smf.logit(
        "home_win ~ off + dfn + home_field - 1",
        data=train.assign(home_win=(train["result"] > 0).astype(int)),
    ).fit(disp=0)


def market_probability(games):
    """Home win probability from the moneylines, bookmaker margin removed."""
    def implied(line):
        return np.where(line < 0, -line / (-line + 100), 100 / (line.abs() + 100))

    home = implied(games["home_moneyline"].astype(float))
    away = implied(games["away_moneyline"].astype(float))
    has_line = games["home_moneyline"].notna() & games["away_moneyline"].notna()
    return np.where(has_line, home / (home + away), np.nan)


def predict_next_week(season):
    """Home win probabilities for the next unplayed regular-season week."""
    games = load_model_games(season)
    if games.empty:
        return None
    slate = games[(games["season"] == season) & games["result"].isna()].copy()
    if slate.empty:
        return None
    slate["model"] = fit_win_model(games).predict(slate)
    slate["market"] = market_probability(slate)
    return slate[["week", "gameday", "home_team", "away_team", "model", "market"]]


@st.cache_data(ttl=CACHE_TTL)
def backtest_season(season):
    """Replay each completed week, fitting only on games played before it."""
    games = load_model_games(season)
    if games.empty:
        return games
    current = games["season"] == season
    played = games[current & games["result"].notna() & (games["result"] != 0)]
    weeks = []
    for week, slate in played.groupby("week"):
        known = games[(games["season"] < season) | (current & (games["week"] < week))]
        slate = slate.assign(model=fit_win_model(known).predict(slate))
        weeks.append(slate)
    if not weeks:
        return pd.DataFrame()
    done = pd.concat(weeks)
    done["market"] = market_probability(done)
    home_won = done["result"] > 0
    model_home = done["model"] >= 0.5
    done["pick"] = np.where(model_home, done["home_team"], done["away_team"])
    done["winner"] = np.where(home_won, done["home_team"], done["away_team"])
    done["confidence"] = np.where(model_home, done["model"], 1 - done["model"])
    done["correct"] = (model_home == home_won).astype(int)
    market_right = ((done["market"] >= 0.5) == home_won).astype(float)
    done["market_correct"] = market_right.where(done["market"].notna())
    return done


MATCHUP_CSS = """<style>
.mu-hero{background:linear-gradient(120deg,#0f172a,#1e3a8a);color:#fff;border-radius:16px;padding:22px 28px;margin-bottom:18px}
.mu-hero h2{color:#fff;margin:0 0 6px;font-size:1.7rem;padding:0}
.mu-hero p{margin:0;color:#cbd5e1;font-size:.92rem;line-height:1.5}
.mu-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px;margin-bottom:28px}
.mu-card{background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:14px;padding:14px 16px;box-shadow:0 4px 14px rgba(15,23,42,.08)}
.mu-date{display:flex;justify-content:space-between;font-size:.72rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em}
.mu-split{background:#fef3c7;color:#92400e;border-radius:20px;padding:0 8px;font-weight:700}
.mu-teams{display:flex;justify-content:space-between;align-items:center;margin:10px 0}
.mu-team{text-align:center;width:40%;opacity:.55}
.mu-team.pick{opacity:1}
.mu-team img{width:58px;height:58px;object-fit:contain;display:block;margin:0 auto}
.mu-abbr{font-weight:700;font-size:.9rem}
.mu-pct{font-size:1.5rem;font-weight:800;line-height:1.2}
.mu-at{color:#94a3b8;font-weight:700}
.mu-bar{display:flex;height:10px;border-radius:6px;overflow:hidden;gap:2px}
.mu-market{font-size:.75rem;color:#64748b;text-align:center;margin-top:8px}
</style>"""


def matchup_card(game, teams):
    away, home = game.away_team, game.home_team
    home_pct = round(100 * game.model)
    away_pct = 100 - home_pct
    home_pick = game.model >= 0.5

    def side(abbr, pct, pick):
        logo = teams.loc[abbr, "team_logo_espn"].replace("500-dark", "500")
        return (f'<div class="mu-team{" pick" if pick else ""}"><img src="{logo}" alt="">'
                f'<div class="mu-abbr">{abbr}</div><div class="mu-pct">{pct}%</div></div>')

    market, badge = "No betting line yet", ""
    if pd.notna(game.market):
        favorite = home if game.market >= 0.5 else away
        market = f"Betting market: {favorite} {max(game.market, 1 - game.market):.0%}"
        if (game.market >= 0.5) != home_pick:
            badge = '<span class="mu-split">Market disagrees</span>'

    day = pd.to_datetime(game.gameday).strftime("%a, %b %d")
    return (
        f'<div class="mu-card"><div class="mu-date"><span>{day}</span>{badge}</div>'
        f'<div class="mu-teams">{side(away, away_pct, not home_pick)}'
        f'<div class="mu-at">@</div>{side(home, home_pct, home_pick)}</div>'
        f'<div class="mu-bar">'
        f'<div style="width:{away_pct}%;background:{teams.loc[away, "team_color"]}"></div>'
        f'<div style="width:{home_pct}%;background:{teams.loc[home, "team_color"]}"></div>'
        f'</div><div class="mu-market">{market}</div></div>'
    )


def matchup_html(slate, teams):
    # Closest thing to a headline first: most confident picks lead
    order = (slate["model"] - 0.5).abs().sort_values(ascending=False).index
    cards = "".join(matchup_card(g, teams) for g in slate.loc[order].itertuples())
    return (
        f'{MATCHUP_CSS}<div class="mu-hero"><h2>Week {slate["week"].iloc[0]} Win Probabilities</h2>'
        '<p>Each pick comes from a logistic regression on the gap between the two teams in '
        'offensive and defensive EPA per play this season, plus home field, trained on '
        'regular seasons since 2018. It does not know about injuries, rested starters, '
        'weather or strength of schedule. In a 2022-2025 test it picked 64% of winners, '
        'against 69% for betting favorites.</p></div>'
        f'<div class="mu-grid">{cards}</div>'
    )


def matchup_section():
    slate = predict_next_week(CURRENT_SEASON)
    if slate is None:
        st.info("No upcoming regular-season matchups to predict.")
        return
    teams = nfl.load_teams().to_pandas().set_index("team_abbr")
    st.markdown(matchup_html(slate, teams), unsafe_allow_html=True)


def backtest_section():
    st.subheader(f"{CURRENT_SEASON} Report Card: Predictions vs. Results")
    done = backtest_season(CURRENT_SEASON)
    if done.empty:
        st.info("No completed weeks to grade yet. Grading starts at Week 5.")
        return

    right, total = done["correct"].sum(), len(done)
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Picks Correct", f"{right / total:.0%}", f"{right} of {total}",
                delta_color="off")
    col2.metric("Expected From Its Own Odds", f"{done['confidence'].mean():.0%}")
    col3.metric("Betting Favorites Correct", f"{done['market_correct'].mean():.0%}")

    weekly = done.groupby("week").agg(
        Model=("correct", "mean"), Market=("market_correct", "mean"),
        Expected=("confidence", "mean"),
    )
    fig = go.Figure()
    for name, label, style in [
        ("Model", "Model: actual", dict(color="#1d4ed8", width=4)),
        ("Expected", "Model: expected", dict(color="#1d4ed8", width=2, dash="dot")),
        ("Market", "Betting favorites: actual", dict(color="#f59e0b", width=3)),
    ]:
        fig.add_trace(go.Scatter(
            x=weekly.index, y=weekly[name], name=label, line=style,
            mode="lines+markers", hovertemplate="Week %{x}: %{y:.0%}",
        ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="lightgray",
                  annotation_text="Coin flip")
    fig.update_xaxes(title="Week", dtick=1)
    fig.update_yaxes(title="Winners Picked", tickformat=".0%", range=[0, 1.05])
    fig.update_layout(title="Accuracy by Week", legend=dict(orientation="h", y=1.08))
    show(fig, height=450)

    # One tile per game: green if the pick won, most confident at the bottom
    done = done.sort_values(["week", "confidence"], ascending=[True, False]).copy()
    done["slot"] = done.groupby("week").cumcount()
    fig = go.Figure()
    for flag, label, color in [(1, "Correct", "#15803d"), (0, "Missed", "#dc2626")]:
        part = done[done["correct"] == flag]
        fig.add_trace(go.Bar(
            x=part["week"], y=[1] * len(part), base=part["slot"], name=label,
            marker=dict(color=color, line=dict(color="white", width=2)),
            text=[f"{g.pick} {g.confidence:.0%}" for g in part.itertuples()],
            textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(color="white"),
            customdata=part[["away_team", "home_team", "winner"]],
            hovertemplate="%{customdata[0]} @ %{customdata[1]}<br>Pick: %{text}"
                          "<br>Winner: %{customdata[2]}<extra></extra>",
        ))
    fig.update_layout(barmode="overlay", bargap=0.08,
                      title="Every Pick (most confident at the bottom)",
                      legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(title="Week", dtick=1)
    fig.update_yaxes(visible=False)
    show(fig, height=650)
    st.caption(
        "A replay, not a record of picks published at the time: each week is refit on "
        "earlier games only. Ties are left out. 'Expected' is the average probability "
        "the model gave its own picks. Market lines are those stored in the schedule data."
    )


# ------------------------------------------------------------------
# Quarterbacks
# ------------------------------------------------------------------

def qb_totals(plays):
    return (
        plays.groupby(["passer_player_id", "posteam"], as_index=False)
        .agg(
            passer=("passer_player_name", "first"),
            firsts=("first_down_pass", "sum"),
            tds=("pass_touchdown", "sum"),
        )
    )


def first_down_qb(pbp):
    distances = {
        "All Passes": None,
        "Short Passes (<20 yards)": lambda d: d["air_yards"] < 20,
        "Long Passes (>=20 yards)": lambda d: d["air_yards"] >= 20,
    }
    col1, col2 = st.columns(2)
    distance = col1.selectbox("Pass Distance", list(distances))
    location = col2.selectbox(
        "Pass Location",
        ["All Locations", *sorted(pbp["pass_location"].dropna().unique())],
    )

    plays = pbp[(pbp["pass_attempt"] == 1) & pbp["air_yards"].notna()]
    if distances[distance]:
        plays = plays[distances[distance](plays)]
    if location != "All Locations":
        plays = plays[plays["pass_location"] == location]

    qbs = qb_totals(plays)
    if len(qbs) < 3 or qbs["firsts"].nunique() < 2 or qbs["tds"].nunique() < 2:
        st.warning("Not enough observations to calculate a regression.")
        return

    fig = px.scatter(
        qbs, x="firsts", y="tds", trendline="ols",
        hover_name="passer", hover_data=["posteam"],
        title=f"Touchdowns vs First Downs<br><sup>{distance} | {location}</sup>",
        labels={"firsts": "Passing First Downs", "tds": "Passing Touchdowns"},
    )
    fit = px.get_trendline_results(fig)["px_fit_results"].iloc[0]
    intercept, slope = fit.params
    fig.add_annotation(
        x=0.05, y=0.95, xref="paper", yref="paper", showarrow=False,
        text=f"y = {slope:.3f}x {intercept:+.3f}<br>R² = {fit.rsquared:.3f}",
        font=dict(size=14, color="red"), bgcolor="white",
        bordercolor="red", borderwidth=1, borderpad=6,
    )
    show(fig, height=500)

    st.markdown(
        f"- With these filters, first downs account for **{fit.rsquared:.0%}** of the "
        "variation in touchdowns between passers. This is an association, not proof "
        "of cause.\n"
        "- All passers are included, so backups with very few throws affect the fit."
    )


def top_10_firsts_bar(pbp):
    qbs = qb_totals(pbp[pbp["first_down_pass"] == 1])
    if qbs.empty:
        st.warning("No passing first downs found.")
        return
    top10 = qbs.nlargest(10, "firsts")

    fig = px.bar(
        top10, x="firsts", y="passer", orientation="h", text="firsts",
        color="tds", color_continuous_scale="Blues", hover_data=["posteam"],
        title="Top 10 QBs by Passing First Downs",
        labels={"firsts": "# of First Downs", "passer": "Quarterback",
                "tds": "Touchdowns"},
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(categoryorder="total ascending")
    show(fig, height=500)

    leader = top10.iloc[0]
    st.markdown(
        f"**{leader['passer']} ({leader['posteam']})** leads the league in passing "
        f"first downs with {leader['firsts']:.0f}. The correlation between first "
        f"downs and touchdowns across passers is r = {qbs['firsts'].corr(qbs['tds']):.2f}."
    )


def air_yards_vs_yac_chart(pbp, top_n=20):
    # Completions only, so the two pieces add up to yards gained through the air
    qbs = (
        pbp[pbp["complete_pass"] == 1]
        .groupby(["passer_player_id", "posteam"], as_index=False)
        .agg(
            passer=("passer_player_name", "first"),
            completions=("complete_pass", "sum"),
            air=("air_yards", "sum"),
            yac=("yards_after_catch", "sum"),
        )
    )
    if qbs.empty:
        st.warning("No completions found.")
        return

    qbs["total"] = qbs["air"] + qbs["yac"]
    qbs = qbs.nlargest(top_n, "total")
    qbs["QB"] = qbs["passer"] + " (" + qbs["posteam"] + ")"
    qbs["air_per"] = qbs["air"] / qbs["completions"]
    qbs["yac_per"] = qbs["yac"] / qbs["completions"]
    qbs = qbs.rename(columns={"air": "Air Yards", "yac": "Yards After Catch"})

    fig = px.bar(
        qbs, x=["Air Yards", "Yards After Catch"], y="QB", orientation="h",
        hover_data={"completions": True, "total": ":,.0f",
                    "air_per": ":.1f", "yac_per": ":.1f"},
        labels={"value": "Yards on Completions", "variable": "",
                "completions": "Completions", "total": "Total Yards",
                "air_per": "Air Yards / Completion",
                "yac_per": "YAC / Completion", "QB": "Quarterback"},
        title=f"Top {len(qbs)} QBs: Air Yards vs. Yards After Catch",
    )
    fig.update_yaxes(categoryorder="total ascending", title=None)
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=0))
    show(fig, height=700)


def yardage_correlation_charts(pbp):
    st.subheader("Air Yards or YAC: Which Tracks Touchdowns and First Downs?")
    col1, col2 = st.columns(2)
    basis = col1.radio("Compare", ["Per completion", "Season totals"], horizontal=True)
    min_comp = col2.slider("Minimum Completions", 25, 300, 100, 25)

    qbs = (
        pbp[pbp["complete_pass"] == 1]
        .groupby(["passer_player_id", "posteam"], as_index=False)
        .agg(
            passer=("passer_player_name", "first"),
            completions=("complete_pass", "sum"),
            air=("air_yards", "sum"),
            yac=("yards_after_catch", "sum"),
            tds=("pass_touchdown", "sum"),
            firsts=("first_down_pass", "sum"),
        )
    )
    qbs = qbs[qbs["completions"] >= min_comp].copy()

    yardage = {"air": "Air Yards", "yac": "Yards After Catch"}
    outcomes = {"tds": "Touchdowns", "firsts": "First Downs"}
    suffix = ""
    if basis == "Per completion":
        for column in [*yardage, *outcomes]:
            qbs[column] = qbs[column] / qbs["completions"]
        suffix = " per Completion"

    if len(qbs) < 3 or (qbs[[*yardage, *outcomes]].nunique() < 2).any():
        st.warning("Not enough quarterbacks. Lower the minimum completions.")
        return

    corr = qbs[list(yardage)].apply(lambda x: qbs[list(outcomes)].corrwith(x))
    summary = corr.rename(index=outcomes, columns=yardage)
    fig = px.bar(
        summary, barmode="group", text_auto=".2f", range_y=[-1, 1],
        labels={"index": "", "value": "Correlation (r)", "variable": ""},
        title=f"Correlation Across {len(qbs)} Quarterbacks ({basis})",
    )
    show(fig, height=450)

    for outcome, outcome_name in outcomes.items():
        air, yac = corr.loc[outcome, "air"], corr.loc[outcome, "yac"]
        closer = "Air yards" if abs(air) > abs(yac) else "Yards after catch"
        st.markdown(
            f"- **{outcome_name}:** {closer} has the stronger correlation "
            f"(air r = {air:.2f}, YAC r = {yac:.2f})."
        )
    st.caption(
        "Correlation is not cause. With few quarterbacks, small gaps in r may be noise."
    )

    for outcome, outcome_name in outcomes.items():
        for column, side in zip(yardage, st.columns(2)):
            fig = px.scatter(
                qbs, x=column, y=outcome, trendline="ols", hover_name="passer",
                hover_data=["posteam", "completions"],
                title=f"{yardage[column]} vs. {outcome_name} (r = {corr.loc[outcome, column]:.2f})",
                labels={column: yardage[column] + suffix,
                        outcome: outcome_name + suffix},
            )
            with side:
                show(fig, height=450)


@st.cache_data(ttl=CACHE_TTL, show_spinner="Loading pressure data...")
def load_pressure_throws(season):
    """Return (pass attempts with a `pressured` flag, True if pressure was charted)."""
    pbp = load_pbp(season)
    throws = pbp[
        (pbp["pass_attempt"] == 1) & (pbp["sack"] != 1) & (pbp["qb_spike"] != 1)
        & (pbp["two_point_attempt"] != 1) & pbp["passer_player_id"].notna()
    ]
    columns = ["game_id", "play_id", "passer_player_id", "passer_player_name",
               "posteam", "complete_pass", "qb_hit"]
    throws = throws[columns]

    try:
        charted = nfl.load_participation(season).to_pandas()
    except ValueError:  # season not released yet: fall back to QB hits
        return throws.assign(pressured=throws["qb_hit"] == 1), False

    charted = charted.rename(columns={"nflverse_game_id": "game_id"})
    throws = throws.merge(
        charted[["game_id", "play_id", "was_pressure"]], on=["game_id", "play_id"]
    ).dropna(subset=["was_pressure"])
    return throws.assign(pressured=throws["was_pressure"].astype(bool)), True


def pressure_completion_chart():
    st.subheader("Completion Percentage Under Pressure")
    col1, col2 = st.columns(2)
    season = col1.selectbox(
        "Season", [CURRENT_SEASON - i for i in range(3)], key="pressure_season"
    )
    min_throws = col2.slider("Minimum Pressured Attempts", 10, 100, 25, 5)

    throws, charted = load_pressure_throws(season)
    label = "Under Pressure" if charted else "When Hit"
    if not charted:
        st.info(
            f"Charted pressure isn't available for {season} yet. This view uses "
            "throws where the QB was hit, which misses hurries. Don't compare it "
            "directly with earlier seasons."
        )

    qbs = (
        throws.groupby(["passer_player_id", "pressured"])["complete_pass"]
        .agg(["mean", "size"])
        .unstack()
    )
    if True not in qbs.columns.get_level_values(1):
        st.warning("No pressured attempts found.")
        return
    names = throws.groupby("passer_player_id").agg(
        passer=("passer_player_name", "first"),
        team=("posteam", lambda t: "/".join(t.unique())),
    )
    table = names.assign(
        pressured=qbs[("mean", True)], clean=qbs[("mean", False)],
        pressured_att=qbs[("size", True)], clean_att=qbs[("size", False)],
    )
    table = table[table["pressured_att"] >= min_throws].dropna()
    if table.empty:
        st.warning("No quarterbacks meet the minimum. Lower the slider.")
        return
    table["QB"] = table["passer"] + " (" + table["team"] + ")"
    table = table.sort_values("pressured")

    clean_label = "Clean Pocket" if charted else "Not Hit"
    long = table.rename(columns={"pressured": label, "clean": clean_label}).melt(
        id_vars=["QB", "pressured_att", "clean_att"],
        value_vars=[label, clean_label], var_name="Situation", value_name="rate",
    )
    fig = px.scatter(
        long, x="rate", y="QB", color="Situation",
        hover_data={"rate": ":.1%", "pressured_att": True, "clean_att": True},
        labels={"rate": "Completion %", "QB": "Quarterback",
                "pressured_att": f"Attempts {label}",
                "clean_att": f"Attempts, {clean_label}"},
        title=f"{season} Completion %: {label} vs. {clean_label}",
    )
    for row in table.itertuples():  # line joining each QB's two dots
        fig.add_shape(type="line", x0=row.pressured, x1=row.clean,
                      y0=row.QB, y1=row.QB, layer="below",
                      line=dict(color="lightgray", width=3))
    fig.update_traces(marker_size=10)
    fig.update_yaxes(categoryorder="array", categoryarray=table["QB"], title=None)
    fig.update_xaxes(tickformat=".0%")
    show(fig, height=max(450, 24 * len(table)))
    st.caption("Sacks and spikes are excluded. Throwaways count as incompletions.")


@st.cache_data(ttl=CACHE_TTL)
def load_pfr_passing(season):
    return nfl.load_pfr_advstats(
        seasons=season, stat_type="pass", summary_level="season"
    ).to_pandas()


@st.cache_data(ttl=CACHE_TTL)
def load_pfr_ids(season):
    """Map Pro Football Reference IDs to play-by-play player IDs."""
    ids = nfl.load_rosters(season).to_pandas()[["pfr_id", "gsis_id"]]
    return ids.dropna().drop_duplicates("pfr_id")


def pressure_rate_chart(pbp):
    st.subheader(f"{CURRENT_SEASON} Pressure Faced vs. Completion Percentage")
    min_attempts = st.slider("Minimum Pass Attempts", 50, 400, 150, 25)

    # Traded players have several rows; the season total has the most attempts
    pfr = (
        load_pfr_passing(CURRENT_SEASON)
        .sort_values("pass_attempts", ascending=False)
        .drop_duplicates("pfr_id")
    )
    throws = pbp[
        (pbp["pass_attempt"] == 1) & (pbp["sack"] != 1) & (pbp["qb_spike"] != 1)
        & (pbp["two_point_attempt"] != 1)
    ]
    completion = throws.groupby("passer_player_id", as_index=False).agg(
        completion_rate=("complete_pass", "mean")
    )
    qbs = (
        pfr[pfr["pass_attempts"] >= min_attempts]
        .merge(load_pfr_ids(CURRENT_SEASON), on="pfr_id")
        .merge(completion, left_on="gsis_id", right_on="passer_player_id")
    )
    if qbs.empty:
        st.warning("No quarterbacks meet the minimum. Lower the slider.")
        return
    qbs["completion_pct"] = 100 * qbs["completion_rate"]

    fig = px.scatter(
        qbs, x="pressure_pct", y="completion_pct", hover_name="player",
        hover_data={
            "team": True, "pass_attempts": True, "times_pressured": True,
            "times_hurried": True, "times_hit": True, "times_blitzed": True,
            "bad_throw_pct": True, "pressure_pct": ":.1f", "completion_pct": ":.1f",
        },
        labels={
            "pressure_pct": "Pressure Rate (%)",
            "completion_pct": "Completion % (all throws)", "team": "Team",
            "pass_attempts": "Pass Attempts", "times_pressured": "Times Pressured",
            "times_hurried": "Hurried", "times_hit": "Hit",
            "times_blitzed": "Blitzed", "bad_throw_pct": "Bad Throw %",
        },
    )
    fig.update_traces(marker_size=11)
    add_reference_lines(
        fig, x=qbs["pressure_pct"].mean(), y=qbs["completion_pct"].mean(),
        x_label="Average Pressure", y_label="Average Completion %",
    )
    show(fig)
    st.caption(
        "Pressure data: Pro Football Reference. Completion % covers all throws, "
        "not only the pressured ones."
    )


# ------------------------------------------------------------------
# Quarterbacks: conversions by yards to go and pressure
# ------------------------------------------------------------------

DISTANCE_LABELS = ["1-3", "4-6", "7-10", "11+"]
MIN_CELL = 5  # hide a quarterback's cell below this many dropbacks


@st.cache_data(ttl=CACHE_TTL, show_spinner="Preparing dropbacks...")
def load_dropbacks(season):
    """Return (dropbacks with `pressured` and `converted`, True if charted).

    Includes passes, sacks and scrambles. Spikes, two-point tries and plays
    wiped out by penalty are excluded.
    """
    pbp = load_pbp(season)
    plays = pbp[
        (pbp["qb_dropback"] == 1) & pbp["play_type"].isin(["pass", "run"])
        & (pbp["qb_spike"] != 1) & (pbp["two_point_attempt"] != 1)
        & pbp["down"].notna() & pbp["passer_id"].notna()
    ].copy()

    # A first down or an offensive touchdown counts; penalty first downs do not
    plays["converted"] = (
        (plays["first_down_pass"] == 1) | (plays["first_down_rush"] == 1)
        | ((plays["touchdown"] == 1) & (plays["td_team"] == plays["posteam"]))
    ).astype(int)

    try:
        charted = nfl.load_participation(season).to_pandas()
    except ValueError:  # season not released yet
        charted = None

    if charted is None:
        plays["pressured"] = (plays["sack"] == 1) | (plays["qb_hit"] == 1)
    else:
        charted = charted.rename(columns={"nflverse_game_id": "game_id"})
        plays = plays.merge(
            charted[["game_id", "play_id", "was_pressure"]],
            on=["game_id", "play_id"],
        ).dropna(subset=["was_pressure"])
        plays["pressured"] = plays["was_pressure"].astype(bool)

    plays["distance"] = pd.cut(
        plays["ydstogo"], [0, 3, 6, 10, float("inf")], labels=DISTANCE_LABELS
    ).astype(str)
    columns = ["passer_id", "passer", "posteam", "down", "ydstogo", "distance",
               "pressured", "converted"]
    return plays[columns], charted is not None


def add_expected_conversion(plays):
    """League expected conversion from down, yards to go and pressure."""
    model = smf.logit(
        "converted ~ C(down) + np.log(ydstogo) * C(pressured)", data=plays
    ).fit(disp=0)
    return plays.assign(expected=model.predict(plays))


def conversion_section():
    st.subheader("First-Down Conversion by Yards to Go and Pressure")
    col1, col2, col3 = st.columns(3)
    season = col1.selectbox(
        "Season", [CURRENT_SEASON - i for i in range(3)], key="conv_season"
    )
    downs = col2.multiselect("Downs", [1, 2, 3, 4], default=[3, 4])
    min_plays = col3.slider("Minimum Dropbacks", 10, 300, 50, 10)

    plays, charted = load_dropbacks(season)
    yes, no = ("Pressured", "Clean") if charted else ("Sacked or Hit", "Not Sacked or Hit")
    if not charted:
        st.info(
            f"Charted pressure isn't available for {season}. 'Sacked or hit' "
            "misses hurries and depends partly on how the play ended, so expect "
            "a different gap than charted seasons show."
        )
    if not downs:
        st.warning("Select at least one down.")
        return

    # Fit on all downs, then filter, so the baseline doesn't change with the filter
    plays = add_expected_conversion(plays)
    plays = plays[plays["down"].isin(downs)]
    plays = plays.assign(situation=plays["pressured"].map({True: yes, False: no}))

    # League picture
    league = plays.groupby(["distance", "situation"], as_index=False).agg(
        rate=("converted", "mean"), dropbacks=("converted", "size")
    )
    fig = px.bar(
        league, x="distance", y="rate", color="situation", barmode="group",
        text_auto=".0%", hover_data=["dropbacks"],
        category_orders={"distance": DISTANCE_LABELS, "situation": [no, yes]},
        labels={"distance": "Yards to Go", "rate": "Conversion Rate",
                "situation": "", "dropbacks": "Dropbacks"},
        title=f"{season} League Conversion Rate",
    )
    fig.update_yaxes(tickformat=".0%")
    show(fig, height=450)

    # One row per quarterback
    qbs = plays.groupby("passer_id").agg(
        passer=("passer", "first"),
        team=("posteam", lambda t: "/".join(t.unique())),
        dropbacks=("converted", "size"),
        actual=("converted", "mean"),
        expected=("expected", "mean"),
        pressure_rate=("pressured", "mean"),
    )
    qbs = qbs[qbs["dropbacks"] >= min_plays].copy()
    if qbs.empty:
        st.warning("No quarterbacks meet the minimum. Lower the slider.")
        return
    qbs["over_expected"] = qbs["actual"] - qbs["expected"]
    qbs["QB"] = qbs["passer"] + " (" + qbs["team"] + ")"
    qbs = qbs.sort_values("over_expected", ascending=False)

    fig = px.bar(
        qbs, x="over_expected", y="QB", orientation="h", color="over_expected",
        color_continuous_scale="RdBu", color_continuous_midpoint=0,
        hover_data={"dropbacks": True, "actual": ":.1%", "expected": ":.1%",
                    "pressure_rate": ":.1%", "over_expected": ":+.1%"},
        labels={"over_expected": "Conversion Rate Over Expected", "dropbacks": "Dropbacks",
                "actual": "Actual", "expected": "Expected",
                "pressure_rate": f"{yes} Rate"},
        title="Conversions Over Expected (given down, yards to go and pressure)",
    )
    fig.update_yaxes(categoryorder="total ascending", title=None)
    fig.update_xaxes(tickformat="+.0%")
    fig.update_layout(coloraxis_showscale=False)
    show(fig, height=max(450, 22 * len(qbs)))

    # Quarterback x distance, split by pressure
    cells = plays.groupby(["passer_id", "situation", "distance"])["converted"].agg(
        ["mean", "size"]
    )
    fig = make_subplots(cols=2, shared_yaxes=True, subplot_titles=[no, yes],
                        horizontal_spacing=0.02)
    for column, situation in enumerate([no, yes], start=1):
        grid = cells.reindex(pd.MultiIndex.from_product(
            [qbs.index, [situation], DISTANCE_LABELS], names=cells.index.names
        ))
        shape = (len(qbs), len(DISTANCE_LABELS))
        rate = grid["mean"].to_numpy().reshape(shape)
        size = grid["size"].fillna(0).to_numpy().reshape(shape)
        text = [[f"{r:.0%} ({n:.0f})" if n >= MIN_CELL else ""
                 for r, n in zip(*row)] for row in zip(rate, size)]
        fig.add_trace(go.Heatmap(
            z=np.where(size >= MIN_CELL, rate, np.nan), x=DISTANCE_LABELS,
            y=qbs["QB"], text=text, texttemplate="%{text}", zmin=0, zmax=1,
            colorscale="YlGnBu", showscale=False, hoverongaps=False,
            hovertemplate="%{y}<br>%{x} yards: %{text}<extra></extra>",
        ), row=1, col=column)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Yards to Go", type="category")
    fig.update_layout(title="Conversion Rate (dropbacks) by Quarterback")
    show(fig, height=max(450, 26 * len(qbs) + 150))
    st.caption(
        f"Cells with fewer than {MIN_CELL} dropbacks are blank, and small counts are "
        "noisy. Expected rates come from a logistic model fit on all downs that season."
    )


# ------------------------------------------------------------------
# Running backs: play-by-play
# ------------------------------------------------------------------

RB_LABELS = {
    "attempts": "Rushing Attempts", "yards_per_carry": "Yards Per Carry",
    "ryoe_total": "Total RYOE", "ryoe_per": "RYOE Per Attempt",
    "success_rate": "Success Rate", "explosive_rate": "Explosive Run Rate",
    "first_down_rate": "First Downs Per Attempt", "rushing_tds": "Touchdowns",
    "first_downs": "Rushing First Downs", "rusher": "Running Back",
}
RB_HOVER = {
    "team": True, "attempts": True, "yards_per_carry": ":.2f", "ryoe_per": ":.2f",
    "ryoe_total": ":.1f", "success_rate": ":.1%", "explosive_rate": ":.1%",
}


def rb_scatter(rb, x, y, size, color, title, **kwargs):
    return px.scatter(
        rb, x=x, y=y, size=size, color=color, title=title, size_max=25,
        hover_name="rusher", hover_data=RB_HOVER, labels=RB_LABELS,
        color_continuous_scale=SCALE, **kwargs,
    )


def ryoe_chart(rb):
    fig = rb_scatter(
        rb, "ryoe_per", "ryoe_total", "attempts", "yards_per_carry",
        "Total RYOE vs. RYOE Per Attempt",
        subtitle="RYOE = rushing yards over expected.",
    )
    add_reference_lines(fig, x=0, y=0)
    show(fig, 700)


def efficiency_chart(rb):
    fig = rb_scatter(
        rb, "yards_per_carry", "success_rate", "attempts", "explosive_rate",
        "Rushing Efficiency",
        subtitle="Explosive = 10+ yards. Success = 40% / 60% / 100% of yards to go.",
    )
    add_reference_lines(
        fig, x=rb["yards_per_carry"].mean(), y=rb["success_rate"].mean(),
        x_label="Average YPC", y_label="Average Success Rate",
    )
    show(fig, 700)


def first_down_chart(rb):
    fig = rb_scatter(
        rb, "attempts", "first_down_rate", "first_downs", "rushing_tds",
        "First-Down Efficiency",
    )
    add_reference_lines(
        fig, x=rb["attempts"].mean(), y=rb["first_down_rate"].mean(),
        x_label="Average Attempts", y_label="Average First-Down Rate",
    )
    show(fig)


def top_ryoe_chart(rb, top_n=15):
    fig = px.bar(
        rb.nlargest(top_n, "ryoe_per"), x="ryoe_per", y="rusher", orientation="h",
        color="success_rate", color_continuous_scale=SCALE, labels=RB_LABELS,
        hover_data=["team", "attempts", "yards_per_carry", "ryoe_total"],
        title=f"Top {top_n} Running Backs: RYOE Per Attempt",
    )
    fig.update_yaxes(categoryorder="total ascending", title=None)
    show(fig)


# ------------------------------------------------------------------
# Running backs: yards after contact (PFR)
# ------------------------------------------------------------------

def prepare_yac(raw, min_carries):
    df = raw[raw["pos"].isin(["RB", "FB"])]

    # Drop "2TM"-style total rows only when the per-team rows also exist
    total = df["tm"].str.match(r"^\d+TM$", na=False)
    df = df[~total | ~df["pfr_id"].isin(df.loc[~total, "pfr_id"])]

    df = df.groupby("pfr_id", as_index=False).agg(
        player=("player", "first"),
        tm=("tm", lambda t: "/".join(sorted(set(t.dropna())))),
        att=("att", "sum"), yds=("yds", "sum"), yac=("yac", "sum"),
        ybc=("ybc", "sum"), brk_tkl=("brk_tkl", "sum"),
    )
    df = df[df["att"] >= min_carries].copy()

    df["YAC Per Attempt"] = df["yac"] / df["att"]
    df["YBC Per Attempt"] = df["ybc"] / df["att"]
    df["Yards Per Attempt"] = df["yds"] / df["att"]
    df["Broken Tackles Per 100"] = 100 * df["brk_tkl"] / df["att"]
    df["YAC % of Yards"] = 100 * df["yac"] / df["yds"].where(df["yds"] > 0)
    return df


def show_table(df):
    st.dataframe(df.round(2), width="stretch", hide_index=True)


def running_back_yac():
    st.subheader("Yards After Contact")
    col1, col2 = st.columns(2)
    seasons = list(range(2018, CURRENT_SEASON + 1))
    season = col1.selectbox("Season", seasons, index=len(seasons) - 1)
    min_carries = col2.slider("Minimum Carries", 25, 250, 75, 25)

    df = prepare_yac(load_pfr_rushing(season), min_carries)
    if df.empty:
        st.warning("No running backs meet the minimum carries requirement.")
        return

    metrics = ["YAC Per Attempt", "YBC Per Attempt", "Broken Tackles Per 100",
               "YAC % of Yards", "Yards Per Attempt"]
    ranks = df[metrics].rank(ascending=False).add_suffix(" Rank")
    overall = df[["player", "tm", "att"]].join(ranks)
    overall["Average Ranking"] = ranks.mean(axis=1)
    overall.insert(0, "Rank", overall["Average Ranking"].rank(method="min").astype(int))

    names = {"player": "Running Back", "tm": "Team", "att": "Carries",
             "yds": "Rushing Yards", "yac": "Total YAC", "brk_tkl": "Broken Tackles"}

    # Tables and charts are laid out in side-by-side pairs
    left, right = st.columns(2)
    left.markdown("**Overall Rankings**")
    with left:
        show_table(overall.sort_values("Rank").rename(columns=names))
    right.markdown("**Statistics**")
    columns = ["player", "tm", "att", "yds", "yac", "YAC Per Attempt",
               "YBC Per Attempt", "brk_tkl", "Broken Tackles Per 100"]
    with right:
        show_table(df.sort_values("YAC Per Attempt", ascending=False)[columns]
                   .rename(columns=names))

    hover = ["tm", "att", "yds", "yac", "brk_tkl"]

    fig = px.bar(
        df.nlargest(10, "YAC Per Attempt"), x="YAC Per Attempt", y="player",
        orientation="h", color="YAC Per Attempt", text_auto=".2f",
        hover_data=hover, labels=names, title="Top 10: YAC Per Attempt",
    )
    fig.update_yaxes(categoryorder="total ascending")
    left, right = st.columns(2)
    with left:
        show(fig)

    fig = px.scatter(
        df, x="YBC Per Attempt", y="YAC Per Attempt", size="att", color="tm",
        hover_name="player", hover_data=hover, labels=names,
        title="Yards Before vs. After Contact",
    )
    add_reference_lines(fig, x=df["YBC Per Attempt"].mean(),
                        y=df["YAC Per Attempt"].mean())
    with right:
        show(fig)

    fig = px.scatter(
        df, x="Broken Tackles Per 100", y="YAC Per Attempt", size="att",
        color="tm", hover_name="player", hover_data=hover, labels=names,
        title="Broken Tackles vs. YAC Efficiency",
    )
    left, right = st.columns(2)
    with left:
        show(fig)

    fig = px.bar(
        df, x="yac", y="player", orientation="h", color="tm",
        hover_data=hover, labels=names, title="Total Yards After Contact",
    )
    fig.update_yaxes(categoryorder="total ascending")
    with right:
        show(fig, max(650, 20 * len(df)))


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------

def main():
    pbp = load_pbp(CURRENT_SEASON)
    display_header(pbp)

    team_tab, qb_tab, rb_tab = st.tabs(
        ["Team EPA", "QB First Down Efficiency", "Running Back Efficiency"]
    )

    with team_tab:
        matchup_section()
        backtest_section()
        team_epa_tab(pbp)

    with qb_tab:
        left, right = st.columns(2)
        with left:
            first_down_qb(pbp)
        with right:
            top_10_firsts_bar(pbp)
        air_yards_vs_yac_chart(pbp)  # full width, below both columns
        yardage_correlation_charts(pbp)
        pressure_rate_chart(pbp)
        pressure_completion_chart()
        conversion_section()

    with rb_tab:
        st.header("Rushing Efficiency and First-Down Efficiency")
        rb = calculate_rushing(pbp, load_rb_ids(CURRENT_SEASON))
        left, right = st.columns(2)
        with left:
            if rb.empty:
                st.warning("No qualifying running backs yet.")
            else:
                ryoe_chart(rb)
                first_down_chart(rb)
        with right:
            if not rb.empty:
                efficiency_chart(rb)
                top_ryoe_chart(rb)

        running_back_yac()  # below both columns, so it can use the full width


main()