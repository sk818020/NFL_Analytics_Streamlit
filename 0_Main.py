import nflreadpy as nfl
import plotly.express as px
import statsmodels.formula.api as smf
import streamlit as st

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

    qb_tab, rb_tab = st.tabs(["QB First Down Efficiency", "Running Back Efficiency"])

    with qb_tab:
        left, right = st.columns(2)
        with left:
            first_down_qb(pbp)
        with right:
            top_10_firsts_bar(pbp)
        air_yards_vs_yac_chart(pbp)  # full width, below both columns
        yardage_correlation_charts(pbp)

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