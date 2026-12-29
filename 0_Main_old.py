import nflreadpy as nfl
import streamlit as st
import pandas as pd
import plotly_express as px
import datetime as dt
import statsmodels.formula.api as smf

from streamlit import session_state

st.set_page_config(layout='wide')

seasons = range(2026, 2026+1)
data = nfl.load_pbp(seasons)
data = data.to_pandas()

team_info = nfl.load_teams()
team_info = team_info.to_pandas()

def display_header():

    st.markdown("""
        <style>
            .block-container {
                padding-top: 5rem;
            }

            .custom-header {
                background-color: #1E293B;
                color: white;
                padding: 1rem 2rem;
                border-radius: 8px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 1.5rem;
            }

            .custom-header h1 {
                margin: 0;
                font-size: 1.5rem;
                color: white;
            }
        </style>

        <div class="custom-header">
            <h1>📊 NFL Analytics</h1>
            <span>Last updated: 12-27-2026</span>
        </div>
    """, unsafe_allow_html=True)

display_header()

@st.cache_data(show_spinner=False)
def calculate_ryoe(df, min_attempts=50):

    import pandas as pd
    import statsmodels.formula.api as smf

    # ------------------------------------------
    # 1. Prepare data
    # ------------------------------------------

    pbp = df.copy()

    # Filter qualifying rushing attempts
    required_columns = [
        'season',
        'play_type',
        'rusher_id',
        'rusher',
        'down',
        'run_location',
        'rushing_yards',
        'ydstogo',
        'yardline_100',
        'score_differential'
    ]

    missing_columns = [
        col for col in required_columns
        if col not in pbp.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    run = pbp.loc[
        (pbp['play_type'] == 'run') &
        (pbp['rusher_id'].notna()) &
        (pbp['rusher'].notna()) &
        (pbp['down'].notna()) &
        (pbp['run_location'].notna()) &
        (pbp['rushing_yards'].notna()) &
        (pbp['ydstogo'].notna()) &
        (pbp['yardline_100'].notna()) &
        (pbp['score_differential'].notna())
    ].copy()

    # Ensure numeric variables are numeric
    numeric_columns = [
        'rushing_yards',
        'ydstogo',
        'yardline_100',
        'score_differential'
    ]

    for col in numeric_columns:
        run[col] = pd.to_numeric(
            run[col],
            errors='coerce'
        )

    run = run.dropna(
        subset=numeric_columns
    ).copy()

    # ------------------------------------------
    # 2. Convert categorical variables
    # ------------------------------------------

    # Convert down to numeric
    run['down'] = pd.to_numeric(
        run['down'],
        errors='coerce'
    )

    run = run.dropna(subset=['down']).copy()

    # Convert categorical variables
    run['run_location'] = run['run_location'].astype('category')

    # ------------------------------------------
    # 3. Expected rushing yards model
    # ------------------------------------------

    formula = """
        rushing_yards ~
        C(down) +
        ydstogo +
        I(ydstogo**2) +
        C(down):ydstogo +
        yardline_100 +
        C(run_location) +
        score_differential
    """

    model = smf.ols(
        formula=formula,
        data=run
    ).fit()

    # ------------------------------------------
    # 4. Calculate RYOE
    # ------------------------------------------

    run['expected_yards'] = model.predict(run)

    run['ryoe'] = (
        run['rushing_yards'] -
        run['expected_yards']
    )

    # ------------------------------------------
    # 5. Calculate explosive runs
    # ------------------------------------------

    # Explosive run = 10+ yards
    run['explosive'] = (
        run['rushing_yards'] >= 10
    ).astype(int)

    # ------------------------------------------
    # 6. Calculate rushing success
    # ------------------------------------------

    # Calculate rushing success
    run['success'] = (
            (
                    (run['down'] == 1) &
                    (run['rushing_yards'] >= 0.4 * run['ydstogo'])
            ) |
            (
                    (run['down'] == 2) &
                    (run['rushing_yards'] >= 0.6 * run['ydstogo'])
            ) |
            (
                    (run['down'] == 3) &
                    (run['rushing_yards'] >= run['ydstogo'])
            ) |
            (
                    (run['down'] == 4) &
                    (run['rushing_yards'] >= run['ydstogo'])
            )
    ).astype(int)

    # ------------------------------------------
    # 7. Aggregate player statistics
    # ------------------------------------------

    ryoe = (
        run.groupby(
            ['season', 'rusher_id', 'rusher'],
            observed=True
        )
        .agg(
            attempts=('ryoe', 'count'),

            rushing_yards=('rushing_yards', 'sum'),

            yards_per_carry=('rushing_yards', 'mean'),

            expected_yards=('expected_yards', 'sum'),

            ryoe_total=('ryoe', 'sum'),

            ryoe_per=('ryoe', 'mean'),

            explosive_runs=('explosive', 'sum'),

            explosive_rate=('explosive', 'mean'),

            success_rate=('success', 'mean')
        )
        .reset_index()
    )

    # ------------------------------------------
    # 8. Filter minimum rushing attempts
    # ------------------------------------------

    ryoe = ryoe.loc[
        ryoe['attempts'] >= min_attempts
    ].copy()

    # ------------------------------------------
    # 9. Additional formatting
    # ------------------------------------------

    rate_columns = [
        'explosive_rate',
        'success_rate'
    ]

    # Sort by total RYOE
    ryoe = ryoe.sort_values(
        'ryoe_total',
        ascending=False
    ).reset_index(drop=True)

    return ryoe, model

def rushing_efficiency_graph(ryoe):

    fig = px.scatter(
        ryoe,
        x='yards_per_carry',
        y='success_rate',
        size='attempts',
        color='explosive_rate',
        hover_name='rusher',
        hover_data={
            'season': True,
            'attempts': True,
            'yards_per_carry': ':.2f',
            'ryoe_per': ':.2f',
            'success_rate': ':.1%',
            'explosive_rate': ':.1%',
            'ryoe_total': ':.1f'
        },
        color_continuous_scale='ylgnbu',
        size_max=25,
        title='Running Back Rushing Efficiency',
        subtitle='Explosive rate is rate of plays >= 10 yards. Success reflects how many yards achieved given yards needed.',
        labels={
            'yards_per_carry': 'Yards Per Carry',
            'success_rate': 'Rushing Success Rate',
            'explosive_rate': 'Explosive Run Rate',
            'attempts': 'Rushing Attempts'
        },
        template='plotly_white'
    )

    # Average reference lines
    fig.add_hline(
        y=ryoe['success_rate'].mean(),
        line_dash='dash',
        line_color='gray',
        annotation_text='Average Success Rate'
    )

    fig.add_vline(
        x=ryoe['yards_per_carry'].mean(),
        line_dash='dash',
        line_color='gray',
        annotation_text='Average YPC'
    )

    fig.update_layout(
        height=700,
        hovermode='closest',
        coloraxis_colorbar_title='Explosive Rate'
    )

    st.plotly_chart(
        fig,
        width = 'content'
    )

def top_rushing_efficiency(ryoe, top_n=15):

    top = (
        ryoe.sort_values(
            'ryoe_per',
            ascending=False
        )
        .head(top_n)
        .sort_values('ryoe_per')
    )

    fig = px.bar(
        top,
        x='ryoe_per',
        y='rusher',
        orientation='h',
        color='success_rate',
        hover_data=[
            'attempts',
            'yards_per_carry',
            'explosive_rate',
            'ryoe_total'
        ],
        color_continuous_scale='ylgnbu',
        title=f'Top {top_n} Running Backs - RYOE Per Attempt',
        labels={
            'ryoe_per': 'RYOE Per Attempt',
            'rusher': 'Running Back',
            'success_rate': 'Success Rate'
        },
        template='plotly_white'
    )

    fig.update_layout(
        height=650,
        yaxis_title=None
    )

    st.plotly_chart(
        fig,
        width = 'content'
    )

def ryoe_graph(df, min_attempts=50):

    ryoe, model = calculate_ryoe(df, min_attempts)

    fig = px.scatter(
        ryoe,
        x='attempts',
        y='ryoe_total',
        color='ryoe_per',
        size='yards_per_carry',
        hover_name='rusher',
        hover_data={
            'season': True,
            'attempts': True,
            'ryoe_total': ':.1f',
            'ryoe_per': ':.2f',
            'yards_per_carry': ':.2f',
            'expected_yards': ':.2f'
        },
        color_continuous_scale='ylgnbu',
        title='Running Back Rushing Yards Over Expected',
        labels={
            'attempts': 'Rushing Attempts',
            'ryoe_total': 'Total RYOE',
            'ryoe_per': 'RYOE Per Attempt',
            'yards_per_carry': 'Yards Per Carry'
        },
        template='plotly_white'
    )

    # Zero reference line
    fig.add_hline(
        y=0,
        line_dash='dash',
        line_color='gray'
    )

    fig.update_layout(
        height=650,
        hovermode='closest',
        coloraxis_colorbar_title='RYOE / Attempt'
    )

    st.plotly_chart(
        fig,
        width = 'content'
    )

    return ryoe, model

def ryoe_efficiency_graph(ryoe):

    fig = px.scatter(
        ryoe,
        x='ryoe_per',
        y='ryoe_total',
        size='attempts',
        color='yards_per_carry',
        hover_name='rusher',
        hover_data={
            'season': True,
            'attempts': True,
            'ryoe_total': ':.1f',
            'ryoe_per': ':.2f',
            'yards_per_carry': ':.2f'
        },
        color_continuous_scale='ylgnbu',
        size_max=35,
        title='Running Back Efficiency: Total RYOE vs. RYOE Per Attempt',
        subtitle='RYOE = rush yards over expected. The number of yards over what they would be expected to get.',
        labels={
            'ryoe_per': 'RYOE Per Attempt',
            'ryoe_total': 'Total RYOE',
            'attempts': 'Rushing Attempts',
            'yards_per_carry': 'Yards Per Carry'
        },
        template='plotly_white'
    )

    # Reference lines
    fig.add_hline(
        y=0,
        line_dash='dash',
        line_color='gray'
    )

    fig.add_vline(
        x=0,
        line_dash='dash',
        line_color='gray'
    )

    fig.update_layout(
        height=700,
        hovermode='closest',
        coloraxis_colorbar_title='Yards Per Carry'
    )

    st.plotly_chart(
        fig,
        width = 'content'
    )

def first_down_qb(df):



    # ----------------------------------
    # FILTERS
    # ----------------------------------

    col1, col2 = st.columns(2)

    with col1:
        pass_filter = st.selectbox(
            'Pass Distance',
            [
                'All Passes',
                'Short Passes (<20 yards)',
                'Long Passes (>=20 yards)'
            ],
            key='qb_pass_distance'
        )

    with col2:
        locations = sorted(
            df['pass_location'].dropna().unique().tolist()
        )

        location_filter = st.selectbox(
            'Pass Location',
            ['All Locations'] + locations,
            key='qb_pass_location'
        )

    # ----------------------------------
    # FILTER DATA
    # ----------------------------------

    plot_data = df[
        (df['pass_attempt'] == 1) &
        (df['air_yards'].notna()) &
        (df['passer_player_name'].notna())
    ].copy()

    # Distance filter
    if pass_filter == 'Short Passes (<20 yards)':
        plot_data = plot_data[plot_data['air_yards'] < 20]

    elif pass_filter == 'Long Passes (>=20 yards)':
        plot_data = plot_data[plot_data['air_yards'] >= 20]

    # Location filter
    if location_filter != 'All Locations':
        plot_data = plot_data[
            plot_data['pass_location'] == location_filter
        ]

    # ----------------------------------
    # AGGREGATE QB STATISTICS
    # ----------------------------------

    qbs = plot_data.groupby(
        ['passer_player_name', 'posteam']
    ).agg(
        firsts=('first_down', 'sum'),
        tds=('pass_touchdown', 'sum')
    ).reset_index()

    # Check sufficient observations
    if len(qbs) < 2 or qbs['firsts'].nunique() < 2:
        st.warning('Not enough observations to calculate regression.')
        return

    # ----------------------------------
    # SCATTER PLOT
    # ----------------------------------

    fig = px.scatter(
        qbs,
        x='firsts',
        y='tds',
        size='tds',
        size_max=20,
        hover_data=[
            'passer_player_name',
            'posteam',
            'firsts',
            'tds'
        ],
        trendline='ols',
        width=750,
        height=500,
        labels={
            'firsts': 'Passing First Downs',
            'tds': 'Passing Touchdowns'
        },
        title='Touchdowns vs First Downs',
        template='plotly_white'
    )

    # ----------------------------------
    # REGRESSION RESULTS
    # ----------------------------------

    results = px.get_trendline_results(fig)
    model = results['px_fit_results'].iloc[0]

    params = model.params

    intercept = float(params[0])
    slope = float(params[1])
    r_squared = float(model.rsquared)

    sign = '+' if intercept >= 0 else '-'

    equation = (
        f'y = {slope:.3f}x {sign} {abs(intercept):.3f}'
        f'<br>R² = {r_squared:.3f}'
    )

    # Regression annotation
    fig.add_annotation(
        x=0.05,
        y=0.95,
        xref='paper',
        yref='paper',
        text=equation,
        showarrow=False,
        font=dict(size=14, color='red'),
        align='left',
        bgcolor='white',
        bordercolor='red',
        borderwidth=1,
        borderpad=6
    )

    # Subtitle
    fig.add_annotation(
        text=(
            f'{pass_filter} | '
            f'{location_filter} | '
            'Relationship between passing first downs and touchdowns'
        ),
        xref='paper',
        yref='paper',
        x=0.5,
        y=1.08,
        showarrow=False,
        font=dict(size=12, color='gray')
    )

    # Layout
    fig.update_layout(
        template='plotly_white',
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=24)
        ),
        margin=dict(l=70, r=70, t=110, b=70)
    )

    st.plotly_chart(fig, width = 'content')

def top_10_firsts_bar(data):

    # Filter passing first downs
    qbs = data.query(
        'first_down == 1 and passer_player_name.notnull()'
    )

    # Aggregate QB statistics
    qbs = qbs.groupby(
        ['passer_player_name', 'posteam']
    ).agg(
        firsts=('first_down', 'sum'),
        tds=('pass_touchdown', 'sum')
    ).reset_index()

    # Sort and select top 10
    top10 = (
        qbs.sort_values('firsts', ascending=False)
        .head(10)
        .copy()
    )

    # Create bar chart
    fig = px.bar(
        top10,
        x='firsts',
        y='passer_player_name',
        orientation='h',
        title='Top 10 QBs by Number of First Downs',
        labels={
            'firsts': '# of First Downs',
            'passer_player_name': 'Quarterback',
            'tds': 'Passing Touchdowns'
        },
        height=500,
        text='firsts',
        color='tds',
        color_continuous_scale='Blues',
        hover_data=['posteam', 'tds']
    )

    fig.update_traces(
        textposition='outside'
    )

    fig.update_layout(
        template='plotly_white',
        yaxis=dict(
            categoryorder='total ascending'
        ),
        coloraxis_colorbar=dict(
            title='Touchdowns'
        )
    )

    st.plotly_chart(fig, width = 'content')

    # Identify league leader
    leader = top10.iloc[0]['passer_player_name']
    leader_team = top10.iloc[0]['posteam']

    # Calculate correlation between first downs and touchdowns
    if len(qbs) >= 2:
        correlation = qbs['firsts'].corr(qbs['tds'])

        st.markdown(
            f"**{leader} ({leader_team})** leads the league "
            f"in passing first downs with {top10.iloc[0]['firsts']}. "
            f"The correlation between passing first downs and "
            f"touchdowns across qualifying quarterbacks is "
            f"{correlation:.1%}."
        )

def rb_first_down_efficiency(df):

    # ----------------------------------
    # FILTER DATA
    # ----------------------------------

    # Identify player column
    player_col = (
        'rusher_player_name'
        if 'rusher_player_name' in df.columns
        else 'rusher'
    )

    # Identify rushing first-down column
    first_down_col = (
        'first_down_rush'
        if 'first_down_rush' in df.columns
        else 'first_down'
    )

    # Filter rushing attempts
    runs = df.loc[
        (df['play_type'] == 'run') &
        (df[player_col].notna()) &
        (df['posteam'].notna())
    ].copy()

    # ----------------------------------
    # AGGREGATE STATISTICS
    # ----------------------------------

    qbs = (
        runs.groupby(
            ['season', player_col, 'posteam']
        )
        .agg(
            attempts=('play_type', 'count'),
            first_downs=(first_down_col, 'sum'),
            rushing_yards=('rushing_yards', 'sum'),
            rushing_tds=('rush_touchdown', 'sum')
        )
        .reset_index()
    )

    # ----------------------------------
    # CALCULATE EFFICIENCY
    # ----------------------------------

    qbs['first_down_rate'] = (
        qbs['first_downs'] / qbs['attempts']
    )

    qbs['yards_per_carry'] = (
        qbs['rushing_yards'] / qbs['attempts']
    )

    # Minimum attempts
    qbs = qbs.loc[
        qbs['attempts'] >= 50
    ].copy()

    if qbs.empty:
        st.warning('No qualifying running backs found.')
        return

    # ----------------------------------
    # SCATTER PLOT
    # ----------------------------------

    fig = px.scatter(
        qbs,
        x='attempts',
        y='first_down_rate',
        size='first_downs',
        color='rushing_tds',
        size_max=25,
        hover_name=player_col,
        hover_data={
            'season': True,
            'posteam': True,
            'attempts': True,
            'first_downs': True,
            'first_down_rate': ':.1%',
            'yards_per_carry': ':.2f',
            'rushing_tds': True
        },
        color_continuous_scale='ylgnbu',
        title='Running Back First-Down Efficiency',
        labels={
            'attempts': 'Rushing Attempts',
            'first_down_rate': 'First Downs Per Attempt',
            'first_downs': 'Rushing First Downs',
            'rushing_tds': 'Touchdowns'
        },
        template='plotly_white'
    )

    # ----------------------------------
    # REFERENCE LINES
    # ----------------------------------

    fig.add_hline(
        y=qbs['first_down_rate'].mean(),
        line_dash='dash',
        line_color='gray',
        annotation_text='Average First-Down Rate'
    )

    fig.add_vline(
        x=qbs['attempts'].mean(),
        line_dash='dash',
        line_color='gray',
        annotation_text='Average Attempts'
    )

    # ----------------------------------
    # LAYOUT
    # ----------------------------------

    fig.update_layout(
        height=655,
        hovermode='closest',
        coloraxis_colorbar_title='Touchdowns',
        title=dict(
      #      x = 0.5
        )
    )

    st.plotly_chart(
        fig,
        width='content'
    )

    return qbs

def rb_yac_dashboard():

    st.header("Running Back Yards After Contact Analytics")

    # ----------------------------------
    # LOAD DATA
    # ----------------------------------

    @st.cache_data
    def load_yac(season):
        df = nfl.load_pfr_advstats(
            seasons=season,
            stat_type="rush",
            summary_level="season"
        ).to_pandas()

        return df

    col1, col2 = st.columns(2)

    with col1:
        season = st.selectbox(
            "Season",
            list(range(2018, 2027)),
            index=8
        )

    with col2:
        min_carries = st.slider(
            "Minimum Carries",
            25, 250, 75, 25
        )

    df = load_yac(season)

    # ----------------------------------
    # FILTER RUNNING BACKS
    # ----------------------------------

    df = df[df["pos"] == "RB"].copy()

    # Avoid counting multi-team total rows
    # when individual team rows also exist.
    multi_team = df["tm"].str.match(r"^\d+TM$", na=False)

    team_rows = df[~multi_team]

    multi_ids = team_rows["pfr_id"].unique()

    df = df[
        ~multi_team |
        ~df["pfr_id"].isin(multi_ids)
    ].copy()

    df = df[df["att"] >= min_carries].copy()

    # ----------------------------------
    # CALCULATE METRICS
    # ----------------------------------

    df["YAC Per Attempt"] = df["yac"] / df["att"]

    df["YBC Per Attempt"] = df["ybc"] / df["att"]

    df["Broken Tackles Per 100"] = (
        df["brk_tkl"] / df["att"] * 100
    )

    df["YAC % of Rushing Yards"] = (
        df["yac"] / df["yds"] * 100
    )

    df["Rushing Yards Per Attempt"] = (
        df["yds"] / df["att"]
    )

    # ----------------------------------
    # RANKING TABLE
    # ----------------------------------

    st.subheader("Running Back Rankings")

    ranking = df.sort_values(
        "YAC Per Attempt",
        ascending=False
    )

    st.dataframe(
        ranking[
            [
                "player",
                "tm",
                "att",
                "yds",
                "yac",
                "YAC Per Attempt",
                "YBC Per Attempt",
                "brk_tkl",
                "Broken Tackles Per 100"
            ]
        ].rename(columns={
            "player": "Player",
            "tm": "Team",
            "att": "Carries",
            "yds": "Rushing Yards",
            "yac": "Total YAC",
            "brk_tkl": "Broken Tackles"
        }).round(2),
        width='content',
        hide_index=True
    )

    # ----------------------------------
    # CHART 1: YAC PER ATTEMPT
    # ----------------------------------

    st.subheader("Yards After Contact Per Attempt")
    ranking['YAC Per Attempt'] = ranking['YAC Per Attempt'].round(2)
    print(ranking.columns)
    fig = px.bar(
        ranking.sort_values("YAC Per Attempt").tail(10), #.head(10),
        x="YAC Per Attempt",
        y="player",
        orientation="h",
        color="YAC Per Attempt",
        hover_data=[
            "tm",
            "att",
            "yac",
            "brk_tkl"
        ],
        text = 'YAC Per Attempt',
        labels={
            "player": "Running Back",
            "YAC Per Attempt": "YAC Per Carry"
        },
        title="Running Back YAC Efficiency"
    )

    fig.update_layout(height=700)

    st.plotly_chart(fig, width = 'content')

    # ----------------------------------
    # CHART 2: YAC VS YBC
    # ----------------------------------

    st.subheader("Yards Before vs. After Contact")

    fig = px.scatter(
        df,
        x="YBC Per Attempt",
        y="YAC Per Attempt",
        size="att",
        color="tm",
        hover_name="player",
        hover_data=[
            "att",
            "yds",
            "yac",
            "brk_tkl"
        ],
        title="RB Contact Efficiency",
        labels={
            "YBC Per Attempt": "Yards Before Contact / Attempt",
            "YAC Per Attempt": "Yards After Contact / Attempt"
        }
    )

    fig.add_hline(
        y=df["YAC Per Attempt"].mean(),
        line_dash="dash"
    )

    fig.add_vline(
        x=df["YBC Per Attempt"].mean(),
        line_dash="dash"
    )

    st.plotly_chart(fig, width='content')

    # ----------------------------------
    # CHART 3: BROKEN TACKLES
    # ----------------------------------

    st.subheader("Broken Tackle Effectiveness")

    fig = px.scatter(
        df,
        x="Broken Tackles Per 100",
        y="YAC Per Attempt",
        size="att",
        color="tm",
        hover_name="player",
        hover_data=[
            "brk_tkl",
            "att",
            "yac"
        ],
        title="Broken Tackles vs. YAC Efficiency",
        labels={
            "Broken Tackles Per 100": "Broken Tackles per 100 Carries",
            "YAC Per Attempt": "YAC Per Attempt"
        }
    )

    st.plotly_chart(fig, width = 'content')

    # ----------------------------------
    # CHART 4: TOTAL YAC PRODUCTION
    # ----------------------------------

    st.subheader("Total Yards After Contact")
    ranking_sorted = ranking.sort_values('yac', ascending = False)
    player_order = ranking_sorted['player'].drop_duplicates().tolist()
    fig = px.bar(
       ranking_sorted,
        x="yac",
        y="player",
        orientation="h",
        color="tm",
        hover_data=[
            "att",
            "YAC Per Attempt",
            "brk_tkl"
        ],
        labels={
            "yac": "Total Yards After Contact",
            "player": "Running Back"
        },
        category_orders={
            'player':player_order
        }
    )

    fig.update_layout(height=700)

    st.plotly_chart(fig, width='content')


def running_back_yac():

    @st.cache_data
    def load_yac(season):
        df = nfl.load_pfr_advstats(
            seasons=season,
            stat_type="rush",
            summary_level="season"
        ).to_pandas()

        return df

    # ----------------------------------
    # FILTERS
    # ----------------------------------

    col1, col2 = st.columns(2)

    with col1:
        season = st.selectbox(
            "Season",
            list(range(2018, 2027)),
            index=8,
            key="yac_season"
        )

    with col2:
        min_carries = st.slider(
            "Minimum Carries",
            25, 250, 75, 25,
            key="yac_min_carries"
        )

    df = load_yac(season)

    # ----------------------------------
    # FILTER RUNNING BACKS
    # ----------------------------------

    df = df[df["pos"] == "RB"].copy()

    # Remove multi-team aggregate rows
    multi_team = df["tm"].str.match(r"^\d+TM$", na=False)

    team_rows = df[~multi_team]
    multi_ids = team_rows["pfr_id"].unique()

    df = df[
        ~multi_team |
        ~df["pfr_id"].isin(multi_ids)
    ].copy()

    # Combine individual team rows for traded players
    df = (
        df.groupby(
            ["pfr_id", "player", "pos"],
            as_index=False
        )
        .agg({
            "att": "sum",
            "yds": "sum",
            "yac": "sum",
            "ybc": "sum",
            "brk_tkl": "sum",
            "tm": lambda x: "/".join(
                sorted(set(x.dropna()))
            )
        })
    )

    df = df[df["att"] >= min_carries].copy()

    if df.empty:
        st.warning("No running backs meet the minimum carries requirement.")
        return

    # ----------------------------------
    # CALCULATE METRICS
    # ----------------------------------

    df["YAC Per Attempt"] = df["yac"] / df["att"]

    df["YBC Per Attempt"] = df["ybc"] / df["att"]

    df["Broken Tackles Per 100"] = (
        df["brk_tkl"] / df["att"] * 100
    )

    df["YAC % of Rushing Yards"] = (
        df["yac"] / df["yds"] * 100
    ).where(df["yds"] != 0)

    df["Rushing Yards Per Attempt"] = (
        df["yds"] / df["att"]
    )

    # ----------------------------------
    # CALCULATE OVERALL RANKINGS
    # ----------------------------------

    rank_metrics = [
        "YAC Per Attempt",
        "YBC Per Attempt",
        "Broken Tackles Per 100",
        "YAC % of Rushing Yards",
        "Rushing Yards Per Attempt"
    ]

    rank_columns = []

    for metric in rank_metrics:

        rank_col = f"{metric} Rank"

        df[rank_col] = df[metric].rank(
            ascending=False,
            method="average"
        )

        rank_columns.append(rank_col)

    df["Average Rank"] = df[rank_columns].mean(axis=1)

    df["Overall Rank"] = df["Average Rank"].rank(
        ascending=True,
        method="min"
    ).astype(int)

    ranking = df.sort_values(
        "YAC Per Attempt",
        ascending=False
    ).copy()

    # ----------------------------------
    # TABLE 1: OVERALL RANKINGS
    # ----------------------------------

    st.subheader("Overall Running Back Rankings")

    overall = df.sort_values(
        "Average Rank",
        ascending=True
    )

    display_cols = [
        "Overall Rank",
        "player",
        "tm",
        "att",
        *rank_columns,
        "Average Rank"
    ]

    st.dataframe(
        overall[display_cols].rename(columns={
            "Overall Rank": "Rank",
            "player": "Running Back",
            "tm": "Team",
            "att": "Carries",
            "Average Rank": "Average Ranking"
        }).round(2),
        width="content",
        hide_index=True
    )

    # ----------------------------------
    # TABLE 2: INDIVIDUAL STATISTICS
    # ----------------------------------

    st.subheader("Running Back Statistics")

    st.dataframe(
        ranking[
            [
                "player",
                "tm",
                "att",
                "yds",
                "yac",
                "YAC Per Attempt",
                "YBC Per Attempt",
                "brk_tkl",
                "Broken Tackles Per 100"
            ]
        ].rename(columns={
            "player": "Player",
            "tm": "Team",
            "att": "Carries",
            "yds": "Rushing Yards",
            "yac": "Total YAC",
            "brk_tkl": "Broken Tackles"
        }).round(2),
        width="content",
        hide_index=True
    )

    # ----------------------------------
    # CHART 1: YAC PER ATTEMPT
    # ----------------------------------

    st.subheader("Yards After Contact Per Attempt")

    top_yac = ranking.nlargest(
        10, "YAC Per Attempt"
    ).sort_values("YAC Per Attempt")

    fig = px.bar(
        top_yac,
        x="YAC Per Attempt",
        y="player",
        orientation="h",
        color="YAC Per Attempt",
        hover_data=[
            "tm",
            "att",
            "yac",
            "brk_tkl"
        ],
        text="YAC Per Attempt",
        labels={
            "player": "Running Back",
            "YAC Per Attempt": "YAC Per Carry"
        },
        title="Running Back YAC Efficiency"
    )

    fig.update_layout(height=600)

    st.plotly_chart(fig, width="content")

    # ----------------------------------
    # CHART 2: YAC VS YBC
    # ----------------------------------

    st.subheader("Yards Before vs. After Contact")

    fig = px.scatter(
        df,
        x="YBC Per Attempt",
        y="YAC Per Attempt",
        size="att",
        color="tm",
        hover_name="player",
        hover_data=[
            "att",
            "yds",
            "yac",
            "brk_tkl"
        ],
        title="RB Contact Efficiency",
        labels={
            "YBC Per Attempt": "Yards Before Contact / Attempt",
            "YAC Per Attempt": "Yards After Contact / Attempt"
        }
    )

    fig.add_hline(
        y=df["YAC Per Attempt"].mean(),
        line_dash="dash"
    )

    fig.add_vline(
        x=df["YBC Per Attempt"].mean(),
        line_dash="dash"
    )

    st.plotly_chart(fig, width="content")

    # ----------------------------------
    # CHART 3: BROKEN TACKLES
    # ----------------------------------

    st.subheader("Broken Tackle Effectiveness")

    fig = px.scatter(
        df,
        x="Broken Tackles Per 100",
        y="YAC Per Attempt",
        size="att",
        color="tm",
        hover_name="player",
        hover_data=[
            "brk_tkl",
            "att",
            "yac"
        ],
        title="Broken Tackles vs. YAC Efficiency",
        labels={
            "Broken Tackles Per 100": "Broken Tackles per 100 Carries",
            "YAC Per Attempt": "YAC Per Attempt"
        }
    )

    st.plotly_chart(fig, width="content")

    # ----------------------------------
    # CHART 4: TOTAL YAC PRODUCTION
    # ----------------------------------

    st.subheader("Total Yards After Contact")

    ranking_sorted = ranking.sort_values(
        "yac",
        ascending=True
    )

    player_order = (
        ranking_sorted["player"].drop_duplicates().tolist()
    )

    fig = px.bar(
        ranking_sorted,
        x="yac",
        y="player",
        orientation="h",
        color="tm",
        hover_data=[
            "att",
            "YAC Per Attempt",
            "brk_tkl"
        ],
        labels={
            "yac": "Total Yards After Contact",
            "player": "Running Back"
        },
        category_orders={
            "player": player_order
        }
    )

    fig.update_layout(height=700)

    st.plotly_chart(fig, width="content")

    return df

tab1, tab2 = st.tabs(['QB First Down Efficiency', 'Running Back Efficiency'])

with tab1:

    col1, col2 = st.columns(2)

    with col1:
        first_down_qb(data)
        st.markdown('- An R-squared of ~.95 means that first downs explain **~95%** of the outcome variability. The outcome'
                    ' in this case is touchdowns.', width = 600)
        st.markdown('- You will also notice that the data can be filtered by short (<20 yards) passes and long'
                    ' (>= 20 yards) passes, and by location thrown to (left, right, or center).'
                    '   - You will notice that selecting short passes to the right has the highest R-squared among'
                    '     the sub-categories, at .82 or it explains 82% of the variability of the data. Overall though,'
                    '     including all pass distances and all pass location results in the highest performing R-squared.')

    with col2:
        top_10_firsts_bar(data)

with tab2:
    st.header('Rushing Efficiency and First-down Efficiency')

    col1, col2 = st.columns(2)

    with col1:
        ryoe, model = calculate_ryoe(data, min_attempts=50)

        calculate_ryoe(data)

        ryoe_efficiency_graph(ryoe)

        rb_first_down_efficiency(data)

    with col2:

        rushing_efficiency_graph(ryoe)

        top_rushing_efficiency(ryoe)

        running_back_yac()   

