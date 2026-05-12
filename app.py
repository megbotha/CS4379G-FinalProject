from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="COVID Mortality Lens Dashboard",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#ff2bd6"
INK = "#f5f7ff"
MUTED = "#a8b0d6"
SURFACE = "rgba(14, 17, 33, 0.86)"
PANEL = "rgba(24, 29, 52, 0.94)"
GRID = "rgba(170, 184, 255, 0.16)"
PLOT_TEXT = "#f5f7ff"
PLOT_SUBTLE = "#c3cbef"
NEON_DIVERGING_SCALE = [
    [0.0, "#00e5ff"],
    [0.18, "#275dff"],
    [0.38, "#8b2cff"],
    [0.50, "#11152b"],
    [0.62, "#ff2bd6"],
    [0.82, "#ff4d4d"],
    [1.0, "#ffe95c"],
]
NEON_SEQUENTIAL_SCALE = [
    [0.0, "#12172f"],
    [0.16, "#275dff"],
    [0.34, "#8b2cff"],
    [0.52, "#ff2bd6"],
    [0.70, "#ff4d4d"],
    [0.86, "#ff9f1c"],
    [1.0, "#ffe95c"],
]
CONTINENT_COLORS = {
    "Africa": "#ff2bd6",
    "Asia": "#ffe95c",
    "Europe": "#00e5ff",
    "North America": "#275dff",
    "Oceania": "#33ff99",
    "South America": "#ff9f1c",
}
METRIC_LABELS = {
    "total_deaths_per_million": "Confirmed deaths per million",
    "excess_mortality_cumulative_per_million": "Excess mortality per million",
    "death_gap_per_million": "Death gap per million",
    "excess_to_confirmed_ratio": "Excess-to-confirmed ratio",
    "rank_shift": "Rank shift",
    "people_fully_vaccinated_per_hundred": "Fully vaccinated per 100 people",
    "total_cases_per_million": "Confirmed cases per million",
    "gdp_per_capita": "GDP per capita",
    "median_age": "Median age",
    "life_expectancy": "Life expectancy",
    "human_development_index": "Human Development Index",
    "hospital_beds_per_thousand": "Hospital beds per 1,000",
    "diabetes_prevalence": "Diabetes prevalence",
    "stringency_index": "Stringency index",
}
DATA_COLUMNS = [
    "country",
    "date",
    "total_cases_per_million",
    "new_deaths_smoothed",
    "new_deaths_smoothed_per_million",
    "total_deaths",
    "total_deaths_per_million",
    "excess_mortality",
    "excess_mortality_cumulative",
    "excess_mortality_cumulative_absolute",
    "excess_mortality_cumulative_per_million",
    "stringency_index",
    "people_fully_vaccinated_per_hundred",
    "total_vaccinations_per_hundred",
    "code",
    "continent",
    "population",
    "population_density",
    "median_age",
    "life_expectancy",
    "gdp_per_capita",
    "diabetes_prevalence",
    "handwashing_facilities",
    "hospital_beds_per_thousand",
    "human_development_index",
]


def resolve_data_path() -> Path:
    candidates = [Path("datasets/ourworldindata.csv"), Path("ourworldindata.csv")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find `ourworldindata.csv` in either the repo root or `datasets/`."
    )


def first_valid(series: pd.Series) -> object:
    valid = series.dropna()
    if valid.empty:
        return np.nan
    return valid.iloc[0]


def last_valid(series: pd.Series) -> object:
    valid = series.dropna()
    if valid.empty:
        return np.nan
    return valid.iloc[-1]


def compact_number(value: float | int | None, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    abs_value = abs(float(value))
    if abs_value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.{decimals}f}B"
    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.{decimals}f}M"
    if abs_value >= 1_000:
        return f"{value / 1_000:.{decimals}f}K"
    return f"{value:,.{decimals}f}"


def format_table_value(value: object, column: str) -> str:
    if pd.isna(value):
        return "N/A"
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return str(value)
    if column.endswith("ratio") or "ratio" in column:
        return f"{float(value):,.2f}"
    if (
        column in {"count"}
        or column.endswith("_count")
        or column in {"population"}
        or column.endswith("_rank")
        or column == "rank_shift"
    ):
        return f"{float(value):,.0f}"
    return f"{float(value):,.1f}"


def render_dark_table(df: pd.DataFrame, container=st) -> None:
    display_df = df.copy()
    display_df.columns = [
        column.replace("_", " ").replace("per million", "/M").title()
        for column in display_df.columns
    ]
    formatted = display_df.copy()
    for column in formatted.columns:
        source_column = column.replace(" ", "_").lower()
        formatted[column] = formatted[column].map(
            lambda value, col=source_column: format_table_value(value, col)
        )
    table_html = formatted.to_html(index=False, border=0, classes="dark-table", escape=True)
    container.markdown(
        f'<div class="dark-table-wrap">{table_html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading and preparing the OWID COVID dataset...")
def load_base_data() -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    data_path = resolve_data_path()
    df = pd.read_csv(data_path, usecols=DATA_COLUMNS, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = [
        column
        for column in DATA_COLUMNS
        if column not in {"country", "date", "continent", "code"}
    ]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates().dropna(subset=["country", "date"]).copy()

    country_df = (
        df[df["continent"].notna()]
        .sort_values(["country", "date"])
        .reset_index(drop=True)
    )
    world_df = df[df["country"].eq("World")].sort_values("date").reset_index(drop=True)
    return data_path, country_df, world_df


def build_country_snapshot(country_df: pd.DataFrame) -> pd.DataFrame:
    if country_df.empty:
        return pd.DataFrame()

    snapshot = (
        country_df.groupby("country", sort=False)
        .agg(
            continent=("continent", first_valid),
            code=("code", first_valid),
            latest_date=("date", "max"),
            population=("population", "max"),
            population_density=("population_density", "max"),
            median_age=("median_age", "max"),
            life_expectancy=("life_expectancy", "max"),
            gdp_per_capita=("gdp_per_capita", "max"),
            diabetes_prevalence=("diabetes_prevalence", "max"),
            handwashing_facilities=("handwashing_facilities", "max"),
            hospital_beds_per_thousand=("hospital_beds_per_thousand", "max"),
            human_development_index=("human_development_index", "max"),
            total_cases_per_million=("total_cases_per_million", "max"),
            total_deaths=("total_deaths", "max"),
            total_deaths_per_million=("total_deaths_per_million", "max"),
            excess_mortality=("excess_mortality", "max"),
            excess_mortality_cumulative=("excess_mortality_cumulative", "max"),
            excess_mortality_cumulative_absolute=(
                "excess_mortality_cumulative_absolute",
                "max",
            ),
            excess_mortality_cumulative_per_million=(
                "excess_mortality_cumulative_per_million",
                "max",
            ),
            stringency_index=("stringency_index", "mean"),
            people_fully_vaccinated_per_hundred=(
                "people_fully_vaccinated_per_hundred",
                "max",
            ),
            total_vaccinations_per_hundred=("total_vaccinations_per_hundred", "max"),
        )
        .reset_index()
    )

    snapshot["death_gap_per_million"] = (
        snapshot["excess_mortality_cumulative_per_million"]
        - snapshot["total_deaths_per_million"]
    )
    snapshot["excess_to_confirmed_ratio"] = np.where(
        snapshot["total_deaths_per_million"] > 0,
        snapshot["excess_mortality_cumulative_per_million"]
        / snapshot["total_deaths_per_million"],
        np.nan,
    )
    snapshot["has_comparison_data"] = snapshot[
        ["total_deaths_per_million", "excess_mortality_cumulative_per_million"]
    ].notna().all(axis=1)

    gdp_values = snapshot["gdp_per_capita"].dropna()
    if gdp_values.nunique() >= 4:
        snapshot["gdp_band"] = pd.qcut(
            snapshot["gdp_per_capita"],
            q=4,
            labels=["Low GDP", "Lower-mid GDP", "Upper-mid GDP", "High GDP"],
            duplicates="drop",
        )
    else:
        snapshot["gdp_band"] = pd.Series(["Insufficient GDP data"] * len(snapshot))

    comparison = snapshot[snapshot["has_comparison_data"]].copy()
    if not comparison.empty:
        snapshot.loc[comparison.index, "confirmed_rank"] = comparison[
            "total_deaths_per_million"
        ].rank(ascending=False, method="min")
        snapshot.loc[comparison.index, "excess_rank"] = comparison[
            "excess_mortality_cumulative_per_million"
        ].rank(ascending=False, method="min")
        snapshot["rank_shift"] = snapshot["confirmed_rank"] - snapshot["excess_rank"]
        snapshot["abs_rank_shift"] = snapshot["rank_shift"].abs()
        snapshot["direction"] = np.where(
            snapshot["rank_shift"] >= 0,
            "Looks worse under excess mortality",
            "Looks less severe under excess mortality",
        )
    else:
        snapshot["confirmed_rank"] = np.nan
        snapshot["excess_rank"] = np.nan
        snapshot["rank_shift"] = np.nan
        snapshot["abs_rank_shift"] = np.nan
        snapshot["direction"] = np.nan

    return snapshot


def filter_snapshot(
    snapshot: pd.DataFrame,
    selected_continents: list[str],
    min_population_millions: float,
    selected_countries: list[str],
) -> pd.DataFrame:
    if snapshot.empty:
        return snapshot
    filtered = snapshot[snapshot["continent"].isin(selected_continents)].copy()
    filtered = filtered[
        filtered["population"].fillna(0) >= min_population_millions * 1_000_000
    ].copy()
    if selected_countries:
        filtered = filtered[filtered["country"].isin(selected_countries)].copy()
    return filtered


def comparison_only(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["has_comparison_data"]].copy()


def empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16, "color": MUTED},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=360,
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        paper_bgcolor=SURFACE,
        plot_bgcolor=PANEL,
        font={"family": "Avenir, Helvetica, sans-serif", "color": PLOT_TEXT},
    )
    return fig


def finalize_figure(fig: go.Figure, height: int = 430) -> go.Figure:
    colorbar_style = {
        "title": {"font": {"color": PLOT_TEXT, "size": 13}},
        "tickfont": {"color": PLOT_SUBTLE, "size": 12},
        "outlinecolor": "rgba(214,222,255,0.30)",
        "bordercolor": "rgba(214,222,255,0.20)",
        "bgcolor": "rgba(14,17,33,0.76)",
    }
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=PANEL,
        font={"family": "Avenir, Helvetica, sans-serif", "color": PLOT_TEXT, "size": 13},
        title={"font": {"size": 18, "color": PLOT_TEXT}},
        margin={"l": 20, "r": 20, "t": 64, "b": 24},
        legend_title_text="",
        legend={
            "font": {"color": PLOT_TEXT, "size": 12},
            "title": {"font": {"color": PLOT_TEXT, "size": 12}},
            "bgcolor": "rgba(14,17,33,0.58)",
            "bordercolor": "rgba(214,222,255,0.16)",
            "borderwidth": 1,
        },
        hoverlabel={
            "bgcolor": "#11152b",
            "bordercolor": "#00e5ff",
            "font": {"color": PLOT_TEXT},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor=GRID,
        title_font={"color": PLOT_TEXT, "size": 13},
        tickfont={"color": PLOT_SUBTLE, "size": 11},
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor=GRID,
        title_font={"color": PLOT_TEXT, "size": 13},
        tickfont={"color": PLOT_SUBTLE, "size": 11},
        automargin=True,
    )
    fig.update_coloraxes(colorbar=colorbar_style)
    fig.update_traces(colorbar=colorbar_style, selector={"type": "heatmap"})
    fig.update_annotations(font={"color": PLOT_TEXT, "size": 12})
    return fig


def build_scatter_figure(filtered_df: pd.DataFrame, use_log_scale: bool) -> go.Figure:
    scatter_df = comparison_only(filtered_df)
    if use_log_scale:
        scatter_df = scatter_df[
            (scatter_df["total_deaths_per_million"] > 0)
            & (scatter_df["excess_mortality_cumulative_per_million"] > 0)
        ].copy()
    if scatter_df.empty:
        return empty_figure("No countries have both mortality metrics under these filters.")

    fig = px.scatter(
        scatter_df,
        x="total_deaths_per_million",
        y="excess_mortality_cumulative_per_million",
        color="continent",
        color_discrete_map=CONTINENT_COLORS,
        size="population",
        size_max=34,
        hover_name="country",
        hover_data={
            "population": ":,.0f",
            "death_gap_per_million": ":,.1f",
            "excess_to_confirmed_ratio": ":,.2f",
            "confirmed_rank": ":,.0f",
            "excess_rank": ":,.0f",
            "rank_shift": ":,.0f",
        },
        labels={
            "total_deaths_per_million": METRIC_LABELS["total_deaths_per_million"],
            "excess_mortality_cumulative_per_million": METRIC_LABELS[
                "excess_mortality_cumulative_per_million"
            ],
        },
    )

    max_val = max(
        scatter_df["total_deaths_per_million"].max(),
        scatter_df["excess_mortality_cumulative_per_million"].max(),
    )
    min_val = 1 if use_log_scale else 0
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line={"dash": "dash", "color": "#d6deff", "width": 1.4},
            name="Parity line",
            hoverinfo="skip",
        )
    )
    if use_log_scale:
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
    fig.update_layout(
        title="Confirmed deaths vs. excess mortality",
        legend_title_text="Continent",
    )
    return finalize_figure(fig, height=520)


def build_rank_shift_figure(
    filtered_df: pd.DataFrame, sort_mode: str, top_n: int
) -> go.Figure:
    rank_df = comparison_only(filtered_df).dropna(subset=["rank_shift"])
    if rank_df.empty:
        return empty_figure("No rank shifts are available for this filtered set.")

    if sort_mode == "Largest upward shifts":
        plot_df = rank_df.sort_values("rank_shift", ascending=False).head(top_n)
    elif sort_mode == "Largest downward shifts":
        plot_df = rank_df.sort_values("rank_shift", ascending=True).head(top_n)
    else:
        plot_df = rank_df.sort_values("abs_rank_shift", ascending=False).head(top_n)
    plot_df = plot_df.sort_values("rank_shift", ascending=True)

    fig = px.bar(
        plot_df,
        x="rank_shift",
        y="country",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Looks worse under excess mortality": "#ff2bd6",
            "Looks less severe under excess mortality": "#00e5ff",
        },
        hover_data={
            "continent": True,
            "confirmed_rank": ":,.0f",
            "excess_rank": ":,.0f",
            "death_gap_per_million": ":,.1f",
        },
        labels={"rank_shift": "Confirmed rank - excess rank", "country": ""},
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#d6deff")
    fig.update_layout(title="Countries whose rankings move the most")
    return finalize_figure(fig, height=max(400, top_n * 30 + 180))


def build_choropleth(
    filtered_df: pd.DataFrame, metric: str, height: int = 510
) -> go.Figure:
    map_df = filtered_df.dropna(subset=["code", metric]).copy()
    if map_df.empty:
        return empty_figure("The selected map metric is not available for these countries.")
    color_scale = (
        NEON_DIVERGING_SCALE
        if metric in {"death_gap_per_million", "rank_shift"}
        else NEON_SEQUENTIAL_SCALE
    )
    fig = px.choropleth(
        map_df,
        locations="code",
        color=metric,
        hover_name="country",
        hover_data={
            "continent": True,
            "total_deaths_per_million": ":,.1f",
            "excess_mortality_cumulative_per_million": ":,.1f",
            "death_gap_per_million": ":,.1f",
            "rank_shift": ":,.0f",
        },
        color_continuous_scale=color_scale,
        labels={metric: METRIC_LABELS.get(metric, metric)},
    )
    fig.update_geos(
        showframe=False,
        showcoastlines=False,
        projection_type="natural earth",
        bgcolor="rgba(0,0,0,0)",
        landcolor="#171d36",
        lakecolor="#11152b",
        oceancolor="#090d1c",
        countrycolor="rgba(245,247,255,0.28)",
        coastlinecolor="rgba(245,247,255,0.18)",
        showcountries=True,
    )
    fig.update_layout(
        title=f"Global mortality lens map: {METRIC_LABELS.get(metric, metric)}",
        coloraxis_colorbar={
            "title": {"text": METRIC_LABELS.get(metric, metric)},
            "len": 0.72,
        },
    )
    return finalize_figure(fig, height=height)


def build_continent_box(filtered_df: pd.DataFrame, metric: str) -> go.Figure:
    plot_df = filtered_df.dropna(subset=[metric]).copy()
    if plot_df.empty:
        return empty_figure("No continent distribution is available with these filters.")
    fig = px.box(
        plot_df,
        x="continent",
        y=metric,
        color="continent",
        color_discrete_map=CONTINENT_COLORS,
        points="all",
        hover_name="country",
        labels={"continent": "", metric: METRIC_LABELS.get(metric, metric)},
    )
    fig.update_layout(title=f"Distribution by continent: {METRIC_LABELS.get(metric, metric)}")
    return finalize_figure(fig)


def build_gap_histogram(filtered_df: pd.DataFrame) -> go.Figure:
    plot_df = comparison_only(filtered_df).dropna(subset=["excess_to_confirmed_ratio"])
    plot_df = plot_df[plot_df["excess_to_confirmed_ratio"].replace([np.inf, -np.inf], np.nan).notna()]
    if plot_df.empty:
        return empty_figure("No ratio values are available for these filters.")
    fig = px.histogram(
        plot_df,
        x="excess_to_confirmed_ratio",
        color="continent",
        color_discrete_map=CONTINENT_COLORS,
        nbins=32,
        marginal="rug",
        hover_data=["country"],
        labels={"excess_to_confirmed_ratio": "Excess-to-confirmed ratio"},
    )
    fig.add_vline(x=1, line_dash="dash", line_color="#d6deff")
    fig.update_layout(title="How often does excess mortality exceed confirmed deaths?")
    return finalize_figure(fig)


def build_driver_scatter(filtered_df: pd.DataFrame, driver: str, outcome: str) -> go.Figure:
    plot_df = comparison_only(filtered_df).dropna(subset=[driver, outcome])
    if plot_df.shape[0] < 3:
        return empty_figure("Not enough countries have this driver and outcome available.")
    fig = px.scatter(
        plot_df,
        x=driver,
        y=outcome,
        color="continent",
        color_discrete_map=CONTINENT_COLORS,
        size="population",
        size_max=30,
        hover_name="country",
        hover_data={
            "death_gap_per_million": ":,.1f",
            "excess_to_confirmed_ratio": ":,.2f",
            "rank_shift": ":,.0f",
        },
        labels={
            driver: METRIC_LABELS.get(driver, driver),
            outcome: METRIC_LABELS.get(outcome, outcome),
        },
    )
    corr = plot_df[[driver, outcome]].corr().iloc[0, 1]
    finite = plot_df[[driver, outcome]].replace([np.inf, -np.inf], np.nan).dropna()
    if finite[driver].nunique() > 1:
        slope, intercept = np.polyfit(finite[driver], finite[outcome], 1)
        x_values = np.linspace(finite[driver].min(), finite[driver].max(), 80)
        y_values = slope * x_values + intercept
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                name="Linear fit",
                line={"color": "#ffe95c", "dash": "dash", "width": 2},
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title=(
            f"{METRIC_LABELS.get(driver, driver)} vs. "
            f"{METRIC_LABELS.get(outcome, outcome)} (r={corr:.2f})"
        )
    )
    return finalize_figure(fig)


def build_correlation_heatmap(filtered_df: pd.DataFrame) -> go.Figure:
    variables = [
        "total_deaths_per_million",
        "excess_mortality_cumulative_per_million",
        "death_gap_per_million",
        "excess_to_confirmed_ratio",
        "gdp_per_capita",
        "median_age",
        "life_expectancy",
        "human_development_index",
        "hospital_beds_per_thousand",
        "people_fully_vaccinated_per_hundred",
        "stringency_index",
    ]
    available = [col for col in variables if col in filtered_df.columns]
    corr_df = filtered_df[available].replace([np.inf, -np.inf], np.nan).dropna(how="all")
    corr = corr_df.corr(min_periods=8)
    corr = corr.dropna(how="all").dropna(axis=1, how="all")
    if corr.empty:
        return empty_figure("Not enough overlapping numeric data for a correlation matrix.")

    labels = [METRIC_LABELS.get(col, col) for col in corr.columns]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale=NEON_DIVERGING_SCALE,
            zmin=-1,
            zmax=1,
            hovertemplate="%{y}<br>%{x}<br>Correlation: %{z:.2f}<extra></extra>",
            colorbar={"title": "r"},
        )
    )
    fig.update_layout(title="Correlation scan across mortality and country factors")
    return finalize_figure(fig, height=620)


def build_world_timeline(world_df: pd.DataFrame, date_range: tuple[pd.Timestamp, pd.Timestamp]) -> go.Figure:
    start_date, end_date = date_range
    plot_df = world_df[world_df["date"].between(start_date, end_date)].copy()
    if plot_df.empty or plot_df["new_deaths_smoothed"].dropna().empty:
        return empty_figure("No global timeline data is available for this date range.")
    fig = px.area(
        plot_df,
        x="date",
        y="new_deaths_smoothed",
        labels={
            "date": "Date",
            "new_deaths_smoothed": "World new deaths, 7-day smoothed",
        },
    )
    fig.update_traces(line={"color": "#ff5ea8", "width": 2}, fillcolor="rgba(255,94,168,0.18)")
    fig.update_layout(title="Global context: reported deaths over time")
    return finalize_figure(fig, height=360)


def build_country_mortality_timeline(country_df: pd.DataFrame, country: str) -> go.Figure:
    plot_df = country_df[country_df["country"].eq(country)].copy()
    if plot_df.empty:
        return empty_figure("No time series is available for the selected country.")
    line_df = plot_df.melt(
        id_vars=["date"],
        value_vars=[
            "total_deaths_per_million",
            "excess_mortality_cumulative_per_million",
        ],
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])
    if line_df.empty:
        return empty_figure("The selected country has no cumulative mortality time series.")
    line_df["metric"] = line_df["metric"].map(METRIC_LABELS)
    fig = px.line(
        line_df,
        x="date",
        y="value",
        color="metric",
        labels={"date": "Date", "value": "Deaths per million", "metric": ""},
    )
    fig.update_traces(line={"width": 3})
    fig.update_layout(title=f"{country}: cumulative mortality lenses over time")
    return finalize_figure(fig, height=430)


def build_country_daily_timeline(country_df: pd.DataFrame, country: str) -> go.Figure:
    plot_df = country_df[country_df["country"].eq(country)].copy()
    if plot_df.empty:
        return empty_figure("No daily data is available for the selected country.")
    fig = go.Figure()
    if plot_df["new_deaths_smoothed_per_million"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=plot_df["date"],
                y=plot_df["new_deaths_smoothed_per_million"],
                mode="lines",
                name="New deaths per million",
                line={"color": ACCENT, "width": 2.4},
            )
        )
    if plot_df["people_fully_vaccinated_per_hundred"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=plot_df["date"],
                y=plot_df["people_fully_vaccinated_per_hundred"],
                mode="lines",
                name="Fully vaccinated per 100",
                yaxis="y2",
                line={"color": "#00e5ff", "width": 2.4},
            )
        )
        fig.update_layout(
            yaxis2={
                "title": "Fully vaccinated per 100",
                "overlaying": "y",
                "side": "right",
                "range": [0, 100],
            }
        )
    if not fig.data:
        return empty_figure("This country lacks daily death and vaccination series.")
    fig.update_layout(
        title=f"{country}: reported mortality intensity and vaccine coverage",
        yaxis={"title": "New deaths per million"},
    )
    return finalize_figure(fig, height=430)


def build_top_gap_lollipop(filtered_df: pd.DataFrame, top_n: int) -> go.Figure:
    plot_df = comparison_only(filtered_df).dropna(subset=["death_gap_per_million"])
    if plot_df.empty:
        return empty_figure("No death-gap values are available for these filters.")
    plot_df = plot_df.reindex(plot_df["death_gap_per_million"].abs().sort_values(ascending=False).index)
    plot_df = plot_df.head(top_n).sort_values("death_gap_per_million")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["death_gap_per_million"],
            y=plot_df["country"],
            mode="markers",
            marker={
                "size": 13,
                "color": plot_df["death_gap_per_million"],
                "colorscale": NEON_DIVERGING_SCALE,
                "cmid": 0,
                "line": {"color": "#f5f7ff", "width": 1},
            },
            customdata=np.stack(
                [
                    plot_df["continent"],
                    plot_df["total_deaths_per_million"],
                    plot_df["excess_mortality_cumulative_per_million"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{y}<br>Continent: %{customdata[0]}"
                "<br>Gap: %{x:,.1f} per million"
                "<br>Confirmed: %{customdata[1]:,.1f}"
                "<br>Excess: %{customdata[2]:,.1f}<extra></extra>"
            ),
        )
    )
    for _, row in plot_df.iterrows():
        fig.add_shape(
            type="line",
            x0=0,
            x1=row["death_gap_per_million"],
            y0=row["country"],
            y1=row["country"],
            line={"color": "rgba(214,222,255,0.28)", "width": 2},
        )
    fig.add_vline(x=0, line_dash="dash", line_color="#d6deff")
    fig.update_layout(
        title="Largest gaps between excess mortality and confirmed deaths",
        xaxis_title="Excess mortality minus confirmed deaths per million",
        yaxis_title="",
    )
    return finalize_figure(fig, height=max(400, top_n * 30 + 170))


def build_coverage_chart(snapshot: pd.DataFrame) -> go.Figure:
    if snapshot.empty:
        return empty_figure("No countries are available for coverage analysis.")
    coverage = (
        snapshot.groupby("continent")
        .agg(
            countries=("country", "nunique"),
            confirmed=("total_deaths_per_million", lambda s: s.notna().sum()),
            excess=("excess_mortality_cumulative_per_million", lambda s: s.notna().sum()),
            both=("has_comparison_data", "sum"),
        )
        .reset_index()
    )
    coverage_long = coverage.melt(
        id_vars=["continent", "countries"],
        value_vars=["confirmed", "excess", "both"],
        var_name="coverage_type",
        value_name="country_count",
    )
    coverage_long["coverage_type"] = coverage_long["coverage_type"].map(
        {
            "confirmed": "Confirmed deaths available",
            "excess": "Excess mortality available",
            "both": "Both metrics available",
        }
    )
    fig = px.bar(
        coverage_long,
        x="continent",
        y="country_count",
        color="coverage_type",
        barmode="group",
        labels={"continent": "", "country_count": "Country count"},
        color_discrete_sequence=["#275dff", "#ff2bd6", "#33ff99"],
    )
    fig.update_layout(title="Metric availability by continent")
    return finalize_figure(fig)


def render_metric_cards(snapshot: pd.DataFrame, filtered_df: pd.DataFrame) -> None:
    comp_df = comparison_only(filtered_df)
    total_countries = max(snapshot["country"].nunique(), 1)
    coverage_pct = 100 * comp_df["country"].nunique() / total_countries
    median_rank_shift = comp_df["abs_rank_shift"].median()
    median_gap = comp_df["death_gap_per_million"].median()
    median_ratio = comp_df["excess_to_confirmed_ratio"].replace([np.inf, -np.inf], np.nan).median()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Countries in filtered view", f"{filtered_df['country'].nunique():,}")
    col2.metric("Comparable countries", f"{comp_df['country'].nunique():,}", f"{coverage_pct:.1f}% of all")
    col3.metric("Median rank movement", "N/A" if pd.isna(median_rank_shift) else f"{median_rank_shift:.0f} places")
    col4.metric("Median excess / confirmed", "N/A" if pd.isna(median_ratio) else f"{median_ratio:.2f}x")

    if not comp_df.empty:
        biggest_shift = comp_df.loc[comp_df["abs_rank_shift"].idxmax()]
        st.caption(
            f"Most sensitive country in this view: {biggest_shift['country']} moves "
            f"{biggest_shift['rank_shift']:.0f} ranking places. Median death gap: "
            f"{median_gap:,.0f} per million."
        )


def render_sidebar(
    country_df: pd.DataFrame,
    snapshot_all: pd.DataFrame,
) -> tuple[str, tuple[pd.Timestamp, pd.Timestamp], list[str], float, list[str], bool, str, int, str, str, str]:
    with st.sidebar:
        st.title("Navigation")
        view = st.radio(
            "Choose a view",
            [
                "Overview",
                "Metric comparison",
                "Drivers & hypotheses",
                "Country drill-down",
                "Data quality",
            ],
        )

        st.divider()
        st.header("Global filters")
        min_date = country_df["date"].min().date()
        max_date = country_df["date"].max().date()
        date_range_input = st.date_input(
            "Analysis date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_range_input, tuple) and len(date_range_input) == 2:
            start_date, end_date = date_range_input
        else:
            start_date, end_date = min_date, max_date
        if start_date > end_date:
            start_date, end_date = end_date, start_date

        all_continents = sorted(snapshot_all["continent"].dropna().unique().tolist())
        selected_continents = st.multiselect(
            "Continents",
            options=all_continents,
            default=all_continents,
        )
        max_population_millions = float(snapshot_all["population"].fillna(0).max() / 1_000_000)
        min_population_millions = st.slider(
            "Minimum population (millions)",
            min_value=0.0,
            max_value=float(np.ceil(max_population_millions)),
            value=0.0,
            step=1.0,
        )
        selected_countries = st.multiselect(
            "Optional country focus",
            options=sorted(snapshot_all["country"].tolist()),
            default=[],
        )

        st.divider()
        st.header("Chart options")
        use_log_scale = st.checkbox("Use log scale in scatter", value=False)
        sort_mode = st.selectbox(
            "Rank-shift sorting",
            options=[
                "Largest absolute shifts",
                "Largest upward shifts",
                "Largest downward shifts",
            ],
        )
        top_n = st.slider("Countries in top-N charts", 5, 30, 15, 1)
        map_metric = st.selectbox(
            "Map metric",
            options=[
                "death_gap_per_million",
                "excess_mortality_cumulative_per_million",
                "total_deaths_per_million",
                "rank_shift",
            ],
            format_func=lambda metric: METRIC_LABELS.get(metric, metric),
        )
        driver = st.selectbox(
            "Hypothesis driver",
            options=[
                "gdp_per_capita",
                "median_age",
                "human_development_index",
                "hospital_beds_per_thousand",
                "people_fully_vaccinated_per_hundred",
                "stringency_index",
            ],
            format_func=lambda metric: METRIC_LABELS.get(metric, metric),
        )
        outcome = st.selectbox(
            "Hypothesis outcome",
            options=[
                "excess_to_confirmed_ratio",
                "death_gap_per_million",
                "excess_mortality_cumulative_per_million",
                "total_deaths_per_million",
            ],
            format_func=lambda metric: METRIC_LABELS.get(metric, metric),
        )

        st.caption("Source: Our World in Data COVID-19 dataset included in this project.")

    return (
        view,
        (pd.Timestamp(start_date), pd.Timestamp(end_date)),
        selected_continents,
        min_population_millions,
        selected_countries,
        use_log_scale,
        sort_mode,
        top_n,
        map_metric,
        driver,
        outcome,
    )


def render_header(data_path: Path, date_range: tuple[pd.Timestamp, pd.Timestamp]) -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(0,229,255,0.18), transparent 22%),
                radial-gradient(circle at top right, rgba(255,43,214,0.18), transparent 26%),
                linear-gradient(180deg, #050711 0%, #0a0d20 48%, #10142f 100%);
            color: #f5f7ff;
        }
        .stApp,
        .stApp p,
        .stApp li,
        .stApp label,
        .stApp .stMarkdown,
        .stApp .stText,
        .stApp .stCaption,
        .stApp .st-emotion-cache-10trblm,
        .stApp .st-emotion-cache-16idsys,
        .stApp .st-emotion-cache-ue6h4q,
        .stApp .st-emotion-cache-1kyxreq {
            color: #f5f7ff;
        }
        .block-container { padding-top: 1.6rem; padding-bottom: 2.2rem; }
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"] {
            background: #050711 !important;
            color: #f5f7ff !important;
        }
        header[data-testid="stHeader"]::before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 0;
            height: 3px;
            background: linear-gradient(90deg, #ff2bd6, #ff4d4d, #ff9f1c, #ffe95c, #33ff99, #00e5ff, #275dff, #8b2cff);
        }
        section[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(5,7,17,0.98), rgba(16,20,47,0.98)),
                linear-gradient(135deg, rgba(255,43,214,0.20), rgba(0,229,255,0.16));
            border-right: 1px solid rgba(0,229,255,0.30);
        }
        section[data-testid="stSidebar"]::before {
            content: "";
            display: block;
            height: 5px;
            background: linear-gradient(90deg, #ff2bd6, #ff4d4d, #ff9f1c, #ffe95c, #33ff99, #00e5ff, #275dff, #8b2cff);
        }
        section[data-testid="stSidebar"] * {
            color: #eef2ff;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 8px;
            padding: 0.18rem 0.25rem;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(255,43,214,0.24), rgba(0,229,255,0.18));
            border: 1px solid rgba(255,233,92,0.28);
        }
        h1, h2, h3, .stSubheader, .stHeader {
            color: #f7f4ff;
        }
        [data-testid="stCaptionContainer"] p,
        .stCaption,
        .stApp .stMarkdown small {
            color: #c3cbef !important;
        }
        label[data-testid="stWidgetLabel"],
        div[data-testid="stWidgetLabel"] p,
        div.row-widget.stRadio > label,
        div.row-widget.stSelectbox label,
        div.row-widget.stMultiSelect label,
        div.row-widget.stSlider label,
        div.row-widget.stCheckbox label,
        div.row-widget.stDateInput label {
            color: #eef2ff !important;
            font-weight: 600;
        }
        .hero {
            background:
                linear-gradient(90deg, rgba(255,43,214,0.20), rgba(255,159,28,0.14), rgba(51,255,153,0.12), rgba(0,229,255,0.18)),
                linear-gradient(135deg, rgba(8,11,27,0.98) 0%, rgba(16,20,47,0.98) 100%);
            border: 1px solid rgba(0,229,255,0.24);
            border-radius: 8px;
            box-shadow: 0 22px 48px rgba(0,0,0,0.34);
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }
        .eyebrow {
            color: #ffe95c;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .hero h1 {
            color: #f7f4ff;
            text-shadow: 0 0 24px rgba(0,229,255,0.22);
            font-size: 2.25rem;
            margin: 0;
            line-height: 1.08;
        }
        .hero p { color: #c3cbef; font-size: 1.02rem; max-width: 920px; margin: 0.55rem 0 0; }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(16,20,47,0.94), rgba(5,7,17,0.92));
            border: 1px solid rgba(0,229,255,0.22);
            border-radius: 8px;
            padding: 0.7rem 0.8rem;
            box-shadow: inset 0 0 0 1px rgba(255,43,214,0.08);
        }
        div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"], div[data-testid="stMetricDelta"] {
            color: #f5f7ff;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stDateInputField"] {
            background: rgba(17,21,43,0.86);
            border-color: rgba(143,155,255,0.18);
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input,
        div[data-testid="stDateInputField"] input,
        div[data-baseweb="tag"] span {
            color: #f5f7ff !important;
        }
        div[data-baseweb="tag"] {
            background: rgba(0,229,255,0.12) !important;
            border: 1px solid rgba(0,229,255,0.30) !important;
        }
        [data-testid="stExpander"] {
            background: rgba(16,20,47,0.72);
            border: 1px solid rgba(255,43,214,0.16);
            border-radius: 8px;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #f5f7ff !important;
        }
        [data-testid="stAlertContainer"] {
            color: #f5f7ff;
        }
        .dark-table-wrap {
            width: 100%;
            max-height: 440px;
            overflow: auto;
            border: 1px solid rgba(0,229,255,0.24);
            border-radius: 8px;
            background: rgba(5,7,17,0.82);
            box-shadow: inset 0 0 0 1px rgba(255,43,214,0.08);
        }
        table.dark-table {
            width: 100%;
            border-collapse: collapse;
            color: #f5f7ff;
            font-size: 0.86rem;
        }
        table.dark-table thead th {
            position: sticky;
            top: 0;
            z-index: 1;
            background: linear-gradient(90deg, rgba(255,43,214,0.28), rgba(0,229,255,0.20));
            color: #ffffff;
            font-weight: 700;
            text-align: left;
            padding: 0.6rem 0.75rem;
            border-bottom: 1px solid rgba(255,233,92,0.30);
            white-space: nowrap;
        }
        table.dark-table tbody td {
            padding: 0.55rem 0.75rem;
            border-bottom: 1px solid rgba(195,203,239,0.12);
            color: #edf2ff;
            white-space: nowrap;
        }
        table.dark-table tbody tr:nth-child(even) {
            background: rgba(39,93,255,0.08);
        }
        table.dark-table tbody tr:hover {
            background: rgba(255,233,92,0.12);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">CS4379G Final Project - Megan Botha</div>
            <h1>COVID-19 Mortality Lenses</h1>
            <p>
                A multi-view dashboard comparing confirmed COVID-19 deaths with excess mortality.
                Use the sidebar to filter continents, population size, countries, and dates, then
                drill into ranking shifts, geographic patterns, possible explanatory factors, and
                data coverage limitations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Loaded `{data_path}`. Current analysis window: "
        f"{date_range[0].date()} to {date_range[1].date()}."
    )


def render_overview(
    snapshot: pd.DataFrame,
    filtered_df: pd.DataFrame,
    world_df: pd.DataFrame,
    date_range: tuple[pd.Timestamp, pd.Timestamp],
    map_metric: str,
    top_n: int,
) -> None:
    render_metric_cards(snapshot, filtered_df)
    st.plotly_chart(build_choropleth(filtered_df, map_metric, height=680), width="stretch")

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        st.plotly_chart(build_world_timeline(world_df, date_range), width="stretch")
    with col2:
        st.plotly_chart(build_top_gap_lollipop(filtered_df, top_n), width="stretch")
    with col3:
        st.plotly_chart(build_gap_histogram(filtered_df), width="stretch")


def render_metric_comparison(
    filtered_df: pd.DataFrame,
    use_log_scale: bool,
    sort_mode: str,
    top_n: int,
) -> None:
    st.subheader("Metric comparison")
    st.markdown(
        "Countries above the parity line have excess mortality higher than confirmed deaths. "
        "The rank-shift chart makes the same issue concrete as a country ordering problem."
    )
    st.plotly_chart(build_scatter_figure(filtered_df, use_log_scale), width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(build_rank_shift_figure(filtered_df, sort_mode, top_n), width="stretch")
    with col2:
        st.plotly_chart(build_continent_box(filtered_df, "death_gap_per_million"), width="stretch")


def render_hypotheses(
    filtered_df: pd.DataFrame,
    driver: str,
    outcome: str,
) -> None:
    st.subheader("Hypotheses and explanatory analysis")
    st.markdown(
        """
        The core working hypotheses
        are that reporting capacity, demographic structure, health-system strength, and vaccine
        coverage may help explain why confirmed-death counts and excess-mortality estimates diverge.
        """
    )
    col1, col2 = st.columns([1.05, 0.95])
    with col1:
        st.plotly_chart(build_driver_scatter(filtered_df, driver, outcome), width="stretch")
    with col2:
        st.plotly_chart(build_correlation_heatmap(filtered_df), width="stretch")

    comp_df = comparison_only(filtered_df)
    if comp_df.empty:
        st.info("No comparable countries remain after filtering, so hypothesis summaries are unavailable.")
        return

    high_gap = comp_df.sort_values("death_gap_per_million", ascending=False).head(5)
    low_gap = comp_df.sort_values("death_gap_per_million", ascending=True).head(5)
    st.markdown("**Countries to investigate next**")
    c1, c2 = st.columns(2)
    render_dark_table(
        high_gap[
            [
                "country",
                "continent",
                "death_gap_per_million",
                "excess_to_confirmed_ratio",
                "gdp_per_capita",
            ]
        ],
        c1,
    )
    render_dark_table(
        low_gap[
            [
                "country",
                "continent",
                "death_gap_per_million",
                "excess_to_confirmed_ratio",
                "gdp_per_capita",
            ]
        ],
        c2,
    )


def render_country_drilldown(
    country_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    date_range: tuple[pd.Timestamp, pd.Timestamp],
) -> None:
    st.subheader("Country drill-down")
    available_countries = sorted(filtered_df["country"].dropna().unique().tolist())
    if not available_countries:
        st.warning("No countries are available after the current filters.")
        return

    default_index = 0
    comp_df = comparison_only(filtered_df)
    if not comp_df.empty:
        default_country = comp_df.sort_values("abs_rank_shift", ascending=False).iloc[0]["country"]
        default_index = available_countries.index(default_country) if default_country in available_countries else 0
    country = st.selectbox("Select a country to inspect", available_countries, index=default_index)

    country_rows = filtered_df[filtered_df["country"].eq(country)]
    if country_rows.empty:
        st.warning("The selected country is not in the filtered snapshot.")
        return
    row = country_rows.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Population", compact_number(row.get("population"), 1))
    c2.metric(
        "Confirmed deaths /M",
        "N/A" if pd.isna(row.get("total_deaths_per_million")) else f"{row['total_deaths_per_million']:,.0f}",
    )
    c3.metric(
        "Excess mortality /M",
        "N/A"
        if pd.isna(row.get("excess_mortality_cumulative_per_million"))
        else f"{row['excess_mortality_cumulative_per_million']:,.0f}",
    )
    c4.metric(
        "Rank shift",
        "N/A" if pd.isna(row.get("rank_shift")) else f"{row['rank_shift']:,.0f}",
    )

    scoped_country_df = country_df[
        country_df["date"].between(date_range[0], date_range[1])
    ].copy()
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(build_country_mortality_timeline(scoped_country_df, country), width="stretch")
    with col2:
        st.plotly_chart(build_country_daily_timeline(scoped_country_df, country), width="stretch")

    st.markdown("**Country snapshot**")
    detail_cols = [
        "country",
        "continent",
        "latest_date",
        "population",
        "total_cases_per_million",
        "total_deaths_per_million",
        "excess_mortality_cumulative_per_million",
        "death_gap_per_million",
        "excess_to_confirmed_ratio",
        "confirmed_rank",
        "excess_rank",
        "rank_shift",
        "gdp_per_capita",
        "median_age",
        "life_expectancy",
        "human_development_index",
        "hospital_beds_per_thousand",
        "people_fully_vaccinated_per_hundred",
    ]
    render_dark_table(country_rows[detail_cols])


def render_data_quality(snapshot: pd.DataFrame, filtered_df: pd.DataFrame) -> None:
    st.subheader("Data quality and coverage")
    st.markdown(
        "The biggest analytical caveat is coverage: confirmed deaths are widespread in the dataset, "
        "but excess mortality is available for a much smaller set of countries. This view keeps that limitation visible."
    )
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(build_coverage_chart(snapshot), width="stretch")
    with col2:
        missing = filtered_df.copy()
        missing["missing_excess_mortality"] = missing[
            "excess_mortality_cumulative_per_million"
        ].isna()
        missing["missing_confirmed_deaths"] = missing["total_deaths_per_million"].isna()
        summary = pd.DataFrame(
            {
                "Status": [
                    "Countries in filtered view",
                    "Have confirmed deaths per million",
                    "Have excess mortality per million",
                    "Have both metrics",
                    "Missing excess mortality",
                ],
                "Count": [
                    filtered_df["country"].nunique(),
                    filtered_df["total_deaths_per_million"].notna().sum(),
                    filtered_df["excess_mortality_cumulative_per_million"].notna().sum(),
                    filtered_df["has_comparison_data"].sum(),
                    missing["missing_excess_mortality"].sum(),
                ],
            }
        )
        render_dark_table(summary)

    missing_table = filtered_df[
        filtered_df["total_deaths_per_million"].isna()
        | filtered_df["excess_mortality_cumulative_per_million"].isna()
    ][["country", "continent", "total_deaths_per_million", "excess_mortality_cumulative_per_million"]]
    with st.expander("Countries missing one of the comparison metrics"):
        if missing_table.empty:
            st.success("Every country in the filtered view has both comparison metrics.")
        else:
            render_dark_table(missing_table)

    with st.expander("Filtered comparison table"):
        table_df = comparison_only(filtered_df).sort_values("abs_rank_shift", ascending=False)
        render_dark_table(
            table_df[
                [
                    "country",
                    "continent",
                    "total_deaths_per_million",
                    "excess_mortality_cumulative_per_million",
                    "death_gap_per_million",
                    "excess_to_confirmed_ratio",
                    "confirmed_rank",
                    "excess_rank",
                    "rank_shift",
                    "population",
                    "gdp_per_capita",
                ]
            ],
        )


def main() -> None:
    data_path, country_df, world_df = load_base_data()
    snapshot_all = build_country_snapshot(country_df)

    (
        view,
        date_range,
        selected_continents,
        min_population_millions,
        selected_countries,
        use_log_scale,
        sort_mode,
        top_n,
        map_metric,
        driver,
        outcome,
    ) = render_sidebar(country_df, snapshot_all)

    render_header(data_path, date_range)

    if not selected_continents:
        st.warning("Select at least one continent to render the dashboard.")
        return

    scoped_country_df = country_df[country_df["date"].between(date_range[0], date_range[1])].copy()
    snapshot = build_country_snapshot(scoped_country_df)
    filtered_df = filter_snapshot(
        snapshot,
        selected_continents=selected_continents,
        min_population_millions=min_population_millions,
        selected_countries=selected_countries,
    )

    if filtered_df.empty:
        st.warning("The current filters returned no countries. Try broadening the selection.")
        return

    if view == "Overview":
        render_overview(snapshot, filtered_df, world_df, date_range, map_metric, top_n)
    elif view == "Metric comparison":
        render_metric_comparison(filtered_df, use_log_scale, sort_mode, top_n)
    elif view == "Drivers & hypotheses":
        render_hypotheses(filtered_df, driver, outcome)
    elif view == "Country drill-down":
        render_country_drilldown(country_df, filtered_df, date_range)
    else:
        render_data_quality(snapshot, filtered_df)


if __name__ == "__main__":
    main()
