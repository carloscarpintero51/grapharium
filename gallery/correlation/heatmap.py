"""Practical example of heatmap_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Heatmap",
    "A matrix of values shown as colors: where the values are high and low at a glance",
)
show_params(gph.heatmap_chart)

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Two-hour blocks: "12 AM", "2 AM"... "10 PM"
HOURS = [f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}" for h in range(0, 24, 2)]


@st.cache_data
def load_seattle() -> pd.DataFrame:
    # Daily weather in Seattle 2012-2015, with the month and the day of the month
    weather = data.seattle_weather()
    weather["month"] = weather["date"].dt.strftime("%b")
    weather["day"] = weather["date"].dt.day
    return weather


@st.cache_data
def load_correlations() -> tuple[pd.DataFrame, list[str]]:
    # Correlation between the numeric columns of data.cars(), in long format
    numeric = data.cars().select_dtypes("number")
    corr = numeric.corr().rename_axis("variable").reset_index()
    long = gph.to_long(corr, "variable", series_name="other", value_name="correlation")
    return long, numeric.columns.tolist()


@st.cache_data
def load_movies() -> pd.DataFrame:
    # Rating of 3,201 movies on IMDB and on Rotten Tomatoes
    return data.movies()


@st.cache_data
def load_nyc_temps() -> pd.DataFrame:
    # Average, maximum and minimum temperature of each month in New York (2012-2015)
    nyc = data.weather().query("location == 'New York'").copy()
    nyc["month"] = nyc["date"].dt.strftime("%b")
    nyc["Avg (°C)"] = (nyc["temp_max"] + nyc["temp_min"]) / 2
    nyc = nyc.rename(columns={"temp_max": "Max (°C)", "temp_min": "Min (°C)"})
    monthly = nyc.groupby("month", sort=False)[["Avg (°C)", "Max (°C)", "Min (°C)"]].mean()
    return gph.to_long(monthly.reset_index(), "month", series_name="stat", value_name="temp")


@st.cache_data
def load_commits() -> pd.DataFrame:
    # Commits per hour of a GitHub repository (January-May 2015)
    commits = data.github()
    commits["time"] = pd.to_datetime(commits["time"])
    commits["weekday"] = commits["time"].dt.strftime("%a")
    hour = commits["time"].dt.hour // 2 * 2
    commits["hours"] = [HOURS[h // 2] for h in hour]
    return commits


@st.cache_data
def load_calendar() -> pd.DataFrame:
    # Commits of each day of March 2015 (0 on days without commits), with their position in the
    # calendar: column = day of the week, row = week of the month
    commits = load_commits()
    daily = commits.groupby(commits["time"].dt.normalize())["count"].sum()
    month = pd.date_range("2015-03-01", "2015-03-31")
    cal = pd.DataFrame({"date": month, "commits": daily.reindex(month, fill_value=0).values})
    cal["weekday"] = cal["date"].dt.strftime("%a")
    cal["day"] = cal["date"].dt.day
    cal["week"] = (cal["day"] - 1 + month[0].weekday()) // 7
    cal["date"] = cal["date"].dt.strftime("%a, %b %d")
    return cal


@st.cache_data
def load_contributions() -> tuple[pd.DataFrame, list[str]]:
    # Commits of each day (January-May 2015) laid out like GitHub's contribution calendar: one
    # column per week, one row per day of the week
    commits = load_commits()
    daily = commits.groupby(commits["time"].dt.normalize())["count"].sum()
    days = pd.date_range("2015-01-01", "2015-05-31")
    contrib = pd.DataFrame({"date": days, "commits": daily.reindex(days, fill_value=0)})
    monday = contrib["date"] - pd.to_timedelta(contrib["date"].dt.day_of_week, unit="D")
    contrib["week"] = monday.dt.strftime("%d %b")
    contrib["weekday"] = contrib["date"].dt.strftime("%a")
    contrib["date"] = contrib["date"].dt.strftime("%a, %b %d")
    return contrib, list(dict.fromkeys(contrib["week"]))


seattle = load_seattle()
correlations, variables = load_correlations()
movies = load_movies()
nyc_temps = load_nyc_temps()
commits = load_commits()
calendar = load_calendar()
contributions, weeks = load_contributions()

# Lower triangle of the matrix: each pair only once, without the diagonal
position = {name: i for i, name in enumerate(variables)}
lower = correlations[
    correlations["variable"].map(position) > correlations["other"].map(position)
]

st.subheader("Basic")
st.caption(
    "The highest daily max temperature in Seattle (2012-2015) for each day of the year. "
    "The daily rows are aggregated per cell with the max."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            seattle, x="day", y="month", value="temp_max", aggregate="max",
            value_format=",.1f", color_title="Max temp (°C)", height=250,
        )
    )

st.subheader("Legend position")
st.caption(
    "The color legend below, as a horizontal gradient: the cells take the full width."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            seattle, x="day", y="month", value="temp_max", aggregate="max",
            value_format=",.1f", color_title="Max temp (°C)", height=300,
            legend_position="bottom",
        )
    )

st.subheader("Correlation matrix")
st.caption(
    "Correlation between the numeric columns of the cars dataset. Values cross 0, so "
    "the palette is diverging; the color scale is fixed from -1 to 1."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            correlations, x="other", y="variable", value="correlation",
            color_domain=(-1, 1), show_labels=True, value_format=".2f",
            color_title="Correlation", x_label_angle=-30, width=560, height=460,
        ),
        width="content",
    )

st.subheader("Lower triangle")
st.caption(
    "Each pair only once: the upper half and the diagonal are filtered out in pandas "
    "before calling the chart."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            lower, x="other", y="variable", value="correlation",
            x_order=variables[:-1], y_order=variables[1:], color_domain=(-1, 1),
            show_labels=True, value_format=".2f", color_title="Correlation",
            cell_padding=0.08, corner_radius=4, x_label_angle=-30, width=520,
            height=400,
        ),
        width="content",
    )

st.subheader("2D histogram")
st.caption(
    "Two numeric columns grouped into bins: each cell counts the movies with that IMDB "
    "and Rotten Tomatoes rating. Empty cells have no movies."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            movies, x="IMDB Rating", y="Rotten Tomatoes Rating", value=None,
            x_bins=40, y_bins=20, cell_padding=0, value_format=",.0f",
            x_title="IMDB rating", y_title="Rotten Tomatoes rating", height=450,
        )
    )

st.subheader("Circles and a diverging palette")
st.caption(
    "Monthly temperatures in New York (2012-2015) with the Vega scheme \"blueorange\": "
    "below 0 °C in blue, above in orange. The month axis sits on top, like a table "
    "header."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            nyc_temps, x="month", y="stat", value="temp", shape="circle",
            show_labels=True, label_format=",.0f", value_format=",.1f",
            color_title="Temperature (°C)", x_axis_position="top", cell_padding=0.025,
            height=200,
        )
    )

st.subheader("Activity by weekday and hour")
st.caption(
    "Commits to a GitHub repository by weekday and two-hour block. The order of both "
    "axes is given with x_order and y_order."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            commits, x="weekday", y="hours", value="count", aggregate="sum",
            x_order=DAYS, y_order=HOURS, corner_radius=4, cell_padding=0.15,
            x_axis_position="top", value_format=",.0f", color_title="Commits",
            width=440, height=520,
        ),
        width="content",
    )

st.subheader("Calendar")
st.caption(
    "Commits per day in March 2015: one row per week, the day of the month written in "
    "each cell and the y axis hidden."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            calendar, x="weekday", y="week", value="commits", x_order=DAYS,
            label="day", show_labels=True, show_y_axis=False, corner_radius=6,
            cell_padding=0.12, x_axis_position="top", value_format=",.0f",
            color_title="Commits", tooltip_fields=["date"], width=400, height=300,
        ),
        width="content",
    )

st.subheader("Calendar with circles")
st.caption("The same month as a compact dot calendar, without labels.")
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            calendar, x="weekday", y="week", value="commits", x_order=DAYS,
            shape="circle", show_y_axis=False, cell_padding=0.12,
            x_axis_position="top", value_format=",.0f", color_title="Commits",
            tooltip_fields=["date"], width=300, height=250,
        ),
        width="content",
    )

st.subheader("Square cells")
st.caption(
    "A contributions calendar: one column per week and one row per weekday. With many "
    "more columns than rows the cells would come out stretched, so square_cells sizes "
    "them with the side that fits both axes; the grid keeps the cells together and is "
    "centered in the space left over."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            contributions, x="week", y="weekday", value="commits", x_order=weeks,
            y_order=DAYS, square_cells=True, corner_radius=3, cell_padding=0.15,
            x_axis_position="top", value_format=",.0f", color_title="Commits",
            tooltip_fields=["date"], height=230,
        )
    )

st.subheader("Custom palette: a Vega scheme")
st.caption(
    "Any Vega color scheme by name instead of the theme palette, e.g. to match a "
    "dashboard. Unlike the theme palette, it looks the same in light and dark mode. "
    "See all the schemes in the [Vega docs](https://vega.github.io/vega/docs/schemes/)."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            calendar, x="weekday", y="week", value="commits", x_order=DAYS,
            label="day", show_labels=True, show_y_axis=False, corner_radius=6,
            cell_padding=0.12, x_axis_position="top", value_format=",.0f",
            color_title="Commits", tooltip_fields=["date"], palette="blues",
            width=400, height=300,
        ),
        width="content",
    )

st.subheader("Custom palette: your own colors")
st.caption(
    "A list of colors from low to high; for a diverging scale the middle color sits at "
    "color_midpoint. The cell text still switches between light and dark."
)
with show_code():
    st.altair_chart(
        gph.heatmap_chart(
            correlations, x="other", y="variable", value="correlation",
            color_domain=(-1, 1), palette=["#1B7837", "#F7F7F7", "#762A83"],
            show_labels=True, value_format=".2f", color_title="Correlation",
            x_label_angle=-30, width=560, height=460,
        ),
        width="content",
    )

st.subheader("Selection")
st.caption(
    "Click a cell to select it (shift+click for several); the others fade. The event "
    "returns the x and y of each cell."
)
with show_code():
    event = st.altair_chart(
        gph.heatmap_chart(
            commits, x="weekday", y="hours", value="count", aggregate="sum",
            x_order=DAYS, y_order=HOURS, corner_radius=4, cell_padding=0.15,
            value_format=",.0f", color_title="Commits", selection_name="sel",
            palette="bluegreen", height=480, square_cells=True
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        cells = pd.DataFrame(event.selection["sel"])
        st.dataframe(commits.merge(cells, on=["weekday", "hours"]), hide_index=True)
