"""Practical example of target_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Target bar",
    "How far each category got toward its limit or goal, and which ones went past it",
)
show_params(gph.target_bar_chart)


@st.cache_data
def load() -> pd.DataFrame:
    # Daily weather in Seattle, 2012-2015
    weather = data.seattle_weather()
    weather["date"] = pd.to_datetime(weather["date"])
    weather["month"] = weather["date"].dt.strftime("%b")
    weather["year"] = weather["date"].dt.year
    weather["sunny"] = weather["weather"] == "sun"
    return weather


def vs_normal(weather: pd.DataFrame, column: str) -> pd.DataFrame:
    """Monthly total of 2015 against the monthly average of 2012-2014 (the "normal")."""
    monthly = weather.groupby(["month", "year"], sort=False)[column].sum().unstack("year")
    return pd.DataFrame({
        "month": monthly.index,
        "value": monthly[2015].to_numpy(),
        "normal": monthly[[2012, 2013, 2014]].mean(axis=1).round(1).to_numpy(),
    })


weather = load()
rain = vs_normal(weather, "precipitation")  # limit: going over is bad
sun = vs_normal(weather, "sunny")  # goal: reaching it is good

st.subheader("Basic")
st.caption(
    "Rain in Seattle in 2015 against the 2012-2014 average of each month. "
    "Going over the average is flagged in red."
)
with show_code():
    st.altair_chart(
        gph.target_bar_chart(rain, x="month", target="normal", value_format=",.0f",
                             y_title="Precipitation (mm)", height=450)
    )

st.subheader("Goal: going over is good")
st.caption(
    "Sunny days in 2015 against the usual number for each month: "
    "months that reached it turn green."
)
with show_code():
    st.altair_chart(
        gph.target_bar_chart(sun, x="month", target="normal", over_target="good",
                             value_format=",.0f", y_title="Sunny days", height=450)
    )

st.subheader("Target style")
st.caption(
    "The target can be drawn as the faded bar, as the line at its end, or both "
    "(default). Left: bar only. Right: line only."
)
left, right = st.columns(2)
with left, show_code():
    st.altair_chart(
        gph.target_bar_chart(rain, x="month", target="normal", value_format=",.0f",
                             target_style="bar", label_parts=("percent",), height=450)
    )
with right, show_code():
    st.altair_chart(
        gph.target_bar_chart(rain, x="month", target="normal", value_format=",.0f",
                             target_style="line", label_parts=("percent",), height=450)
    )

st.subheader("Gap between bars")
st.caption(
    "Less room between months (`category_gap`): both bars get thicker and keep their "
    "proportion."
)
with show_code():
    st.altair_chart(
        gph.target_bar_chart(rain, x="month", target="normal", value_format=",.0f",
                             y_title="Precipitation (mm)", height=450, category_gap=0.1)
    )

st.subheader("Labels only")
st.caption(
    "Value axis and gridlines hidden, like a budget dashboard: the labels already give "
    "every value. Sorted by progress before charting."
)
rain_sorted = rain.assign(progress=rain["value"] / rain["normal"])
rain_sorted = rain_sorted.sort_values("progress", ascending=False)
with show_code():
    st.altair_chart(
        gph.target_bar_chart(rain_sorted, x="month", target="normal", value_format=",.0f",
                             status_labels=("Drier than usual", "Wetter than usual"),
                             show_value_axis=False, show_grid=False, height=450)
    )

st.subheader("Vertical")
st.caption("Same goal chart with vertical bars; labels stack as value/target over the percent.")
with show_code():
    st.altair_chart(
        gph.target_bar_chart(sun, x="month", target="normal", over_target="good",
                             value_format=",.0f", orientation="vertical")
    )

st.subheader("Percent only")
st.caption("Shorter labels with just the share of the goal reached.")
with show_code():
    st.altair_chart(
        gph.target_bar_chart(sun, x="month", target="normal", over_target="good",
                             value_format=",.0f", label_parts=("percent",), height=450)
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line at a fixed value, a band over the summer (`axis=\"x\"`; without it, over a range of "
    "values) and two notes. Their rings stay on the value and their texts go past the goal and the "
    "label."
)
with show_code():
    st.altair_chart(
        gph.target_bar_chart(
            sun, x="month", target="normal", over_target="good", value_format=",.0f",
            orientation="vertical", y_title="Sunny days", height=520,
            ref_lines=[gph.RefLine(15, label="Half the month")],
            ref_bands=[gph.RefBand("Jun", "Aug", axis="x", label="Summer")],
            notes=[gph.Note("Sunniest\nmonth", x="Jul", y=25),
                   gph.Note("Furthest\nfrom goal", x="Jan", y=2)],
        )
    )

st.subheader("Selection")
st.caption("Click a bar to select its month; click the legend to highlight a status.")
with show_code():
    event = st.altair_chart(
        gph.target_bar_chart(rain, x="month", target="normal", value_format=",.0f",
                             selection_name="sel", height=450),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = [point["month"] for point in event.selection["sel"]]
        st.dataframe(rain[rain["month"].isin(months)], hide_index=True)
