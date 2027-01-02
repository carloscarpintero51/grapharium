"""Practical example of extremes_line_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Extremes line",
    "How a single running total moved over time, and where it peaked and bottomed out",
)
show_params(gph.extremes_line_chart)


@st.cache_data
def load_net_jobs() -> pd.DataFrame:
    # Net jobs created in the US since January 2006: cumulative sum of the monthly change in
    # nonfarm employment (given in thousands). It works like a balance: it drops with the 2008
    # crisis and recovers.
    e = data.us_employment()
    e["net_jobs"] = e["nonfarm_change"].cumsum() * 1000
    return e[["month", "net_jobs"]]


@st.cache_data
def load_rain_balance() -> pd.DataFrame:
    # Rain "balance" of Seattle in 2015: cumulative rain minus the daily average of the year. It
    # goes up in rainy spells and down in dry ones.
    w = data.seattle_weather()
    w["date"] = pd.to_datetime(w["date"])
    w = w[w["date"].dt.year == 2015].copy()
    w["rain_balance"] = (w["precipitation"] - w["precipitation"].mean()).cumsum()
    return w[["date", "rain_balance", "weather"]]


jobs = load_net_jobs()
rain = load_rain_balance()

st.subheader("Basic")
st.caption(
    "Net US jobs added since January 2006. The color follows the level of the line and "
    "the markers show its high and low."
)
with show_code():
    st.altair_chart(
        gph.extremes_line_chart(
            jobs, x="month", y="net_jobs", value_format=",.0f", axis_format="~s",
        )
    )

st.subheader("Biggest jumps")
st.caption(
    "max_labels adds the value of the points with the largest change from the previous "
    "one. The y axis starts at 0 and the whole palette is used."
)
with show_code():
    st.altair_chart(
        gph.extremes_line_chart(
            rain, x="date", y="rain_balance", value_format=",.1f", max_labels=4,
            auto_scale_y=False, color_floor=0, y_title="Rain balance (mm)",
            tooltip_fields=["weather"],
        )
    )

st.subheader("Custom colors")
st.caption(
    "palette changes the colors of the line, from its lowest to its highest level: a Vega "
    "scheme or a list of colors. max_color and min_color change the markers."
)
with show_code():
    st.altair_chart(
        gph.extremes_line_chart(
            jobs, x="month", y="net_jobs", value_format=",.0f", axis_format="~s",
            palette=["#f2b134", "#7b3fa0"], color_floor=0, max_color="#7b3fa0",
            min_color="#d98e04",
        )
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line at a fixed value, a band over a range of dates (`axis=\"x\"`; without it, of values) "
    "and a note. On the high, the low or a labeled jump, the note goes after their value."
)
with show_code():
    st.altair_chart(
        gph.extremes_line_chart(
            jobs, x="month", y="net_jobs", value_format=",.0f", axis_format="~s",
            ref_lines=[gph.RefLine(0, label="Start of 2006")],
            ref_bands=[gph.RefBand("2007-12-01", "2009-06-01", axis="x", label="Recession")],
            notes=[gph.Note("Jobs kept falling\nafter it ended", x="2010-02-01", y=-5442000)],
        )
    )

st.subheader("Zoom and pan")
st.caption("Scroll to zoom and drag to pan along the x axis; double-click to reset.")
with show_code():
    st.altair_chart(
        gph.extremes_line_chart(
            rain, x="date", y="rain_balance", value_format=",.1f", zoom=True, pan=True,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a point to send its date to Python; click it again to clear it. Dates come back as ISO text: pd.to_datetime "
    "turns them into datetimes to filter the data."
)
with show_code():
    event = st.altair_chart(
        gph.extremes_line_chart(
            jobs, x="month", y="net_jobs", value_format=",.0f", axis_format="~s",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = pd.to_datetime([point["month"] for point in event.selection["sel"]])
        st.dataframe(jobs[jobs["month"].isin(months)], hide_index=True)
