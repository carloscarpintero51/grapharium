"""Practical example of gauge_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Gauge", "How far a value is from a goal or a limit, as a half ring")
show_params(gph.gauge_chart)


@st.cache_data
def load_kpis() -> dict[str, float]:
    # Seattle: rain of 2015 up to November against the annual average of 2012-2014 (a limit: going
    # over is bad) and sunny days of 2015 against the best year (a goal)
    df = data.seattle_weather()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    yearly_rain = df[df["year"] < 2015].groupby("year")["precipitation"].sum()
    sunny = df[df["weather"] == "sun"].groupby("year").size()
    return {
        "rain": float(df.loc[df["date"] < "2015-12-01", "precipitation"]
                      .where(df["year"] == 2015).sum()),
        "rain_avg": float(yearly_rain.mean()),
        "sunny": float(sunny[2015]),
        "sunny_best": float(sunny[sunny.index < 2015].max()),
    }


kpis = load_kpis()

st.subheader("Basic")
st.caption("Render with width='content' so the chart keeps its size.")
with show_code():
    st.altair_chart(
        gph.gauge_chart(kpis["rain"], kpis["rain_avg"], value_format=",.0f",
                        y_title="Rain Jan-Nov 2015 (mm)"),
        width="content",
    )

st.subheader("Traffic light")
st.caption("The bar takes the color of the zone the value falls in. "
           "By default low is green (a limit); higher_is_better flips it (a goal). "
           "Move the sliders to see the color change at each threshold.")
# Options: from 0 to a bit more than the maximum, plus the actual value (default)
rain_options = sorted({round(kpis["rain_avg"] * p / 100) for p in range(0, 131, 5)}
                      | {round(kpis["rain"])})
sunny_options = sorted(set(range(0, round(kpis["sunny_best"]) + 31, 10))
                       | {round(kpis["sunny"])})
slider1, slider2 = st.columns(2)
rain_value = slider1.select_slider(
    "Rain Jan-Nov 2015 (mm)", options=rain_options, value=round(kpis["rain"]),
    format_func=lambda v: f"{v:,} mm ({v / kpis['rain_avg']:.0%} of average)",
)
sunny_value = slider2.select_slider(
    "Sunny days 2015", options=sunny_options, value=round(kpis["sunny"]),
    format_func=lambda v: f"{v} days",
)
with show_code():
    col1, col2 = st.columns(2)
    col1.altair_chart(
        gph.gauge_chart(rain_value, kpis["rain_avg"], value_format=",.0f",
                        thresholds=(kpis["rain_avg"] * 0.6, kpis["rain_avg"] * 0.85),
                        y_title="Rain Jan-Nov 2015 (mm)"),
        width="content",
    )
    col2.altair_chart(
        gph.gauge_chart(sunny_value, kpis["sunny_best"], value_format=",.0f",
                        thresholds=(120, 160), higher_is_better=True,
                        y_title="Sunny days 2015"),
        width="content",
    )

st.subheader("Zones")
st.caption("The whole track is painted by zone and a needle marks the value.")
with show_code():
    st.altair_chart(
        gph.gauge_chart(kpis["rain"], kpis["rain_avg"], value_format=",.0f",
                        style="zones", thresholds=(kpis["rain_avg"] * 0.6,
                                                   kpis["rain_avg"] * 0.85),
                        show_label=False, show_marker_label=True, thickness=0.2,
                        y_title="Rain Jan-Nov 2015 (mm)"),
        width="content",
    )

st.subheader("KPI cards")
st.caption("Next to st.metric in a horizontal container, with an icon in the center.")
with show_code():
    col1, col2 = st.columns(2)

    with col1.container(horizontal=True, horizontal_alignment="center",
                        vertical_alignment="center", border=True):
        st.altair_chart(
            gph.gauge_chart(kpis["rain"], kpis["rain_avg"], value_format=",.0f",
                            label_type="icon", icon=":material/rainy:", width=140,
                            y_title="Rain Jan-Nov 2015 (mm)"),
            width="content",
        )
        st.metric("Rain Jan-Nov 2015", f"{kpis['rain']:,.0f} mm", width="content")

    with col2.container(horizontal=True, horizontal_alignment="center",
                        vertical_alignment="center", border=True):
        st.altair_chart(
            gph.gauge_chart(kpis["sunny"], kpis["sunny_best"], value_format=",.0f",
                            label_type="icon", icon=":material/sunny:", width=140,
                            thresholds=(120, 160), higher_is_better=True,
                            y_title="Sunny days 2015"),
            width="content",
        )
        st.metric("Sunny days", f"{kpis['sunny']:,.0f}", width="content")

st.subheader("Options")
st.caption("Over the max the arc is full but the label shows the real value; "
           "no value shows '–'.")
with show_code():
    cols = st.columns(4)
    cols[0].altair_chart(gph.gauge_chart(1.15, value_format=".0%", width=150),
                         width="content")
    cols[1].altair_chart(gph.gauge_chart(0.4, value_format=".0%", width=150,
                                         thickness=0.3, rounded=False, show_marker=False),
                         width="content")
    cols[2].altair_chart(
        gph.gauge_chart(0.7, value_format=".0%", width=150, style="zones",
                        thresholds=(0.25, 0.5, 0.75),
                        zone_colors=["#C6D1E1", "#93A8E8", "#5074EF", "#2E4BB5"]),
        width="content",
    )
    cols[3].altair_chart(gph.gauge_chart(None, 1200, value_format="$,.0f", width=150),
                         width="content")
