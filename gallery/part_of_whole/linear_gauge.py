"""Practical example of linear_gauge_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Linear gauge",
    "How far a value is from a goal or a limit, as a bar with its scale",
)
show_params(gph.linear_gauge_chart)


@st.cache_data
def load_rain() -> dict[str, float]:
    # Seattle: rain of 2015 up to November against the annual average of 2012-2014 (a limit: going
    # over is bad)
    df = data.seattle_weather()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    yearly = df[df["year"] < 2015].groupby("year")["precipitation"].sum()
    rain_2015 = df[(df["year"] == 2015) & (df["date"] < "2015-12-01")]["precipitation"]
    return {"rain": float(rain_2015.sum()), "rain_avg": float(yearly.mean())}


@st.cache_data
def load_mpg() -> dict[str, float]:
    # Average fuel economy (miles per gallon) of the cars of each origin, within the range of all
    # the cars; quartiles 1 and 3 act as limits (higher is better)
    cars = data.cars().dropna(subset=["Miles_per_Gallon"])
    mpg = cars["Miles_per_Gallon"].astype(float)
    return {
        "by_origin": mpg.groupby(cars["Origin"]).mean().to_dict(),
        "min": float(mpg.min()), "max": float(mpg.max()),
        "q1": float(mpg.quantile(0.25)), "q3": float(mpg.quantile(0.75)),
    }


rain = load_rain()
mpg = load_mpg()

st.subheader("Basic")
with show_code():
    st.altair_chart(gph.linear_gauge_chart(
        rain["rain"], rain["rain_avg"], value_format=",.0f",
        y_title="Rain Jan-Nov 2015 (mm)",
    ))

st.subheader("Traffic light")
st.caption("The bar takes the color of the zone the value falls in. "
           "By default low is green (a limit); higher_is_better flips it (a goal). "
           "Move the slider to see the color change at 60% and 85% of the average.")
# Options: from 0 to 130% of the average in steps of 5%, plus the actual value (default)
rain_options = sorted({round(rain["rain_avg"] * p / 100) for p in range(0, 131, 5)}
                      | {round(rain["rain"])})
rain_value = st.select_slider(
    "Rain Jan-Nov 2015 (mm)", options=rain_options, value=round(rain["rain"]),
    format_func=lambda v: f"{v:,} mm ({v / rain['rain_avg']:.0%} of average)",
)
with show_code():
    st.altair_chart(gph.linear_gauge_chart(
        rain_value, rain["rain_avg"], value_format=",.0f",
        thresholds=(rain["rain_avg"] * 0.6, rain["rain_avg"] * 0.85),
        y_title="Rain Jan-Nov 2015 (mm)",
    ))

st.subheader("Zones")
st.caption("The whole track is painted by zone and a needle marks the value. "
           "The scale does not need to start at 0.")
with show_code():
    st.altair_chart(gph.linear_gauge_chart(
        mpg["by_origin"]["USA"], mpg["max"], min_value=mpg["min"], value_format=",.1f",
        style="zones", thresholds=(mpg["q1"], mpg["q3"]), higher_is_better=True,
        y_title="Average miles per gallon (USA)",
    ))

st.subheader("One per KPI")
st.caption("Same scale and zones, one gauge per origin.")
with show_code():
    for origin, value in mpg["by_origin"].items():
        st.altair_chart(gph.linear_gauge_chart(
            value, mpg["max"], min_value=mpg["min"], value_format=",.1f",
            style="zones", thresholds=(mpg["q1"], mpg["q3"]), higher_is_better=True,
            title=origin, show_value_axis=origin == "USA", bar_size=12,
        ))

st.subheader("Options")
st.caption("Over the max the bar is full but the label shows the real value; "
           "no value shows only the track.")
with show_code():
    st.altair_chart(gph.linear_gauge_chart(1.15, value_format=".0%", axis_format=".0%"))
    st.altair_chart(gph.linear_gauge_chart(0.4, value_format=".0%", rounded=False,
                                           show_value_axis=False, bar_size=24))
    st.altair_chart(gph.linear_gauge_chart(
        0.7, value_format=".0%", axis_format=".0%", style="zones",
        thresholds=(0.25, 0.5, 0.75),
        zone_colors=["#C6D1E1", "#93A8E8", "#5074EF", "#2E4BB5"],
    ))
    st.altair_chart(gph.linear_gauge_chart(None, 1200, axis_format="$,.0f",
                                           style="zones", thresholds=(800, 1000)))
