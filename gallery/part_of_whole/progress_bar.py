"""Practical example of progress_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from grapharium.core.theme import CATEGORICAL
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Progress bar",
    "How far one or more goals or KPIs have progressed, one row each",
)
show_params(gph.progress_bar_chart)

ICONS = {"sun": ":material/sunny:", "rain": ":material/rainy:",
         "fog": ":material/foggy:", "drizzle": ":material/grain:",
         "snow": ":material/ac_unit:"}


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Seattle: days of each weather type in 2015, their share of the year and the 2012-2014 record
    # (the year with the most days of that type) as the goal of each row
    df = data.seattle_weather()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    days = df.groupby(["weather", "year"]).size().unstack(fill_value=0)
    out = pd.DataFrame({
        "weather": days.index.str.capitalize(),
        "days_2015": days[2015],
        "share_2015": days[2015] / days[2015].sum(),
        "record": days[[2012, 2013, 2014]].max(axis=1),
        "icon": days.index.map(ICONS),
    })
    return out.sort_values("share_2015", ascending=False).reset_index(drop=True)


@st.cache_data
def load_rain() -> dict[str, float]:
    # Rain of 2015 up to November against the annual average of 2012-2014
    df = data.seattle_weather()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    yearly = df[df["year"] < 2015].groupby("year")["precipitation"].sum()
    rain_2015 = df[(df["year"] == 2015) & (df["date"] < "2015-12-01")]["precipitation"]
    return {"rain": float(rain_2015.sum()), "rain_avg": float(yearly.mean())}


weather = load_weather()
rain = load_rain()
sunny = weather[weather["weather"] == "Sun"]
rain_kpi = pd.DataFrame({"kpi": ["Rain vs yearly average"], "rain": [rain["rain"]],
                         "icon": [":material/water_drop:"]})

st.subheader("Basic")
st.caption("One indicator with an icon, its name and its progress.")
with show_code():
    with st.container(border=True):
        st.altair_chart(gph.progress_bar_chart(
            rain_kpi, x="kpi", y="rain", max_value=rain["rain_avg"], icon="icon",
            value_format=",.0f", y_title="Rain (mm)",
        ))

st.subheader("Segments")
st.caption("style='segments' draws ticks instead of a bar. Without name or value, "
           "it fits under a metric.")
with show_code():
    with st.container(border=True):
        st.metric("Sunny days in 2015", f"{sunny['share_2015'].iloc[0]:.0%}")
        st.altair_chart(gph.progress_bar_chart(
            sunny, x="weather", y="share_2015", style="segments",
            show_label=False, show_value=False,
        ))

st.subheader("Several KPIs")
st.caption("One row per indicator, each with a color from the categorical palette.")
with show_code():
    st.altair_chart(gph.progress_bar_chart(
        weather, x="weather", y="share_2015", icon="icon",
        title="Days by weather in 2015", y_title="Share of days",
    ))

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (all of them in the "
    "[Vega docs](https://vega.github.io/vega/docs/schemes/)), a list of colors, one per "
    "row in order, or a dict that gives each indicator its own color (the rest go gray)."
)
with show_code():
    st.altair_chart(gph.progress_bar_chart(
        weather, x="weather", y="share_2015", icon="icon",
        palette={"Sun": "#f4a261", "Rain": "#457b9d", "Fog": "#8d99ae",
                 "Drizzle": "#90bede", "Snow": "#a8dadc"},
    ))

st.subheader("Goal per row and one color")
st.caption("max_value can be a column: 2015 days against the 2012-2014 record. "
           "value_type='value' writes the value instead of the progress.")
with show_code():
    st.altair_chart(gph.progress_bar_chart(
        weather, x="weather", y="days_2015", max_value="record", style="segments",
        value_type="value", value_format=",.0f", color=CATEGORICAL[1],
        bar_size=20, segments=30, tooltip_fields=["share_2015"], y_title="Days",
    ))

st.subheader("Options")
st.caption("Over the goal the bar is full and below 0 empty, but the label shows the "
           "real value; no value shows '–'. rounded=False squares the ends.")
with show_code():
    edge = pd.DataFrame({"category": ["Over goal", "Below zero", "No value"],
                         "value": [1.15, -0.2, None]})
    st.altair_chart(gph.progress_bar_chart(edge, rounded=False, bar_size=16))

st.subheader("Selection")
with show_code():
    event = st.altair_chart(
        gph.progress_bar_chart(weather, x="weather", y="share_2015", icon="icon",
                               selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        types = [point["weather"] for point in event.selection["sel"]]
        st.dataframe(weather[weather["weather"].isin(types)], hide_index=True)
