"""Practical example of kpi_donut_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header
from grapharium.core.theme import NEUTRAL

page_header(
    "KPI donut",
    "How far a single indicator is from its goal, next to a metric",
)
show_params(gph.kpi_donut_chart)


@st.cache_data
def load_kpis() -> dict[str, float]:
    # Seattle weather KPIs in 2015: proportion of sunny days, and rain of 2015 against 2014 (it can
    # go over 100%)
    df = data.seattle_weather()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    weather_2015 = df[df["year"] == 2015]
    rain = df.groupby("year")["precipitation"].sum()
    return {
        "sunny": float((weather_2015["weather"] == "sun").mean()),
        "rain_vs_2014": float(rain[2015] / rain[2014]),
    }


kpis = load_kpis()

st.subheader("Basic")
st.caption("Render with width='content' so the chart keeps its size.")
with show_code():
    st.altair_chart(gph.kpi_donut_chart(kpis["sunny"], y_title="Sunny days"), width="content")

st.subheader("KPI cards")
st.caption("Next to st.metric in a horizontal container; value or icon in the center.")
with show_code():
    col1, col2 = st.columns(2)

    with col1.container(horizontal=True, horizontal_alignment="center",
                        vertical_alignment="center", border=True):
        st.altair_chart(
            gph.kpi_donut_chart(
                kpis["sunny"], label_type="icon", icon=":material/sunny:",
                y_title="Sunny days",
            ),
            width="content",
        )
        st.metric("Sunny days", f"{kpis['sunny']:.0%}", width="content")

    with col2.container(horizontal=True, horizontal_alignment="center",
                        vertical_alignment="center", border=True):
        st.altair_chart(
            gph.kpi_donut_chart(kpis["rain_vs_2014"], y_title="Rain vs 2014"),
            width="content",
        )
        st.metric("Rain vs 2014", f"{kpis['rain_vs_2014']:.0%}", width="content")

st.subheader("Options")
st.caption("Over 100% the ring is full but the label shows the real value; no value shows '–'.")
with show_code():
    cols = st.columns(4)
    cols[0].altair_chart(gph.kpi_donut_chart(1.15, value_format=".1%"), width="content")
    cols[1].altair_chart(gph.kpi_donut_chart(0.4, thickness=0.12, rounded=False),
                         width="content")
    cols[2].altair_chart(gph.kpi_donut_chart(0.6, color=NEUTRAL), width="content")
    cols[3].altair_chart(gph.kpi_donut_chart(None), width="content")
