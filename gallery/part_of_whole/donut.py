"""Practical example of donut_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Donut", "How a total splits between a few categories")
show_params(gph.donut_chart)


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Days of each weather type in Seattle (2015): integer values
    df = data.seattle_weather()
    df = df[pd.to_datetime(df["date"]).dt.year == 2015]
    days = df.groupby("weather", as_index=False).size().rename(columns={"size": "days"})
    return days.sort_values("days", ascending=False)


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Total barley yield (bushels/acre) by site in 1932: decimal values
    df = data.barley()
    df = df[df["year"] == 1932].astype({"site": str})
    return df.groupby("site", as_index=False)["yield"].sum()


@st.cache_data
def load_population() -> pd.DataFrame:
    # Population of the 63 gapminder countries in 2005: many categories
    df = data.gapminder()
    df = df[df["year"] == 2005].sort_values("pop", ascending=False)
    return df[["country", "pop"]]


weather = load_weather()

st.subheader("Basic")
with show_code():
    st.altair_chart(
        gph.donut_chart(
            weather, x="weather", y="days", value_format=",.0f", y_title="Days",
            center_value=int(weather["days"].sum()), center_label="Days",
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (here \"set2\"; all of them in the [Vega docs](https://vega.github.io/vega/docs/schemes/)), "
    "or a list of colors, one per slice in order."
)
with show_code():
    st.altair_chart(
        gph.donut_chart(
            weather, x="weather", y="days", value_format=",.0f", y_title="Days",
            palette="set2",
        )
    )

st.subheader("Decimal values, no legend")
st.caption("The center can show any measure, not only the total: here the average per site.")
barley = load_barley()
with show_code():
    st.altair_chart(
        gph.donut_chart(
            barley, x="site", y="yield", value_format=",.1f", y_title="Yield",
            center_value=barley["yield"].mean(), center_format=",.1f",
            center_label="Avg per site", show_legend=False, height=260,
        )
    )

st.subheader("Many categories")
st.caption("max_slices keeps the 6 largest countries and adds the rest as 'Other'.")
population = load_population()
with show_code():
    st.altair_chart(
        gph.donut_chart(
            population, x="country", y="pop", value_format=",.0f", y_title="Population",
            x_title="Country", max_slices=7, other_label="Other countries",
            center_value=population["pop"].sum(), center_format=".2s",
            center_label="People", thickness=0.25, gap=6,
        )
    )

st.subheader("Legend position")
st.caption(
    "The legend below the ring, centered: good for narrow columns, where it wraps into "
    "several rows."
)
with show_code():
    st.altair_chart(
        gph.donut_chart(
            weather, x="weather", y="days", value_format=",.0f", y_title="Days",
            legend_position="bottom",
        )
    )

st.subheader("Square ends")
st.caption("rounded=False draws straight slice ends, for a more formal look.")
with show_code():
    st.altair_chart(
        gph.donut_chart(
            weather, x="weather", y="days", value_format=",.0f", y_title="Days",
            center_value=int(weather["days"].sum()), center_label="Days",
            rounded=False,
        )
    )

st.subheader("Selection")
st.caption("Click a slice to select it; click the legend to highlight a weather type.")
with show_code():
    event = st.altair_chart(
        gph.donut_chart(
            weather, x="weather", y="days", value_format=",.0f", selection_name="sel",
            center_value=int(weather["days"].sum()), center_label="Days",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        types = [point["weather"] for point in event.selection["sel"]]
        st.dataframe(weather[weather["weather"].isin(types)], hide_index=True)
