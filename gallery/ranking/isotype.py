"""Practical example of isotype_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Isotype",
    "How much of each thing, as rows of repeated icons where each icon is a fixed amount",
)
show_params(gph.isotype_chart)


@st.cache_data
def load_weather() -> pd.DataFrame:
    weather = data.seattle_weather()
    weather["year"] = pd.to_datetime(weather["date"]).dt.year.astype(str)
    return weather


@st.cache_data
def load_population() -> pd.DataFrame:
    # US population by sex in three censuses
    population = data.population()
    population = population[population["year"].isin([1900, 1950, 2000])]
    population = population.groupby(["year", "sex"], as_index=False)["people"].sum()
    population["year"] = population["year"].astype(str)
    population["sex"] = population["sex"].map({1: "Men", 2: "Women"})
    return population


weather = load_weather()
# Days of each weather type in Seattle in 2015
days = (weather[weather["year"] == "2015"]
        .groupby("weather", sort=False, as_index=False).size())
WEATHER_ICONS = {
    "sun": "sunny", "rain": "rainy", "fog": "foggy", "drizzle": "rainy_light",
    "snow": "weather_snowy",
}

st.subheader("Basic")
st.caption("Days of each weather type in Seattle, 2015. With no `unit`, each icon is a "
           "round amount (here 10 days) so the longest row has at most 20 icons.")
with show_code():
    st.altair_chart(
        gph.isotype_chart(
            days, x="weather", y="size", icons=WEATHER_ICONS, value_format=",.0f",
            y_title="Days", height=300,
        )
    )

st.subheader("Series")
st.caption("US population by sex in three censuses: one block per year and one row per "
           "series, as in the classic Isotype charts. Each icon is 10 million people.")
population = load_population()
with show_code():
    st.altair_chart(
        gph.isotype_chart(
            population, x="year", y="people", series="sex",
            icons={"Men": "man", "Women": "woman"}, unit=10_000_000,
            value_format=".3s", y_title="People",
        )
    )

st.subheader("Part of a whole")
st.caption("Share of sunny days in Seattle per year: each icon is 10% of the days, "
           "and the faded icons complete the 100%.")
sunny = (weather.assign(sunny=weather["weather"] == "sun")
         .groupby("year", as_index=False)["sunny"].mean())
with show_code():
    st.altair_chart(
        gph.isotype_chart(
            sunny, x="year", y="sunny", icons="sunny", unit=0.1, max_value=1,
            show_track=True, value_format=".0%", y_title="Sunny days", height=260,
        )
    )

st.subheader("Palette and spacing")
st.caption("Cars per origin with a Vega color scheme and icons closer together (`gap`). "
           "Each icon is 10 cars, rounded up so no origin is left without one.")
cars = data.cars().groupby("Origin", as_index=False).size()
with show_code():
    st.altair_chart(
        gph.isotype_chart(
            cars, x="Origin", y="size", icons="directions_car", unit=10, rounding="ceil",
            palette="dark2", gap=0, value_format=",.0f", y_title="Cars", height=240,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a row to select it; click the legend to highlight a series. The event returns "
    "the year and the sex of each row."
)
with show_code():
    event = st.altair_chart(
        gph.isotype_chart(
            population, x="year", y="people", series="sex",
            icons={"Men": "man", "Women": "woman"}, unit=10_000_000,
            value_format=".3s", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        chosen = pd.DataFrame(event.selection["sel"])
        st.dataframe(population.merge(chosen, on=["year", "sex"]), hide_index=True)
