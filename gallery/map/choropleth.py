"""Practical example of choropleth_chart."""

import json
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Choropleth map",
    "Regions colored by a value: how a measure changes across countries, states or "
    "any territory",
)
show_params(gph.choropleth_chart)


@st.cache_data
def load_countries() -> pd.DataFrame:
    # Life expectancy (years) and income per person (dollars) of 187 countries (Gapminder), with
    # the difference from the world average
    countries = data.gapminder_health_income()
    countries["vs_mean"] = countries["health"] - countries["health"].mean()
    return countries


@st.cache_data
def load_states() -> pd.DataFrame:
    # Population, engineers per inhabitant and hurricanes of each US state (without Puerto Rico,
    # which isn't in the map)
    states = data.population_engineers_hurricanes()
    return states[states["state"] != "Puerto Rico"]


@st.cache_data
def load_counties() -> tuple[dict, pd.DataFrame]:
    # TopoJSON of the US counties (vega-datasets) and their unemployment rate in 2009. Only the
    # counties with a shape in the map (some Virginia cities don't have one)
    topology = json.load(urlopen(data.us_10m.url))
    ids = {g["id"] for g in topology["objects"]["counties"]["geometries"] if g["type"]}
    unemployment = data.unemployment()
    return topology, unemployment[unemployment["id"].isin(ids)]


countries = load_countries()
africa = countries[countries["region"] == "sub_saharan_africa"]
states = load_states()
us_topology, unemployment = load_counties()

st.subheader("Basic: every country")
st.caption(
    "Life expectancy in 187 countries, joined to the world map by name. Countries "
    "without data stay gray."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            countries, region="country", value="health", value_format=".1f",
            color_title="Life expectancy (years)", region_title="Country",
        )
    )

st.subheader("A continent")
st.caption(
    "Income per person in Europe, with the value written in the 25 largest countries. "
    "continent= draws only that continent and frames it: overseas territories and the "
    "east of Russia fall outside the frame."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            countries, region="country", value="income", continent="Europe",
            value_format="$,.0f", color_title="Income per person", legend_format="$.2s",
            show_labels=True, label_format="$.2s", max_labels=25, height=500,
        )
    )

st.subheader("A country: US states")
st.caption(
    "Population of each US state. With geography=\"us_states\" the default projection "
    "places Alaska and Hawaii in insets below the rest."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            states, region="state", value="population", geography="us_states",
            value_format=",.0f", legend_format=".2s", color_title="Population",
            region_title="State",
        )
    )

st.subheader("Color classes")
st.caption(
    "Engineers per inhabitant in classes of equal width: one color per class and a "
    "legend with one swatch each, easier to read than a gradient when what matters is "
    "the band each state falls in."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            states, region="state", value="engineers", geography="us_states",
            color_bins=5, value_format=".2%", legend_format=".2%",
            color_title="Engineers", legend_position="right", show_labels=True,
            label_format=".1%", max_labels=35,
        )
    )

st.subheader("Diverging palette")
st.caption(
    "Life expectancy above and below the world average: values on both sides of 0, so "
    "the palette is diverging and the neutral color sits at the average."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            countries, region="country", value="vs_mean", value_format="+.1f",
            color_title="Years vs world mean", legend_format="+.0f",
        )
    )

st.subheader("Only the regions with data")
st.caption(
    "Sub-Saharan Africa only. With show_missing=False the countries without data are "
    "not drawn and the map frames the ones that remain."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            africa, region="country", value="health", show_missing=False,
            value_format=".1f", color_title="Life expectancy (years)",
            show_labels=True, label_format=".0f", max_labels=30, height=500,
        )
    )

st.subheader("Custom frame and projection")
st.caption(
    "Life expectancy in Southeast Asia with a frame of your own "
    "(west, south, east, north) and the Mercator projection of web maps. What falls "
    "outside the frame is cut at its edge."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            countries, region="country", value="health", extent=(92, -11, 141, 24),
            projection="mercator", value_format=".1f",
            color_title="Life expectancy (years)", show_labels=True,
            label_format=".0f", max_labels=10, height=450,
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme by name (here \"oranges\") or a list of colors from low to "
    "high. Unlike the theme palette, it looks the same in light and dark mode. See all "
    "the schemes in the [Vega docs](https://vega.github.io/vega/docs/schemes/)."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            states, region="state", value="hurricanes", geography="us_states",
            palette="oranges", color_breaks=[0, 1, 10, 25, 50, 125],
            value_format=",.0f", legend_format=",.0f", color_title="Hurricanes",
            legend_position="right",
        )
    )

st.subheader("Your own map: TopoJSON")
st.caption(
    "Any map in GeoJSON or TopoJSON (a dict, a file or a GeoDataFrame). Here the "
    "counties of a TopoJSON from vega-datasets, joined by their \"id\" (FIPS code) to "
    "the 2009 unemployment rate."
)
with show_code():
    st.altair_chart(
        gph.choropleth_chart(
            unemployment, region="id", value="rate", geography=us_topology,
            topojson_object="counties", feature_key="id", projection="albersUsa",
            border_width=0.1, color_bins=6, value_format=".1%", legend_format=".0%",
            color_title="Unemployment", region_title="County (FIPS)",
        )
    )

st.subheader("Selection")
st.caption(
    "Click a country to select it (shift+click for several); the others fade. The "
    "event returns the country as written in the DataFrame."
)
with show_code():
    event = st.altair_chart(
        gph.choropleth_chart(
            countries, region="country", value="health", value_format=".1f",
            color_title="Life expectancy (years)", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        picked = pd.DataFrame(event.selection["sel"])
        st.dataframe(countries.merge(picked, on="country"), hide_index=True)
