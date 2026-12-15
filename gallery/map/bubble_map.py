"""Practical example of bubble_map_chart."""

import json
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Bubble map",
    "Circles sized by a value on a map: where a quantity concentrates, one bubble per "
    "place or per region",
)
show_params(gph.bubble_map_chart)


@st.cache_data
def load_countries() -> pd.DataFrame:
    # Population (millions), life expectancy and income of 187 countries (Gapminder), with the
    # difference in life expectancy from the world average
    countries = data.gapminder_health_income()
    countries["population_m"] = countries["population"] / 1e6
    countries["vs_mean"] = countries["health"] - countries["health"].mean()
    countries["world_region"] = countries["region"].map(WORLD_REGIONS)
    return countries


# Readable names of Gapminder's world regions (for the legend)
WORLD_REGIONS = {
    "america": "America", "east_asia_pacific": "East Asia & Pacific",
    "europe_central_asia": "Europe & Central Asia",
    "middle_east_north_africa": "Middle East & North Africa",
    "south_asia": "South Asia", "sub_saharan_africa": "Sub-Saharan Africa",
}


@st.cache_data
def load_airports() -> pd.DataFrame:
    # Flights departing from each US airport (vega-datasets), with its position
    flights = data.flights_airport().groupby("origin", as_index=False)["count"].sum()
    airports = data.airports()
    return flights.merge(airports, left_on="origin", right_on="iata")


@st.cache_data
def load_earthquakes() -> pd.DataFrame:
    # One week of USGS earthquakes (GeoJSON from vega-datasets): position and magnitude
    features = json.load(urlopen(data.earthquakes.url))["features"]
    quakes = pd.DataFrame({
        "lon": [f["geometry"]["coordinates"][0] for f in features],
        "lat": [f["geometry"]["coordinates"][1] for f in features],
        "magnitude": [f["properties"]["mag"] for f in features],
        "place": [f["properties"]["place"] for f in features],
    })
    return quakes[quakes["magnitude"] >= 2.5]


countries = load_countries()
airports = load_airports()
florida = airports[airports["state"] == "FL"]
quakes = load_earthquakes()

st.subheader("Basic: one bubble per country")
st.caption(
    "Population of 187 countries, joined to the world map by name: each bubble sits at "
    "the center of its country. The color repeats the value, so size and color share "
    "one legend."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            countries, "population_m", region="country", value_format=",.1f",
            size_title="Population (M)", region_title="Country",
        )
    )

st.subheader("One bubble per coordinate")
st.caption(
    "Flights leaving each US airport, placed by longitude and latitude, with the "
    "10 busiest airports labeled on top of their bubble."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            airports, "count", lon="longitude", lat="latitude", label="iata",
            geography="us_states", value_format=",.0f", size_title="Flights",
            region_title="Airport", tooltip_fields=["name", "city"],
            show_labels=True, max_labels=10, legend_position="bottom",
        )
    )

st.subheader("A continent")
st.caption(
    "Population in Europe: continent= draws only that continent and frames it; the "
    "15 biggest countries carry their name."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            countries, "population_m", region="country", continent="Europe",
            value_format=",.1f", size_title="Population (M)", show_labels=True,
            max_labels=15, height=500,
        )
    )

st.subheader("A second variable in color: diverging palette")
st.caption(
    "Size is population and color is life expectancy above or below the world "
    "average, so the palette is diverging with the neutral color at 0."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            countries, "population_m", region="country", color="vs_mean",
            color_scheme="diverging", value_format=",.1f", color_format="+.1f",
            size_title="Population (M)", color_title="Years vs world mean",
            region_title="Country",
        )
    )

st.subheader("Groups: categorical palette")
st.caption(
    "Population colored by world region: a text column in color= gives one color per "
    "group, in the order they appear in the data. Click a region in the legend to "
    "highlight it (shift+click for several)."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            countries, "population_m", region="country", color="world_region",
            value_format=",.1f", size_title="Population (M)", color_title="World region",
            region_title="Country",
        )
    )

st.subheader("Custom palette")
st.caption(
    "Earthquakes of magnitude 2.5 or more in one week, colored with the Vega scheme "
    "\"plasma\" (a name or a list of colors). Smaller bubbles keep the dense areas "
    "readable. See all the schemes in the "
    "[Vega docs](https://vega.github.io/vega/docs/schemes/)."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            quakes, "magnitude", label="place", palette="plasma",
            color_scheme="sequential", size_range=(4, 400), value_format=".1f",
            size_title="Magnitude", region_title="Place",
        )
    )

st.subheader("A globe you can turn")
st.caption(
    "The same earthquakes on an orthographic projection, over the sphere and a "
    "graticule. center= picks the point facing the reader and rotation_sliders= adds "
    "two sliders to turn the globe; only the bubbles on the visible side are drawn."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            quakes, "magnitude", label="place", projection="orthographic",
            show_sphere=True, show_graticule=True, center=(-120, 30),
            rotation_sliders=True, color_scheme="sequential", size_range=(4, 400),
            value_format=".1f", size_title="Magnitude", region_title="Place",
            height=500,
        )
    )

st.subheader("One color, framed to the data")
st.caption(
    "Florida airports with a single theme color and no legend. extent=\"data\" frames "
    "the map around the bubbles."
)
with show_code():
    st.altair_chart(
        gph.bubble_map_chart(
            florida, "count", lon="longitude", lat="latitude", label="iata",
            geography="us_states", extent="data", color_scheme="single",
            show_legend=False, value_format=",.0f", size_title="Flights",
            show_labels=True, max_labels=8, height=500,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a bubble to select it (shift+click for several); the others fade. Click it "
    "again, or an empty spot away from the bubbles, to clear it. The event returns "
    "the country as written in the DataFrame."
)
with show_code():
    event = st.altair_chart(
        gph.bubble_map_chart(
            countries, "population_m", region="country", value_format=",.1f",
            size_title="Population (M)", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        picked = pd.DataFrame(event.selection["sel"])
        st.dataframe(countries.merge(picked, on="country"), hide_index=True)
