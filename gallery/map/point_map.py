"""Practical example of point_map_chart."""

import json
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Point map",
    "One marker per place on a map: where things are, how they spread and where they "
    "cluster",
)
show_params(gph.point_map_chart)


@st.cache_data
def load_airports() -> pd.DataFrame:
    # The 3,376 US airports in vega-datasets, with their position
    return data.airports()


@st.cache_data
def load_traffic() -> pd.DataFrame:
    # Airports with scheduled flights (vega-datasets) and their size by the flights departing from
    # each one, from smallest to largest: the large ones are drawn on top
    flights = data.flights_airport().groupby("origin", as_index=False)["count"].sum()
    traffic = flights.merge(data.airports(), left_on="origin", right_on="iata")
    traffic["size"] = pd.cut(traffic["count"], [0, 1_000, 20_000, float("inf")],
                             labels=["Small", "Medium", "Large"]).astype(str)
    return traffic.sort_values("count")


@st.cache_data
def load_earthquakes() -> pd.DataFrame:
    # One week of USGS earthquakes (GeoJSON from vega-datasets): position and magnitude
    features = json.load(urlopen(data.earthquakes.url))["features"]
    return pd.DataFrame({
        "lon": [f["geometry"]["coordinates"][0] for f in features],
        "lat": [f["geometry"]["coordinates"][1] for f in features],
        "magnitude": [f["properties"]["mag"] for f in features],
        "place": [f["properties"]["place"] for f in features],
    })


@st.cache_data
def load_rich_countries() -> pd.DataFrame:
    # Countries with an income per person above $45,000 (Gapminder)
    countries = data.gapminder_health_income()
    return countries[countries["income"] > 45_000]


airports = load_airports()
traffic = load_traffic()
florida = airports[airports["state"] == "FL"]
quakes = load_earthquakes()
rich = load_rich_countries()

st.subheader("Basic: one point per coordinate")
st.caption(
    "Every airport in the US, placed by longitude and latitude on the map of the "
    "states (Alaska and Hawaii in insets). Hover a point to see its name."
)
with show_code():
    st.altair_chart(
        gph.point_map_chart(
            airports, "longitude", "latitude", label="name", geography="us_states",
            region_title="Airport", tooltip_fields=["city", "state"],
        )
    )

st.subheader("Groups: categorical palette and pins")
st.caption(
    "Airports with scheduled flights, colored by size (a text column in color= gives "
    "one color per group, in the order they appear in the data). The pin marker points "
    "at the airport with its tip. Click a group in the legend to highlight it."
)
with show_code():
    st.altair_chart(
        gph.point_map_chart(
            traffic, "longitude", "latitude", label="iata", color="size",
            geography="us_states", marker="pin", marker_size=60, color_title="Airport size",
            region_title="Airport", tooltip_fields=["name", "count"],
            legend_position="bottom",
        )
    )

st.subheader("A numeric color: custom palette")
st.caption(
    "Earthquakes of one week, colored by magnitude with the Vega scheme \"plasma\" (a "
    "name or a list of colors). See all the schemes in the "
    "[Vega docs](https://vega.github.io/vega/docs/schemes/)."
)
with show_code():
    st.altair_chart(
        gph.point_map_chart(
            quakes, label="place", color="magnitude", palette="plasma",
            color_scheme="sequential", value_format=".1f", color_title="Magnitude",
            region_title="Place",
        )
    )

st.subheader("One point per region")
st.caption(
    "Countries with an income per person above $45,000, joined to the map by name: "
    "each pin sits at the center of its country. continent= frames Europe."
)
with show_code():
    st.altair_chart(
        gph.point_map_chart(
            rich, region="country", color="income", continent="Europe", marker="pin",
            marker_size=100, value_format="$,.0f", legend_format="$.2s",
            color_title="Income per person", show_labels=True, height=500,
        )
    )

st.subheader("Hollow markers, framed to the data")
st.caption(
    "Florida airports as hollow triangles in a single theme color (no color column, no "
    "legend). extent=\"data\" frames the map around the points."
)
with show_code():
    st.altair_chart(
        gph.point_map_chart(
            florida, "longitude", "latitude", label="name", geography="us_states",
            extent="data", marker="triangle-up", marker_size=60, filled=False,
            region_title="Airport", height=500,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a point to select it (shift+click for several); the others fade. Click it "
    "again, or an empty spot away from the points, to clear it. The event returns the "
    "index of the row in the DataFrame."
)
with show_code():
    event = st.altair_chart(
        gph.point_map_chart(
            traffic, "longitude", "latitude", label="iata", color="size",
            geography="us_states", region_title="Airport", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        rows = [p["index"] for p in event.selection["sel"]]
        st.dataframe(traffic.loc[rows], hide_index=True)
