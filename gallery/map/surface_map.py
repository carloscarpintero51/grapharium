"""Practical example of surface_map_chart."""

import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Surface map",
    "A value measured at scattered points, interpolated across the territory as "
    "bands of color: how prices, rain or temperature change between the points",
)
show_params(gph.surface_map_chart)


@st.cache_data
def load_rain() -> pd.DataFrame:
    # Annual rain (mm) on a 1° world grid (vega-datasets): one point per cell
    grid = json.load(urlopen(data.annual_precip.url))
    values = np.array(grid["values"], dtype=float).reshape(grid["height"], grid["width"])
    lon, lat = np.meshgrid(-179.5 + np.arange(grid["width"]),
                           89.5 - np.arange(grid["height"]))
    return pd.DataFrame({"lon": lon.ravel(), "lat": lat.ravel(), "rain": values.ravel()})


@st.cache_data
def load_states() -> dict:
    # TopoJSON of the US states (vega-datasets), without Alaska, Hawaii or Puerto Rico (FIPS ids 2,
    # 15 and 72)
    topology = json.load(urlopen(data.us_10m.url))
    states = topology["objects"]["states"]
    geometries = [g for g in states["geometries"] if g["id"] not in (2, 15, 72)]
    return {**topology, "objects": {"states": {**states, "geometries": geometries}}}


world_rain = load_rain()
africa = world_rain[world_rain["lon"].between(-20, 52)
                    & world_rain["lat"].between(-36, 38)]
rain = world_rain[world_rain["lon"].between(-125, -66)
                  & world_rain["lat"].between(24, 50)]  # 48 contiguous states
stations = rain.sample(150, random_state=4)
us_states = load_states()

st.subheader("Basic: rain across Africa")
st.caption(
    "Annual rain measured on a 1° grid, interpolated and clipped to the land of the "
    "built-in world map, from the Sahara to the rainforest of the Congo. A gentle "
    "power with the 30 nearest points smooths out the noise of the grid; "
    "color_domain splits 0-3,000 mm into classes (wetter places take the last one)."
)
with show_code():
    st.altair_chart(
        gph.surface_map_chart(
            africa, value="rain", geography="world", extent=(-20, -36, 52, 38),
            power=1.5, neighbors=30, color_domain=(0, 3000), color_bins=6,
            value_format=",.0f", color_title="Rain (mm/year)", height=550,
        )
    )

st.subheader("Classes of your own and a palette")
st.caption(
    "Annual rain across the US states, with class limits of your own "
    "(color_breaks) and a Vega color scheme. Values below the first limit fall in the "
    "first class and values above the last one, in the last."
)
with show_code():
    st.altair_chart(
        gph.surface_map_chart(
            rain, value="rain", geography="us_states",
            color_breaks=[0, 250, 500, 750, 1000, 1250, 1500, 2000, 3000],
            palette="blues", value_format=",.0f", legend_format=",.0f",
            color_title="Rain (mm/year)", height=450,
        )
    )

st.subheader("From a few stations: power")
st.caption(
    "150 stations only, drawn on top (show_points). A high power (here 5, as the "
    "\"distance coefficient\" in QGIS) makes each station rule its surroundings; "
    "the default 2 gives a smoother surface."
)
with show_code():
    st.altair_chart(
        gph.surface_map_chart(
            stations, value="rain", geography="us_states", power=5,
            show_points=True, color_bins=6, palette="spectral",
            value_format=",.0f", color_title="Rain (mm/year)", height=450,
        )
    )

st.subheader("Your own map: TopoJSON")
st.caption(
    "Any map in GeoJSON or TopoJSON (a dict, a file or a GeoDataFrame): districts of "
    "a city, provinces of a country... The surface is clipped to its outline and "
    "framed on it. Here the states of a TopoJSON from vega-datasets."
)
with show_code():
    st.altair_chart(
        gph.surface_map_chart(
            rain, value="rain", geography=us_states, projection="albersUsa",
            color_bins=10, palette="viridis", reverse_palette=True,
            value_format=",.0f", color_title="Rain (mm/year)", height=450,
        )
    )

st.subheader("No basemap, many points")
st.caption(
    "Without geography the surface fills the rectangle of the points. With "
    "thousands of points, neighbors= uses only the nearest ones to each cell: much "
    "faster, and the surface follows what is local."
)
with show_code():
    st.altair_chart(
        gph.surface_map_chart(
            data.windvectors(), "longitude", "latitude", "speed", neighbors=16,
            color_bins=12, value_format=".1f", color_title="Wind (m/s)",
            legend_position="bottom", height=450,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a band to select it (shift+click for several); the others fade. The event "
    "returns the limits of its class."
)
with show_code():
    event = st.altair_chart(
        gph.surface_map_chart(
            africa, value="rain", geography="world", extent=(-20, -36, 52, 38),
            power=1.5, neighbors=30, color_domain=(0, 3000), color_bins=6,
            value_format=",.0f", color_title="Rain (mm/year)", height=550,
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
