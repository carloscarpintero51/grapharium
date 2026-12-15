"""Practical example of connection_map_chart."""

import json
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Connection map",
    "Routes that link places in order: where each one goes, which places it connects "
    "and where they meet",
)
show_params(gph.connection_map_chart)

# Six long-distance Amtrak trains as GeoJSON: one LineString per train going through its main
# stations (approximate coordinates). A small GeoJSON: that of the London tube lines (almost 8,000
# vertices) made the page slow
CHICAGO, LOS_ANGELES = [-87.64, 41.88], [-118.24, 34.05]
SEATTLE, SACRAMENTO, NEW_ORLEANS = [-122.33, 47.60], [-121.49, 38.58], [-90.07, 29.95]
AMTRAK = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "properties": {"train": name},
         "geometry": {"type": "LineString", "coordinates": stations}}
        for name, stations in {
            "California Zephyr": [CHICAGO, [-95.94, 41.26], [-104.99, 39.74],
                                  [-111.89, 40.76], [-119.81, 39.53], SACRAMENTO,
                                  [-122.29, 37.84]],
            "Coast Starlight": [SEATTLE, [-122.68, 45.52], [-123.03, 44.94],
                                [-122.39, 40.59], SACRAMENTO, [-122.27, 37.80],
                                [-120.66, 35.28], [-119.70, 34.42], LOS_ANGELES],
            "Crescent": [[-74.01, 40.71], [-75.17, 39.95], [-77.04, 38.90],
                         [-80.84, 35.23], [-84.39, 33.75], [-86.80, 33.52],
                         NEW_ORLEANS],
            "Empire Builder": [CHICAGO, [-87.91, 43.04], [-93.09, 44.95],
                               [-96.79, 46.88], [-101.30, 48.23], [-109.68, 48.55],
                               [-114.34, 48.41], [-117.43, 47.66], SEATTLE],
            "Southwest Chief": [CHICAGO, [-94.58, 39.10], [-104.61, 38.25],
                                [-106.65, 35.08], [-111.65, 35.20], LOS_ANGELES],
            "Sunset Limited": [NEW_ORLEANS, [-95.37, 29.76], [-98.49, 29.42],
                               [-106.49, 31.76], [-110.97, 32.22], LOS_ANGELES],
        }.items()
    ],
}

# Two vans leave the depot (Westminster), visit their stops and come back
DELIVERY_ROUTES = {
    "Van A (west)": ["Westminster", "Kensington and Chelsea", "Hammersmith and Fulham",
                     "Ealing", "Brent", "Camden", "Westminster"],
    "Van B (east)": ["Westminster", "Tower Hamlets", "Newham", "Greenwich", "Lewisham",
                     "Southwark", "Westminster"],
}

# A trip around Europe: the countries in the order of the visit
GRAND_TOUR = ["Portugal", "Spain", "France", "Switzerland", "Italy", "Austria",
              "Czechia", "Germany", "Netherlands", "United Kingdom"]


@st.cache_data
def load_route() -> pd.DataFrame:
    # A route through nine US airports (vega-datasets), in order: one row per stop
    airports = data.airports().set_index("iata")
    stops = ["SEA", "SFO", "LAX", "LAS", "DEN", "DFW", "ORD", "JFK", "ATL"]
    return airports.loc[stops, ["name", "city", "latitude", "longitude"]].reset_index()


@st.cache_data
def load_london() -> dict:
    # London boroughs (TopoJSON from vega-datasets): the base map
    return json.load(urlopen(data.london_boroughs.url))


@st.cache_data
def load_delivery() -> pd.DataFrame:
    # One row per stop, with the center of the borough (vega-datasets) as its position
    centroids = data.london_centroids().set_index("name")
    rows = []
    for van, stops in DELIVERY_ROUTES.items():
        for seq, stop in enumerate(stops, start=1):
            rows.append({"van": van, "seq": seq, "stop": stop,
                         "lon": centroids.at[stop, "cx"], "lat": centroids.at[stop, "cy"]})
    return pd.DataFrame(rows)


@st.cache_data
def load_hub() -> pd.DataFrame:
    # The 20 destinations with the most flights from Atlanta: one connection per row, with the
    # position of each airport
    airports = data.airports()[["iata", "city", "latitude", "longitude"]]
    flights = data.flights_airport().query("origin == 'ATL'").nlargest(20, "count")
    flights = flights.merge(airports.add_prefix("origin_"), left_on="origin",
                            right_on="origin_iata")
    return flights.merge(airports.add_prefix("dest_"), left_on="destination",
                         right_on="dest_iata")


route = load_route()
london = load_london()
trains = gph.geo_lines(AMTRAK)  # one vertex per row: train, path, order, lon, lat
delivery = load_delivery()
tour = pd.DataFrame({"stage": range(1, len(GRAND_TOUR) + 1), "country": GRAND_TOUR})
hub = load_hub()

st.subheader("Basic")
st.caption(
    "One row per stop, in the order of the rows: the route goes from airport to airport "
    "with straight legs, and each stop carries its code (stop=, show_labels=True)."
)
with show_code():
    st.altair_chart(
        gph.connection_map_chart(
            route, "longitude", "latitude", stop="iata", geography="us_states",
            stop_title="Airport", tooltip_fields=["city"], show_labels=True,
        )
    )

st.subheader("Lines from a GeoJSON / TopoJSON")
st.caption(
    "Six Amtrak long-distance trains, written as a GeoJSON with one LineString per "
    "train: gph.geo_lines turns it into one row per vertex. path= is each line and "
    "series= colors it by train; click a train in the legend to highlight it."
)
with show_code():
    st.altair_chart(
        gph.connection_map_chart(
            trains, path="path", series="train", geography="us_states",
            path_title="", series_title="Train", show_points=False, line_width=2.5,
        )
    )

st.subheader("Several routes, stops in order")
st.caption(
    "Two vans leave the depot in Westminster and come back: one row per stop, path= "
    "groups them by van and order= sets the order of the visit. The stops where both "
    "routes pass come first in the labels."
)
with show_code():
    st.altair_chart(
        gph.connection_map_chart(
            delivery, path="van", order="seq", stop="stop", series="van",
            geography=london, projection="mercator", series_title="Van",
            show_labels=True, point_size=50, legend_position="bottom", height=500,
        )
    )

st.subheader("Joined by region name, smooth line")
st.caption(
    "Without coordinates, region= places each stop at the center of its country. "
    "interpolate=\"catmull-rom\" draws a smooth curve through every stop."
)
with show_code():
    st.altair_chart(
        gph.connection_map_chart(
            tour, region="country", order="stage", continent="Europe",
            interpolate="catmull-rom", stop_title="Country", tooltip_fields=["stage"],
            show_labels=True, height=450,
        )
    )

st.subheader("One connection per row")
st.caption(
    "source= and target= draw one straight leg per row: the 20 busiest routes out of "
    "Atlanta, by the longitude and latitude of each airport. The 8 labels go to the "
    "places with the most connections."
)
with show_code():
    st.altair_chart(
        gph.connection_map_chart(
            hub, source="origin", target="destination", source_lon="origin_longitude",
            source_lat="origin_latitude", target_lon="dest_longitude",
            target_lat="dest_latitude", geography="us_states", source_title="From",
            target_title="To", tooltip_fields=["count", "dest_city"], show_labels=True,
            max_labels=8,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a route to select it (shift+click for several); the others fade. Click an "
    "empty spot of the map, away from the routes, to clear it. The event returns its "
    "path value as written in the DataFrame."
)
with show_code():
    event = st.altair_chart(
        gph.connection_map_chart(
            delivery, path="van", order="seq", stop="stop", series="van",
            geography=london, projection="mercator", show_legend=False,
            selection_name="sel", height=450,
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        picked = pd.DataFrame(event.selection["sel"])
        st.dataframe(delivery.merge(picked, on="van"), hide_index=True)
