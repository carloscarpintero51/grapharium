"""Practical example of sankey_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Sankey",
    "Where each part of a total comes from and where it goes, step by step",
)
show_params(gph.sankey_chart)


@st.cache_data
def load_flights() -> pd.DataFrame:
    # Flights between the 8 airports with the most departures (one row per origin-destination pair)
    flights = data.flights_airport()
    busiest = flights.groupby("origin")["count"].sum().nlargest(8).index
    flights = flights[flights["origin"].isin(busiest) & flights["destination"].isin(busiest)]
    return flights.rename(columns={"count": "flights"})


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # One row per penguin; those of unknown sex are dropped
    penguins = data.penguins()
    return penguins[penguins["Sex"].isin(["MALE", "FEMALE"])]


@st.cache_data
def load_movies() -> pd.DataFrame:
    # Worldwide gross by genre and rating (one row per movie)
    movies = data.movies()
    return movies.rename(columns={"Major Genre": "Genre", "MPAA Rating": "Rating"})


flights = load_flights()

st.subheader("Basic")
st.caption(
    "Flights between the 8 busiest airports: each airport appears as an origin (left) and "
    "as a destination (right), with the same color. Hover a flow or an airport."
)
with show_code():
    st.altair_chart(
        gph.sankey_chart(
            flights, steps=["origin", "destination"], value="flights",
            value_format=",.0f", height=500,
        )
    )

st.subheader("Several steps")
st.caption(
    "Each penguin's path from its island to its species and sex (value=None counts rows)."
)
penguins = load_penguins()
with show_code():
    st.altair_chart(
        gph.sankey_chart(
            penguins, steps=["Island", "Species", "Sex"], value=None,
            value_format=",.0f", value_title="Penguins",
        )
    )

st.subheader("Grouping and colors")
st.caption(
    "Worldwide gross by genre and rating: the 6 largest genres (the rest as Other), "
    "sorted by value and colored by rating."
)
movies = load_movies()
with show_code():
    st.altair_chart(
        gph.sankey_chart(
            movies, steps=["Genre", "Rating"], value="Worldwide Gross", max_nodes=6,
            node_order="value", link_color="target", value_format="$.3s",
        )
    )

st.subheader("Selection")
st.caption(
    "Click a flow to select it (use selection_target=\"node\" to select nodes instead). "
    "The event returns the step columns and the categories at both ends."
)
with show_code():
    event = st.altair_chart(
        gph.sankey_chart(
            penguins, steps=["Island", "Species", "Sex"], value=None,
            value_format=",.0f", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    for link in event.selection["sel"]:
        chosen = penguins[
            (penguins[link["source_step"]] == link["source"])
            & (penguins[link["target_step"]] == link["target"])
        ]
        st.dataframe(chosen, hide_index=True)
