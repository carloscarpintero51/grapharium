"""Practical example of radar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Radar", "The profile of each series across three or more variables")
show_params(gph.radar_chart)


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Average barley yield (bushels/acre) by site and year: one axis per site
    barley = data.barley().astype({"site": str, "year": str})
    return barley.groupby(["site", "year"], sort=False, as_index=False)["yield"].mean()


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # Average measurements by species, each one as a percentage of its maximum: the units are
    # different (mm and g) and all the axes share a scale, so they are normalized first in pandas
    penguins = data.penguins()
    measures = [c for c in penguins.columns if "(" in c]
    means = penguins.groupby("Species", as_index=False)[measures].mean()
    means[measures] = means[measures] / means[measures].max() * 100
    long = gph.to_long(means, "Species", measures, series_name="measure",
                       value_name="percent")
    return long.assign(measure=long["measure"].str.replace(r" \(.*\)", "", regex=True))


df = load_barley()

st.subheader("Basic")
st.caption("Average barley yield per site, 1931 vs. 1932.")
with show_code():
    st.altair_chart(
        gph.radar_chart(
            df, x="site", y="yield", series="year", value_format=",.1f",
            axis_format=",.0f", y_title="Yield (bu/acre)",
        )
    )

st.subheader("Custom palette")
st.caption(
    "Your own colors instead of the theme palette, one per series in order: the line, "
    "the markers and the fill take it."
)
with show_code():
    st.altair_chart(
        gph.radar_chart(
            df, x="site", y="yield", series="year", value_format=",.1f",
            axis_format=",.0f", y_title="Yield (bu/acre)", palette=["#264653", "#e76f51"],
        )
    )

st.subheader("A single profile")
st.caption("One series: no legend, and the outline carries the shape.")
with show_code():
    st.altair_chart(
        gph.radar_chart(
            df[df["year"] == "1932"], x="site", y="yield", value_format=",.1f",
            axis_format=",.0f", max_value=60, rings=3, fill_opacity=0.25,
        )
    )

st.subheader("Shape and markers")
st.caption("No fill, square markers and a bare grid: good for overlapping profiles.")
with show_code():
    st.altair_chart(
        gph.radar_chart(
            df, x="site", y="yield", series="year", value_format=",.1f",
            axis_format=",.0f", fill=False, marker_shape="square", marker_size=90,
            line_width=3, show_value_axis=False,
        )
    )

st.subheader("Variables with different units")
st.caption("Penguin measurements (mm and g) scaled to a percentage of the largest mean.")
penguins = load_penguins()
with show_code():
    st.altair_chart(
        gph.radar_chart(
            penguins, x="measure", y="percent", series="Species", value_format=".1f",
            axis_format=".0f", min_value=0, max_value=100, rings=4,
            y_title="% of the largest mean",
        )
    )

st.subheader("Selection")
st.caption(
    "Click a vertex to select its whole series; click the legend to highlight one. The "
    "event returns the series (the year), not the vertex."
)
with show_code():
    event = st.altair_chart(
        gph.radar_chart(
            df, x="site", y="yield", series="year", value_format=",.1f",
            axis_format=",.0f", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        years = [point["year"] for point in event.selection["sel"]]
        st.dataframe(df[df["year"].isin(years)], hide_index=True)
