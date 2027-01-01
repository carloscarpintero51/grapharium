"""Practical example of histogram_boxplot_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Histogram with boxplot",
    "The shape of a numeric variable (bars) and its five-number summary (box), "
    "aligned on the same x axis",
)
show_params(gph.histogram_boxplot_chart)


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Acceleration (0 to 60 mph, in seconds) and horsepower of 406 cars from 1970-1982
    return data.cars()


@st.cache_data
def load_movies() -> pd.DataFrame:
    # IMDB rating (1-10) of 3,201 movies; only those with a rating
    return data.movies().dropna(subset=["IMDB Rating"])


cars = load_cars()
movies = load_movies()

st.subheader("Basic")
st.caption(
    "Acceleration of every car. The box marks the middle 50 % of the cars (from Q1 to "
    "Q3) and the median; the dots on the right are the outliers, beyond 1.5 × IQR. "
    "Hover the box for the summary and a dot to see its value."
)
with show_code():
    st.altair_chart(
        gph.histogram_boxplot_chart(cars, x="Acceleration", x_title="0-60 mph (s)")
    )

st.subheader("Reference lines")
st.caption(
    "The mean (dashed) and the median (solid) cross both the box and the bars. Their "
    "text goes below the box so it never covers it."
)
with show_code():
    st.altair_chart(
        gph.histogram_boxplot_chart(
            cars, x="Acceleration", x_title="0-60 mph (s)",
            ref_lines=[
                gph.RefLine("mean", axis="x", label="Mean", show_value=True,
                            color="#FF3621"),
                gph.RefLine("median", axis="x", label="Median", show_value=True,
                            color="#00A972", dash="solid"),
            ],
        )
    )

st.subheader("Bands and notes")
typical = cars["Acceleration"].between(12, 18).mean()
most_common = cars["Acceleration"].between(14, 15, inclusive="left").sum()
slowest = cars["Acceleration"].between(24, 25, inclusive="left").sum()
st.caption(
    f"A band over a range of the variable (`axis=\"x\"`), with {typical:.0%} of the cars, crosses the "
    "box and the bars. The notes go on the histogram: `x` is an acceleration and `y` a height, here "
    "the number of cars in the bar."
)
with show_code():
    st.altair_chart(
        gph.histogram_boxplot_chart(
            cars, x="Acceleration", bin_width=1, x_title="0-60 mph (s)",
            ref_bands=[gph.RefBand(12, 18, axis="x", label="From 12 to 18 s")],
            notes=[
                gph.Note("Most common", x=14.5, y=most_common),
                gph.Note("Slowest cars", x=24.5, y=slowest, distance=40),
            ],
        )
    )

st.subheader("Points, labels and the mean")
st.caption(
    "Horsepower in 20 hp bins with the count on top of each bar. Every car is a dot "
    "over the box (hover one to see its name), the box writes its median, Q1 and Q3, "
    "and the diamond is the mean: to the right of the median, toward the long tail."
)
with show_code():
    st.altair_chart(
        gph.histogram_boxplot_chart(
            cars, x="Horsepower", bin_width=20, show_labels=True, show_points=True,
            show_mean=True, show_box_labels=True, tooltip_fields=["Name"],
            x_title="Horsepower",
        )
    )

st.subheader("Percent and min-max whiskers")
st.caption(
    "IMDB rating of every movie as a share of the total. With "
    "`whisker_range=\"min-max\"` the whiskers reach the lowest and highest rating, so "
    "there are no outliers. Scroll to zoom and drag to pan: the box moves with the bars."
)
with show_code():
    st.altair_chart(
        gph.histogram_boxplot_chart(
            movies, x="IMDB Rating", stat="percent", whisker_range="min-max",
            show_box_labels=True, x_title="IMDB rating", zoom=True, pan=True,
        )
    )

st.subheader("Selection")
st.caption("Click a bar to select it; the event returns the limits of its bin.")
with show_code():
    event = st.altair_chart(
        gph.histogram_boxplot_chart(
            cars, x="Acceleration", bin_width=1, x_title="0-60 mph (s)",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    for point in event.selection["sel"]:
        in_bin = cars["Acceleration"].between(
            point["bin_start"], point["bin_end"], inclusive="left",
        )
        st.dataframe(cars.loc[in_bin, ["Name", "Acceleration", "Horsepower"]],
                     hide_index=True)
