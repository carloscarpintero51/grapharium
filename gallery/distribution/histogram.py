"""Practical example of histogram_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Histogram",
    "How the values of a numeric variable are spread, counted in equal-width bins",
)
show_params(gph.histogram_chart)


@st.cache_data
def load_movies() -> pd.DataFrame:
    # IMDB rating (1-10) of 3,201 movies; only those with a rating
    return data.movies().dropna(subset=["IMDB Rating"])


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Acceleration (0 to 60 mph, in seconds) of 406 cars from 1970-1982
    return data.cars()


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Daily maximum temperature in Seattle (2012-2015) and the weather type of the day
    return data.seattle_weather()


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # Measurements of 344 penguins of three species
    return data.penguins()


movies = load_movies()
cars = load_cars()
weather = load_weather()
penguins = load_penguins()

st.subheader("Basic")
st.caption(
    "IMDB rating of every movie. The bin width is automatic (numpy's rule, rounded to "
    "1, 2 or 5 times a power of 10): most movies sit between 5.5 and 7.5, with a long "
    "tail of bad ones."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(movies, x="IMDB Rating", x_title="IMDB rating")
    )

st.subheader("Bin width, percent and labels")
st.caption(
    "One bin per rating point (`bin_width=1`), each bar as a share of all movies, "
    "with the value written on top. `bin_spacing=6` leaves 6 px between the bars "
    "(0 = touching bars; the default, 1, a thin line) and `corner_radius=8` rounds "
    "their top corners (the default, 0, leaves them square)."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            movies, x="IMDB Rating", bin_width=1, bin_spacing=6, corner_radius=8,
            stat="percent", show_labels=True, show_value_axis=False, show_grid=False,
            x_title="IMDB rating",
        )
    )

st.subheader("Reference lines")
st.caption(
    "The mean and the median of the ratings, and a fixed target. The lines go over the "
    "bars, so the bars never hide them."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            movies, x="IMDB Rating", x_title="IMDB rating",
            ref_lines=[
                gph.RefLine("mean", axis="x", label="Mean", show_value=True),
                gph.RefLine("median", axis="x", label="Median", show_value=True,
                            dash="dotted"),
                gph.RefLine(8, axis="x", label="Target", color="#00A972", dash="solid"),
            ],
        )
    )

st.subheader("Bands and notes")
good = movies["IMDB Rating"].between(6, 8).mean()
most_common = movies["IMDB Rating"].between(6.5, 7, inclusive="left").sum()
worst = (movies["IMDB Rating"] < 3).sum()
st.caption(
    f"A band over a range of the variable (`axis=\"x\"`), with {good:.0%} of the movies, and two "
    "notes: `x` is a rating and `y` a height, here the number of movies in the bar."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            movies, x="IMDB Rating", bin_width=0.5, x_title="IMDB rating",
            ref_bands=[gph.RefBand(6, 8, axis="x", label="From 6 to 8")],
            notes=[
                gph.Note("Most common", x=6.75, y=most_common),
                gph.Note(f"{worst} movies below 3", x=2.75, y=26, distance=40),
            ],
        )
    )

st.subheader("Bars and a density curve")
st.caption(
    "Acceleration of the cars as a probability density, with the normal distribution "
    "that has their mean and standard deviation (`curve=\"normal\"`): the data follow it "
    "closely. `curve=\"kde\"` (the default) draws the smoothed shape of the data instead."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            cars, x="Acceleration", stat="density", display="both", curve="normal",
            bins=30, x_title="0-60 mph (s)", y_title="Probability density",
        )
    )

st.subheader("Stacked series")
st.caption(
    "Daily max temperature in Seattle in 5 °C bins, split by the weather of the day. "
    "The whole pile is the histogram of all days; each block, what each weather adds."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            weather, x="temp_max", series="weather", bin_width=5,
            x_title="Max temperature (°C)", value_format=",.0f",
        )
    )

st.subheader("Overlapping series")
st.caption(
    "Flipper length of each penguin species, every series from zero and translucent, "
    "each with its own density curve. Click a species in the legend to highlight it."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            penguins, x="Flipper Length (mm)", series="Species", series_mode="overlay",
            display="both", x_title="Flipper length (mm)", zoom=True, pan=True,
        )
    )

st.subheader("Curves only")
st.caption(
    "With several series the curves alone compare the shapes best: Gentoo penguins "
    "are heavier, and their curve has a shoulder (males and females)."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            penguins, x="Body Mass (g)", series="Species", display="curve",
            stat="percent", x_title="Body mass (g)", value_format=".1%",
        )
    )

st.subheader("Threshold")
efficient = (cars["Miles_per_Gallon"] >= 30).mean()
st.caption(
    f"Fuel economy of the cars against a 30 mpg target: {efficient:.0%} of them reach "
    "it. `threshold` paints the bars that reach it (the one holding the target "
    "included) and leaves the rest gray; `over_threshold=\"bad\"` would paint them "
    "red and `threshold_color` any color of your own. The dashed line is a reference "
    "line."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            cars, x="Miles_per_Gallon", bin_width=2, threshold=30,
            threshold_labels=("Below target", "Above target"),
            x_title="Miles per gallon", x_axis_format=",.0f",
            ref_lines=[gph.RefLine(30, axis="x", label="Target", show_value=True)],
        )
    )

st.subheader("Gradient palette")
st.caption(
    "Each bar colored by its position on x with the diverging palette, split at 5.5 "
    "(`color_midpoint`): below it the bad movies, above it the good ones. With "
    "`bin_spacing=0` the bars touch and the colors flow as one gradient."
)
with show_code():
    st.altair_chart(
        gph.histogram_chart(
            movies, x="IMDB Rating", bin_width=0.5, bin_spacing=0,
            color_scheme="diverging", color_midpoint=5.5, x_title="IMDB rating",
        )
    )

st.subheader("Selection")
st.caption("Click a bar to select it; the event returns the limits of its bin.")
with show_code():
    event = st.altair_chart(
        gph.histogram_chart(
            movies, x="IMDB Rating", bin_width=1, x_title="IMDB rating",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    for point in event.selection["sel"]:
        in_bin = movies["IMDB Rating"].between(
            point["bin_start"], point["bin_end"], inclusive="left",
        )
        st.dataframe(movies.loc[in_bin, ["Title", "IMDB Rating", "Major Genre"]],
                     hide_index=True)
