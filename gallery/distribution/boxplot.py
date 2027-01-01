"""Practical example of boxplot_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Boxplot",
    "The five-number summary of a numeric variable, one box per category",
)
show_params(gph.boxplot_chart)


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Fuel economy, horsepower and origin of 406 cars from 1970-1982
    return data.cars()


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # Measurements of 344 penguins of three species; only those with their sex recorded
    df = data.penguins()
    return df[df["Sex"].isin(["MALE", "FEMALE"])]


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Daily maximum temperature in Seattle (2012-2015), with the month as a date
    df = data.seattle_weather()
    month = pd.to_datetime(df["date"]).dt.month.astype(str)
    df["month"] = pd.to_datetime(month, format="%m")
    return df


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Barley yield (bushels/acre) by site: 20 plots in each one
    return data.barley().astype({"site": str})


cars = load_cars()
penguins = load_penguins()
weather = load_weather()
barley = load_barley()
# Monthly price of three tech stocks by year (2006-2009), year as text
stocks = data.stocks()
stocks = stocks[stocks["symbol"].isin(["GOOG", "AAPL", "MSFT"])
                & stocks["date"].dt.year.between(2006, 2009)]
stocks = stocks.assign(year=stocks["date"].dt.year.astype(str))

st.subheader("Basic")
st.caption(
    "Fuel economy by origin. The box is the middle 50% of the cars, the line inside it "
    "the median, and the dots the outliers (farther than 1.5 x IQR from the box)."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            cars, x="Origin", y="Miles_per_Gallon", y_title="Miles per gallon",
            value_format=",.1f",
        )
    )

st.subheader("Series")
st.caption(
    "Two boxes per species, one per sex, with the legend in the top-right corner. "
    "Click a sex in the legend to highlight its boxes; click it again or on an empty spot "
    "to release it."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            penguins, x="Species", y="Body Mass (g)", series="Sex",
            y_title="Body mass (g)", value_format=",.0f", axis_format=",.2s",
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Monthly prices per year. MSFT's boxes are squashed at the bottom next to GOOG's: "
    "click it in the legend to show only its boxes, with the axis fitted to them. Click "
    "it again, or an empty spot, to bring back all of them; shift+click adds more."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            stocks, x="year", y="price", series="symbol", value_format="$,.2f",
            show_mean=True, legend_zoom=True,
        )
    )

st.subheader("Every observation")
st.caption(
    "The points are the penguins themselves, spread out next to their box: the box "
    "tells the summary, the cloud tells the sample size and the real shape."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            penguins, x="Species", y="Flipper Length (mm)", series="Sex",
            show_points=True, points_position="beside", jitter=0.7,
            y_title="Flipper length (mm)", value_format=",.0f",
        )
    )

st.subheader("Points over the box, whiskers to the extremes")
st.caption(
    "A small sample: every car is drawn over its box and the whiskers reach the "
    "minimum and the maximum, so there are no outliers to single out."
)
cars_80s = cars[cars["Year"].dt.year >= 1980]
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            cars_80s, x="Origin", y="Horsepower", y_title="Horsepower",
            whisker_range="min-max", show_points=True, point_size=28,
            point_opacity=0.5, box_width=0.5, show_mean=True, value_format=",.0f",
        )
    )

st.subheader("Horizontal, with the IQR stats")
st.caption(
    "Barley yield per site. Horizontal fits long names, and the labels write Q3, the "
    "median and Q1 of each box."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            barley, x="site", y="yield", orientation="horizontal", show_labels=True,
            value_format=",.1f", x_title="Site", y_title="Yield (bushels/acre)",
            height=420,
        )
    )

st.subheader("Sequential palette: the median gives the color")
st.caption(
    "Daily max temperature per month in Seattle. With `color_scheme=\"sequential\"` the "
    "color comes from the median of each box, so the warm months stand out without "
    "reading the axis."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            weather, x="month", y="temp_max", color_scheme="sequential",
            date_format="%b", value_format=",.1f", y_title="Max temperature (°C)",
            show_points=True, point_size=8, point_opacity=0.25, jitter=0.8,
            zoom=True, pan=True
        )
    )

st.subheader("Reference lines")
st.caption(
    "The mean of all the cars and a target: most models from the USA are below that mean, and "
    "most from Europe and Japan above it."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            cars, x="Origin", y="Miles_per_Gallon", y_title="Miles per gallon",
            value_format=",.1f",
            ref_lines=[
                gph.RefLine("mean", label="Mean", show_value=True),
                gph.RefLine(35, label="Target", color="#00A972", dash="solid"),
            ],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A range of values (the default) or of categories (`axis=\"x\"`) behind the boxes, and a note "
    "on the most economical car of Europe and of Japan: both are outliers."
)
with show_code():
    st.altair_chart(
        gph.boxplot_chart(
            cars, x="Origin", y="Miles_per_Gallon", y_title="Miles per gallon",
            value_format=",.1f",
            ref_bands=[
                gph.RefBand(30, 40, label="Target"),
                gph.RefBand("Europe", "Japan", axis="x", label="Imports"),
            ],
            notes=[
                gph.Note("VW Rabbit diesel", x="Europe", y=44.3),
                gph.Note("Mazda GLC", x="Japan", y=46.6),
            ],
        )
    )

st.subheader("Selection")
st.caption("Click a box to select its category; the others fade.")
with show_code():
    event = st.altair_chart(
        gph.boxplot_chart(
            cars, x="Origin", y="Miles_per_Gallon", y_title="Miles per gallon",
            value_format=",.1f", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        chosen = [point["Origin"] for point in event.selection["sel"]]
        st.dataframe(cars[cars["Origin"].isin(chosen)], hide_index=True)
