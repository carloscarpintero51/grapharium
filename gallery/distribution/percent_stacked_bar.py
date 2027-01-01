"""Practical example of percent_stacked_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Percent stacked bar",
    "How the mix of parts changes across categories, whatever their totals",
)
show_params(gph.percent_stacked_bar_chart)


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Days of each weather type per month in Seattle (2015), in long format
    df = data.seattle_weather()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    df = df[df["month"].dt.year == 2015]
    return df.groupby(["month", "weather"], as_index=False).size().rename(
        columns={"size": "days"}
    )


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Number of models by cylinders and origin: very different totals per cylinder count
    cars = data.cars().sort_values("Cylinders")
    cars["Cylinders"] = cars["Cylinders"].astype(str) + " cyl"
    return cars.groupby(["Cylinders", "Origin"], sort=False, as_index=False).size()


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Barley yield (bushels/acre) by variety, site and year
    return data.barley().astype({"variety": str, "site": str, "year": str})


weather = load_weather()
cars = load_cars()

st.subheader("Basic")
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            weather, x="month", y="days", series="weather", value_format=",.0f",
            date_format="%b",
        )
    )

st.subheader("Labels")
st.caption("Share inside each segment; segments under 5% are left unlabeled.")
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            weather, x="month", y="days", series="weather", value_format=",.0f",
            date_format="%b", show_labels=True, percent_format=".0%"
        )
    )

st.subheader("Very different totals")
st.caption("From 4 to 200+ car models per group: the mix is still comparable.")
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            cars, x="Cylinders", y="size", series="Origin", value_format=",.0f",
            show_labels=True,
        )
    )

st.subheader("Gap between bars")
st.caption(
    "With hardly any gap (`category_gap`) and square corners, the bars read almost like an "
    "area: the eye follows how the mix changes over time."
)
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            weather, x="month", y="days", series="weather", value_format=",.0f",
            date_format="%b", category_gap=0.05, corner_radius=0,
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (here \"tableau10\"), or a list "
    "of colors, one per series in order."
)
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            cars, x="Cylinders", y="size", series="Origin", value_format=",.0f",
            show_labels=True, palette="tableau10",
        )
    )

st.subheader("Horizontal")
st.caption("Share of each site in the total yield of every barley variety.")
barley = load_barley()
by_variety = barley.groupby(["variety", "site"], sort=False, as_index=False)["yield"].sum()
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            by_variety, x="variety", y="yield", series="site", value_format=",.0f",
            show_labels=True, percent_format=".0%", min_label_share=0.1, orientation="horizontal", height=450,
        )
    )

st.subheader("Reference lines")
st.caption("A line at 50% (`RefLine(0.5)`), to see where the first origin passes half of the models.")
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            cars, x="Cylinders", y="size", series="Origin", value_format=",.0f",
            ref_lines=[gph.RefLine(0.5, label="Half")],
        )
    )

st.subheader("Bands")
st.caption(
    "A band over a category, with its text above the chart: every car with 8 cylinders in the "
    "dataset comes from the US."
)
with show_code():
    st.altair_chart(
        gph.percent_stacked_bar_chart(
            cars, x="Cylinders", y="size", series="Origin", value_format=",.0f",
            ref_bands=[gph.RefBand("8 cyl", "8 cyl", axis="x", label="Only from the US")],
        )
    )

st.subheader("Selection")
st.caption(
    "Click a bar to select its month; click the legend to highlight a weather type. "
    "The event returns the month as the axis label (date_format), so the data is filtered "
    "by that text."
)
with show_code():
    event = st.altair_chart(
        gph.percent_stacked_bar_chart(
            weather, x="month", y="days", series="weather", value_format=",.0f",
            date_format="%b", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = [point["month"] for point in event.selection["sel"]]
        st.dataframe(weather[weather["month"].dt.strftime("%b").isin(months)], hide_index=True)
