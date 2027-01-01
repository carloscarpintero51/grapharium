"""Practical example of dual_axis_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Dual axis",
    "How two variables with different units move together over the same x axis",
)
show_params(gph.dual_axis_chart)


@st.cache_data
def load_seattle() -> pd.DataFrame:
    # Seattle 2015 by month: total rain (mm) and average maximum (°C), one row per month
    w = data.seattle_weather()
    w["date"] = pd.to_datetime(w["date"])
    w = w[w["date"].dt.year == 2015]
    month = w["date"].dt.to_period("M").dt.to_timestamp().rename("month")
    return w.groupby(month).agg(
        precipitation=("precipitation", "sum"), temp_max=("temp_max", "mean"),
    ).reset_index()


@st.cache_data
def load_india() -> pd.DataFrame:
    # Life expectancy and fertility of India every 5 years (year as a number)
    g = data.gapminder()
    return g[g["country"] == "India"]


@st.cache_data
def load_pareto() -> pd.DataFrame:
    # Cars by make (first word of the name, with the typos of the dataset fixed) from most to
    # least, with the cumulative proportion (0-1) for the curve
    brand = data.cars()["Name"].str.split().str[0].str.title()
    brand = brand.replace({"Vw": "Volkswagen", "Vokswagen": "Volkswagen",
                           "Chevy": "Chevrolet", "Chevroelt": "Chevrolet",
                           "Maxda": "Mazda", "Toyouta": "Toyota", "Amc": "AMC",
                           "Bmw": "BMW", "Mercedes": "Mercedes-Benz", "Hi": "IH",
                           "Capri": "Mercury"})
    out = brand.value_counts().rename_axis("brand").reset_index(name="cars")
    out["cum_share"] = out["cars"].cumsum() / out["cars"].sum()
    return out


seattle = load_seattle()
india = load_india()
pareto = load_pareto()

st.subheader("Bars and a line")
st.caption(
    "Monthly rain in Seattle (bars, left axis) and the average high temperature (line, "
    "right axis), with the yearly mean temperature as a dotted line in its color. "
    "Click a series in the legend to highlight it; click it again or anywhere else on the "
    "chart to release it."
)
with show_code():
    st.altair_chart(
        gph.dual_axis_chart(
            seattle, x="month", y="precipitation", y2="temp_max", y_mark="bar",
            date_format="%b", y_title="Precipitation (mm)",
            y2_title="Max temperature (°C)", value_format=",.0f", y2_value_format=".1f",
            auto_scale_y2=True,
            ref_lines=[gph.RefLine("mean", series="temp_max", dash="dotted")],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "July was both the driest and the warmest month. A note with `series` reads its value on the "
    "axis of that series and takes its color; without it, on the left axis."
)
with show_code():
    st.altair_chart(
        gph.dual_axis_chart(
            seattle, x="month", y="precipitation", y2="temp_max", y_mark="bar",
            date_format="%b", y_title="Precipitation (mm)",
            y2_title="Max temperature (°C)", value_format=",.0f", y2_value_format=".1f",
            ref_bands=[gph.RefBand("2015-05-01", "2015-07-01", axis="x", label="Dry months")],
            notes=[
                gph.Note("2 mm", x="2015-07-01", y=2.3),
                gph.Note("28 °C", x="2015-07-01", y=28.1, series="temp_max"),
            ],
        )
    )

st.subheader("Two lines")
st.caption(
    "Life expectancy and fertility in India: each axis fits its own range, and the "
    "dotted style tells the lines apart besides the color."
)
with show_code():
    st.altair_chart(
        gph.dual_axis_chart(
            india, x="year", y="life_expect", y2="fertility",
            y_title="Life expectancy (years)", y2_title="Fertility (children per woman)",
            value_format=".1f", y2_value_format=".2f", x_axis_format="d",
            auto_scale_y=True, auto_scale_y2=True, show_points=True,
            line_dash={"fertility": "dotted"},
        )
    )

st.subheader("Custom palette")
st.caption(
    "Your own colors instead of the theme palette: the first for y, the second for y2. "
    "A custom palette looks the same in light and dark mode."
)
with show_code():
    st.altair_chart(
        gph.dual_axis_chart(
            india, x="year", y="life_expect", y2="fertility",
            y_title="Life expectancy (years)", y2_title="Fertility (children per woman)",
            value_format=".1f", y2_value_format=".2f", x_axis_format="d",
            auto_scale_y=True, auto_scale_y2=True, palette=["#2a9d8f", "#e76f51"],
        )
    )

st.subheader("Pareto")
st.caption(
    "Cars per brand sorted from most to least (bars, left axis) and the cumulative share "
    "of all cars (line, right axis): the dashed line at 80% shows how few brands make up "
    "most of the dataset. Bars keep the row order of the DataFrame, so sort it first; "
    "`category_gap` sets the room between them."
)
with show_code():
    st.altair_chart(
        gph.dual_axis_chart(
            pareto, x="brand", y="cars", y2="cum_share", y_mark="bar",
            y_title="Cars", y2_title="Cumulative share", value_format=",.0f",
            y2_value_format=".0%", y2_axis_format="%", show_points=True,
            category_gap=0.05,
            ref_lines=[gph.RefLine(0.8, series="cum_share", label="80%")],
        )
    )

st.subheader("Selection")
st.caption(
    "Click a month to select it (the other bars fade); click it again to clear it. With "
    "bars the event returns the axis label."
)
with show_code():
    event = st.altair_chart(
        gph.dual_axis_chart(
            seattle, x="month", y="precipitation", y2="temp_max", y_mark="bar",
            date_format="%b", y_title="Precipitation (mm)",
            y2_title="Max temperature (°C)", value_format=",.0f", y2_value_format=".1f",
            auto_scale_y2=True, selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = [point["month"] for point in event.selection["sel"]]
        st.dataframe(seattle[seattle["month"].dt.strftime("%b").isin(months)], hide_index=True)
