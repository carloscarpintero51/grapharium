"""Practical example of treemap_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Treemap",
    "How a total splits into categories (and groups of categories), by area",
)
show_params(gph.treemap_chart)

# US employment sectors grouped as in the BLS classification
SECTORS = {
    "Goods-producing": {
        "Mining & logging": "mining_and_logging",
        "Construction": "construction",
        "Manufacturing": "manufacturing",
    },
    "Private services": {
        "Trade, transport & utilities": "trade_transportation_utilties",
        "Information": "information",
        "Financial activities": "financial_activities",
        "Professional & business": "professional_and_business_services",
        "Education & health": "education_and_health_services",
        "Leisure & hospitality": "leisure_and_hospitality",
        "Other services": "other_services",
    },
    "Government": {"Government": "government"},
}


@st.cache_data
def load_jobs() -> pd.DataFrame:
    # US jobs by sector in December 2015 (the data comes in thousands)
    last = data.us_employment().iloc[-1]
    return pd.DataFrame([
        {"group": group, "sector": sector, "jobs": last[column] * 1000}
        for group, sectors in SECTORS.items() for sector, column in sectors.items()
    ])


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Number of cars by origin and cylinders (the mosaic of the Altair gallery)
    cars = data.cars().sort_values("Cylinders")
    cars["cylinders"] = cars["Cylinders"].astype(str) + " cyl"
    return cars.groupby(["Origin", "cylinders"], sort=False, as_index=False).size()


jobs = load_jobs()

st.subheader("Basic")
st.caption("US jobs by sector, December 2015.")
with show_code():
    st.altair_chart(gph.treemap_chart(jobs, x="sector", y="jobs", value_format=".3s"))

st.subheader("Groups")
st.caption("The same sectors grouped into goods, private services and government.")
with show_code():
    st.altair_chart(
        gph.treemap_chart(jobs, x="sector", y="jobs", series="group", value_format=".3s")
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (here \"tableau10\"; all of them in the [Vega docs](https://vega.github.io/vega/docs/schemes/)), "
    "or a list of colors, one per group in order."
)
with show_code():
    st.altair_chart(
        gph.treemap_chart(
            jobs, x="sector", y="jobs", series="group", value_format=".3s",
            palette="tableau10",
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click a group in the legend to open it: it fills the whole chart, laid out again, so "
    "small sectors such as Mining & logging get their labels. Click it again, or a gap "
    "between rectangles, to go back; one group at a time."
)
with show_code():
    st.altair_chart(
        gph.treemap_chart(
            jobs, x="sector", y="jobs", series="group", value_format=".3s",
            legend_zoom=True,
        )
    )

st.subheader("Mosaic")
st.caption("Cars by origin and number of cylinders: one column per origin, in data order.")
cars = load_cars()
with show_code():
    st.altair_chart(
        gph.treemap_chart(
            cars, x="cylinders", y="size", series="Origin", layout="slice_dice",
            sort=False, value_format=",.0f", y_title="Cars",
        )
    )

st.subheader("Selection")
st.caption(
    "Click a sector to select it; click it again to clear it. Click the legend to highlight a group. The event returns "
    "the group and the sector of each rectangle."
)
with show_code():
    event = st.altair_chart(
        gph.treemap_chart(
            jobs, x="sector", y="jobs", series="group", value_format=".3s",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        chosen = pd.DataFrame(event.selection["sel"])
        st.dataframe(jobs.merge(chosen, on=["group", "sector"]), hide_index=True)
