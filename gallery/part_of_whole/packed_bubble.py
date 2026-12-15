"""Practical example of packed_bubble_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Packed bubble",
    "How a total splits into a few categories, as bubbles sized by their share",
)
show_params(gph.packed_bubble_chart)

# Column of data.us_employment() for each sector
SECTORS = {
    "Trade, transport & utilities": "trade_transportation_utilties",
    "Education & health": "education_and_health_services",
    "Government": "government",
    "Professional & business": "professional_and_business_services",
    "Leisure & hospitality": "leisure_and_hospitality",
    "Manufacturing": "manufacturing",
    "Financial activities": "financial_activities",
    "Construction": "construction",
    "Other services": "other_services",
    "Information": "information",
    "Mining & logging": "mining_and_logging",
}


@st.cache_data
def load_weather() -> pd.DataFrame:
    # Days of each weather type in Seattle in 2015
    weather = data.seattle_weather()
    weather = weather[pd.to_datetime(weather["date"]).dt.year == 2015]
    return weather.groupby("weather", sort=False, as_index=False).size()


@st.cache_data
def load_jobs() -> pd.DataFrame:
    # US jobs by sector in December 2015 (the data comes in thousands)
    last = data.us_employment().iloc[-1]
    return pd.DataFrame({"sector": list(SECTORS),
                         "jobs": [last[c] * 1000 for c in SECTORS.values()]})


days = load_weather()

st.subheader("Basic")
st.caption("Share of days of each weather type in Seattle, 2015.")
with show_code():
    st.altair_chart(gph.packed_bubble_chart(days, x="weather", y="size", height=300))

st.subheader("Names inside")
st.caption("US jobs by sector, December 2015: the name above the share, no legend.")
jobs = load_jobs()
with show_code():
    st.altair_chart(
        gph.packed_bubble_chart(
            jobs, x="sector", y="jobs", label="name_share", show_legend=False,
            value_format=".3s",
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (here \"dark2\"; all of them in the [Vega docs](https://vega.github.io/vega/docs/schemes/)), "
    "or a list of colors, one per bubble in order. The soft style tints them."
)
with show_code():
    st.altair_chart(gph.packed_bubble_chart(days, x="weather", y="size", height=300,
                                            palette="dark2"))

st.subheader("Solid style")
st.caption("Full palette colors, with the number of days instead of the share.")
with show_code():
    st.altair_chart(
        gph.packed_bubble_chart(
            days, x="weather", y="size", style="solid", label="name_value",
            value_format=",.0f", y_title="Days", height=300,
        )
    )

st.subheader("Selection")
st.caption("Click a bubble to select it; click the legend to highlight a weather type.")
with show_code():
    event = st.altair_chart(
        gph.packed_bubble_chart(
            days, x="weather", y="size", height=300, selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        types = [point["weather"] for point in event.selection["sel"]]
        st.dataframe(days[days["weather"].isin(types)], hide_index=True)
