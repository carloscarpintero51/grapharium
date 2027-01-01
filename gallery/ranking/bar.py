"""Practical example of bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Bar", "How one value compares across categories, and which ones lead")
show_params(gph.bar_chart)

# US employment sectors (columns of data.us_employment) with their readable name
SECTORS = {
    "mining_and_logging": "Mining and logging",
    "construction": "Construction",
    "manufacturing": "Manufacturing",
    "retail_trade": "Retail trade",
    "information": "Information",
    "financial_activities": "Financial activities",
    "professional_and_business_services": "Professional services",
    "education_and_health_services": "Education and health",
    "leisure_and_hospitality": "Leisure and hospitality",
    "government": "Government",
}
# Makes of data.cars spelled in several ways
BRAND_ALIASES = {"vw": "volkswagen", "vokswagen": "volkswagen", "chevy": "chevrolet",
                 "chevroelt": "chevrolet", "maxda": "mazda", "toyouta": "toyota",
                 "mercedes-benz": "mercedes", "hi": "international"}
BRAND_ACRONYMS = {"Amc": "AMC", "Bmw": "BMW"}


@st.cache_data
def load_life() -> pd.DataFrame:
    # Life expectancy by country in 2005
    g = data.gapminder()
    return g[g["year"] == 2005][["country", "life_expect"]]


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Average yield of each barley variety (12 plots: 6 sites x 2 years) and its standard deviation
    stats = data.barley().groupby("variety")["yield"].agg(["mean", "std"])
    return stats.reset_index().rename(columns={"mean": "yield", "std": "std"})


@st.cache_data
def load_job_change() -> pd.DataFrame:
    # Jobs gained or lost by sector in the crisis (January 2008 -> December 2009), in thousands
    emp = data.us_employment().set_index("month")[list(SECTORS)]
    change = emp.loc["2009-12-01"] - emp.loc["2008-01-01"]
    return pd.DataFrame({"sector": change.index.map(SECTORS), "change": change.to_numpy()})


@st.cache_data
def load_brands() -> pd.DataFrame:
    # Average fuel economy (miles per gallon) of each make, with how many models it has
    cars = data.cars().dropna(subset=["Miles_per_Gallon"])
    brand = cars["Name"].str.split().str[0].replace(BRAND_ALIASES).str.title()
    cars["brand"] = brand.replace(BRAND_ACRONYMS)
    return (cars.groupby("brand")["Miles_per_Gallon"].agg(mpg="mean", models="size")
            .reset_index())


@st.cache_data
def load_rain() -> pd.DataFrame:
    # Total rain of each month of 2015 in Seattle (mm)
    w = data.seattle_weather()
    w = w[w["date"].dt.year == 2015]
    month = w["date"].dt.to_period("M").dt.to_timestamp().rename("month")
    return w.groupby(month)["precipitation"].sum().reset_index()


life = load_life()
barley = load_barley()
jobs = load_job_change()
brands = load_brands()
rain = load_rain()

st.subheader("Basic")
st.caption("The 15 countries with the longest life expectancy in 2005.")
with show_code():
    st.altair_chart(
        gph.bar_chart(
            life, x="country", y="life_expect", sort="descending", max_bars=15,
            value_format=".1f", y_title="Life expectancy (years)", height=420,
        )
    )

st.subheader("Gap between bars")
st.caption(
    "Thinner bars with more room between them (`category_gap`): 0 = touching, 0.5 = a gap as "
    "wide as the bar."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            life, x="country", y="life_expect", sort="descending", max_bars=15,
            value_format=".1f", y_title="Life expectancy (years)", height=420,
            category_gap=0.5,
        )
    )

st.subheader("Error bars")
st.caption(
    "Average barley yield per variety ± one standard deviation across its 12 plots: "
    "the spread is much larger than the gaps between varieties."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            barley, x="variety", y="yield", error="std", sort="descending",
            show_labels=True, value_format=".1f", show_value_axis=False,
        )
    )

st.subheader("Positive and negative")
st.caption(
    "US jobs gained or lost per sector during the 2008-2009 crisis (thousands). "
    "Green and red because here up is good and down is bad."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            jobs, x="sector", y="change", sort="ascending", sign_colors="semantic",
            show_labels=True, value_format="+,.0f", axis_format=",.0f",
        )
    )

st.subheader("Lollipop")
st.caption(
    "Average fuel economy of each car brand: with many categories, a lollipop shows "
    "the same ranking with much less ink."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            brands, x="brand", y="mpg", sort="descending", style="lollipop",
            value_format=".1f", y_title="Miles per gallon", tooltip_fields=["models"],
            height=750,
        )
    )

st.subheader("Vertical")
st.caption("Seattle rain per month in 2015 (mm): the dates become month names.")
with show_code():
    st.altair_chart(
        gph.bar_chart(
            rain, x="month", y="precipitation", date_format="%b", orientation="vertical",
            show_labels=True, value_format=".0f", show_value_axis=False, show_grid=False,
        )
    )

st.subheader("Reference lines")
st.caption(
    "The monthly mean and a fixed value (`ref_lines`): which months were rainier than usual. "
    "The lines go on the value axis in both orientations."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            rain, x="month", y="precipitation", date_format="%b", orientation="vertical",
            value_format=".0f", y_title="Rain (mm)",
            ref_lines=[
                gph.RefLine("mean", label="Mean", show_value=True),
                gph.RefLine(200, label="Very wet", color="#E0262F", dash="solid"),
            ],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A band over some categories (`axis=\"x\"`) or over a range of values (the default), and a "
    "note on one bar. The dates can be passed as dates, although the axis writes them as months."
)
with show_code():
    st.altair_chart(
        gph.bar_chart(
            rain, x="month", y="precipitation", date_format="%b", orientation="vertical",
            value_format=".0f", y_title="Rain (mm)",
            ref_bands=[gph.RefBand("2015-05-01", "2015-07-01", axis="x", label="Dry months")],
            notes=[
                gph.Note("Wettest month", x="2015-12-01", y=284.5, position="left",
                         distance=50),
            ],
        )
    )

st.subheader("Selection")
st.caption("Click a bar to select its country (shift+click for several).")
with show_code():
    event = st.altair_chart(
        gph.bar_chart(
            life, x="country", y="life_expect", sort="descending", max_bars=10,
            value_format=".1f", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        countries = [point["country"] for point in event.selection["sel"]]
        st.dataframe(life[life["country"].isin(countries)], hide_index=True)
