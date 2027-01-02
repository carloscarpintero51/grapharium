"""Practical example of waterfall_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Waterfall",
    "How a starting value rises and falls step by step to a final result",
)
show_params(gph.waterfall_chart)

# Sectors of US nonfarm employment (they add up to the "nonfarm" total)
SECTORS = {
    "mining_and_logging": "Mining and logging",
    "construction": "Construction",
    "manufacturing": "Manufacturing",
    "trade_transportation_utilties": "Trade, transportation and utilities",
    "information": "Information",
    "financial_activities": "Financial activities",
    "professional_and_business_services": "Professional and business services",
    "education_and_health_services": "Education and health services",
    "leisure_and_hospitality": "Leisure and hospitality",
    "other_services": "Other services",
    "government": "Government",
}


@st.cache_data
def load() -> pd.DataFrame:
    # US nonfarm employment (thousands of jobs) and its monthly change, 2006-2015
    return data.us_employment()


df = load()

st.subheader("Basic")
st.caption("Monthly change in US nonfarm jobs during 2009; the last bar is the net change.")
y2009 = df[df["month"].dt.year == 2009]
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            y2009, x="month", y="nonfarm_change", date_format="%b", total_label="2009",
            value_format=",.0f", y_title="Jobs (thousands)",
        )
    )

st.subheader("Gap between bars")
st.caption(
    "With the bars touching (`category_gap=0`) each step starts right where the previous one "
    "ends, so the connectors aren't needed."
)
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            y2009, x="month", y="nonfarm_change", date_format="%b", total_label="2009",
            value_format=",.0f", y_title="Jobs (thousands)", category_gap=0,
            show_connectors=False,
        )
    )

st.subheader("Subtotals")
st.caption("Quarterly change in 2008 and 2009, with the 2008 subtotal in between.")
crisis = df[df["month"].dt.year.isin([2008, 2009])].copy()
crisis["quarter"] = crisis["month"].dt.to_period("Q").astype(str).str.replace(
    r"(\d{4})Q(\d)", r"Q\2 \1", regex=True,
)
quarters = crisis.groupby("quarter", sort=False, as_index=False)["nonfarm_change"].sum()
# Subtotal row after Q4 2008: NaN value = uses the running total up to there
quarters = pd.concat([
    quarters.iloc[:4], pd.DataFrame({"quarter": ["2008"], "nonfarm_change": [None]}),
    quarters.iloc[4:],
], ignore_index=True)
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            quarters, x="quarter", y="nonfarm_change", totals=["2008"], total_label="2008-09",
            value_format=",.0f", y_title="Jobs (thousands)",
        )
    )

st.subheader("Labels only")
st.caption("Value axis and gridlines hidden: the labels already give every value.")
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            quarters, x="quarter", y="nonfarm_change", totals=["2008"], total_label="2008-09",
            show_value_axis=False, show_grid=False,
            value_format=",.0f", y_title="Jobs (thousands)",
        )
    )

st.subheader("Many steps, few labels")
st.caption("Three years of monthly changes; only the 6 largest moves (and the total) get a label.")
three_years = df[df["month"].dt.year.between(2008, 2010)]
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            three_years, x="month", y="nonfarm_change", date_format="%b %y",
            total_label="Net", max_labels=6, axis_format=",.0f",
            value_format=",.0f", y_title="Jobs (thousands)",
        )
    )

st.subheader("Horizontal")
st.caption("Jobs gained or lost by sector from Dec 2008 to Dec 2009; the last bar is the net change.")
dec = df.set_index("month").loc[["2008-12-01", "2009-12-01"], list(SECTORS)]
by_sector = (dec.iloc[1] - dec.iloc[0]).rename(SECTORS).rename_axis("sector")
by_sector = by_sector.reset_index(name="change")
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            by_sector, x="sector", y="change", total_label="Net change",
            orientation="horizontal", height=450,
            value_format=",.0f", y_title="Jobs (thousands)",
        )
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line at a fixed level of the running total, a band over some steps (`axis=\"x\"`; without "
    "it, over a range of values) and a note on one bar, joined to it by a line."
)
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            quarters, x="quarter", y="nonfarm_change", totals=["2008"], total_label="2008-09",
            value_format=",.0f", y_title="Jobs (thousands)",
            ref_lines=[gph.RefLine(-5000, label="5 million jobs lost")],
            ref_bands=[gph.RefBand("Q1 2008", "Q2 2009", axis="x", label="Recession")],
            notes=[gph.Note("Largest fall", x="Q1 2009", y=-4200, distance=45)],
        )
    )

st.subheader("Inverted colors")
st.caption(
    "Monthly change in atmospheric CO2 during 2019; rising is bad here, so increases are "
    "red and decreases green."
)
co2 = data.co2_concentration().set_index("Date")["CO2"]
co2_2019 = co2.diff()[co2.index.year == 2019].round(2)
co2_2019 = pd.DataFrame({"month": co2_2019.index.strftime("%b"), "co2_change": co2_2019.values})
with show_code():
    st.altair_chart(
        gph.waterfall_chart(
            co2_2019, x="month", y="co2_change", total_label="2019", invert_colors=True,
            value_format=",.2f", y_title="CO2 (ppm)",
        )
    )

st.subheader("Selection")
st.caption(
    "Click a bar to select its month; click the legend to highlight a bar type. The event "
    "returns the axis label, so the total bar (not a row of the data) filters nothing."
)
with show_code():
    event = st.altair_chart(
        gph.waterfall_chart(
            y2009, x="month", y="nonfarm_change", date_format="%b", total_label="2009",
            selection_name="sel",
            value_format=",.0f", y_title="Jobs (thousands)",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = [point["month"] for point in event.selection["sel"]]
        st.dataframe(y2009[y2009["month"].dt.strftime("%b").isin(months)], hide_index=True)
