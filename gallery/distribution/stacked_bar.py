"""Practical example of stacked_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Stacked bar", "How a total per category splits into its parts")
show_params(gph.stacked_bar_chart)


@st.cache_data
def load() -> pd.DataFrame:
    # Days of each weather type per month in Seattle (2015), in long format
    df = data.seattle_weather()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    df = df[df["month"].dt.year == 2015]
    return df.groupby(["month", "weather"], as_index=False).size().rename(
        columns={"size": "days"}
    )


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Barley yield (bushels/acre) by variety, site and year
    return data.barley().astype({"variety": str, "site": str, "year": str})


df = load()

st.subheader("Basic")
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True
        )
    )

st.subheader("Single series")
totals = df.groupby("month", as_index=False)["days"].sum()
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            totals, x="month", y="days", value_format=",.0f", date_format="%b", y_title="Days",
        )
    )

st.subheader("Custom palette")
st.caption(
    "Colors that mean something: one per weather type, in the order the series appear "
    "(fog, rain, sun, drizzle). Labels switch between dark and light text on each color."
)
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True, show_segment_labels=True,
            palette=["#9aa5b1", "#3b78c2", "#f2b134", "#8ec5e8"],
        )
    )

st.subheader("Gap between bars")
st.caption(
    "Thinner bars with more room between them (`category_gap`): 0 = touching, 0.5 = a gap as "
    "wide as the bar."
)
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            category_gap=0.5,
        )
    )

st.subheader("Labels and crosshair")
st.caption(
    "Total on top of each bar and the value of each segment inside it (segments under 5 % "
    "of the axis are skipped); the dashed line follows the hovered bar's total."
)
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True, show_segment_labels=True, crosshair=True,
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click a weather type in the legend to show only its segments, stacked again from zero "
    "with the axis fitted to them: drizzle and fog days are hard to read on top of the "
    "sunny and rainy ones. Each visible segment shows its value. Click it again, or an "
    "empty spot, to bring back all of them; shift+click adds more."
)
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True, legend_zoom=True,
        )
    )

st.subheader("Horizontal")
st.caption("Total barley yield per variety, split by site; sorted by total in pandas.")
barley = load_barley()
by_variety = barley.groupby(["variety", "site"], as_index=False)["yield"].sum()
ranking = by_variety.groupby("variety")["yield"].sum().sort_values(ascending=False)
by_variety = by_variety.set_index("variety").loc[ranking.index].reset_index()
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            by_variety, x="variety", y="yield", series="site", value_format=",.0f",
            show_labels=True, orientation="horizontal", height=450,
        )
    )

st.subheader("Reference lines")
st.caption("The mean of the totals: which varieties yield more than the average one.")
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            by_variety, x="variety", y="yield", series="site", value_format=",.0f",
            orientation="horizontal", height=450,
            ref_lines=[gph.RefLine("mean", label="Mean", show_value=True)],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A band over a range of values, to see which varieties are close to the average, and a note at "
    "the end of a bar."
)
with show_code():
    st.altair_chart(
        gph.stacked_bar_chart(
            by_variety, x="variety", y="yield", series="site", value_format=",.0f",
            orientation="horizontal", height=450,
            ref_bands=[gph.RefBand(392, 434, label="Mean ± 5%")],
            notes=[gph.Note("Lowest yield", x="Svansota", y=365)],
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
        gph.stacked_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        months = [point["month"] for point in event.selection["sel"]]
        st.dataframe(df[df["month"].dt.strftime("%b").isin(months)], hide_index=True)
