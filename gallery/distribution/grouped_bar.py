"""Practical example of grouped_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("Grouped bar", "How the parts of each category compare with each other")
show_params(gph.grouped_bar_chart)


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
        gph.grouped_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
        )
    )

st.subheader("Labels")
st.caption("Value on each bar; only the 10 largest to avoid overlap.")
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True, max_labels=10,
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (here \"set2\"), or a list of "
    "colors, one per series in order. reverse_palette flips the order."
)
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            palette="set2", reverse_palette=True,
        )
    )

st.subheader("Gaps")
st.caption(
    "Bars touching within each group (`bar_gap=0`) and more room between groups "
    "(`category_gap`): each month reads as one block."
)
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f",
            date_format="%b", category_gap=0.3, bar_gap=0,
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click a weather type in the legend to show only its bars, with the axis fitted to "
    "them: drizzle and fog days are hard to read next to the sunny and rainy ones. Click it "
    "again, or an empty spot, to bring back all of them; shift+click adds more."
)
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            df, x="month", y="days", series="weather", value_format=",.0f", date_format="%b",
            show_labels=True, legend_zoom=True,
        )
    )

st.subheader("Negative values")
st.caption("Monthly change in average max temperature vs. the previous year.")
weather = data.seattle_weather()
weather["date"] = pd.to_datetime(weather["date"])
temp = weather.groupby(
    [weather["date"].dt.year.rename("year"), weather["date"].dt.month.rename("month")]
)["temp_max"].mean().unstack("year")
change = temp[[2014, 2015]].sub(temp[[2013, 2014]].to_numpy()).reset_index()
change = gph.to_long(change, "month", series_name="year", value_name="change")
change["month"] = pd.to_datetime(change["month"].astype(str), format="%m")
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            change, x="month", y="change", series="year", value_format="+.1f",
            date_format="%b", y_title="°C",
        )
    )

st.subheader("Horizontal")
st.caption("Average barley yield per site, 1931 vs. 1932.")
barley = load_barley()
by_site = barley.groupby(["site", "year"], sort=False, as_index=False)["yield"].mean()
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            by_site, x="site", y="yield", series="year", value_format=",.1f",
            show_labels=True, orientation="horizontal", height=400,
        )
    )

st.subheader("Reference lines")
st.caption(
    "The mean of each year in its color (`RefLine(series=...)`): only in Morris was 1932 better "
    "than 1931."
)
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            by_site, x="site", y="yield", series="year", value_format=",.1f",
            orientation="horizontal", height=400,
            ref_lines=[
                gph.RefLine("mean", series="1931", label="1931 mean", show_value=True),
                gph.RefLine("mean", series="1932", label="1932 mean", show_value=True),
            ],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A band over one category and a note on one of its bars (`Note(series=...)`): only in Morris "
    "was 1932 better than 1931."
)
with show_code():
    st.altair_chart(
        gph.grouped_bar_chart(
            by_site, x="site", y="yield", series="year", value_format=",.1f",
            orientation="horizontal", height=400,
            ref_bands=[gph.RefBand("Morris", "Morris", axis="x")],
            notes=[
                gph.Note("The only site\nthat improved", x="Morris", y=41.5, series="1932",
                         distance=30),
            ],
        )
    )

st.subheader("Selection")
st.caption(
    "Click a group to select its month; click the legend to highlight a weather type. "
    "The event returns the month as the axis label (date_format), so the data is filtered "
    "by that text."
)
with show_code():
    event = st.altair_chart(
        gph.grouped_bar_chart(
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
