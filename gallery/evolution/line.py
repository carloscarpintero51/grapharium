"""Practical example of line_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Line",
    "How one or more numeric variables change over time (or any ordered axis)",
)
show_params(gph.line_chart)


@st.cache_data
def load_stocks() -> pd.DataFrame:
    # Monthly closing price of 5 tech stocks, 2000-2010 (long format)
    return data.stocks()


@st.cache_data
def load_temperatures() -> pd.DataFrame:
    # Average maximum of each month in Seattle, one year per series. Month as text: categories in
    # order of appearance (Jan..Dec).
    w = data.seattle_weather()
    w["date"] = pd.to_datetime(w["date"])
    w["month"] = w["date"].dt.strftime("%b")
    w["year"] = w["date"].dt.year.astype(str)
    return w.groupby(["year", "month"], sort=False, as_index=False)["temp_max"].mean()


@st.cache_data
def load_life() -> pd.DataFrame:
    # Life expectancy every 5 years (year as a number: numeric axis)
    g = data.gapminder()
    return g[g["country"].isin(["China", "India", "Brazil", "Nigeria", "Japan"])]


stocks = load_stocks()
temps = load_temperatures()
life = load_life()
goog = stocks[stocks["symbol"] == "GOOG"]
apple_msft = stocks[stocks["symbol"].isin(["AAPL", "MSFT"])]
# Price of GOOG and its 6-month moving average, as two series (long format)
goog_trend = pd.concat([
    goog.assign(series="GOOG"),
    goog.assign(series="6-month average", price=goog["price"].rolling(6).mean()),
])

st.subheader("Basic")
st.caption("Monthly closing price of five tech stocks. Hover to compare them on a date.")
with show_code():
    st.altair_chart(
        gph.line_chart(stocks, x="date", y="price", series="symbol", value_format="$,.2f")
    )

st.subheader("Gradient area")
st.caption(
    "A single series with a gradient fill, a smooth curve and the y axis fitted to the "
    "data instead of starting at 0."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            goog, x="date", y="price", area="gradient", interpolate="monotone",
            auto_scale_y=True, value_format="$,.2f", axis_format="$,.0f",
            y_title="GOOG price",
        )
    )

st.subheader("Solid area, two series")
st.caption("A plain translucent fill works better than a gradient when areas overlap.")
with show_code():
    st.altair_chart(
        gph.line_chart(
            apple_msft, x="date", y="price", series="symbol", area="solid",
            value_format="$,.2f", axis_format="$,.0f",
        )
    )

st.subheader("Reference lines")
st.caption(
    "A vertical line marks an event (Lehman Brothers' collapse) and horizontal ones mark "
    "statistics of a single series and a fixed target, each with its own style."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            apple_msft, x="date", y="price", series="symbol", value_format="$,.2f",
            date_format="%b %Y",
            ref_lines=[
                gph.RefLine("2008-09-15", axis="x", label="Lehman Brothers",
                            show_value=True),
                gph.RefLine("mean", series="AAPL", label="AAPL mean", show_value=True),
                gph.RefLine("median", series="MSFT", label="MSFT median",
                            show_value=True, dash="dotted"),
                gph.RefLine(150, label="Target", color="#00A972", dash="solid", width=1),
            ],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A band shades a period (the 2007-2009 recession) or a range of values, and a note explains "
    "one point. From a distance of 20 px, a line joins the note with its point."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            goog, x="date", y="price", value_format="$,.2f", axis_format="$,.0f",
            date_format="%b %Y", y_title="GOOG price",
            ref_bands=[
                gph.RefBand("2007-12-01", "2009-06-01", axis="x", label="Recession"),
                gph.RefBand(start=600, label="Over $600", color="#00A972"),
            ],
            notes=[
                gph.Note("Peak\n$707", x="2007-10-01", y=707, position="left",
                         distance=30),
            ],
        )
    )

st.subheader("Markers on a category axis")
st.caption(
    "Months as categories, one line per year, square markers and both grids: the x one "
    "helps read each month."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            temps, x="month", y="temp_max", series="year", value_format=".1f",
            show_points=True, point_shape="square", interpolate="monotone",
            auto_scale_y=True, show_x_grid=True, y_title="Max temperature (°C)",
        )
    )

st.subheader("Direct labels instead of a legend")
st.caption(
    "Each line is named at its end, so the legend can go. Labels that would overlap are "
    "pushed apart."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            life, x="year", y="life_expect", series="country", value_format=".1f",
            x_axis_format="d", end_labels="both", show_legend=False, show_points=True,
            auto_scale_y=True, show_grid=False, show_x_grid=True,
            y_title="Life expectancy (years)",
        )
    )

st.subheader("Steps")
st.caption("Step interpolation: the value holds until the next point (e.g. prices, rates).")
with show_code():
    st.altair_chart(
        gph.line_chart(
            goog[goog["date"].dt.year == 2008], x="date", y="price",
            interpolate="step-after", value_format="$,.2f", date_format="%b %Y",
            x_axis_format="%b",
        )
    )

st.subheader("Line style per series")
st.caption(
    "A dotted line sets a reference series (a moving average) apart from the actual "
    "values; the legend shows each line's style."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            goog_trend, x="date", y="price", series="series", value_format="$,.2f",
            interpolate="monotone", line_dash={"6-month average": "dotted"},
        )
    )

st.subheader("Custom palette")
st.caption(
    "A Vega color scheme instead of the theme palette (\"dark2\", \"set2\", "
    "\"tableau10\"...; all of them in the [Vega docs](https://vega.github.io/vega/docs/schemes/)), "
    "or a list of colors, one per series in order. A custom palette looks the same in "
    "light and dark mode."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            stocks, x="date", y="price", series="symbol", value_format="$,.2f",
            palette="dark2",
        )
    )

st.subheader("Legend position")
st.caption(
    "The legend on the right, in a column, next to the end of the lines. It also goes at the "
    "bottom or on the left; a side suits many series, because a row of names doesn't wrap."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            stocks, x="date", y="price", series="symbol", value_format="$,.2f",
            legend_position="right", end_labels="value",
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click a stock in the legend to show only that line, with the y axis fitted to its "
    "values: MSFT and IBM look flat next to GOOG. Click it again, or an empty spot, to "
    "bring back all of them; shift+click adds more."
)
with show_code():
    st.altair_chart(
        gph.line_chart(
            stocks, x="date", y="price", series="symbol", value_format="$,.2f",
            legend_zoom=True,
        )
    )

st.subheader("Zoom and pan")
st.caption("Scroll to zoom and drag to pan the date axis; double click resets.")
with show_code():
    st.altair_chart(
        gph.line_chart(
            stocks, x="date", y="price", series="symbol", value_format="$,.2f",
            zoom=True, pan=True, show_x_grid=True,
        )
    )

st.subheader("Selection")
st.caption(
    "Click near a date to select it (the line and points stay marked); click it again, "
    "or click the axes or the margins, to clear it. Click the legend to highlight a stock. Dates come back as ISO text: pd.to_datetime turns them into "
    "datetimes to filter the data."
)
with show_code():
    event = st.altair_chart(
        gph.line_chart(
            stocks, x="date", y="price", series="symbol", value_format="$,.2f",
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        dates = pd.to_datetime([point["date"] for point in event.selection["sel"]])
        st.dataframe(stocks[stocks["date"].isin(dates)], hide_index=True)
