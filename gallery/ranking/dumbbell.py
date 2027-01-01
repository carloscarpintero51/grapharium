"""Practical example of dumbbell_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Dumbbell",
    "How two values compare within each category, and how far apart they are",
)
show_params(gph.dumbbell_chart)


@st.cache_data
def load_barley() -> pd.DataFrame:
    # Barley yield (bushels/acre) in Minnesota, 1931 and 1932: Cleveland's classic example. Year as
    # text: it is the series (one color per year).
    return data.barley().astype({"year": str, "variety": str, "site": str})


@st.cache_data
def load_life() -> pd.DataFrame:
    # Life expectancy by country in 1955 and in 2005
    g = data.gapminder()
    return g[g["year"].isin([1955, 2005])].astype({"year": str})


@st.cache_data
def load_years(years: tuple[int, ...]) -> pd.DataFrame:
    # Life expectancy by country in the requested years
    g = data.gapminder()
    return g[g["year"].isin(years)].astype({"year": str})


@st.cache_data
def load_temperature_stats() -> pd.DataFrame:
    # Daily maximum in Seattle by month: minimum, percentiles and maximum, in long format
    w = data.seattle_weather()
    w["month"] = w["date"].dt.strftime("%b")
    stats = {0: "Minimum", 0.25: "25th percentile", 0.5: "Median",
             0.75: "75th percentile", 1: "Maximum"}
    q = w.groupby("month", sort=False)["temp_max"].quantile(list(stats))
    q.index = q.index.set_names(["month", "stat"])
    q = q.reset_index()
    q["stat"] = q["stat"].map(stats)
    return q


@st.cache_data
def load_population() -> pd.DataFrame:
    # US population in 2000 by age group and sex (millions)
    p = data.population()
    p = p[p["year"] == 2000].copy()
    p["age"] = p["age"].astype(str) + "+"
    p["sex"] = p["sex"].map({1: "Men", 2: "Women"})
    p["people"] = p["people"] / 1e6
    return p


# Flags (Flag Icons, MIT license) from https://allsvgicons.com/pack/flag/, by their two-letter ISO
# code: https://i.allsvgicons.com/flag/<code>-4x3.svg
ISO = {
    "Afghanistan": "af", "Argentina": "ar", "Australia": "au", "Austria": "at",
    "Bahamas": "bs", "Bangladesh": "bd", "Barbados": "bb", "Belgium": "be",
    "Bolivia": "bo", "Brazil": "br", "Canada": "ca", "Chile": "cl", "China": "cn",
    "Colombia": "co", "Costa Rica": "cr", "Croatia": "hr", "Cuba": "cu",
    "Dominican Republic": "do", "Ecuador": "ec", "Egypt": "eg", "El Salvador": "sv",
    "Finland": "fi", "France": "fr", "Georgia": "ge", "Germany": "de", "Greece": "gr",
    "Grenada": "gd", "Haiti": "ht", "Hong Kong, China": "hk", "Iceland": "is",
    "India": "in", "Indonesia": "id", "Iran": "ir", "Iraq": "iq", "Ireland": "ie",
    "Israel": "il", "Italy": "it", "Jamaica": "jm", "Japan": "jp", "Kenya": "ke",
    "Lebanon": "lb", "Mexico": "mx", "Netherlands": "nl", "New Zealand": "nz",
    "Nigeria": "ng", "North Korea": "kp", "Norway": "no", "Pakistan": "pk", "Peru": "pe",
    "Philippines": "ph", "Poland": "pl", "Portugal": "pt", "Rwanda": "rw",
    "Saudi Arabia": "sa", "South Africa": "za", "South Korea": "kr", "Spain": "es",
    "Switzerland": "ch", "Turkey": "tr", "United Kingdom": "gb", "United States": "us",
    "Venezuela": "ve",
}
flags = {country: f"https://i.allsvgicons.com/flag/{code}-4x3.svg"
         for country, code in ISO.items()}

barley = load_barley()
life = load_life()
europe = ["Japan", "Switzerland", "Italy", "Spain", "France", "Austria", "Germany",
          "Netherlands", "Greece", "Finland", "Portugal", "Poland"]
oldest = life[life["country"].isin(europe)]
recent = load_years((1990, 2005))
recent = recent[recent["country"].isin(
    ["Japan", "Iceland", "Israel", "Chile", "Cuba", "Mexico", "Turkey", "China",
     "Egypt", "India", "Rwanda", "Haiti", "Nigeria", "Kenya", "South Africa"]
)]
three_years = load_years((1955, 1980, 2005))
three_years = three_years[three_years["country"].isin(europe)]
temperature = load_temperature_stats()
population = load_population()
by_variety = barley.groupby(["variety", "year"], sort=False, as_index=False)["yield"].mean()
by_site = barley.groupby(["site", "year"], sort=False, as_index=False)["yield"].mean()

st.subheader("Basic")
st.caption("Average barley yield per variety: almost every variety did worse in 1932.")
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            by_variety, x="variety", y="yield", series="year", value_format=",.1f",
            y_title="Yield (bushels/acre)",
        )
    )

st.subheader("Custom palette")
st.caption(
    "Your own colors, one per series in order: a gray for the baseline year puts the "
    "focus on 1932."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            by_variety, x="variety", y="yield", series="year", value_format=",.1f",
            y_title="Yield (bushels/acre)", palette=["#9aa5b1", "#e76f51"],
        )
    )

st.subheader("Sorted by difference, with labels")
st.caption(
    "Life expectancy in 1955 and 2005, sorted by how many years it grew. "
    "Labels sit outside the dots."
)
countries = ["Japan", "Mexico", "Turkey", "Brazil", "India", "China", "Egypt", "Rwanda",
             "Nigeria", "Iraq", "Finland", "United States", "Afghanistan", "Germany"]
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            life[life["country"].isin(countries)], x="country", y="life_expect",
            series="year", sort="difference", show_labels=True, value_format=".0f",
            show_value_axis=False, height=450,
        )
    )

st.subheader("Flags next to each category")
st.caption(
    "Life expectancy in 1955 and 2005. Any image URL works as an icon: these flags come "
    "from allsvgicons.com. The gradient line and the signed difference show how much "
    "each country gained."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            oldest, x="country", y="life_expect", series="year", sort="last",
            icons=flags, line_color="gradient", line_width=6, show_labels=True,
            label_mode="difference", value_format=".1f", height=450,
        )
    )

st.subheader("Line colored by direction")
st.caption(
    "Life expectancy in 1990 and 2005. The line takes the color of the series at its "
    "high end: the 2005 color where it grew, the 1990 color where it fell (Kenya, South "
    "Africa). Series names sit on the first row instead of a legend."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            recent, x="country", y="life_expect", series="year", sort="difference",
            icons=flags, line_color="direction", line_width=6,
            legend_position="inline", show_labels=True, label_mode="difference",
            value_format=".1f", height=500,
        )
    )

st.subheader("Diverging palette")
st.caption(
    "Three years on the theme's diverging palette: 1955 and 2005 at the two ends, 1980 "
    "in the neutral middle. The line joins only 1955 and 2005; the dashed line is the "
    "2005 mean (a reference line computed on one series takes its color)."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            three_years, x="country", y="life_expect", series="year", sort="last",
            diverging=True, line_color="gradient", line_width=5,
            line_between=("1955", "2005"), value_format=".1f", height=450,
            ref_lines=[gph.RefLine("mean", series="2005")],
        )
    )

st.subheader("More points per row: percentiles")
st.caption(
    "Daily high temperature in Seattle per month: the line spans the minimum to the "
    "maximum (gray ticks), the dots are the quartiles and the median. The statistics "
    "are computed in pandas."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            temperature, x="month", y="temp_max", series="stat", value_format=".1f",
            palette={"25th percentile": "#d4a373", "Median": "#c1121f",
                     "75th percentile": "#d4a373"},
            point_shape={"Minimum": "tick", "Maximum": "tick"},
            point_size={"Minimum": 250, "Maximum": 250}, y_title="°C",
        )
    )

st.subheader("Icons as points")
st.caption(
    "US population in 2000 by age group: a Material Symbols icon for each series "
    "(man, woman) instead of a dot."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            population, x="age", y="people", series="sex", value_format=".2f",
            point_shape={"Men": "man", "Women": "woman"}, point_size=400,
            y_title="People (millions)", height=480,
        )
    )

st.subheader("Zoom and pan")
st.caption(
    "All 62 countries sorted by their 2005 value. Scroll to zoom and drag to pan the "
    "value axis; double click resets."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            life, x="country", y="life_expect", series="year", sort="last",
            value_format=".1f", zoom=True, pan=True, point_size=50, height=1100,
        )
    )

st.subheader("Vertical")
st.caption("Average yield per site, from 0. Morris is the only site that grew in 1932.")
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            by_site, x="site", y="yield", series="year", value_format=",.1f",
            y_title="Yield (bushels/acre)", orientation="vertical", zero=True,
            show_labels=True,
        )
    )

st.subheader("Bands and notes")
st.caption(
    "Life expectancy in 1990 and 2005, with the range below 60 years shaded. South Africa and Kenya "
    "are the only two that went down. A note at the end of a line goes away from it, and with "
    "`series` it takes the color of that year."
)
with show_code():
    st.altair_chart(
        gph.dumbbell_chart(
            recent, x="country", y="life_expect", series="year", sort="difference",
            value_format=".1f", height=450,
            ref_bands=[gph.RefBand(None, 60, label="Below 60 years")],
            notes=[
                gph.Note("Up 8 years", x="Rwanda", y=58.2, series="2005"),
                gph.Note("Down 12 years", x="South Africa", y=52.1, series="2005"),
            ],
        )
    )

st.subheader("Selection")
st.caption("Click a row to select its variety; click the legend to highlight a year.")
with show_code():
    event = st.altair_chart(
        gph.dumbbell_chart(
            by_variety, x="variety", y="yield", series="year", value_format=",.1f",
            y_title="Yield (bushels/acre)", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        varieties = [point["variety"] for point in event.selection["sel"]]
        st.dataframe(by_variety[by_variety["variety"].isin(varieties)], hide_index=True)
