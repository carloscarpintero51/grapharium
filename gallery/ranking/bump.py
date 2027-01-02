"""Practical example of bump_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Bump chart",
    "How the ranking of each item changes over time: who climbs, who falls, who overtakes",
)
show_params(gph.bump_chart)

COUNTRIES = ["Spain", "France", "Italy", "Germany", "Netherlands", "Ireland", "Austria",
             "Belgium", "Poland", "Switzerland", "Finland", "Norway"]


@st.cache_data
def load_life() -> pd.DataFrame:
    # Life expectancy of 12 European countries every 5 years (1955-2005)
    g = data.gapminder()
    return g[g["country"].isin(COUNTRIES)].astype({"year": int})


@st.cache_data
def load_jobs() -> pd.DataFrame:
    # People by occupation in the US per decade (men + women), 1850-2000
    jobs = data.jobs()
    return jobs.groupby(["year", "job"], as_index=False)["count"].sum().astype({"year": int})


@st.cache_data
def load_unemployment() -> pd.DataFrame:
    # Average unemployed people by year and sector in the US (thousands), 2000-2009
    u = data.unemployment_across_industries()
    u = u[u["year"] < 2010]
    return u.groupby(["year", "series"], as_index=False)["count"].mean().astype({"year": int})


def stripes(colors: list[str], vertical: bool = True) -> str:
    """Striped flag (3:2) as SVG text, with a gray border for the white background."""
    n = len(colors)
    if vertical:
        rects = "".join(f"<rect x='{3 * i / n}' width='{3 / n}' height='2' fill='{c}'/>"
                        for i, c in enumerate(colors))
    else:
        rects = "".join(f"<rect y='{2 * i / n}' width='3' height='{2 / n}' fill='{c}'/>"
                        for i, c in enumerate(colors))
    border = ("<rect width='3' height='2' fill='none' stroke='#9aa0a6' "
              "stroke-width='0.08'/>")
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 3 2'>{rects}{border}</svg>"


life = load_life()
jobs = load_jobs()
unemployment = load_unemployment()

st.subheader("Basic")
st.caption(
    "Life expectancy rank of 12 European countries, 1955-2005. Ranks are computed from "
    "the values (`ranking`); hover a line to follow one country."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            life, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f",
        )
    )

st.subheader("Highlight a few series")
st.caption(
    "The rest go gray. Spain climbed from 11th to 3rd, while Ireland fell from 7th to "
    "11th. Names on both ends replace the rank axis."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            life, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f", highlight=["Spain", "Ireland"], end_labels="both",
            show_value_axis=False,
        )
    )

st.subheader("Top N with entries and exits")
st.caption(
    "The 10 most common occupations in the US per decade, coloring the final top 3. A "
    "line stops when its job leaves the top 10 and starts again if it comes back."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            jobs, x="year", y="count", series="job", ranking="descending", max_rank=10,
            highlight_top=3, value_format=",.0f", height=450,
        )
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line between two ranks, a band over the first three (bands include both ranks whole) and a "
    "note. They also go on the periods, with `axis=\"x\"`."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            life, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f", highlight=["Spain"],
            ref_lines=[gph.RefLine(6.5, label="Top half")],
            ref_bands=[gph.RefBand(1, 3, label="Top 3")],
            notes=[gph.Note("First time\nin the top 3", x=1985, y=3)],
        )
    )

st.subheader("Image icons")
st.caption(
    "A flag on both ends of each line (SVG markup; an image URL or file also works). "
    "Images keep their own colors."
)
flags = {
    "France": stripes(["#002654", "#FFFFFF", "#CE1126"]),
    "Italy": stripes(["#008C45", "#F4F5F0", "#CD212A"]),
    "Ireland": stripes(["#169B62", "#FFFFFF", "#FF883E"]),
    "Belgium": stripes(["#000000", "#FDDA24", "#EF3340"]),
    "Germany": stripes(["#000000", "#DD0000", "#FFCE00"], vertical=False),
    "Netherlands": stripes(["#AE1C28", "#FFFFFF", "#21468B"], vertical=False),
    "Austria": stripes(["#C8102E", "#FFFFFF", "#C8102E"], vertical=False),
    "Poland": stripes(["#FFFFFF", "#DC143C"], vertical=False),
}
striped = life[life["country"].isin(list(flags))]
with show_code():
    st.altair_chart(
        gph.bump_chart(
            striped, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f", icons=flags, icon_size=24, end_labels="both",
            show_value_axis=False, show_grid=False,
        )
    )

st.subheader("Material icons")
st.caption(
    "Sectors with the most unemployed people in the US, 2000-2009. Material Symbols "
    "icons are drawn in the color of their line; here only on the last point."
)
sector_icons = {
    "Wholesale and Retail Trade": "store", "Manufacturing": "factory",
    "Construction": "apartment", "Business services": "work",
    "Education and Health": "school", "Leisure and hospitality": "restaurant",
    "Self-employed": "person", "Transportation and Utilities": "local_shipping",
    "Finance": "payments", "Government": "groups", "Information": "computer",
    "Agriculture": "eco", "Mining and Extraction": "oil_barrel",
}
with show_code():
    st.altair_chart(
        gph.bump_chart(
            unemployment, x="year", y="count", series="series", ranking="descending",
            value_format=",.0f", icons=sector_icons, icon_side="right", icon_size=20,
            highlight=["Construction", "Manufacturing", "Government"], height=450,
        )
    )

st.subheader("Line shape, markers and palette")
st.caption(
    "Straight lines (`interpolate=\"linear\"`), no markers (the point under the cursor "
    "still shows), a legend instead of names, and a Vega color scheme."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            life, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f", interpolate="linear", show_points=False,
            end_labels=None, show_legend=True, palette="tableau10", show_x_grid=True,
        )
    )

st.subheader("Zoom and pan")
st.caption(
    "Top 25 occupations: scroll to zoom and drag to pan both axes; double click resets. "
    "With zoom the names sit inside the plot, in a margin on the right."
)
with show_code():
    st.altair_chart(
        gph.bump_chart(
            jobs, x="year", y="count", series="job", ranking="descending", max_rank=25,
            highlight_top=5, value_format=",.0f", zoom=True, pan=True, height=600,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a line to select its country (it stays highlighted); click it again to "
    "clear it."
)
with show_code():
    event = st.altair_chart(
        gph.bump_chart(
            life, x="year", y="life_expect", series="country", ranking="descending",
            value_format=".1f", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        chosen = [point["country"] for point in event.selection["sel"]]
        st.dataframe(life[life["country"].isin(chosen)], hide_index=True)
