"""Practical example of bipolar_bar_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Bipolar bar",
    "Where each value falls between two opposite poles, and which pole it leans to",
)
show_params(gph.bipolar_bar_chart)

# Column of data.cars() -> (scale, left pole, right pole)
SCALES = {
    "Horsepower": ("Power", "Modest", "Powerful"),
    "Weight_in_lbs": ("Weight", "Light", "Heavy"),
    "Displacement": ("Engine", "Small", "Large"),
    "Miles_per_Gallon": ("Fuel economy", "Thirsty", "Efficient"),
    "Acceleration": ("0-60 mph time", "Quick", "Leisurely"),
}


@st.cache_data
def load() -> pd.DataFrame:
    # Percentile of each car on each variable (0 = the lowest of the 406, 1 = the highest), in long
    # format: one row per car and scale. The chart averages the rows of each scale, so the profile
    # of an origin is its average percentile.
    cars = data.cars()
    ranks = cars[list(SCALES)].rank(pct=True)
    ranks["origin"] = cars["Origin"].astype(str)
    long = ranks.melt(id_vars="origin", var_name="column", value_name="value")
    poles = pd.DataFrame(SCALES, index=["scale", "left", "right"]).T
    return long.join(poles, on="column")


cars = load()
usa = cars[cars["origin"] == "USA"]
europe = cars[cars["origin"] == "Europe"]
japan = cars[cars["origin"] == "Japan"]

st.subheader("Basic")
st.caption(
    "Profile of American cars from the cars dataset: average percentile of their cars on "
    "each variable. 62% Powerful = on average, more powerful than 62% of all cars."
)
with show_code():
    st.altair_chart(gph.bipolar_bar_chart(usa))

st.subheader("Sequential palette")
st.caption("One color from the left pole to the right one, for scales that go from less to more.")
with show_code():
    st.altair_chart(gph.bipolar_bar_chart(europe, color_scheme="sequential"))

st.subheader("Categorical palette")
st.caption("Each scale in a plain color of its own, like a personality test result.")
with show_code():
    st.altair_chart(gph.bipolar_bar_chart(japan, color_scheme="categorical"))

st.subheader("Your own palette")
st.caption(
    "A Vega color scheme by name, or a list of CSS colors from the left pole to the "
    "right one (the middle color is the neutral point)."
)
with show_code():
    st.altair_chart(gph.bipolar_bar_chart(usa, palette="purplegreen"))
with show_code():
    st.altair_chart(
        gph.bipolar_bar_chart(europe, palette=["#2a9d8f", "#e9e5dc", "#e76f51"])
    )

st.subheader("Score scale with value labels")
st.caption(
    "Percentiles as 0-100 scores: the domain sets where each pole is, and the labels "
    "show the score itself. Value axis and gridlines turned on."
)
japan_scores = japan.assign(value=japan["value"] * 100)
with show_code():
    st.altair_chart(
        gph.bipolar_bar_chart(japan_scores, domain=(0, 100), label_mode="value",
                              value_format=",.0f", y_title="Percentile",
                              show_value_axis=True, show_grid=True)
    )

st.subheader("Selection")
st.caption("Click a scale to select it; the others fade out.")
with show_code():
    event = st.altair_chart(
        gph.bipolar_bar_chart(usa, selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        scales = [point["scale"] for point in event.selection["sel"]]
        st.dataframe(usa[usa["scale"].isin(scales)], hide_index=True)
