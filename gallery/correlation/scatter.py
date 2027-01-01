"""Practical example of scatter_chart."""

import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Scatter",
    "The relationship between two numeric variables, one point per row",
)
show_params(gph.scatter_chart)

# Gapminder regions (the `cluster` column is a code)
REGIONS = {
    0: "South Asia", 1: "Europe & Central Asia", 2: "Sub-Saharan Africa",
    3: "America", 4: "East Asia & Pacific", 5: "Middle East & North Africa",
}


@st.cache_data
def load_cars() -> pd.DataFrame:
    # Horsepower, fuel economy and weight of 406 cars from 1970-1982
    return data.cars()


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # Measurements of 344 penguins of three species (Palmer Station, Antarctica)
    return data.penguins()


@st.cache_data
def load_countries() -> pd.DataFrame:
    # One country per row in 2005, with its region and the change in life expectancy since 1985
    g = data.gapminder()
    g["region"] = g["cluster"].map(REGIONS)
    y2005 = g[g["year"] == 2005].set_index("country")
    y1985 = g[g["year"] == 1985].set_index("country")
    y2005["life_change"] = y2005["life_expect"] - y1985["life_expect"]
    return y2005.reset_index()


cars = load_cars()
penguins = load_penguins()
countries = load_countries()

st.subheader("Basic")
st.caption(
    "Horsepower against fuel economy, colored by origin. Hover a point to see the car; "
    "click the legend to highlight an origin."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            x_title="Horsepower", y_title="Miles per gallon", value_format=",.1f",
            x_value_format=",.0f",
        )
    )

st.subheader("Hollow markers, axes from 0")
st.caption(
    "Hollow circles show where points pile up. Both axes start at 0; the other end "
    "stays automatic."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            filled=False, x_domain=(0, None), y_domain=(0, None),
            x_title="Horsepower", y_title="Miles per gallon", value_format=",.1f",
            x_value_format=",.0f",
        )
    )

st.subheader("Bubbles: point size from a column")
st.caption(
    "Penguin flipper length against body mass, by species, with the point size from the "
    "beak depth. Big bubbles are drawn below small ones."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            penguins, x="Flipper Length (mm)", y="Body Mass (g)", color="Species",
            size="Beak Depth (mm)", x_title="Flipper Length (mm)",
            y_title="Body Mass (g)", value_format=",.1f",
        )
    )

st.subheader("Sequential palette")
st.caption(
    "A numeric color column gets the sequential palette: heavier cars burn more fuel "
    "and have more horsepower."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Weight_in_lbs", y="Miles_per_Gallon", color="Horsepower",
            label="Name", x_title="Weight (lbs)", y_title="Miles per gallon",
            value_format=",.1f", x_value_format=",.0f", point_shape="square",
        )
    )

st.subheader("Diverging palette")
st.caption(
    "Fertility against life expectancy in 2005, colored by the change in life expectancy "
    "since 1985: the palette splits at 0 (countries where it fell vs. rose)."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            countries, x="fertility", y="life_expect", color="life_change",
            color_scheme="diverging", color_midpoint=0, color_title="Change since 1985",
            label="country", x_title="Fertility (children per woman)",
            y_title="Life expectancy (years)", value_format=",.1f",
        )
    )

st.subheader("Log scale and labels")
st.caption(
    "Population spans five orders of magnitude, so the x axis is logarithmic. Bubble "
    "size is population too; only the 8 most extreme countries are labeled."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            countries, x="pop", y="life_expect", color="region", size="pop",
            label="country", show_labels=True, max_labels=8, log_x=True,
            x_axis_format="~s", legend_format="~s", color_title="Region",
            size_title="Population", x_title="Population",
            y_title="Life expectancy (years)", value_format=",.1f",
            x_value_format=",.0f", height=450,
        )
    )

st.subheader("Reference lines on both axes")
st.caption(
    "The mean of each axis splits the cars into four quadrants. Lines can also mark a "
    "fixed value or the statistic of a single color group."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            x_title="Horsepower", y_title="Miles per gallon", value_format=",.1f",
            x_value_format=",.0f",
            ref_lines=[
                gph.RefLine("mean", axis="x", label="Mean", show_value=True),
                gph.RefLine("mean", label="Mean", show_value=True),
                gph.RefLine("median", series="Japan", label="Japan median",
                            show_value=True, dash="dotted"),
            ],
        )
    )

st.subheader("Bands and notes")
st.caption(
    "Two bands that cross mark a quadrant: no car here is both powerful and efficient. A note "
    "names the most efficient one."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            x_title="Horsepower", y_title="Miles per gallon", value_format=",.1f",
            x_value_format=",.0f",
            ref_bands=[
                gph.RefBand(start=150, axis="x", label="Powerful"),
                gph.RefBand(start=30, label="Efficient", color="#00A972"),
            ],
            notes=[gph.Note("Mazda GLC", x=65, y=46.6, position="right", distance=25)],
        )
    )

st.subheader("Custom palette")
st.caption(
    "Your own colors instead of the theme palette, e.g. to match a dashboard: one per "
    "category, in order. A reference line of one category takes its color. A Vega "
    "scheme name (\"tableau10\", \"viridis\", \"redblue\"...) also works: see all "
    "of them in the [Vega docs](https://vega.github.io/vega/docs/schemes/)."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            palette=["#264653", "#E76F51", "#2A9D8F"], x_title="Horsepower",
            y_title="Miles per gallon", value_format=",.1f", x_value_format=",.0f",
            ref_lines=[gph.RefLine("median", series="Japan", label="Japan median",
                                   show_value=True)],
        )
    )

st.subheader("No grid, no legend")
st.caption("A lighter look: both grids and the legend hidden.")
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            penguins, x="Beak Length (mm)", y="Beak Depth (mm)", color="Species",
            label="Island", show_grid=False, show_x_grid=False, show_legend=False,
            point_shape="triangle-up", x_title="Beak Length (mm)",
            y_title="Beak Depth (mm)", value_format=",.1f",
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click an origin in the legend to show only its cars, with both axes fitted to "
    "them: Japanese and European cars are crowded in a corner next to the American "
    "ones. Click it again, or an empty spot, to bring back all of them; shift+click "
    "adds more."
)
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            legend_zoom=True, value_format=",.1f", x_value_format=",.0f",
        )
    )

st.subheader("Zoom and pan")
st.caption("Scroll to zoom and drag to pan both axes; double click resets.")
with show_code():
    st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            zoom=True, pan=True, value_format=",.1f", x_value_format=",.0f",
        )
    )

st.subheader("Brush selection")
st.caption(
    "Drag to draw a rectangle: points outside it fade and the range comes back to Python "
    "to filter the data. With pan on, shift+drag pans. Double click clears."
)
with show_code():
    event = st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            brush_name="brush", zoom=True, pan=True, value_format=",.1f",
            x_value_format=",.0f",
        ),
        on_select="rerun",
        selection_mode="brush",
    )
    brush = event.selection["brush"]
    if brush:
        low_hp, high_hp = brush["Horsepower"]
        low_mpg, high_mpg = brush["Miles_per_Gallon"]
        st.dataframe(
            cars[cars["Horsepower"].between(low_hp, high_hp)
                 & cars["Miles_per_Gallon"].between(low_mpg, high_mpg)],
            hide_index=True,
        )

st.subheader("Selection")
st.caption(
    "Click near a point to select it (shift+click for several); the others fade. "
    "Click it again, or an empty spot away from the points, to clear it. The event "
    "returns the row index in the DataFrame."
)
with show_code():
    event = st.altair_chart(
        gph.scatter_chart(
            cars, x="Horsepower", y="Miles_per_Gallon", color="Origin", label="Name",
            selection_name="sel", value_format=",.1f", x_value_format=",.0f",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        rows = [point["index"] for point in event.selection["sel"]]
        st.dataframe(cars.loc[rows], hide_index=True)
