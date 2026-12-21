"""
About page of the gallery: why the package exists and what its users gain.

Sections: tagline, motivation, comparison (one grapharium call against what it would take in
plain Altair), what every chart brings without any setup, how to start, the Playground (the same
charts without code), how to support the project and links. The two
snippets of the comparison are text that is both shown and run (`build_snippet`), so the code on
screen is exactly the one that draws the chart; tests/test_gallery.py checks that both build a
valid spec.

It isn't a chart page: app.py adds it by hand, next to the home.
"""

import ast

import altair as alt
import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from catalog import KOFI_URL, PLAYGROUND_URL, REPO_URL, ROOT, TAGLINE

ASSETS = ROOT / "assets"  # screenshot of the Playground

# The same chart both ways. Short lines: each block goes in half a column.
GPH_SNIPPET = """\
gph.bar_chart(
    life, x="country", y="life_expect",
    sort="descending", max_bars=15,
)"""

ALTAIR_SNIPPET = """\
top = life.nlargest(15, "life_expect")

hover = alt.selection_point(
    on="pointerover",
    clear="pointerout",
    fields=["country"],
    empty=False,
)
y = alt.Y(
    "country:N", sort="-x", title=None,
    axis=alt.Axis(
        ticks=False, domain=False,
    ),
)
x = alt.X(
    "life_expect:Q", title=None,
    axis=alt.Axis(
        format=",.0f", tickCount=5,
        gridDash=[2, 2],
    ),
)
tooltip = [
    alt.Tooltip(
        "country:N", title="Country",
    ),
    alt.Tooltip(
        "life_expect:Q", format=",.2f",
        title="Life expect",
    ),
]
(
    alt.Chart(top)
    .mark_bar(cornerRadiusEnd=3)
    .encode(
        x=x, y=y, tooltip=tooltip,
        opacity=alt.condition(
            hover,
            alt.value(1),
            alt.value(0.7),
        ),
    )
    .add_params(hover)
    .properties(
        width="container", height=400,
    )
    .configure_view(stroke=None)
)"""

# What every chart brings without any setup: (icon, title, description)
FEATURES = [
    (":material/chat_bubble:", "Tooltips",
     "Formatted values and readable titles on every mark, plus any extra columns you ask for."),
    (":material/highlight_mouse_cursor:", "Hover",
     "The bar, point or line closest to the cursor lights up, so you always know what you are reading."),
    (":material/ads_click:", "Clicks reach Python",
     "Pass `selection_name` and a click becomes a Streamlit event your app can react to."),
    (":material/contrast:", "Light and dark",
     "Colors follow the Streamlit theme, and text stays readable in both modes."),
    (":material/zoom_in:", "Zoom and pan",
     "Charts with continuous axes zoom with the wheel and pan by dragging. One flag each."),
    (":material/download:", "Export",
     "`save_image` writes PNG, SVG or JPEG, ready for slides and reports."),
    (":material/cleaning_services:", "Messy data welcome",
     "Missing values, empty tables and a single row draw a sensible chart instead of an error."),
    (":material/sync_alt:", "Jupyter and Streamlit",
     "The same function, the same look, in a notebook or in an app."),
]


@st.cache_data
def load_life() -> pd.DataFrame:
    # Life expectancy by country in 2005 (the same table as the Bar page)
    g = data.gapminder()
    return g[g["year"] == 2005][["country", "life_expect"]]


def build_snippet(code: str, life: pd.DataFrame) -> alt.TopLevelMixin:
    """
    Runs a snippet of the comparison and returns the chart it produces: the value of its last
    expression.

    - code: GPH_SNIPPET or ALTAIR_SNIPPET.
    - life: the life expectancy table both snippets use.
    """
    tree = ast.parse(code)
    last = ast.Expression(tree.body.pop().value)
    scope = {"gph": gph, "alt": alt, "life": life}
    exec(compile(tree, "<snippet>", "exec"), scope)
    return eval(compile(last, "<snippet>", "eval"), scope)


def line_count(code: str) -> int:
    """Lines of code in a snippet (not counting the empty ones)."""
    return sum(1 for line in code.splitlines() if line.strip())


life = load_life()

# --- Tagline and motivation ------------------------------------------------------
st.title(TAGLINE, anchor=False)
st.caption("Professional, interactive charts for data analysts and data scientists.")
with st.container(horizontal=True, gap="small"):
    st.badge("Built on Altair · Vega-Lite", icon=":material/layers:", color="primary")
    st.badge("Jupyter", icon=":material/book:", color="gray")
    st.badge("Streamlit", icon=":material/web:", color="gray")

st.space()
st.subheader("Why this exists", anchor=False)
st.markdown(
    "Exploring data in Python too often means spending more time building charts "
    "than understanding the data. AI assistants can write that code for you, but "
    "generating a new function for every analysis is not practical: each chart starts "
    "from scratch, with its own style and its own quirks."
)
st.markdown(
    "**Grapharium** gives you a simple, practical way to get professional, "
    "good-looking and interactive charts. It builds on [Altair](https://altair-viz.github.io) "
    "(Vega-Lite) and hides the complexity of putting a chart together, so your time "
    "goes into the data, not into the plotting code."
)
st.markdown(
    "Exploring data in Python doesn't have to mean static images, or fighting a "
    "visualization library you never had time to master."
)

# --- Comparison ------------------------------------------------------------------
st.space()
st.subheader(f"One call instead of {line_count(ALTAIR_SNIPPET)} lines", anchor=False)
st.caption("The 15 countries with the longest life expectancy in 2005, both ways.")
left, right = st.columns(2)
with left:
    st.badge("Grapharium · 1 call", icon=":material/bolt:", color="green")
    st.code(GPH_SNIPPET, language="python", wrap_lines=True)
    st.altair_chart(build_snippet(GPH_SNIPPET, life))
with right:
    st.badge(f"Plain Altair · {line_count(ALTAIR_SNIPPET)} lines", icon=":material/code:",
             color="gray")
    st.code(ALTAIR_SNIPPET, language="python", wrap_lines=True)
st.caption(
    "And the plain version still has no Streamlit theme colors, no click events and "
    "no handling of empty or missing data. Every chart in the gallery comes with them."
)

# --- What every chart brings ---------------------------------------------------------
st.space()
st.subheader("Included in every chart", anchor=False)
st.caption("Nothing to configure: it is there from the first line.")
with st.grid(2):
    for icon, title, text in FEATURES:
        with st.container(border=True, height="stretch", gap="small"):
            st.markdown(f"{icon} **{title}**")
            st.caption(text)

# --- How to start ----------------------------------------------------------------
st.space()
st.subheader("Get started", anchor=False)
st.code("pip install grapharium", language="bash")
st.caption(
    "Add the `[ml]` extra (`grapharium[ml]`) for the machine learning charts, "
    "which use scikit-learn."
)
jupyter, streamlit_tab = st.tabs([":material/book: Jupyter", ":material/web: Streamlit"])
with jupyter:
    st.code(
        """\
import grapharium as gph
from altair.datasets import data

gph.enable_theme()  # the package colors, once per notebook
gph.line_chart(data.stocks(), x="date", y="price", series="symbol")""",
        language="python",
    )
with streamlit_tab:
    st.code(
        """\
import streamlit as st
import grapharium as gph
from altair.datasets import data

st.altair_chart(gph.line_chart(data.stocks(), x="date", y="price", series="symbol"))""",
        language="python",
    )

# --- Without code ------------------------------------------------------------------
st.space()
st.subheader("No code? Use the Playground", anchor=False)
st.markdown(
    "The **Grapharium Playground** brings the same charts to anyone with a spreadsheet: "
    "upload a CSV or Excel file (or type the data), pick a chart, adjust it live and "
    "download the image. Nothing to install."
)
with st.container(border=True):
    st.image(
        ASSETS / "playground.png",
        width="stretch",
        link=PLAYGROUND_URL,
        alt="The Playground: chart options on the left, a packed bubble chart and its data table",
    )
st.link_button("Open the Playground", PLAYGROUND_URL, icon=":material/touch_app:", type="primary")

# --- Support -----------------------------------------------------------------------
st.space()
st.subheader("Support the project", anchor=False)
st.markdown(
    "Grapharium is free, open source and maintained in spare time. If it saves you time, "
    "you can buy it a coffee on Ko-fi. Bug reports, chart ideas and pull requests help too."
)

# --- Links -----------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.link_button("Support on Ko-fi", KOFI_URL, icon=":material/favorite:")
    st.link_button("Source on GitHub", REPO_URL, icon=":material/code:")
    st.link_button("Request a chart", f"{REPO_URL}/issues", icon=":material/add_chart:")
    st.page_link("home.py", label="Browse the gallery", icon=":material/grid_view:")
