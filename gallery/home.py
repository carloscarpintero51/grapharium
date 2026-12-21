"""
Home of the gallery: what the package is, a search box and one card per chart.

The cards come from catalog.load_catalog() (title and description of each page), so a new page
shows up here on its own, with its icon if it exists.
"""

import streamlit as st

from catalog import PLAYGROUND_URL, SECTIONS, TAGLINE, load_catalog

ICON_SIZE = 64  # px of the icon of each card (the SVGs are square)
FILTERS = ("home_search", "home_sections")  # keys of the filters that are remembered


def _saved(key: str) -> str:
    """session_state key where a copy of the value of the widget `key` is kept."""
    return f"_saved_{key}"


# Streamlit deletes the state of a widget when a run doesn't draw it (when opening another page),
# so the filter would be lost when coming back to the home. A copy is kept in a key that doesn't
# belong to a widget (those do survive) and restored before drawing it.
for key in FILTERS:
    if key not in st.session_state and _saved(key) in st.session_state:
        st.session_state[key] = st.session_state[_saved(key)]

catalog = load_catalog()
sections = [s for s in SECTIONS if any(e.section == s for e in catalog)]

st.title("Grapharium", anchor=False)
st.markdown(f"**{TAGLINE}**")
st.caption(
    "Interactive charts built only with Altair, ready for Streamlit and Jupyter. "
    "Each page shows one chart with a real dataset, its parameters and the code to copy."
)
st.page_link("about.py", label="Why Grapharium?", icon=":material/arrow_forward:",
             icon_position="right")
with st.container(horizontal=True, gap="small"):
    st.badge(f"{len(catalog)} charts", icon=":material/insert_chart:", color="primary")
    st.badge(f"{len(sections)} categories", icon=":material/category:", color="gray")
    st.badge("import grapharium as gph", icon=":material/code:", color="gray")

st.space()
# For whoever arrives without Python: the same charts, from a spreadsheet
with st.container(border=True, horizontal=True, vertical_alignment="center", gap="medium"):
    with st.container(gap="xxsmall"):
        st.markdown(":material/touch_app: **No code? Try the Playground**")
        st.caption("Upload a CSV or Excel file, pick a chart, adjust it live and download the image.")
    st.link_button("Open the Playground", PLAYGROUND_URL, icon=":material/open_in_new:",
                   icon_position="right", type="primary")

st.space()
query = st.text_input(
    "Search charts",
    key="home_search",
    type="search",
    icon=":material/search:",
    placeholder="Search by name or question, e.g. 'goal', 'over time', 'classifier'",
    live=True,  # filters while typing, after a short pause
    label_visibility="collapsed",
)
selected = st.pills(
    "Categories",
    [s.folder for s in sections],
    key="home_sections",
    selection_mode="single",
    format_func={s.folder: f"{s.icon} {s.label}" for s in sections}.get,
    label_visibility="collapsed",
)
for key in FILTERS:
    st.session_state[_saved(key)] = st.session_state[key]

results = [e for e in catalog if e.matches(query) and (not selected or e.section.folder in selected)]
if query or selected:
    st.caption(f"{len(results)} of {len(catalog)} charts")
if not results:
    st.info(
        "Try fewer or shorter words, or clear the category filter.",
        title="No charts match your search",
        icon=":material/search_off:",
    )

for section in sections:
    entries = [e for e in results if e.section == section]
    if not entries:
        continue
    st.subheader(section.label, anchor=False, icon=section.icon)
    st.caption(section.description)
    # Each card is a cell; height="stretch" evens out the cards of the same row
    with st.grid(3):
        for entry in entries:
            with st.container(border=True, height="stretch", gap="small"):
                if entry.icon:
                    st.image(entry.icon, width=ICON_SIZE)
                st.page_link(
                    entry.path,
                    label=f"**{entry.title}**",
                    icon=":material/arrow_forward:",
                    icon_position="right",
                )
                st.caption(entry.caption)
                st.markdown(f":small[`gph.{entry.function}`]")
