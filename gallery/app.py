"""
Chart gallery: streamlit run gallery/app.py

Each page is gallery/<category>/<chart>.py and is the practical example of that chart (real
dataset + variants + selection event). Pages are discovered automatically (catalog.py): creating
the file in the folder of its category is enough. The title of each page in the menu is the one in
its page_header, and each section has its icon.
"""

from pathlib import Path

import streamlit as st

from catalog import load_catalog

ASSETS = Path(__file__).parent / "assets"  # logo (light and dark) and favicon

st.set_page_config(page_title="Grapharium", page_icon=ASSETS / "favicon.png", layout="centered")
# The logo text is black or white: it is chosen by the browser's light/dark mode
mode = "dark" if st.context.theme.type == "dark" else "light"
st.logo(ASSETS / f"logo_{mode}.svg", size="large")

pages = {"": [
    st.Page("home.py", title="Home", icon=":material/home:", default=True),
    st.Page("about.py", title="About", icon=":material/info:"),
]}
for entry in load_catalog():
    # The section label supports Markdown: the icon goes before the name
    section = f"{entry.section.icon} {entry.section.label}"
    pages.setdefault(section, []).append(st.Page(entry.path, title=entry.title))

st.navigation(pages, position="top").run()
