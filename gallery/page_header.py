"""
Header of each page of the gallery: icon of the chart to the left of the title and, below, the
description.

    page_header("Dumbbell", "How two values compare within each category")

Title and description must be literal texts: catalog.py reads them with `ast` (without running the
page) for the menu and the cards of the home. The icon is found automatically, by the name of the
calling page (gallery/icons/<category>/<chart>.svg).

It isn't a page: app.py only looks for pages in the folders of each category.
"""

import sys
from pathlib import Path

import streamlit as st

from catalog import icon_path

ICON_SIZE = 64  # px of the icon (the SVGs are square)


def page_header(title: str, caption: str) -> None:
    """
    Draws the icon of the page (if it exists) and the title in a row, and the description below.

    - title: name of the chart (also its name in the menu and the home).
    - caption: what question it answers, in one line.
    """
    # The calling page: Streamlit sets __file__ when running it
    page = sys._getframe(1).f_globals.get("__file__")
    icon = icon_path(Path(page)) if page else None
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        if icon:
            st.image(icon, width=ICON_SIZE)
        st.title(title)
    st.caption(caption)
