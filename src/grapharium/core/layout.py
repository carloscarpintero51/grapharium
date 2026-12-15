"""Size, padding, title and renderer: the last step, shared by every chart."""

import copy
from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core.formatting import ChartWidth

Renderer = Literal["svg", "canvas"]

# Rows of data (adding up all the layers) from which finalize draws on canvas. With little
# data SVG and canvas cost the same, and SVG stays sharp with browser zoom and accessible
# (ARIA per mark); with a lot, canvas redraws 1.5-2 times faster (measured with 2,000 and
# 10,000 points). Streamlit already switches to canvas on its own, but above 2000 marks and
# without counting lines.
CANVAS_MIN_ROWS = 500

# Padding (px). It must be a dict with an explicit "bottom": Streamlit's frontend does
# `padding ||= {}` and fills in a missing bottom with 20px, so without padding (or with
# padding=0, falsy in JS) 20 empty px are left below the chart.
# Charts with axes keep Vega's 5px: autosize="fit" measures text a bit short, and with 0 the
# descenders of the x axis labels ("p", "y") get cut off.
CHART_PADDING = {"top": 5, "right": 5, "bottom": 5, "left": 5}
# No text at the edges (e.g. donut): zero, so it fills its box.
NO_PADDING = {"top": 0, "right": 0, "bottom": 0, "left": 0}


def finalize(
    chart: alt.TopLevelMixin,
    *,
    width: ChartWidth,
    height: int,
    title: str | None = None,
    padding: dict = CHART_PADDING,
) -> alt.TopLevelMixin:
    """
    Applies width, height, padding and title (only if there is one), and picks the renderer.

    width="container" fits the container. In Streamlit, with a fixed width (int), render with
    st.altair_chart(chart, width="content"): the default value ("stretch") replaces the
    spec's width with the container's.

    Renderer: with CANVAS_MIN_ROWS rows or more (adding up the layers) it draws on canvas;
    with fewer, in SVG (Vega's default). If the chart already set one (maps force canvas), it
    is respected. To impose one from outside: with_renderer.
    """
    chart = chart.properties(width=width, height=height, padding=padding)
    if title:
        chart = chart.properties(title=title)
    if get_renderer(chart) is None and data_rows(chart) >= CANVAS_MIN_ROWS:
        chart = with_renderer(chart, "canvas")
    return chart


def with_renderer(chart: alt.TopLevelMixin, renderer: Renderer) -> alt.TopLevelMixin:
    """
    Copy of the chart drawn with `renderer` ("svg" or "canvas"), instead of the one the chart
    picked based on the amount of data.

    It is stored in usermeta.embedOptions, which vega-embed reads in Streamlit and in Jupyter.
    It doesn't affect exporting with save_image. Note: choropleth and surface_map need canvas
    (in SVG the tooltip gets stuck when the cursor leaves the map).
    """
    usermeta = getattr(chart, "usermeta", alt.Undefined)
    usermeta = {} if usermeta is alt.Undefined else copy.deepcopy(dict(usermeta))
    usermeta["embedOptions"] = {**usermeta.get("embedOptions", {}), "renderer": renderer}
    return chart.properties(usermeta=usermeta)


def get_renderer(chart: alt.TopLevelMixin) -> Renderer | None:
    """Renderer set in the chart (usermeta.embedOptions), or None if there isn't one."""
    usermeta = getattr(chart, "usermeta", alt.Undefined)
    if usermeta is alt.Undefined:
        return None
    return dict(usermeta).get("embedOptions", {}).get("renderer")


def data_rows(chart) -> int:
    """
    Rows of data in the chart, adding up those of each layer or view (each DataFrame only once
    even if several layers share it) and the named datasets.
    """
    seen: set[int] = set()

    def rows(data) -> int:
        if id(data) in seen:
            return 0
        seen.add(id(data))
        if isinstance(data, pd.DataFrame):
            return len(data)
        # alt.Data / dict with "values": the list is read without to_dict(), which would walk
        # through every value (in maps, every coordinate)
        values = data.get("values") if isinstance(data, dict) else getattr(data, "values", None)
        return len(values) if isinstance(values, list) else 0

    def walk(obj) -> int:
        if not isinstance(obj, alt.SchemaBase):
            return 0
        total = 0
        data = getattr(obj, "data", alt.Undefined)
        if data is not alt.Undefined:
            total += rows(data)
        datasets = getattr(obj, "datasets", alt.Undefined)
        if isinstance(datasets, dict):
            total += sum(len(v) for v in datasets.values() if isinstance(v, list))
        for attr in ("layer", "hconcat", "vconcat", "concat"):
            sub = getattr(obj, attr, alt.Undefined)
            if isinstance(sub, list):
                total += sum(walk(s) for s in sub)
        return total + walk(getattr(obj, "spec", alt.Undefined))

    return walk(chart)
