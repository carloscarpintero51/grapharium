"""Automatic renderer (core.finalize) and with_renderer."""

import altair as alt
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import CANVAS_MIN_ROWS, data_rows, get_renderer


def _series(rows: int) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=rows // 2)
    return pd.DataFrame({
        "date": np.tile(dates, 2),
        "series": np.repeat(["A", "B"], len(dates)),
        "value": np.arange(len(dates) * 2, dtype=float),
    })


def _points(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=rows), "y": rng.normal(size=rows)})


@pytest.mark.parametrize("build", [
    lambda rows: gph.line_chart(_series(rows), series="series"),
    lambda rows: gph.scatter_chart(_points(rows)),
])
def test_few_rows_keep_svg_and_many_use_canvas(build):
    assert get_renderer(build(100)) is None  # not set: SVG, Vega's default
    chart = build(CANVAS_MIN_ROWS * 2)
    assert get_renderer(chart) == "canvas"
    assert chart.to_dict()["usermeta"]["embedOptions"]["renderer"] == "canvas"


def test_maps_keep_their_forced_canvas():
    df = pd.DataFrame({"region": ["United States of America"], "value": [1.0]})
    assert get_renderer(gph.choropleth_chart(df, geography="world")) == "canvas"


def test_with_renderer_overrides_and_does_not_mutate():
    chart = gph.scatter_chart(_points(CANVAS_MIN_ROWS * 2))
    svg = gph.with_renderer(chart, "svg")
    assert get_renderer(svg) == "svg"
    assert get_renderer(chart) == "canvas"
    assert get_renderer(gph.with_renderer(gph.scatter_chart(_points(10)), "canvas")) == "canvas"


def test_with_renderer_keeps_other_usermeta():
    chart = alt.Chart(_points(5)).mark_point().properties(
        usermeta={"embedOptions": {"padding": 3}, "note": "x"})
    usermeta = gph.with_renderer(chart, "canvas").to_dict()["usermeta"]
    assert usermeta == {"embedOptions": {"padding": 3, "renderer": "canvas"}, "note": "x"}


def test_data_rows_counts_shared_data_once():
    df = _points(40)
    other = _points(7)
    layered = alt.layer(alt.Chart(df).mark_point(), alt.Chart(df).mark_line(),
                        alt.Chart(other).mark_rule())
    assert data_rows(layered) == 47
    assert data_rows(alt.Chart(df).mark_point().properties(width=10)) == 40
    assert data_rows(alt.Chart({"values": [{"a": 1}, {"a": 2}]}).mark_point()) == 2
    assert data_rows(alt.Chart(_points(0)).mark_point()) == 0
