"""Tests for the common building blocks (core)."""

import altair as alt
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import (
    add_params,
    build_tooltip,
    click_selection,
    enable_theme,
    escape_field,
    finalize,
    hover_selection,
    scale_selection,
    to_long,
    top_n_mask,
)

DF = pd.DataFrame({"x": [1, 2, 3, 4], "y": [10, -30, 5, 20]})


def test_top_n_mask():
    assert top_n_mask(DF["y"], 2).tolist() == [False, True, False, True]
    assert top_n_mask(DF["y"], None).all()
    assert not top_n_mask(DF["y"], 0).any()


def test_optional_params_are_none_when_disabled():
    assert scale_selection(zoom=False, pan=False) is None
    assert click_selection(None, "x") is None


def test_chart_with_all_params_is_valid_vega_lite():
    # to_dict() validates the spec against the Vega-Lite schema
    chart = alt.Chart(DF).mark_point().encode(
        x="x:Q", y="y:Q", tooltip=build_tooltip([alt.Tooltip("x:Q")], ["y"]),
    )
    chart = add_params(
        chart, hover_selection("x"), click_selection("sel", "x"),
        scale_selection(zoom=True, pan=False), None,
    )
    spec = finalize(chart, width="container", height=300, title="Test").to_dict()
    assert spec["width"] == "container"
    assert spec["title"] == "Test"
    assert len(spec["params"]) == 3


def test_selections_accept_several_fields():
    # A heatmap cell is identified by its x and its y
    assert hover_selection(["x", "y"], nearest=False).param.select.fields == ["x", "y"]
    assert click_selection("sel", ["x", "y"]).param.select.fields == ["x", "y"]
    assert click_selection("sel", "x").param.select.fields == ["x"]


def test_escape_field():
    assert escape_field("price.usd") == r"price\.usd"
    assert escape_field("a[0]") == r"a\[0\]"
    assert escape_field("plain name") == "plain name"


def test_to_long():
    wide = pd.DataFrame({"month": ["Jan"], "sales": [100], "costs": [60]})
    long = to_long(wide, "month")
    assert long.columns.tolist() == ["month", "series", "value"]
    assert len(long) == 2


def test_theme_registers():
    enable_theme()
    assert alt.theme.active == "grapharium"
    alt.theme.enable("default")


def test_click_selection_radius_limits_nearest_and_clears_far_clicks():
    from grapharium.core import click_selection
    plain = click_selection("s", "x", nearest=True).param.to_dict()["select"]
    assert "<=" not in plain["on"]  # without radius, any distance counts
    near = click_selection("s", "x", nearest=True, radius=12).param.to_dict()["select"]
    assert "isVoronoi" in near["on"] and "<= 12" in near["on"]
    assert near["clear"] == f"click[!({near['on'][6:-1]})]"


def test_click_toggles_the_only_selected_item():
    from grapharium.core import click_selection, escape_field
    sel = click_selection("pick", [escape_field("price.usd"), "kind"], nearest=True)
    toggle = sel.param.to_dict()["select"]["toggle"]
    assert toggle.startswith("event.shiftKey || (length(data(\"pick_store\")) == 1")
    assert '["price.usd"]' in toggle and '["kind"]' in toggle  # the unescaped name
    assert "values[1]" in toggle
    # Also without nearest: in a treemap or a heatmap the marks fill the canvas
    plain = click_selection("pick", "x").param.to_dict()["select"]
    assert "pick_store" in plain["toggle"] and "nearest" not in plain


@pytest.mark.parametrize("nearest", [False, True])
def test_click_off_the_data_clears(nearest):
    from grapharium.core import click_selection
    sel = click_selection("pick", "x", nearest=nearest).param.to_dict()["select"]
    off = sel["clear"].removeprefix("click[").removesuffix("], dblclick")
    assert "'axis'" in off and "'group'" in off and "'legend') < 0" in off
    # The same clicks don't pick anything, nor do those on the legend (which don't touch the
    # selection)
    assert sel["on"].startswith(f"click[!({off})") and "'legend') >= 0" in sel["on"]


def test_click_radius_covers_the_mark():
    from grapharium.core import click_radius
    assert click_radius(0) == 10
    assert click_radius(400) == round((400 / 3.141592653589793) ** 0.5 + 10, 1)


@pytest.mark.parametrize("build, radius", [
    (lambda: gph.point_map_chart(pd.DataFrame({"lon": [0, 1], "lat": [0, 1]}),
                                 selection_name="s"), True),
    (lambda: gph.bubble_map_chart(pd.DataFrame({"lon": [0, 1], "lat": [0, 1], "v": [1, 2]}),
                                  "v", selection_name="s"), True),
    (lambda: gph.scatter_chart(pd.DataFrame({"x": [1, 2], "y": [3, 4]}),
                               selection_name="s"), True),
    (lambda: gph.line_chart(pd.DataFrame({"date": ["2026-01-01", "2026-02-01"],
                                            "value": [1, 2]}), selection_name="s"), False),
])
def test_charts_with_nearest_click_can_be_cleared(build, radius):
    spec = build().to_dict()
    select = next(p for p in spec["params"] if p["name"] == "s")["select"]
    assert "toggle" in select
    assert "clear" in select
    assert ("sqrt(" in select["clear"]) == radius
