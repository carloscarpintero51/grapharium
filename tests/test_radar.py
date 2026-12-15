"""Smoke tests for radar_chart."""

import math

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

DF = pd.DataFrame({
    "metric": ["Speed", "Power", "Range", "Price"] * 2,
    "model": ["A"] * 4 + ["B"] * 4,
    "score": [80.0, 55.0, 30.0, 95.0, 40.0, 70.0, 90.0, 20.0],
    "note": list("abcdefgh"),
})


def _layers(spec: dict) -> list[dict]:
    return spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "model"},
    {"series": "model", "selection_name": "sel"},
    {"series": "model", "show_legend": False},
    {"series": "model", "legend_highlight": False},
    {"show_grid": False, "show_value_axis": False, "show_labels": False},
    {"fill": False, "line_width": 0},
    {"show_markers": False, "marker_shape": "diamond", "marker_size": 120},
    {"series": "model", "tooltip_fields": ["note"]},
    {"min_value": 10, "max_value": 100, "rings": 3},
    {"series": "model", "width": 500, "height": 500, "title": "T", "x_title": "Metric",
     "y_title": "Score", "value_format": ",.0f", "axis_format": ".0f",
     "fill_opacity": 0.3},
])
def test_builds_valid_spec(kwargs):
    spec = gph.radar_chart(DF, x="metric", y="score", **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "model", "selection_name": "sel", "show_markers": False},
    {"show_grid": False, "show_value_axis": False, "show_labels": False, "fill": False},
])
def test_compiles_in_vega_lite(kwargs):
    # to_dict() only validates the schema; compiling catches the Vega-Lite errors when merging the
    # scales and axes of the layers
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.radar_chart(DF, x="metric", y="score", **kwargs).to_dict())


def test_params_are_not_duplicated():
    spec = gph.radar_chart(DF, x="metric", y="score", series="model",
                           selection_name="sel").to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 3  # hover, click and legend
    assert all(len(p["views"]) == 1 for p in spec["params"])


def test_every_layer_hides_its_axes():
    # The radar has no Vega axes: if a layer kept its default one, Vega-Lite would fail when
    # merging them (and to_dict() doesn't catch it)
    spec = gph.radar_chart(DF, x="metric", y="score", series="model").to_dict()
    for layer in _layers(spec):
        for channel in ("x", "y"):
            assert layer["encoding"][channel]["axis"] is None


def test_all_layers_share_the_same_scale():
    spec = gph.radar_chart(DF, x="metric", y="score", series="model").to_dict()
    scales = {(layer["encoding"]["x"]["scale"]["range"][0]["expr"],
               layer["encoding"]["y"]["scale"]["range"][0]["expr"])
              for layer in _layers(spec)}
    assert len(scales) == 1  # same radius in all the layers: the radar comes out round


def test_radius_is_the_same_in_x_and_y():
    spec = gph.radar_chart(DF, x="metric", y="score", show_labels=False).to_dict()
    x_range = spec["layer"][0]["encoding"]["x"]["scale"]["range"]
    y_range = spec["layer"][0]["encoding"]["y"]["scale"]["range"]
    radius = [r["expr"].split("-", 1)[1] for r in (x_range[0], y_range[0])]
    assert radius[0] == radius[1]


def test_first_axis_is_at_the_top_and_goes_clockwise():
    spec = gph.radar_chart(DF.iloc[:4], x="metric", y="score", max_value=100).to_dict()
    points = {row["metric"]: row for row in spec["datasets"][
        spec["layer"][-1]["data"]["name"]]}
    speed = points["Speed"]  # first axis: at the top (and negative on screen)
    assert math.isclose(speed["_gph_ux"], 0, abs_tol=1e-9)
    assert math.isclose(speed["_gph_uy"], -0.80)  # 80 of 100
    power = points["Power"]  # second axis: on the right
    assert power["_gph_ux"] > 0 and math.isclose(power["_gph_uy"], 0, abs_tol=1e-9)


def test_values_out_of_range_are_clipped():
    df = DF.assign(score=[200.0, -50.0, 30.0, 95.0] * 2)
    spec = gph.radar_chart(df, x="metric", y="score", min_value=0, max_value=100).to_dict()
    data = spec["datasets"][spec["layer"][-1]["data"]["name"]]
    radii = [math.hypot(row["_gph_ux"], row["_gph_uy"]) for row in data]
    assert max(radii) <= 1 + 1e-9 and min(radii) >= 0


@pytest.mark.parametrize(("rings", "show_grid", "show_value_axis"), [
    (5, True, True), (1, True, False), (3, False, True), (5, False, False),
])
def test_grid_and_ticks_follow_their_options(rings, show_grid, show_value_axis):
    spec = gph.radar_chart(DF, x="metric", y="score", rings=rings, show_grid=show_grid,
                           show_value_axis=show_value_axis).to_dict()
    marks = [layer["mark"] for layer in _layers(spec)]
    kinds = [m["type"] if isinstance(m, dict) else m for m in marks]
    assert ("rule" in kinds) is show_grid  # the radii of the grid
    texts = [layer for layer, kind in zip(_layers(spec), kinds) if kind == "text"]
    tick_layers = [layer for layer in texts
                   if layer["encoding"]["text"]["field"] == "_gph_text"]
    assert len(tick_layers) == (1 if show_value_axis else 0)
    if show_value_axis:
        assert len(spec["datasets"][tick_layers[0]["data"]["name"]]) == rings


def test_axis_labels_follow_show_labels():
    with_labels = gph.radar_chart(DF, x="metric", y="score", show_labels=True).to_dict()
    fields = [layer["encoding"].get("text", {}).get("field")
              for layer in _layers(with_labels)]
    assert "metric" in fields
    without = gph.radar_chart(DF, x="metric", y="score", show_labels=False).to_dict()
    fields = [layer["encoding"].get("text", {}).get("field") for layer in _layers(without)]
    assert "metric" not in fields


def test_labels_leave_room_so_the_radar_does_not_overflow():
    long_names = DF.assign(metric=DF["metric"] + " of the whole fleet")
    spec = gph.radar_chart(long_names, x="metric", y="score").to_dict()
    bare = gph.radar_chart(long_names, x="metric", y="score", show_labels=False).to_dict()
    radius = [s["layer"][0]["encoding"]["x"]["scale"]["range"][0]["expr"]
              for s in (spec, bare)]
    assert radius[0] != radius[1]  # with names, room is reserved for them


def test_marker_shape_and_size_reach_the_mark():
    spec = gph.radar_chart(DF, x="metric", y="score", marker_shape="diamond",
                           marker_size=120).to_dict()
    points = [layer for layer in _layers(spec)
              if isinstance(layer["mark"], dict) and layer["mark"]["type"] == "point"]
    assert points[0]["mark"]["shape"] == "diamond"
    hover_size = points[0]["encoding"]["size"]["condition"]
    hover_size = hover_size[0] if isinstance(hover_size, list) else hover_size
    assert hover_size["value"] == 240  # the marker grows under the cursor
    assert points[0]["encoding"]["size"]["value"] == 120


def test_fill_uses_the_same_color_scale_as_the_line():
    spec = gph.radar_chart(DF, x="metric", y="score", series="model").to_dict()
    fills = [layer["mark"]["fill"]["expr"] for layer in _layers(spec)
             if isinstance(layer["mark"], dict) and "fill" in layer["mark"]]
    assert fills == ["scale('color', datum['_gph_series'])"]


def test_legend_sits_in_the_top_left_corner():
    spec = gph.radar_chart(DF, x="metric", y="score", series="model").to_dict()
    legends = [layer["encoding"]["color"]["legend"] for layer in _layers(spec)
               if "color" in layer.get("encoding", {})]
    assert all(legend == legends[0] for legend in legends)  # a single legend
    assert legends[0]["orient"] == "top-left"


def test_legend_can_be_hidden():
    spec = gph.radar_chart(DF, x="metric", y="score", series="model",
                           show_legend=False).to_dict()
    legends = [layer["encoding"]["color"].get("legend", "missing")
               for layer in _layers(spec) if "color" in layer.get("encoding", {})]
    assert legends and all(legend is None for legend in legends)


def test_auto_max_is_a_round_number():
    spec = gph.radar_chart(DF, x="metric", y="score", rings=1,
                           axis_format=",.0f").to_dict()
    ticks = [layer for layer in _layers(spec)
             if layer["encoding"].get("text", {}).get("field") == "_gph_text"]
    data = spec["datasets"][ticks[0]["data"]["name"]]
    assert data[0]["_gph_text"] == "100"  # maximum 95 -> 100


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row (a single axis)
    DF.iloc[:2],  # two axes: it degenerates into a line, but doesn't fail
    DF.assign(score=np.nan),  # all NaN
    DF.assign(score=0.0),  # all equal (zero range)
    DF.assign(score=-DF["score"]),  # all negative (clipped to the center)
    pd.concat([DF, DF]),  # repeated rows: they are averaged
])
def test_edge_cases(df):
    gph.radar_chart(df, x="metric", y="score", series="model",
                    selection_name="sel").to_dict()


def test_repeated_rows_are_averaged():
    df = pd.concat([DF, DF.assign(score=DF["score"] + 10)])
    spec = gph.radar_chart(df, x="metric", y="score", series="model",
                           max_value=100).to_dict()
    data = spec["datasets"][spec["layer"][-1]["data"]["name"]]
    speed = next(row for row in data if row["metric"] == "Speed")
    assert speed["score"] == 85.0  # (80 + 90) / 2


def test_does_not_modify_input():
    before = DF.copy()
    gph.radar_chart(DF, x="metric", y="score", series="model", tooltip_fields=["note"])
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("kwargs", [
    {"rings": 0}, {"marker_size": -1}, {"line_width": -2}, {"fill_opacity": 1.5},
])
def test_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        gph.radar_chart(DF, x="metric", y="score", **kwargs)


@pytest.mark.parametrize(("kwargs", "field"), [
    ({"series": "model"}, "model"),  # with series, the click returns the series
    ({}, "metric"),  # without series, the axis
])
def test_click_returns_a_field_that_exists_in_the_data(kwargs, field):
    # A field that isn't in the data makes the Streamlit event arrive empty ({"sel": [{}]}), and
    # the spec is built all the same: to_dict() doesn't catch it
    spec = gph.radar_chart(DF, x="metric", y="score", selection_name="sel",
                           **kwargs).to_dict()
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["fields"] == [field]
    rows = spec["datasets"][spec["layer"][-1]["data"]["name"]]
    assert all(field in row for row in rows)


def test_no_voronoi_so_clicking_an_empty_spot_clears_the_selection():
    # Vega-Lite clears the selection bound to the legend when the click does NOT fall on a mark; a
    # voronoi (hover with nearest) covers the whole view and prevents it
    vlc = pytest.importorskip("vl_convert")
    import json

    vega = vlc.vegalite_to_vega(json.dumps(
        gph.radar_chart(DF, x="metric", y="score", series="model",
                        selection_name="sel").to_dict()
    ))
    assert "voronoi" not in json.dumps(vega)


def test_hover_area_is_bigger_than_the_marker():
    spec = gph.radar_chart(DF, x="metric", y="score", marker_size=20).to_dict()
    hit = spec["layer"][-1]["mark"]  # the invisible interaction layer
    assert hit["opacity"] == 0 and hit["size"] >= 400
