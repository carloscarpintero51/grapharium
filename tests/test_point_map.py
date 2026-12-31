"""Smoke tests for point_map_chart."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.map.point_map import _PIN, _PIN_LEGEND

STORES = pd.DataFrame({
    "store": ["Seattle", "Denver", "Atlanta", "Boston", "Austin"],
    "lon": [-122.33, -104.99, -84.39, -71.06, -97.74],
    "lat": [47.61, 39.74, 33.75, 42.36, 30.27],
    "format": ["Flagship", "Mall", "Outlet", "Mall", "Flagship"],
    "sales": [120.0, 80.0, 45.0, 95.0, 60.0],
    "growth": [0.5, -0.3, 0.2, -0.8, 1.1],
})
COUNTRIES = pd.DataFrame({
    "country": ["Spain", "FRA", "de", "Brazil", "Spain"],
    "status": ["Open", "Soon", "Open", "Closed", "Soon"],
})

SQUARES = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "id": "a", "properties": {"name": "Alpha"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}},
        {"type": "Feature", "id": "b", "properties": {"name": "Beta"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]}},
    ],
}


def _stores(**kwargs) -> dict:
    kwargs.setdefault("label", "store")
    kwargs.setdefault("geography", "us_states")
    return gph.point_map_chart(STORES, **kwargs).to_dict()


def _points_layer(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "point")


def _focus_layer(spec: dict) -> dict:
    """The layer of the point under the cursor (filtered by the hover)."""
    return [l for l in spec["layer"] if l["mark"]["type"] == "point"][1]


def _text_layer(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "text")


def _points(spec: dict) -> list[dict]:
    return spec["datasets"][_points_layer(spec)["data"]["name"]]


def _compile(spec: dict) -> dict:
    return vlc.vegalite_to_vega(spec)


# ---------- by coordinates ----------

def test_one_point_per_row_in_df_order_with_a_single_color():
    spec = _stores()
    rows = _points(spec)
    assert [r["store"] for r in rows] == list(STORES["store"])
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 4]
    layer = _points_layer(spec)
    assert layer["mark"]["shape"] == "circle" and layer["mark"]["size"] == 30
    assert layer["mark"]["filled"] is True
    assert layer["encoding"]["color"]["field"] == "_gph_theme_color"
    assert layer["encoding"]["color"]["legend"] is None
    assert "size" not in layer["encoding"]
    assert spec["projection"]["type"] == "albersUsa"
    _compile(spec)


def test_without_label_the_tooltip_gives_the_coordinates():
    spec = gph.point_map_chart(STORES).to_dict()
    titles = [t["title"] for t in _points_layer(spec)["encoding"]["tooltip"]]
    assert titles == ["Latitude", "Longitude"]


def test_tooltip_with_label_color_and_extra_fields():
    spec = _stores(color="format", tooltip_fields=["sales", "store"],
                   region_title="Store", color_title="Format")
    tooltip = _points_layer(spec)["encoding"]["tooltip"]
    assert [t.get("title", t["field"]) for t in tooltip] == ["Store", "Format", "sales"]
    assert tooltip[2]["type"] == "quantitative"


def test_rows_without_coordinates_or_out_of_range_are_dropped():
    df = STORES.astype({"lon": object})
    df.loc[0, "lon"] = np.nan
    df.loc[1, "lat"] = 120  # out of range
    df.loc[2, "lon"] = "x"
    rows = _points(gph.point_map_chart(df, label="store").to_dict())
    assert [r["store"] for r in rows] == ["Boston", "Austin"]


def test_df_is_not_modified():
    before = STORES.copy()
    _stores(color="format", show_labels=True)
    pd.testing.assert_frame_equal(STORES, before)


def test_albers_usa_drops_points_outside_the_50_states():
    df = pd.concat([STORES, pd.DataFrame({"store": ["San Juan"], "lon": [-66.1],
                                          "lat": [18.47]})], ignore_index=True)
    rows = _points(gph.point_map_chart(df, label="store", geography="us_states").to_dict())
    assert "San Juan" not in [r["store"] for r in rows]


# ---------- color ----------

def test_categorical_color_in_order_of_appearance_with_legend_highlight():
    spec = _stores(color="format")
    layer = _points_layer(spec)
    color = layer["encoding"]["color"]
    assert color["type"] == "nominal" and color["field"] == "_gph_color"
    assert color["sort"] == ["Flagship", "Mall", "Outlet"]
    assert color["legend"]["symbolType"] == "circle"
    assert any(p.get("bind") == "legend" for p in spec["params"])
    _compile(spec)


def test_numeric_color_is_sequential_or_diverging():
    seq = _points_layer(_stores(color="sales"))["encoding"]["color"]
    assert seq["type"] == "quantitative" and "domainMid" not in seq["scale"]
    div = _points_layer(_stores(color="growth"))["encoding"]["color"]
    assert div["scale"]["domainMid"] == 0


@pytest.mark.parametrize("palette", ["plasma", ["#000000", "#ffffff"]])
def test_custom_palette(palette):
    spec = _stores(color="sales", palette=palette, reverse_palette=True)
    scale = _points_layer(spec)["encoding"]["color"]["scale"]
    assert scale.get("scheme") == "plasma" or scale.get("range") == ["#000000", "#ffffff"]
    assert scale["reverse"] is True
    _compile(spec)


def test_categorical_palette():
    spec = _stores(color="format", palette="set2")
    assert _points_layer(spec)["encoding"]["color"]["scale"]["scheme"] == "set2"


def test_single_ignores_the_color_column():
    color = _points_layer(_stores(color="format", color_scheme="single"))["encoding"]["color"]
    assert color["field"] == "_gph_theme_color"


def test_rows_without_color_are_dropped():
    df = STORES.assign(format=["Flagship", None, "Outlet", "Mall", None])
    rows = _points(gph.point_map_chart(df, label="store", color="format").to_dict())
    assert [r["store"] for r in rows] == ["Seattle", "Atlanta", "Boston"]


@pytest.mark.parametrize("position", ["right", "bottom", "left", "top"])
def test_show_legend_and_position(position):
    legend = _points_layer(_stores(color="format", legend_position=position))[
        "encoding"]["color"]["legend"]
    assert legend["orient"] == position
    off = _stores(color="format", show_legend=False)
    hidden = _points_layer(off)
    assert not any(p.get("bind") == "legend" for p in off.get("params", []))
    assert hidden["encoding"]["color"]["legend"] is None


def test_numeric_legend_format():
    legend = _points_layer(_stores(color="sales", legend_format="$.2s"))[
        "encoding"]["color"]["legend"]
    assert legend["format"] == "$.2s"


# ---------- marker ----------

@pytest.mark.parametrize("marker", ["square", "diamond", "triangle-up", "triangle-down",
                                    "cross", "M0,-1L1,1L-1,1Z"])
def test_marker_shapes(marker):
    spec = _stores(marker=marker, marker_size=80, color="format")
    layer = _points_layer(spec)
    assert layer["mark"]["shape"] == marker and layer["mark"]["size"] == 80
    assert layer["encoding"]["color"]["legend"]["symbolType"] == marker
    _compile(spec)


def test_pin_marker_points_with_its_tip_and_is_centered_in_the_legend():
    spec = _stores(marker="pin", color="format", show_labels=True, marker_size=100)
    layer = _points_layer(spec)
    assert layer["mark"]["shape"] == _PIN and _PIN.startswith("M0,0")
    assert layer["encoding"]["color"]["legend"]["symbolType"] == _PIN_LEGEND
    assert _text_layer(spec)["mark"]["dy"] == -(1.5 * 10 + 2)  # above the head
    _compile(spec)


def test_hollow_markers_keep_the_color_on_the_stroke():
    spec = _stores(filled=False)
    for layer in (_points_layer(spec), _focus_layer(spec)):
        assert layer["mark"]["filled"] is False
        assert "stroke" not in layer["mark"] and "stroke" not in layer["encoding"]
    assert _points_layer(spec)["mark"]["strokeWidth"] == 1.5
    assert _focus_layer(spec)["mark"]["strokeWidth"] == 3.5


def test_filled_markers_have_a_thin_outline_thicker_on_hover():
    spec = _stores()
    assert _points_layer(spec)["mark"]["strokeWidth"] == 0.5
    focus = _focus_layer(spec)
    assert focus["mark"]["strokeWidth"] == 2
    hover = next(p["name"] for p in spec["params"] if p["select"].get("on") == "pointerover")
    assert focus["transform"] == [{"filter": {"param": hover, "empty": False}}]
    # No conditional strokeWidth: it would re-encode all the points on each movement
    assert "strokeWidth" not in json.dumps(_points_layer(spec)["encoding"])


# ---------- labels ----------

def test_labels_above_each_point_and_max_labels_in_df_order():
    spec = _stores(show_labels=True, max_labels=2)
    text = _text_layer(spec)
    assert text["encoding"]["text"]["field"] == "store"
    assert text["mark"]["dy"] < 0
    rows = spec["datasets"][text["data"]["name"]]
    assert [r["store"] for r in rows if r["_gph_show_label"]] == ["Seattle", "Denver"]
    _compile(spec)


def test_points_with_empty_label_are_not_labeled():
    df = STORES.assign(store=["Seattle", None, "Atlanta", None, "Austin"])
    spec = gph.point_map_chart(df, label="store", show_labels=True, max_labels=2).to_dict()
    rows = _points(spec)
    assert [r["store"] for r in rows if r["_gph_show_label"]] == ["Seattle", "Atlanta"]


def test_labels_outside_the_frame_do_not_count():
    spec = _stores(show_labels=True, max_labels=1, extent=(-110, 25, -60, 50))
    rows = _points(spec)
    assert [r["store"] for r in rows if r["_gph_show_label"]] == ["Denver"]


# ---------- by region ----------

def test_regions_one_point_per_region_first_row_and_warning():
    df = pd.concat([COUNTRIES, pd.DataFrame({"country": ["Atlantis"],
                                             "status": ["Open"]})], ignore_index=True)
    with pytest.warns(UserWarning, match="Atlantis"):
        spec = gph.point_map_chart(df, region="country", color="status",
                                   show_labels=True).to_dict()
    rows = _points(spec)
    assert [r["_gph_name"] for r in rows] == ["Spain", "France", "Germany", "Brazil"]
    assert rows[0]["_gph_color"] == "Open"  # the first row of Spain
    assert _text_layer(spec)["encoding"]["text"]["field"] == "_gph_name"
    params = {p["name"]: p for p in gph.point_map_chart(
        COUNTRIES, region="country", selection_name="pick").to_dict()["params"]}
    assert params["pick"]["select"]["fields"] == ["country"]
    _compile(spec)


def test_regions_in_a_continent_and_custom_geography():
    rows = _points(gph.point_map_chart(COUNTRIES, region="country",
                                       continent="Europe").to_dict())
    assert {r["_gph_name"] for r in rows} == {"Spain", "France", "Germany"}
    custom = pd.DataFrame({"zone": ["Alpha", "Beta"], "kind": ["x", "y"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = gph.point_map_chart(custom, region="zone", geography=SQUARES,
                                   feature_key="name", color="kind").to_dict()
    assert [r["_gph_name"] for r in _points(spec)] == ["Alpha", "Beta"]


# ---------- interaction ----------

def test_selection_by_index_and_opacity_feedback():
    spec = _stores(color="format", selection_name="pick")
    layer = _points_layer(spec)
    params = {p["name"]: p for p in spec["params"]}
    assert params["pick"]["select"]["fields"] == ["index"]
    assert params["pick"]["select"]["nearest"] is True
    assert "condition" in layer["encoding"]["opacity"]
    _compile(spec)


def test_index_column_name_avoids_clashes():
    df = STORES.assign(index=range(5))
    spec = gph.point_map_chart(df, label="store", selection_name="pick").to_dict()
    params = {p["name"]: p for p in spec["params"]}
    assert params["pick"]["select"]["fields"] == ["_gph_index"]


def test_datetime_index_reaches_the_click_as_text():
    df = STORES.set_index(pd.date_range("2026-01-01", periods=5))
    rows = _points(gph.point_map_chart(df, label="store", selection_name="pick").to_dict())
    assert rows[0]["index"] == "2026-01-01T00:00:00"


# ---------- extent and base map ----------

def test_extent_data_and_no_basemap():
    spec = _stores(extent="data")
    assert spec["layer"][0]["mark"]["clip"] is True
    bare = gph.point_map_chart(STORES, geography=None).to_dict()
    assert [l["mark"]["type"] for l in bare["layer"]] == ["point", "point"]
    _compile(bare)


def test_land_color_and_border_width():
    land = _stores(land_color="#eeeeee", border_width=0)["layer"][0]["mark"]
    assert land["fill"] == "#eeeeee" and land["fillOpacity"] == 1
    assert land["strokeWidth"] == 0


# ---------- edge data ----------

@pytest.mark.parametrize("df", [
    STORES.iloc[:0],
    STORES.iloc[:1],
    STORES.assign(lon=-100.0, lat=40.0),  # all at the same place
    STORES.assign(lon=np.nan),
])
def test_edge_data(df):
    spec = gph.point_map_chart(df, label="store", color="format", show_labels=True,
                               extent="data", geography="us_states").to_dict()
    _compile(spec)


def test_width_title_and_height():
    spec = _stores(width=500, height=300, title="Stores")
    assert spec["width"] == 500 and spec["height"] == 300
    assert "Stores" in str(spec["title"])


# ---------- errors ----------

@pytest.mark.parametrize("kwargs, match", [
    ({"marker": "star"}, "marker"),
    ({"marker_size": 0}, "marker_size"),
    ({"opacity": 2}, "opacity"),
    ({"color_scheme": "categorical"}, "needs a color column"),
    ({"color": "format", "color_scheme": "sequential"}, "numeric"),
    ({"lon": "x"}, "no 'x' and 'lat'"),
    ({"label": "missing"}, "not in the DataFrame"),
    ({"show_labels": True, "label": None}, "show_labels"),
    ({"continent": "Europe"}, "continent"),
    ({"max_labels": -1}, "max_labels"),
    ({"legend_position": "middle"}, "legend_position"),
    ({"palette": "not-a-scheme", "color": "format"}, "palette"),
])
def test_errors(kwargs, match):
    kwargs.setdefault("geography", "us_states")
    with pytest.raises(ValueError, match=match):
        gph.point_map_chart(STORES, **kwargs)


def test_label_can_be_the_color_column():
    spec = _stores(label="format", color="format", show_labels=True,
                   tooltip_fields=["format", "sales"])
    rows = _points(spec)
    assert rows[0]["format"] == "Flagship" and rows[0]["_gph_color"] == "Flagship"
    titles = [t.get("title", t["field"]) for t in _points_layer(spec)["encoding"]["tooltip"]]
    assert titles == ["format", "format", "sales"]  # name and group; without repeating the extra
    _compile(spec)
