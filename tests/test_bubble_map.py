"""Smoke tests for bubble_map_chart."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.map.bubble_map import _size_legend_values

CITIES = pd.DataFrame({
    "city": ["Madrid", "Paris", "Berlin", "Rome", "London"],
    "lon": [-3.70, 2.35, 13.40, 12.50, -0.13],
    "lat": [40.42, 48.86, 52.52, 41.90, 51.51],
    "population": [3.3, 2.1, 3.6, 2.8, 8.9],
    "growth": [0.5, -0.3, 0.2, -0.8, 1.1],
})
COUNTRIES = pd.DataFrame({
    "country": ["Spain", "FRA", "de", "Brazil", "Japan", "Spain"],
    "sales": [10.0, 20.0, 30.0, 40.0, 50.0, 5.0],
    "score": [1.0, 2.0, 3.0, 4.0, 5.0, 3.0],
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


def _points(**kwargs) -> dict:
    kwargs.setdefault("label", "city")
    return gph.bubble_map_chart(CITIES, "population", **kwargs).to_dict()


def _regions(**kwargs) -> dict:
    return gph.bubble_map_chart(COUNTRIES, "sales", region="country", **kwargs).to_dict()


def _bubbles_layer(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "circle")


def _scale(encoding: dict) -> dict:
    """Scale without the domain (static_domains sets it, see tests/test_domain.py)."""
    return {k: v for k, v in encoding.get("scale", {}).items() if k != "domain"}


def _bubbles(spec: dict) -> list[dict]:
    layer = _bubbles_layer(spec)
    return spec["datasets"][layer["data"]["name"]]


def _compile(spec: dict) -> dict:
    return vlc.vegalite_to_vega(spec)


# ---------- by coordinates ----------

def test_points_one_bubble_per_row_biggest_first():
    spec = _points()
    rows = _bubbles(spec)
    assert [r["city"] for r in rows] == ["London", "Berlin", "Madrid", "Rome", "Paris"]
    assert rows[0]["_gph_lon"] == -0.13 and rows[0]["index"] == 4  # index of df
    layer = _bubbles_layer(spec)
    assert layer["encoding"]["longitude"]["field"] == "_gph_lon"
    assert layer["encoding"]["size"]["scale"] == {"domain": [0, 8.9], "range": [8.0, 1600.0]}
    _compile(spec)


def test_points_without_label_show_coordinates_in_the_tooltip():
    spec = gph.bubble_map_chart(CITIES, "population").to_dict()
    titles = [t["title"] for t in _bubbles_layer(spec)["encoding"]["tooltip"]]
    assert titles[:3] == ["Latitude", "Longitude", "population"]


def test_points_drop_invalid_rows():
    df = pd.DataFrame({"lon": [0, np.nan, 200, 10, 5], "lat": [0, 1, 1, 95, 5],
                       "value": [1, 2, 3, 4, "x"]})
    assert len(_bubbles(gph.bubble_map_chart(df).to_dict())) == 1


def test_albers_usa_drops_points_it_cannot_place():
    df = pd.DataFrame({"lon": [-100, 144.8, -157.9, -149.9, -66.1],  # Guam, PR outside
                       "lat": [40, 13.4, 21.3, 61.2, 18.4], "value": [1, 2, 3, 4, 5]})
    spec = gph.bubble_map_chart(df, geography="us_states").to_dict()
    assert sorted(r["value"] if "value" in r else r["_gph_value"] for r in _bubbles(spec)) \
        == [1, 3, 4]
    assert spec["projection"]["type"] == "albersUsa"
    _compile(spec)


# ---------- by region ----------

def test_regions_aggregate_and_place_bubbles_at_the_centre():
    rows = {r["_gph_name"]: r for r in _bubbles(_regions())}
    assert set(rows) == {"Spain", "France", "Germany", "Brazil", "Japan"}
    assert rows["Spain"]["_gph_value"] == 15.0  # sum by default
    assert rows["France"]["country"] == "FRA"  # exactly as it is in the DataFrame
    assert -10 < rows["Spain"]["_gph_lon"] < 5 and 35 < rows["Spain"]["_gph_lat"] < 45
    rows = {r["_gph_name"]: r for r in _bubbles(_regions(aggregate="mean", color="score"))}
    assert rows["Spain"]["_gph_value"] == 7.5 and rows["Spain"]["_gph_color"] == 2.0


def test_regions_unknown_warn_and_continent_filters():
    df = pd.DataFrame({"country": ["Spain", "Atlantis"], "v": [1, 2]})
    with pytest.warns(UserWarning, match="1 regions are not in the map.*Atlantis"):
        gph.bubble_map_chart(df, "v", region="country")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = _regions(continent="Europe")
    assert {r["_gph_name"] for r in _bubbles(spec)} == {"Spain", "France", "Germany"}
    assert all(l["mark"].get("clip") for l in spec["layer"])
    _compile(spec)


def test_regions_on_a_custom_geography():
    df = pd.DataFrame({"zone": ["Alpha", "beta"], "v": [1, 2]})
    spec = gph.bubble_map_chart(df, "v", region="zone", geography=SQUARES).to_dict()
    rows = {r["_gph_name"]: r for r in _bubbles(spec)}
    assert set(rows) == {"Alpha", "beta"}  # custom map: the name in the DataFrame
    assert rows["Alpha"]["_gph_lon"] == 0.5
    _compile(spec)


# ---------- color and legends ----------

def test_color_repeats_value_with_one_merged_legend():
    layer = _bubbles_layer(_points())
    assert layer["encoding"]["color"]["legend"] is None
    legend = layer["encoding"]["size"]["legend"]
    assert legend["symbolFillColor"] == {"expr": "scale('color', datum.value)"}
    assert legend["values"] == [4.0, 6.0, 8.0]  # nothing below the smallest bubble (2.1)


def test_negative_values_diverge_by_sign_and_size_by_magnitude():
    spec = gph.bubble_map_chart(CITIES, "growth").to_dict()
    layer = _bubbles_layer(spec)
    color = layer["encoding"]["color"]
    assert _scale(color) == {"range": "diverging", "domainMid": 0}
    assert color["legend"] is not None  # two legends: the size is |value|
    assert "expr" not in json.dumps(layer["encoding"]["size"]["legend"])
    rows = _bubbles(spec)
    assert rows[0]["_gph_size"] == 1.1 and rows[1]["_gph_value"] == -0.8
    _compile(spec)


def test_color_column_palette_and_domain():
    layer = _bubbles_layer(_points(color="growth", palette="plasma", reverse_palette=True,
                                   color_scheme="sequential", color_domain=(0, None)))
    color = layer["encoding"]["color"]
    assert color["field"] == "_gph_color" and color["title"] == "growth"
    assert color["scale"] == {"scheme": "plasma", "reverse": True, "domainMin": 0,
                              "clamp": True}
    with pytest.raises(ValueError, match="not a Vega color scheme"):
        _points(palette="nope")


def test_single_color_and_hidden_legend():
    layer = _bubbles_layer(_points(color_scheme="single"))
    assert layer["encoding"]["color"]["field"] == "_gph_theme_color"
    layer = _bubbles_layer(_points(show_legend=False, color="growth"))
    assert layer["encoding"]["size"]["legend"] is None
    assert layer["encoding"]["color"]["legend"] is None


CHANNELS = pd.DataFrame({
    "lon": [-3.7, 2.35, 13.4, 12.5, -0.13, 4.9],
    "lat": [40.42, 48.86, 52.52, 41.9, 51.51, 52.37],
    "sales": [5.0, 3.0, 8.0, 2.0, 6.0, np.nan],
    "channel": ["Store", "Online", "Store", "Partner", "Online", "Store"],
    "zone": [3, 1, 3, 2, 1, 2],
})


def test_categorical_color_by_group_in_input_order():
    spec = gph.bubble_map_chart(CHANNELS, "sales", color="channel").to_dict()
    layer = _bubbles_layer(spec)
    color = layer["encoding"]["color"]
    assert color["type"] == "nominal" and color["field"] == "_gph_color"
    assert color["sort"] == ["Store", "Online", "Partner"]  # order of appearance
    assert not _scale(color)  # the theme's categorical palette (Streamlit changes it)
    assert color["legend"]["symbolType"] == "circle"
    size_legend = layer["encoding"]["size"]["legend"]
    assert size_legend["symbolFillColor"] != {"expr": "scale('color', datum.value)"}
    tips = {t["title"]: t for t in layer["encoding"]["tooltip"]}
    assert tips["channel"]["type"] == "nominal" and "format" not in tips["channel"]
    _compile(spec)


def test_categorical_legend_highlight_on_the_bubbles():
    spec = gph.bubble_map_chart(CHANNELS, "sales", color="channel",
                                selection_name="pick").to_dict()
    legend = next(p for p in spec["params"] if p.get("bind") == "legend")
    assert legend["select"]["fields"] == ["_gph_color"]
    assert legend["views"] == [_bubbles_layer(spec)["name"]]
    opacity = json.dumps(_bubbles_layer(spec)["encoding"]["opacity"])
    assert legend["name"] in opacity and "pick" in opacity
    off = gph.bubble_map_chart(CHANNELS, "sales", color="channel",
                               legend_highlight=False).to_dict()
    assert not any(p.get("bind") == "legend" for p in off.get("params", []))


def test_categorical_palette_numbers_as_groups_and_regions():
    color = _bubbles_layer(gph.bubble_map_chart(
        CHANNELS, "sales", color="zone", color_scheme="categorical", palette="set2",
        reverse_palette=True).to_dict())["encoding"]["color"]
    assert color["type"] == "nominal" and color["sort"] == [1, 2, 3]
    assert _scale(color) == {"scheme": "set2", "reverse": True}
    df = COUNTRIES.assign(group=["EU", "EU", "EU", "LatAm", "Asia", "Other"])
    spec = gph.bubble_map_chart(df, "sales", region="country", color="group").to_dict()
    rows = {r["_gph_name"]: r for r in _bubbles(spec)}
    assert rows["Spain"]["_gph_color"] == "EU"  # the first row of the region
    assert rows["Brazil"]["_gph_color"] == "LatAm"


def test_legend_position():
    legend = _bubbles_layer(_points(legend_position="bottom"))["encoding"]["size"]["legend"]
    assert legend["orient"] == "bottom" and legend["direction"] == "horizontal"


@pytest.mark.parametrize(("low", "high", "values"), [
    (0, 1370, [100, 300, 1000]), (5, 34000, [3000, 10000, 30000]), (0.1, 6.4, [0.6, 2, 6]),
    (0.2, 1, [0.3, 1]), (2.5, 6.4, [4, 6]), (2, 2, [2]), (0, 0, []),
])
def test_size_legend_values(low, high, values):
    assert _size_legend_values(low, high) == pytest.approx(values)


# ---------- extent ----------

def test_extent_data_frames_the_bubbles():
    spec = _points(extent="data")
    lons = [p[0] for p in spec["projection"]["fit"]["geometry"]["coordinates"]]
    lats = [p[1] for p in spec["projection"]["fit"]["geometry"]["coordinates"]]
    assert min(lons) < -3.7 and max(lons) > 13.4 and min(lats) < 40.42
    assert max(lons) - min(lons) < 30  # Europe, not the world
    _compile(spec)


def test_without_basemap_frames_the_bubbles():
    spec = _points(geography=None)
    assert all(l["mark"]["type"] != "geoshape" for l in spec["layer"])
    assert "fit" in spec["projection"]
    _compile(spec)


# ---------- interaction and labels ----------

def test_hover_and_click_on_the_bubbles_layer():
    spec = _regions(selection_name="pick")
    params = {p["name"]: p for p in spec["params"]}
    assert params["pick"]["select"]["fields"] == ["country"]
    assert params["pick"]["select"]["nearest"] is True
    assert params["pick"]["views"] == [_bubbles_layer(spec)["name"]]
    encoding = _bubbles_layer(spec)["encoding"]
    assert "condition" in encoding["opacity"]
    assert "strokeWidth" not in encoding  # the thick outline goes in the hover layer
    hover = next(p["name"] for p in spec["params"] if p["select"].get("on") == "pointerover")
    focus = [l for l in spec["layer"] if l["mark"]["type"] == "circle"][1]
    assert focus["transform"] == [{"filter": {"param": hover, "empty": False}}]
    assert focus["mark"]["strokeWidth"] == 2
    _compile(spec)
    spec = _points(selection_name="pick")
    assert {p["name"]: p for p in spec["params"]}["pick"]["select"]["fields"] == ["index"]


def test_labels_on_top_of_the_biggest_bubbles():
    spec = _points(show_labels=True, max_labels=2)
    shown = [r["city"] for r in _bubbles(spec) if r["_gph_show_label"]]
    assert shown == ["London", "Berlin"]
    text = spec["layer"][-1]
    assert text["mark"]["type"] == "text" and text["encoding"]["text"]["field"] == "city"
    assert "scale('size'" in text["mark"]["dy"]["expr"]
    spec = _regions(show_labels=True)
    assert spec["layer"][-1]["encoding"]["text"]["field"] == "_gph_name"
    _compile(spec)


def test_tooltip_fields_and_titles():
    df = CITIES.assign(when=pd.Timestamp("2024-01-01"))
    spec = gph.bubble_map_chart(df, "population", label="city", color="growth",
                                region_title="City", size_title="People (M)",
                                color_title="Growth", color_format="+.1%",
                                tooltip_fields=["when", "city"]).to_dict()
    tips = _bubbles_layer(spec)["encoding"]["tooltip"]
    assert [t.get("title", t["field"]) for t in tips] == ["City", "People (M)", "Growth",
                                                         "when"]
    assert tips[2]["format"] == "+.1%" and tips[3]["type"] == "temporal"
    _compile(spec)


# ---------- globe: sphere, graticule and rotation ----------

def test_globe_static_drops_the_hidden_side():
    spec = _points(projection="orthographic", show_sphere=True, show_graticule=True,
                   center=(180, 0))
    marks = [(l["mark"]["type"], l["data"]) for l in spec["layer"][:2]]
    assert marks == [("geoshape", {"sphere": True}), ("geoshape", {"graticule": True})]
    assert spec["layer"][1]["mark"]["filled"] is False
    assert spec["projection"]["rotate"] == [-180.0, 0.0, 0]
    assert spec["projection"]["fit"] == {"expr": "{type: 'Sphere'}"}
    assert _bubbles(spec) == []  # Europe is on the other side of the globe
    spec = _points(projection="orthographic", center=(10, 50))
    assert len(_bubbles(spec)) == len(CITIES)
    assert spec["projection"]["rotate"] == [-10.0, -50.0, 0]
    assert "transform" not in _bubbles_layer(spec)
    _compile(spec)


def test_globe_default_center_and_whole_sphere_fit():
    spec = _points(projection="orthographic")
    assert "rotate" not in spec["projection"]  # the whole world: center (0, 0)
    assert spec["projection"]["fit"] == {"expr": "{type: 'Sphere'}"}
    spec = _points(projection="orthographic", continent="Europe")
    assert spec["projection"]["fit"]["type"] == "Feature"  # the extent wins
    _compile(spec)


def _background(spec: dict) -> list[dict]:
    return [f for f in spec["datasets"]["gph_base_map"]
            if f.get("properties", {}).get("gph_background")]


def test_antarctica_only_when_the_whole_sphere_shows():
    # Background land (it isn't a region) on the globe and with the sphere; no border
    for kwargs in ({"projection": "orthographic"}, {"show_sphere": True}):
        spec = _points(**kwargs)
        antarctica = _background(spec)
        assert len(antarctica) == 1
        assert min(p[1] for poly in antarctica[0]["geometry"]["coordinates"]
                   for p in poly[0]) < -80
        land = next(l for l in spec["layer"] if l["data"] == {"name": "gph_base_map"})
        assert land["encoding"]["strokeWidth"]["condition"][0]["value"] == 0
        _compile(spec)
    # Flat maps, one continent or the US map: as always
    for kwargs in ({}, {"projection": "orthographic", "continent": "Europe"},
                   {"geography": "us_states", "projection": "orthographic"}):
        spec = _points(**kwargs)
        assert _background(spec) == []
        land = next(l for l in spec["layer"] if l["data"] == {"name": "gph_base_map"})
        assert "encoding" not in land


def test_rotation_sliders_turn_the_projection_in_the_browser():
    spec = _points(projection="orthographic", center=(180, 0), rotation_sliders=True,
                   show_labels=True)
    params = {p["name"]: p for p in spec["params"]}
    assert params["gph_center_lon"]["value"] == 180
    assert params["gph_center_lon"]["bind"]["input"] == "range"
    assert params["gph_center_lat"]["value"] == 0
    assert spec["projection"]["rotate"] == {"expr": "[-gph_center_lon, -gph_center_lat, 0]"}
    # All the bubbles are in the data; the visible side is filtered in each bubble layer
    assert len(_bubbles(spec)) == len(CITIES)
    for layer in spec["layer"]:
        if layer["mark"]["type"] in ("circle", "text"):
            assert "gph_center_lon" in layer["transform"][0]["filter"]
    _compile(spec)


def test_rotation_sliders_only_longitude_on_flat_projections():
    spec = _points(projection="equalEarth", center=(150, 40), rotation_sliders=True,
                   show_sphere=True)
    names = [p["name"] for p in spec["params"]]
    assert "gph_center_lon" in names and "gph_center_lat" not in names
    assert spec["projection"]["rotate"] == {"expr": "[-gph_center_lon, 0, 0]"}
    assert "transform" not in _bubbles_layer(spec)  # no hidden side
    assert spec["projection"]["fit"] == {"expr": "{type: 'Sphere'}"}
    spec = _points(projection="equalEarth", center=(150, 40))
    assert spec["projection"]["rotate"] == [-150.0, 0.0, 0]
    _compile(spec)


def test_rotation_sliders_survive_streamlit_renaming():
    # The projection and the filter name the sliders inside expressions
    from streamlit.elements.vega_charts import _stabilize_vega_json_spec

    spec = json.dumps(_points(projection="orthographic", rotation_sliders=True),
                      default=str)
    stable = json.loads(_stabilize_vega_json_spec(spec))
    assert {"gph_center_lon", "gph_center_lat"} <= {p["name"] for p in stable["params"]}
    assert vlc.vegalite_to_svg(stable).startswith("<svg")


# ---------- robust data ----------

def test_nan_empty_one_row_and_duplicates():
    empty = gph.bubble_map_chart(CITIES.iloc[:0], "population").to_dict()
    assert _bubbles(empty) == [] and _bubbles_layer(empty)["encoding"]["size"]["legend"] is None
    _compile(empty)
    one = gph.bubble_map_chart(CITIES.iloc[:1], "population", geography=None,
                               show_labels=True).to_dict()
    _compile(one)
    same = gph.bubble_map_chart(CITIES.assign(population=0.0), "population").to_dict()
    assert _bubbles_layer(same)["encoding"]["size"]["scale"]["domain"] == [0, 1]
    _compile(same)
    assert CITIES.columns.tolist() == ["city", "lon", "lat", "population", "growth"]


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"lon": "population"}, "different column"),
    ({"lat": "nope"}, "no .lon. and .nope. columns"),
    ({"label": "nope"}, "not in the DataFrame"),
    ({"color": "city", "color_scheme": "sequential"}, "needs a numeric color column"),
    ({"color_scheme": "categorical"}, "needs a color column"),
    ({"region": "city", "geography": None}, "needs a geography"),
    ({"feature_key": "id"}, "feature_key only applies"),
    ({"projection": "flat"}, "projection must be one of"),
    ({"color_scheme": "rainbow"}, "color_scheme must be one of"),
    ({"continent": "Atlantis"}, "continent must be one of"),
    ({"extent": "everything"}, "extent must be"),
    ({"extent": (10, 0, 5, 20)}, "west < east"),
    ({"size_range": (10, 5)}, "size_range"),
    ({"opacity": 2}, "opacity"),
    ({"max_labels": -1}, "max_labels"),
    ({"center": (200, 0)}, "center must be"),
    ({"center": "Spain"}, "center must be"),
    ({"geography": "us_states", "show_sphere": True}, "show_sphere do not apply"),
    ({"projection": "albersUsa", "rotation_sliders": True}, "rotation_sliders do not"),
])
def test_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        gph.bubble_map_chart(CITIES, "population", **kwargs)


# ---------- label that matches another column ----------

def _labels(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "text")


@pytest.mark.parametrize("label, color", [("lon", None), ("city", "city"),
                                          ("population", "growth")])
def test_points_label_can_be_any_column(label, color):
    spec = gph.bubble_map_chart(CITIES, "population", label=label, color=color,
                                show_labels=True).to_dict()
    assert _labels(spec)["encoding"]["text"]["field"] in (label, "_gph_value")
    _compile(spec)


def test_label_equal_to_value_writes_the_bubble_value():
    spec = _points(label="population", show_labels=True, label_format=".1f")
    text = _labels(spec)["encoding"]["text"]
    assert text["field"] == "_gph_value" and text["format"] == ".1f"
    spec = _regions(label="sales", show_labels=True)
    assert _labels(spec)["encoding"]["text"]["field"] == "_gph_value"
    spain = next(r for r in _bubbles(spec) if r["_gph_name"] == "Spain")
    assert spain["_gph_value"] == 15.0  # the aggregate, not the first row
    _compile(spec)


def test_regions_label_can_be_the_color_column():
    df = COUNTRIES.assign(group=["x", "y", "x", "y", "x", "x"])
    spec = gph.bubble_map_chart(df, "sales", region="country", label="group",
                                color="group", show_labels=True,
                                tooltip_fields=["group"]).to_dict()
    assert _labels(spec)["encoding"]["text"]["field"] == "group"
    assert _bubbles(spec)[0]["group"] in ("x", "y")
    titles = [t.get("title", t["field"]) for t in _bubbles_layer(spec)["encoding"]["tooltip"]]
    assert titles.count("group") == 1  # the group isn't repeated as an extra
    _compile(spec)
