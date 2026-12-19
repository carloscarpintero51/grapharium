"""Smoke tests for choropleth_chart and its geometries (map/_geo.py)."""

import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.map import _geo
from grapharium.map.choropleth import _nice_classes

COUNTRIES = pd.DataFrame({
    "country": ["Spain", "FRA", "de", "Brazil", "United States", "Korea, Rep.", "Japan"],
    "value": [83.3, 82.5, 81.0, 75.9, 78.5, 83.0, 84.5],
    "change": [1.0, -2.0, 0.5, -1.5, 2.0, 3.0, -0.5],
    "code": ["ES", "FR", "DE", "BR", "US", "KR", "JP"],
})
STATES = pd.DataFrame({
    "state": ["California", "TX", "US-NY", 12, "06"],  # 12 = FIPS of Florida; "06" = CA
    "value": [10.0, 20.0, 30.0, 40.0, 50.0],
})

# Custom GeoJSON: two squares with the winding direction of RFC 7946 (counterclockwise outer
# ring), the opposite of what d3 requires
SQUARES = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "id": "a", "properties": {"name": "Alpha", "code": 1},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}},
        {"type": "Feature", "id": "b", "properties": {"name": "Beta", "code": 2},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]}},
        {"type": "Feature", "properties": {"name": "Point"},
         "geometry": {"type": "Point", "coordinates": [5, 5]}},  # ignored
    ],
}
# The same shape as quantized TopoJSON: arcs as deltas and a transform
TOPOLOGY = {
    "type": "Topology",
    "transform": {"scale": [0.5, 0.5], "translate": [0, 0]},
    "arcs": [
        [[2, 0], [0, 2]],            # (1,0) -> (1,1): shared border
        [[2, 2], [-2, 0], [0, -2], [2, 0]],  # (1,1) -> (0,1) -> (0,0) -> (1,0)
        [[2, 0], [2, 0], [0, 2], [-2, 0]],   # (1,0) -> (2,0) -> (2,1) -> (1,1)
    ],
    "objects": {"zones": {"type": "GeometryCollection", "geometries": [
        {"type": "Polygon", "id": "a", "arcs": [[0, 1]], "properties": {"name": "Alpha"}},
        {"type": "Polygon", "id": "b", "arcs": [[2, ~0]], "properties": {"name": "Beta"}},
    ]}},
}


def _spec(df=COUNTRIES, **kwargs) -> dict:
    kwargs.setdefault("region", "country" if df is COUNTRIES else "region")
    return gph.choropleth_chart(df, **kwargs).to_dict()


def _features(spec: dict) -> list[dict]:
    """The regions of the map: the data of the spec (inline, one Feature per region)."""
    data = spec["data"]
    return data["values"] if "values" in data else spec["datasets"][data["name"]]


def _layer(spec: dict, i: int) -> dict:
    return spec["layer"][i]


def _with_data(spec: dict) -> dict:
    return {f["_gph_name"]: f for f in _features(spec) if f["_gph_has_data"]}


def _compile(spec: dict) -> dict:
    return vlc.vegalite_to_vega(spec)


# ---------- join with the package maps ----------

def test_world_matches_names_codes_and_variants():
    data = _with_data(_spec())
    assert set(data) == {"Spain", "France", "Germany", "Brazil",
                         "United States of America", "South Korea", "Japan"}
    assert data["France"]["country"] == "FRA"  # the value exactly as it is in the DataFrame
    assert data["France"]["_gph_value"] == 82.5


def test_states_match_postal_iso_and_fips():
    df = STATES.rename(columns={"state": "region"})
    data = _with_data(_spec(df, geography="us_states"))
    assert data["Florida"]["_gph_value"] == 40.0
    assert data["Texas"]["_gph_value"] == 20.0
    assert data["New York"]["_gph_value"] == 30.0
    assert data["California"]["_gph_value"] == 30.0  # "California" and "06": the mean
    assert len(_features(_spec(df, geography="us_states"))) == 51


def test_unknown_regions_warn_and_are_left_out():
    df = pd.DataFrame({"region": ["Spain", "Atlantis", "Mordor"], "value": [1, 2, 3]})
    with pytest.warns(UserWarning, match="2 regions are not in the map.*Atlantis"):
        data = _with_data(_spec(df))
    assert set(data) == {"Spain"}


def test_every_builtin_alias_points_to_one_region():
    for name in _geo.BUILTIN:
        owners = {}
        for region in _geo.builtin_regions(name):
            for key in region.keys.values():
                owners.setdefault(key, set()).add(region.id)
        assert all(len(ids) == 1 for ids in owners.values()), name


def test_normalize_key():
    assert _geo.normalize_key("Côte d'Ivoire") == _geo.normalize_key("cote divoire")
    assert _geo.normalize_key("The Gambia") == _geo.normalize_key("Gambia")
    assert {_geo.normalize_key(v) for v in (6, 6.0, "6", "06", np.int64(6))} == {"6"}
    assert _geo.normalize_key(None) == _geo.normalize_key(float("nan")) == ""


# ---------- extent ----------

def test_world_default_projection_is_not_rotated():
    spec = _spec()
    assert spec["projection"] == {"type": "equalEarth"}
    assert len(_features(spec)) > 200  # the whole world, with the countries without data


def test_us_states_use_albers_usa():
    df = STATES.rename(columns={"state": "region"})
    assert _spec(df, geography="us_states")["projection"]["type"] == "albersUsa"


def test_continent_filters_frames_and_clips():
    spec = _spec(continent="Europe")
    names = {f["_gph_name"] for f in _features(spec)}
    assert {"Spain", "France", "Germany"} <= names
    assert not names & {"Brazil", "Japan"}  # rows of other continents: no warning
    projection = spec["projection"]
    assert projection["fit"]["geometry"]["type"] == "MultiPoint"
    assert projection["rotate"][0] == -10.0  # centered on the continent
    assert all(l["mark"].get("clip") for l in spec["layer"])
    _compile(spec)


def test_several_continents_and_extent():
    spec = _spec(continent=["Europe", "Asia"])
    assert {f["_gph_name"] for f in _features(spec)} >= {"Spain", "Japan"}
    spec = _spec(extent=(-10, 35, 30, 60), projection="mercator")
    lons = [p[0] for p in spec["projection"]["fit"]["geometry"]["coordinates"]]
    assert (min(lons), max(lons)) == (-10, 30)
    assert spec["projection"]["type"] == "mercator"


def test_show_missing_false_draws_only_regions_with_data():
    features = _features(_spec(show_missing=False))
    assert len(features) == 7 and all(f["_gph_has_data"] for f in features)


# ---------- color ----------

def test_auto_scheme_sequential_or_diverging():
    scale = _layer(_spec(), 1)["encoding"]["color"]["scale"]
    assert "domainMid" not in scale
    scale = _layer(_spec(value="change"), 1)["encoding"]["color"]["scale"]
    assert scale["range"] == "diverging" and scale["domainMid"] == 0


def test_palette_reverse_and_domain():
    scale = _layer(_spec(palette="oranges", reverse_palette=True, color_domain=(70, None)),
                   1)["encoding"]["color"]["scale"]
    assert scale == {"scheme": "oranges", "reverse": True, "domainMin": 70, "clamp": True}
    with pytest.raises(ValueError, match="not a Vega color scheme"):
        _spec(palette="nope")


@pytest.mark.parametrize(("low", "high", "wanted"),
                         [(0.0011, 0.0145, 5), (0, 100, 5), (3, 97, 4), (50, 51, 3),
                          (-12, 7, 6)])
def test_nice_classes_close_to_wanted(low, high, wanted):
    step, start, count = _nice_classes(low, high, wanted)
    assert start <= low and start + count * step >= high
    assert abs(count - wanted) <= 2


def test_color_bins_index_and_legend():
    spec = _spec(color_bins=4, legend_position="right")
    color = _layer(spec, 1)["encoding"]["color"]
    legend = color["legend"]
    n = len(legend["values"])
    assert legend["type"] == "symbol" and legend["values"] == list(range(n))[::-1]
    assert color["scale"]["domain"] == [0, n - 1]
    data = _with_data(spec)
    assert data["Brazil"]["_gph_color"] == 0 and data["Japan"]["_gph_color"] == n - 1
    _compile(spec)


def test_color_breaks_clamp_outside_values_and_diverging_mid():
    spec = _spec(value="change", color_breaks=[-1, 0, 1, 2])
    data = _with_data(spec)
    assert data["France"]["_gph_color"] == 0  # -2 < -1: first class
    assert data["South Korea"]["_gph_color"] == 2  # 3 > 2: last class
    scale = _layer(spec, 1)["encoding"]["color"]["scale"]
    assert scale["domainMid"] == 0.5  # 0 is the limit between class 0 and class 1
    legend = _layer(spec, 1)["encoding"]["color"]["legend"]
    assert "−1.00 – 0.00" in legend["labelExpr"]


@pytest.mark.parametrize("chart, scale, number_format, text_width", [
    ("choropleth", 100_000, "$,.0f", 67),  # "$100,000" every 68 px
    ("bubble_map", 1_000, ",.0f", 40),     # "1,000" every 45 px
    ("point_map", 1_000, ",.0f", 40),
])
def test_gradient_legend_numbers_keep_a_gap(chart, scale, number_format, text_width):
    # Vega hides the numbers that overlap, but the ones that barely fit were drawn touching
    values = [0.47 * scale, 4.875 * scale]
    df = pd.DataFrame({"region": ["Alpha", "Beta"], "value": values, "growth": values,
                       "lon": [0.5, 1.5], "lat": [0.5, 0.5]})
    options = ({"geography": SQUARES} if chart == "choropleth"
               else {"color": "growth", "color_scheme": "sequential"})
    spec = getattr(gph, f"{chart}_chart")(
        df, legend_position="bottom", legend_format=number_format, width=900, **options).to_dict()
    spec["config"]["legend"] = {"labelFontSize": 16}  # `text_width` is at this size

    # The gradient has all its numbers in one group; the size legend, one group per bubble
    groups = re.findall(r'role-legend-label"[^>]*>(.*?)</g>', vlc.vegalite_to_svg(spec), re.DOTALL)
    labels = max((re.findall(r"<text[^>]*>", group) for group in groups), key=len)
    centers = [float(re.search(r"translate\(([-\d.]+)", text)[1])
               for text in labels if 'opacity="0"' not in text]
    assert len(centers) >= 2
    assert min(b - a for a, b in zip(centers, centers[1:])) - text_width >= 10


def test_hidden_legend():
    assert _layer(_spec(show_legend=False), 1)["encoding"]["color"]["legend"] is None


# ---------- interaction and labels ----------

def test_hover_and_click_on_the_data_layer_only():
    spec = _spec(selection_name="pick")
    params = {p["name"]: p for p in spec.get("params", [])}
    assert params["pick"]["select"]["fields"] == ["country"]
    assert params["pick"]["views"] == [_layer(spec, 1)["name"]]
    encoding = _layer(spec, 1)["encoding"]
    assert "opacity" in encoding
    # Outline on the region itself, drawn on top (no layer that covers the pointer)
    hover = next(n for n, p in params.items() if p["select"]["on"] == "pointerover")
    for channel in ("stroke", "strokeWidth", "order"):
        assert encoding[channel]["condition"][0]["param"] == hover
    assert len(spec["layer"]) == 2
    assert "params" not in _layer(spec, 0)  # no data: they can't be selected
    _compile(spec)


def test_tooltip_titles_and_extra_fields():
    df = COUNTRIES.assign(when=pd.Timestamp("2024-01-01"))
    spec = _spec(df, region="country", region_title="Country", color_title="Years",
                 tooltip_fields=["code", "change", "when"])
    tips = {t.get("title", t["field"]): t for t in _layer(spec, 1)["encoding"]["tooltip"]}
    assert {"Country", "Years", "code"} <= set(tips)
    assert [tips[f]["type"] for f in ("code", "change", "when")] == [
        "nominal", "quantitative", "temporal"]
    _compile(spec)
    missing = _layer(spec, 0)["encoding"]["tooltip"]
    assert missing[1]["field"] == "_gph_missing"
    assert {f["_gph_missing"] for f in _features(spec) if not f["_gph_has_data"]} == {"No data"}


def test_labels_max_labels_and_label_column():
    spec = _spec(show_labels=True, max_labels=2, label="code")
    shown = [f["_gph_name"] for f in _features(spec) if f.get("_gph_show_label")]
    assert sorted(shown) == ["Brazil", "United States of America"]  # the 2 largest ones
    text = spec["layer"][-1]
    assert text["mark"]["type"] == "text" and text["encoding"]["text"]["field"] == "code"
    assert "luminance(scale('color'" in json.dumps(text["encoding"]["color"])
    _compile(spec)


# ---------- robust data ----------

def test_nan_empty_one_row_and_duplicates():
    df = pd.DataFrame({"region": ["Spain", "Spain", "France", None, "Italy"],
                       "value": [1.0, 3.0, np.nan, 5.0, "x"]})
    data = _with_data(_spec(df))
    assert data == {"Spain": data["Spain"]} and data["Spain"]["_gph_value"] == 2.0
    assert _with_data(_spec(df, aggregate="count"))["Spain"]["_gph_value"] == 2
    empty = _spec(pd.DataFrame({"region": [], "value": []}))
    assert not _with_data(empty)
    assert _layer(empty, 1)["encoding"]["color"]["legend"] is None
    _compile(empty)
    one = _spec(pd.DataFrame({"region": ["Peru"], "value": [5]}), color_bins=3)
    _compile(one)
    assert COUNTRIES.columns.tolist() == ["country", "value", "change", "code"]  # unchanged


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"region": "value"}, "must be different"),
    ({"projection": "flat"}, "projection must be one of"),
    ({"continent": "Atlantis"}, "continent must be one of"),
    ({"geography": "us_states", "continent": "Europe"}, "only applies to geography='world'"),
    ({"extent": (10, 0, 5, 20)}, "west < east"),
    ({"color_bins": 3, "color_breaks": [0, 1]}, "not both"),
    ({"color_breaks": [2, 1]}, "low to high"),
    ({"feature_key": "name"}, "only applies to your own geography"),
    ({"geography": "nowhere"}, "no such file"),
    ({"tooltip_fields": ["type"]}, "reserved"),
])
def test_validation(kwargs, message):
    df = COUNTRIES.assign(type="x")
    kwargs.setdefault("region", "country")
    with pytest.raises(ValueError, match=message):
        gph.choropleth_chart(df, **kwargs)


# ---------- custom maps ----------

def test_custom_geojson_fixes_winding_and_picks_the_key():
    df = pd.DataFrame({"region": ["Alpha", "Beta"], "value": [1, 2]})
    spec = _spec(df, geography=SQUARES)
    features = _features(spec)
    assert len(features) == 2  # the point isn't a polygon
    ring = features[0]["geometry"]["coordinates"][0]
    assert _geo._signed_area(ring) < 0  # clockwise outer ring, as d3 requires
    assert spec["projection"]["rotate"] == [-1.0, 0, 0]
    _compile(spec)


def test_custom_feature_key_and_numeric_codes():
    df = pd.DataFrame({"region": ["1", "2"], "value": [1, 2]})
    data = _with_data(_spec(df, geography=SQUARES, feature_key="code"))
    assert set(data) == {"1", "2"}  # custom map: the name in the DataFrame
    data = _with_data(_spec(df.assign(region=["a", "b"]), geography=SQUARES))
    assert set(data) == {"a", "b"}  # chosen automatically: the id
    with pytest.raises(ValueError, match="not a property"):
        _spec(df, geography=SQUARES, feature_key="nope")


def test_topojson_with_transform():
    features = _geo.topojson_features(TOPOLOGY)
    alpha = features[0]["geometry"]["coordinates"][0]
    assert sorted(map(tuple, alpha[:-1])) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    df = pd.DataFrame({"region": ["Alpha", "Beta"], "value": [1, 2]})
    data = _with_data(_spec(df, geography=TOPOLOGY, topojson_object="zones"))
    assert set(data) == {"Alpha", "Beta"}
    with pytest.raises(ValueError, match="topojson_object must be one of"):
        _spec(df, geography=TOPOLOGY, topojson_object="nope")


def test_geo_interface_and_file(tmp_path):
    class Frame:  # like a GeoDataFrame
        __geo_interface__ = SQUARES

    df = pd.DataFrame({"region": ["Alpha"], "value": [1]})
    assert set(_with_data(_spec(df, geography=Frame()))) == {"Alpha"}
    path = tmp_path / "zones.geojson"
    path.write_text(json.dumps(SQUARES), encoding="utf-8")
    assert set(_with_data(_spec(df, geography=path))) == {"Alpha"}
    assert set(_with_data(_spec(df, geography=str(path)))) == {"Alpha"}


def test_geography_without_polygons():
    points = {"type": "FeatureCollection", "features": [SQUARES["features"][2]]}
    with pytest.raises(ValueError, match="no polygons"):
        _spec(pd.DataFrame({"region": ["x"], "value": [1]}), geography=points)


def test_max_labels_counts_only_regions_inside_the_frame():
    spec = _spec(extent=(-10, 35, 30, 60), show_labels=True, max_labels=2)
    shown = sorted(f["_gph_name"] for f in _features(spec) if f.get("_gph_show_label"))
    assert shown == ["France", "Spain"]  # not Brazil or the US, outside the extent


def test_tiny_polygon_still_matches():
    # So small that it loses its area when rounded to 4 decimals: it isn't visible, but the region
    # exists and its row isn't reported as "outside the map"
    tiny = {"type": "Feature", "id": "t", "properties": {"name": "Tiny"},
            "geometry": {"type": "Polygon", "coordinates": [[
                [3, 3], [3.00001, 3], [3.00001, 3.00001], [3, 3]]]}}
    geo = {"type": "FeatureCollection", "features": [*SQUARES["features"], tiny]}
    df = pd.DataFrame({"region": ["Tiny", "Alpha"], "value": [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = _spec(df, geography=geo, show_labels=True)
    labels = {f["_gph_name"]: f["_gph_show_label"] for f in _features(spec)}
    assert labels == {"Alpha": True, "Beta": False, "Tiny": False}
    _compile(spec)


def test_label_point_inside_a_crescent():
    # A "C": the centroid falls in the gap; the label must stay inside
    ring = [[0, 0], [3, 0], [3, 1], [1, 1], [1, 2], [3, 2], [3, 3], [0, 3], [0, 0]]
    x, y = _geo.label_point({"type": "Polygon", "coordinates": [ring]})
    assert _geo._inside(x, y, ring)


def test_no_warning_for_rows_of_other_continents():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _spec(continent="South America")


# ---------- simplification of custom maps ----------

def _border(n: int = 400) -> list[list[float]]:
    """Border from (1, 0) to (1, 1): a zigzag of 0.0001 (not visible) and a 0.2 bump in the middle
    (visible)."""
    points = []
    for i in range(n + 1):
        y = i / n
        bump = 0.2 * max(0.0, 1 - abs(y - 0.5) * 10)
        points.append([round(1 + bump + (0.0001 if i % 2 else 0), 4), round(y, 4)])
    return points


def _dense() -> dict:
    """Two neighboring regions with a border of 401 points ("Alpha" goes along it upwards and
    "Beta" downwards) and an enclave ("Gamma") in the hole of Beta, written from another point and
    in the other direction."""
    border = _border()
    hole = [[1.5 + 0.1 * np.cos(t), 0.5 + 0.1 * np.sin(t)]
            for t in np.linspace(0, 2 * np.pi, 300, endpoint=False)]
    hole = [[round(x, 4), round(y, 4)] for x, y in hole]
    enclave = hole[100:] + hole[:100]
    enclave = enclave[::-1] + [enclave[-1]]
    alpha = [[0, 0], *border, [0, 1], [0, 0]]
    beta = [[1, 0], [2, 0], [2, 1], *border[::-1]]
    feature = lambda name, rings: {"type": "Feature", "properties": {"name": name},
                                   "geometry": {"type": "Polygon", "coordinates": rings}}
    return {"type": "FeatureCollection", "features": [
        feature("Alpha", [alpha]),
        feature("Beta", [beta, hole + [hole[0]]]),
        feature("Gamma", [enclave]),
    ]}


def _ring_points(geometry: dict, ring: int = 0) -> set[tuple]:
    return {tuple(p) for p in geometry["coordinates"][ring]}


def test_simplify_keeps_shared_borders_and_enclaves():
    regions = _geo.custom_regions(_dense())
    alpha, beta, gamma = _geo.simplify_geometries([r.geometry for r in regions], 0.001)
    # Far fewer vertices; the zigzag disappears and the bump stays
    assert len(alpha["coordinates"][0]) < 20
    assert max(x for x, _ in alpha["coordinates"][0]) == pytest.approx(1.2, abs=1e-3)
    # The shared border is the same in both regions (no gaps or overlaps)
    on_border = lambda pts: {p for p in pts if 0.99 < p[0] < 1.3}
    assert on_border(_ring_points(alpha)) == on_border(_ring_points(beta))
    # The enclave matches the hole it leaves, even if they start at different points
    assert _ring_points(gamma) == _ring_points(beta, ring=1)
    assert len(gamma["coordinates"][0]) < 60
    # Winding direction d3 requires: clockwise outer ring, counterclockwise hole
    assert _geo._signed_area(beta["coordinates"][0]) < 0
    assert _geo._signed_area(beta["coordinates"][1]) > 0


def test_simplify_keeps_tiny_rings():
    # A ring smaller than the tolerance stays as it is (the region doesn't disappear)
    tiny = {"type": "Polygon",
            "coordinates": [[[0, 0], [0, 0.0002], [0.0002, 0.0002], [0.0002, 0], [0, 0]]]}
    geometry = _geo.clean_geometry(tiny)
    assert _geo.simplify_geometries([geometry], 1) == [geometry]
    assert _geo.simplify_geometries([geometry], 0) == [geometry]


def test_simplify_tolerance():
    box = (0.0, 0.0, 2.0, 1.0)
    assert _geo.simplify_tolerance(False, box, 800, 400) == 0
    assert _geo.simplify_tolerance(0.01, box, 800, 400) == 0.01
    assert _geo.simplify_tolerance(True, None, 800, 400) == 0
    auto = _geo.simplify_tolerance(True, box, 800, 400)
    assert 0 < auto < 0.002  # half a pixel: 1 degree is 400 px
    # More pixels or a smaller extent: smaller tolerance
    assert _geo.simplify_tolerance(True, box, 1600, 800) < auto
    assert _geo.simplify_tolerance(True, (0, 0, 1, 0.5), 800, 400) < auto
    assert _geo.simplify_tolerance(True, box, "container", 400) <= auto


def _vertices(spec: dict) -> int:
    return sum(len(ring) for f in _features(spec)
               for polygon in _geo._polygon_list(f["geometry"])
               for ring in polygon)


def test_choropleth_simplify_param():
    df = pd.DataFrame({"region": ["Alpha", "Beta", "Gamma"], "value": [1, 2, 3]})
    full = _spec(df, geography=_dense(), simplify=False)
    auto = _spec(df, geography=_dense())
    fixed = _spec(df, geography=_dense(), simplify=0.05)
    assert _vertices(fixed) < _vertices(auto) < _vertices(full) / 5
    _compile(auto)
    # The package maps aren't touched
    world = _spec(simplify=True)
    builtin = {r.name: r.geometry for r in _geo.builtin_regions("world")}
    assert all(f["geometry"] == builtin[f["_gph_name"]] for f in _features(world)
               if f["_gph_name"] in builtin)


def test_geometries_go_to_datasets_as_geojson():
    # The inline data goes to `datasets` without going through alt.Data (Altair doesn't walk every
    # coordinate); Streamlit leaves it in the spec because it starts with a Feature
    spec = _spec(pd.DataFrame({"region": ["Alpha"], "value": [1]}), geography=SQUARES)
    assert "values" not in spec["data"]
    first = spec["datasets"][spec["data"]["name"]][0]
    assert first["type"] == "Feature" and "geometry" in first


@pytest.mark.parametrize("chart", [gph.choropleth_chart, gph.bubble_map_chart,
                                   gph.point_map_chart, gph.connection_map_chart,
                                   gph.surface_map_chart])
@pytest.mark.parametrize("simplify", [-1, float("nan"), "yes"])
def test_simplify_validation(chart, simplify):
    df = pd.DataFrame({"region": ["Alpha"], "value": [1], "lon": [0.5], "lat": [0.5]})
    with pytest.raises(ValueError, match="simplify must be"):
        chart(df, geography=SQUARES, simplify=simplify)


def test_renders_on_canvas():
    # In SVG, the `order` of the hover leaves the tooltip stuck when the cursor leaves the map
    # (only visible with real browser events; see the comment in choropleth)
    assert _spec()["usermeta"] == {"embedOptions": {"renderer": "canvas"}}
