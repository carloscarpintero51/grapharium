"""Smoke tests for connection_map_chart (routes with stops) and geo_lines."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

# Two vans: their stops out of order (order sorts them)
VANS = pd.DataFrame({
    "van": ["A", "A", "A", "B", "B", "B"],
    "stop": ["Depot", "Camden", "Islington", "Depot", "Greenwich", "Lewisham"],
    "seq": [1, 3, 2, 1, 2, 3],
    "lon": [-0.13, -0.14, -0.10, -0.13, 0.00, -0.01],
    "lat": [51.50, 51.54, 51.54, 51.50, 51.48, 51.45],
    "parcels": [0, 12, 7, 0, 9, 4],
})
TOUR = pd.DataFrame({"trip": ["T"] * 4, "country": ["Spain", "FRA", "Italy", "Greece"]})
FLIGHTS = pd.DataFrame({
    "origin": ["Madrid", "Madrid", "Paris"],
    "o_lon": [-3.70, -3.70, 2.35], "o_lat": [40.42, 40.42, 48.86],
    "dest": ["Paris", "New York", "Tokyo"],
    "d_lon": [2.35, -74.01, 139.69], "d_lat": [48.86, 40.71, 35.68],
    "airline": ["IB", "IB", "AF"],
})
COORDS = {"source_lon": "o_lon", "source_lat": "o_lat",
          "target_lon": "d_lon", "target_lat": "d_lat"}
SQUARES = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "id": "a", "properties": {"name": "Alpha"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}},
        {"type": "Feature", "id": "b", "properties": {"name": "Beta"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[3, 0], [4, 0], [4, 1], [3, 1], [3, 0]]]}},
    ],
}
LINES = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "id": "L1", "properties": {"name": "North"},
         "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1], [2, 1]]}},
        {"type": "Feature", "properties": {"name": "South"},
         "geometry": {"type": "MultiLineString",
                      "coordinates": [[[0, -1], [1, -2]], [[3, -1], [4, -1]]]}},
        {"type": "Feature", "properties": {"name": "Spot"},
         "geometry": {"type": "Point", "coordinates": [5, 5]}},
    ],
}


def _vans(**kwargs) -> dict:
    kwargs.setdefault("path", "van")
    return gph.connection_map_chart(VANS, **kwargs).to_dict()


def _layer(spec: dict, mark: str, n: int = 0) -> dict:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark][n]


def _rows(spec: dict, layer: dict) -> list[dict]:
    return spec["datasets"][layer["data"]["name"]]


def _lines(spec: dict) -> pd.DataFrame:
    return pd.DataFrame(_rows(spec, _layer(spec, "line")))


def _hover(spec: dict) -> dict:
    return [l for l in spec["layer"] if l["mark"]["type"] == "point"][-1]


def _params(spec: dict, layer: dict) -> list[dict]:
    return [p for p in spec.get("params", []) if layer.get("name") in p.get("views", [])]


def _compiles(spec: dict) -> None:
    vlc.vegalite_to_vega(spec)


def test_one_line_per_path_with_stops_in_row_order():
    spec = _vans()
    lines = _lines(spec)
    assert lines.groupby("_gph_path").size().tolist() == [3, 3]
    a = lines[lines["_gph_path"] == 0].sort_values("_gph_step")
    assert a["_gph_lon"].tolist() == [-0.13, -0.14, -0.10]  # order of the rows
    layer = _layer(spec, "line")
    assert layer["mark"]["interpolate"] == "linear"
    assert [d["field"] for d in layer["encoding"]["detail"]] == ["_gph_path", "_gph_part"]
    assert layer["encoding"]["order"]["field"] == "_gph_step"
    _compiles(spec)


def test_order_column_sorts_the_stops():
    lines = _lines(_vans(order="seq"))
    a = lines[lines["_gph_path"] == 0].sort_values("_gph_step")
    assert a["_gph_lon"].tolist() == [-0.13, -0.10, -0.14]


def test_without_path_one_route_per_series_or_a_single_route():
    lines = _lines(gph.connection_map_chart(VANS, series="van").to_dict())
    assert lines["_gph_path"].nunique() == 2
    single = _lines(gph.connection_map_chart(VANS).to_dict())
    assert single["_gph_path"].nunique() == 1 and len(single) == 6


def test_df_is_not_modified():
    before = VANS.copy()
    _vans(order="seq", series="van", stop="stop", show_labels=True)
    pd.testing.assert_frame_equal(VANS, before)


def test_rows_without_coordinates_are_dropped_and_the_route_joins_the_rest():
    df = VANS.copy()
    df.loc[1, "lon"] = np.nan
    df.loc[4, "lat"] = 95.0
    lines = _lines(gph.connection_map_chart(df, path="van").to_dict())
    assert lines.groupby("_gph_path").size().tolist() == [2, 2]


def test_series_colors_in_order_with_stroke_legend_and_highlight():
    spec = _vans(series="van")
    color = _layer(spec, "line")["encoding"]["color"]
    assert color["field"] == "van" and color["sort"] == ["A", "B"]
    assert color["legend"]["symbolType"] == "stroke"
    assert any(p["select"].get("fields") == ["van"] and p.get("bind") == "legend"
               for p in _params(spec, _layer(spec, "line")))
    _compiles(spec)


def test_single_color_from_the_theme_and_custom_palette():
    spec = _vans()
    assert _layer(spec, "line")["encoding"]["color"]["field"] == "_gph_theme_color"
    spec = _vans(series="van", palette=["#0019a8", "#dc241f"])
    assert _layer(spec, "line")["encoding"]["color"]["scale"]["range"] == [
        "#0019a8", "#dc241f"]


@pytest.mark.parametrize("interpolate", ["linear", "catmull-rom", "basis"])
def test_interpolate(interpolate):
    spec = _vans(interpolate=interpolate)
    assert {l["mark"]["interpolate"] for l in spec["layer"]
            if l["mark"]["type"] == "line"} == {interpolate}


def test_hover_highlights_the_whole_route_and_tooltip_gives_the_nearest_stop():
    spec = _vans(series="van", stop="stop", tooltip_fields=["parcels"])
    overlay = _layer(spec, "line", 1)
    assert overlay["mark"]["strokeWidth"] == 4.0  # line_width + 2
    assert "param" in overlay["encoding"]["opacity"]["condition"][0]
    hover = _hover(spec)
    assert hover["mark"]["opacity"] == 0
    titles = [t.get("title", t["field"]) for t in hover["encoding"]["tooltip"]]
    assert titles == ["van", "stop", "parcels"]  # path == series: only once
    rows = pd.DataFrame(_rows(spec, hover))
    # Both routes share the depot: it has no hover point of its own
    shared = rows[(rows["_gph_lon"] == -0.13) & (rows["_gph_lat"] == 51.50)]
    assert shared.empty
    # Each intermediate point carries the closest stop and its columns
    named = rows.dropna(subset=["_gph_stop"])
    assert set(named["_gph_stop"]) <= set(VANS["stop"])
    for _, r in named.iterrows():
        assert r["parcels"] == VANS.loc[VANS["stop"] == r["_gph_stop"], "parcels"].iloc[0]


def test_without_names_the_tooltip_gives_the_position():
    titles = [t["title"] for t in _hover(
        gph.connection_map_chart(VANS).to_dict())["encoding"]["tooltip"]]
    assert titles == ["Latitude", "Longitude"]


def test_points_one_per_place_and_series():
    spec = _vans(series="van")
    dots = pd.DataFrame(_rows(spec, _layer(spec, "circle")))
    assert len(dots) == 6  # the depot, once per series
    assert len(_vans(show_points=False)["layer"]) == len(_vans()["layer"]) - 1


def test_labels_on_places_with_more_routes_first():
    spec = _vans(stop="stop", show_labels=True, max_labels=2)
    labels = pd.DataFrame(_rows(spec, _layer(spec, "text")))
    shown = labels[labels["_gph_show_label"]]["_gph_stop"].tolist()
    assert shown == ["Depot", "Camden"]  # two routes go through Depot; then, the order


def test_regions_route_through_country_centers_with_warning():
    df = pd.concat([TOUR, pd.DataFrame({"trip": ["T"], "country": ["Atlantis"]})])
    with pytest.warns(UserWarning, match="Atlantis"):
        spec = gph.connection_map_chart(df, region="country", path="trip",
                                        show_labels=True).to_dict()
    lines = _lines(spec)
    assert len(lines) == 4
    labels = pd.DataFrame(_rows(spec, _layer(spec, "text")))
    assert "France" in set(labels["_gph_stop"])  # name from the map, not "FRA"
    _compiles(spec)


def test_regions_in_a_continent_and_custom_geography():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = gph.connection_map_chart(TOUR, region="country",
                                        continent="Europe").to_dict()
    assert len(_lines(spec)) == 4
    df = pd.DataFrame({"r": ["Alpha", "Beta"]})
    spec = gph.connection_map_chart(df, region="r", geography=SQUARES,
                                    show_labels=True).to_dict()
    assert len(_lines(spec)) == 2


def test_links_one_two_point_line_per_row():
    spec = gph.connection_map_chart(FLIGHTS, source="origin", target="dest", **COORDS,
                                    series="airline", show_labels=True,
                                    selection_name="sel").to_dict()
    lines = _lines(spec)
    assert lines["_gph_path"].nunique() == 3
    titles = [t["title"] for t in _hover(spec)["encoding"]["tooltip"]]
    assert titles[:3] == ["origin", "dest", "airline"]
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["fields"] == ["origin", "dest"]
    _compiles(spec)


def test_links_by_region_and_by_index():
    df = pd.DataFrame({"a": ["Spain", "France"], "b": ["Brazil", "Japan"]})
    assert _lines(gph.connection_map_chart(df, source="a", target="b").to_dict()
                  )["_gph_path"].nunique() == 2
    spec = gph.connection_map_chart(FLIGHTS, **COORDS, selection_name="sel").to_dict()
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["fields"] == ["index"]
    titles = [t["title"] for t in _hover(spec)["encoding"]["tooltip"]]
    assert titles == ["From", "To"]


def test_selection_by_path_and_opacity_feedback():
    spec = _vans(selection_name="sel")
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["fields"] == ["van"]
    assert click["select"]["nearest"] is True
    opacity = _layer(spec, "line")["encoding"]["opacity"]
    assert opacity["condition"][0]["value"] == 0.9 and opacity["value"] == 0.15


def test_route_across_the_antimeridian_is_split_at_the_edge():
    df = pd.DataFrame({"lon": [139.7, -157.9, -118.2], "lat": [35.7, 21.3, 34.1]})
    lines = _lines(gph.connection_map_chart(df).to_dict())
    assert lines["_gph_part"].nunique() == 2
    assert lines["_gph_lon"].abs().max() > 179.9  # the points added at the edge
    # Without a crossing, a single piece
    assert _lines(_vans())["_gph_part"].nunique() == 1


def test_albers_usa_drops_stops_outside_the_50_states():
    df = pd.DataFrame({"lon": [-122.3, -66.1, -84.4], "lat": [47.6, 18.4, 33.7]})
    lines = _lines(gph.connection_map_chart(df, geography="us_states").to_dict())
    assert len(lines) == 2  # San Juan (Puerto Rico) outside


def test_more_than_5000_vertices():
    n = 6000
    df = pd.DataFrame({"lon": np.linspace(-10, 10, n), "lat": np.linspace(40, 50, n),
                       "p": np.arange(n) // 100})
    spec = gph.connection_map_chart(df, path="p", show_points=False).to_dict()
    assert len(_lines(spec)) == n


def test_geo_lines_reads_lines_from_geojson_and_topojson():
    lines = gph.geo_lines(LINES)
    assert list(lines.columns) == ["name", "id", "path", "order", "lon", "lat"]
    assert lines.groupby("path")["name"].first().tolist() == ["North", "South", "South"]
    assert lines["order"].tolist() == [0, 1, 2, 0, 1, 0, 1]
    topo = {"type": "Topology", "arcs": [[[0, 0], [1, 1]], [[1, 1], [2, 1]]],
            "objects": {"r": {"type": "GeometryCollection", "geometries": [
                {"type": "LineString", "arcs": [0, 1], "id": "x"}]}}}
    t = gph.geo_lines(topo)
    assert t[["lon", "lat"]].values.tolist() == [[0, 0], [1, 1], [2, 1]]
    assert t["id"].unique().tolist() == ["x"]
    spec = gph.connection_map_chart(lines, path="path", series="name",
                                    geography=None).to_dict()
    _compiles(spec)
    with pytest.raises(ValueError, match="no lines"):
        gph.geo_lines(SQUARES)


def test_custom_polygons_ignore_lines():
    # A base map with lines: only the polygons are drawn
    mixed = {"type": "FeatureCollection",
             "features": SQUARES["features"] + LINES["features"]}
    spec = gph.connection_map_chart(VANS, geography=mixed).to_dict()
    assert len(spec["datasets"][_layer(spec, "geoshape")["data"]["name"]]) == 2


@pytest.mark.parametrize("df", [
    VANS.iloc[0:0],
    VANS.iloc[:1],
    pd.concat([VANS, VANS]),
    VANS.assign(lon=np.nan),
])
def test_edge_data(df):
    spec = gph.connection_map_chart(df, path="van", series="van", stop="stop",
                                    show_labels=True, selection_name="s").to_dict()
    _compiles(spec)


def test_extent_data_no_basemap_and_title():
    spec = _vans(extent="data", geography=None, title="Vans", width=500, height=300)
    assert "fit" in spec["projection"]
    assert spec["width"] == 500 and spec["height"] == 300
    assert "Vans" in json.dumps(spec["title"])


@pytest.mark.parametrize("kwargs, match", [
    ({"projection": "flat"}, "projection"),
    ({"legend_position": "middle"}, "legend_position"),
    ({"interpolate": "step"}, "interpolate"),
    ({"source": "stop", "target": "stop"}, "different"),
    ({"source": "stop", "target": "van", "path": "van"}, "don't combine"),
    ({"source_lon": "lon"}, "all four"),
    ({"lon": "x"}, "no 'x'"),
    ({"order": "missing"}, "not in the DataFrame"),
    ({"show_labels": True}, "show_labels"),
    ({"region": "stop", "geography": None}, "geography"),
    ({"line_width": 0}, "line_width"),
    ({"opacity": 2}, "opacity"),
    ({"max_labels": -1}, "max_labels"),
    ({"continent": "Europe", "geography": "us_states"}, "continent"),
])
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gph.connection_map_chart(VANS, **kwargs)


def test_empty_path_title_hides_the_path_in_the_tooltip():
    spec = _vans(series="stop", path_title="")
    fields = [t["field"] for t in _hover(spec)["encoding"]["tooltip"]]
    assert "van" not in fields and "stop" in fields
    spec = _vans(series="stop")
    assert [t["title"] for t in _hover(spec)["encoding"]["tooltip"]][0] == "van"


def test_click_also_fades_the_stops_of_other_routes():
    spec = _vans(series="van", selection_name="sel")
    dots = _layer(spec, "circle")
    assert dots["encoding"]["opacity"]["condition"][0]["value"] == 1
    assert "van" in pd.DataFrame(_rows(spec, dots)).columns
    # Route different from the series: one point per stop and route
    spec = _vans(series="stop", selection_name="sel")
    rows = pd.DataFrame(_rows(spec, _layer(spec, "circle")))
    assert len(rows) == 6 and "van" in rows.columns


def test_click_only_near_a_route_and_an_empty_spot_clears():
    spec = _vans(selection_name="sel")
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["on"].startswith("click[") and "<= 15" in click["select"]["on"]
    assert click["select"]["clear"].startswith("click[!(")
    _compiles(spec)
