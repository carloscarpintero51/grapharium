"""Smoke tests for surface_map_chart."""

import json

import numpy as np
import pandas as pd
import pytest
import shapely
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme
from grapharium.map.surface_map import (
    _DATA_BANDS,
    _DATA_BORDERS,
    _DATA_LABELS,
    _DATA_POINTS,
    _idw,
)

_RNG = np.random.default_rng(7)
HOUSES = pd.DataFrame({
    "lon": _RNG.uniform(0.05, 1.95, 60),
    "lat": _RNG.uniform(0.05, 0.95, 60),
})
HOUSES["price"] = 100 + 400 * HOUSES["lon"] + _RNG.normal(0, 20, 60)
HOUSES["zone"] = np.where(HOUSES["lon"] < 1, "west", "east")

SQUARES = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "id": "a", "properties": {"name": "Alpha", "code": "A"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}},
        {"type": "Feature", "id": "b", "properties": {"name": "Beta", "code": "B"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]}},
    ],
}


def _spec(df=HOUSES, **kwargs) -> dict:
    kwargs.setdefault("value", "price")
    return gph.surface_map_chart(df, **kwargs).to_dict()


def _bands(spec: dict) -> list[dict]:
    return spec["datasets"][_DATA_BANDS]


def _band_area(spec: dict) -> float:
    return sum(shapely.geometry.shape(b["geometry"]).area for b in _bands(spec))


@pytest.mark.parametrize("kwargs", [
    {},
    {"geography": SQUARES},
    {"geography": SQUARES, "clip": False, "show_points": True, "show_labels": True},
    {"geography": SQUARES, "show_borders": False, "label": "code", "max_labels": 1},
    {"color_breaks": [0, 200, 400, 600, 1000], "palette": "viridis",
     "reverse_palette": True, "legend_position": "bottom"},
    {"color_bins": 3, "color_domain": (0, 900), "legend_format": ",.0f"},
    {"color_scheme": "diverging", "color_midpoint": 500},
    {"power": 5, "resolution": 50, "neighbors": 8},
    {"selection_name": "pick", "show_points": True, "tooltip_fields": ["zone"]},
    {"extent": "data", "projection": "mercator", "title": "Price", "width": 500},
    {"extent": (0.0, 0.0, 1.0, 1.0), "geography": SQUARES},
    {"geography": "world", "extent": (-1, -1, 3, 2), "clip": False},
    {"show_legend": False, "color_title": "", "simplify": False},
])
def test_builds_and_compiles(kwargs):
    spec = _spec(**kwargs)
    vlc.vegalite_to_svg(json.dumps(spec))
    assert _bands(spec)


def test_layers_and_datasets():
    spec = _spec(geography=SQUARES, show_points=True, show_labels=True)
    assert set(spec["datasets"]) == {_DATA_BANDS, _DATA_BORDERS, _DATA_POINTS,
                                     _DATA_LABELS}
    assert [layer["data"]["name"] for layer in spec["layer"]] == [
        _DATA_BANDS, _DATA_BORDERS, _DATA_POINTS, _DATA_LABELS]
    assert {r["_gph_region"] for r in spec["datasets"][_DATA_LABELS]} == {"Alpha", "Beta"}
    assert len(spec["datasets"][_DATA_POINTS]) == len(HOUSES)
    assert spec["usermeta"]["embedOptions"]["renderer"] == "canvas"
    # The borders have no fill: they don't take the pointer (or the tooltip) away from the bands
    # (filled=False sets fill "transparent", which Vega does count: fill null is needed)
    assert spec["layer"][1]["mark"]["filled"] is False
    assert spec["layer"][1]["encoding"]["fill"] == {"value": None}


def test_bands_cover_the_area_without_gaps_or_overlaps():
    # Without a map: the rectangle of the points with its margin
    spec = _spec()
    geoms = [shapely.geometry.shape(b["geometry"]) for b in _bands(spec)]
    union = shapely.union_all(geoms).area
    assert sum(g.area for g in geoms) == pytest.approx(union, rel=1e-3)
    # With a custom map: the union of its regions (2 x 1)
    assert _band_area(_spec(geography=SQUARES)) == pytest.approx(2.0, rel=1e-3)


def test_clip_follows_the_geography():
    one = {"type": "FeatureCollection", "features": [SQUARES["features"][0]]}
    clipped = _spec(geography=one, extent=(0.0, 0.0, 2.0, 1.0))
    assert _band_area(clipped) == pytest.approx(1.0, rel=1e-3)
    full = _spec(geography=one, extent=(0.0, 0.0, 2.0, 1.0), clip=False)
    assert _band_area(full) == pytest.approx(2.0, rel=1e-3)


def test_classes_and_tooltip():
    spec = _spec(color_breaks=[0, 300, 600, 1000], value_format=",.0f")
    bands = _bands(spec)
    assert {b["_gph_band"] for b in bands} <= {0, 1, 2}
    first = next(b for b in bands if b["_gph_band"] == 0)
    assert (first["from"], first["to"]) == (0, 300)
    assert first["_gph_range"] == "0 – 300"
    legend = spec["layer"][0]["encoding"]["color"]["legend"]
    assert legend["type"] == "symbol"
    assert spec["layer"][0]["encoding"]["tooltip"][0]["field"] == "_gph_range"


def test_values_outside_the_breaks_fall_in_the_end_classes():
    spec = _spec(color_breaks=[300, 400, 500])
    assert {b["_gph_band"] for b in _bands(spec)} == {0, 1}
    assert _band_area(spec) > 0


def test_selection_returns_the_band_limits():
    spec = _spec(selection_name="pick")
    param = next(p for p in spec["params"] if p["name"] == "pick")
    assert param["select"]["fields"] == ["from", "to"]


def test_idw_matches_the_formula():
    known = _RNG.uniform(0, 1, (40, 2))
    values = _RNG.uniform(0, 100, 40)
    cells = np.vstack([known[:3], _RNG.uniform(0, 1, (500, 2))])
    for power in (1, 2, 2.5, 5):
        dist = np.hypot(*(cells[:, None, :] - known[None, :, :]).transpose(2, 0, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = 1 / dist ** power
            expected = (weights * values).sum(axis=1) / weights.sum(axis=1)
        expected[:3] = values[:3]  # a cell on a point takes its value
        got = _idw(known, values, cells, power, None)
        np.testing.assert_allclose(got, expected, rtol=1e-4)
        # With all the points as neighbors, the KD-tree gives the same result
        nearest = _idw(known, values, cells, power, 39)
        assert np.abs(nearest - expected).max() < 5


@pytest.mark.parametrize("df", [
    HOUSES.iloc[:0],
    HOUSES.assign(price=np.nan),
    HOUSES.iloc[:1],
    HOUSES.assign(price=5.0),
    pd.concat([HOUSES.iloc[:3]] * 3),
    HOUSES.assign(price=HOUSES["price"].astype(str).where(HOUSES.index % 2 == 0, "n/a")),
    HOUSES.assign(lon=HOUSES["lon"].where(HOUSES.index % 3 != 0)),
])
@pytest.mark.parametrize("geography", [None, SQUARES])
def test_robust_data(df, geography):
    spec = _spec(df, geography=geography, show_points=True, show_labels=True)
    vlc.vegalite_to_svg(json.dumps(spec))


def test_repeated_points_are_averaged():
    df = pd.DataFrame({"lon": [0.5, 0.5, 1.5], "lat": [0.5, 0.5, 0.5],
                       "price": [100.0, 300.0, 50.0]})
    points = _spec(df, show_points=True)["datasets"][_DATA_POINTS]
    assert sorted(p["_gph_value"] for p in points) == [50.0, 200.0]


def test_constant_value_gives_one_band():
    assert len(_bands(_spec(HOUSES.assign(price=7.0)))) == 1


def test_does_not_modify_df():
    before = HOUSES.copy()
    _spec(geography=SQUARES, show_points=True, tooltip_fields=["zone"])
    pd.testing.assert_frame_equal(HOUSES, before)


def test_no_palette_colors_in_the_marks():
    spec = json.dumps(_spec(geography=SQUARES, show_points=True,
                            show_labels=True)).upper()
    assert [c for c in [*theme.CATEGORICAL, *theme.SEQUENTIAL] if c.upper() in spec] == []


@pytest.mark.parametrize("kwargs, match", [
    ({"lon": "price"}, "different columns"),
    ({"tooltip_fields": ["nope"]}, "not in the DataFrame"),
    ({"power": 0}, "power must be"),
    ({"neighbors": 0}, "neighbors must be"),
    ({"resolution": 5}, "resolution must be"),
    ({"resolution": 2.5}, "resolution must be"),
    ({"color_bins": 0}, "color_bins must be"),
    ({"color_breaks": [3, 1]}, "color_breaks must be"),
    ({"color_domain": (1, 2, 3)}, "color_domain must be"),
    ({"projection": "flat"}, "projection must be"),
    ({"color_scheme": "categorical"}, "color_scheme must be"),
    ({"legend_position": "middle"}, "legend_position must be"),
    ({"border_width": -1}, "border_width must be"),
    ({"max_labels": -1}, "max_labels must be"),
    ({"extent": (5, 0, 1, 1)}, "extent must be"),
    ({"label": "code"}, "need a geography"),
    ({"simplify": -1}, "simplify must be"),
])
def test_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _spec(**kwargs)
