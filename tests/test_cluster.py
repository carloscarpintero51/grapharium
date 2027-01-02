"""Smoke tests for cluster_chart (with fake models: no scikit-learn)."""

import json
from types import SimpleNamespace

import altair as alt
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme
from grapharium.ml.cluster import _pca

RNG = np.random.default_rng(0)
CENTERS = np.array([[0, 0, 0, 0], [6, 6, 0, 3], [0, 6, 6, -3]], dtype=float)
LABELS = np.repeat([0, 1, 2], 30)
DF = pd.DataFrame(CENTERS[LABELS] + RNG.normal(size=(90, 4)),
                  columns=["income", "age", "debt", "score"])
DF["name"] = [f"c{i}" for i in range(90)]
DF["cluster"] = LABELS


def _layers(spec: dict) -> list[dict]:
    out = []
    for layer in spec["layer"]:
        out += _layers(layer) if "layer" in layer else [layer]
    return out


def _points(chart) -> pd.DataFrame:
    """Data of the points: that of the first layer (Altair moves it up to the LayerChart if all the
    layers of scatter_chart share it)."""
    data = chart.layer[0].data
    return chart.data if isinstance(data, type(alt.Undefined)) else data


@pytest.mark.parametrize("kwargs", [
    {},
    {"show_loadings": True, "max_loadings": 2},
    {"projection": "pca", "features": ["income", "age"]},
    {"projection": "none", "features": ["income", "age"]},
    {"standardize": False, "show_centroids": False},
    {"selection_name": "pick", "zoom": True, "pan": True},
    {"label": "name", "show_labels": True, "max_labels": 5, "tooltip_fields": ["debt"]},
    {"palette": "set2", "legend_highlight": False, "show_legend": False},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": False,
     "title": "Clusters", "x_title": "PC1", "y_title": "PC2", "width": 500},
])
def test_builds(kwargs):
    assert gph.cluster_chart(DF, **kwargs).to_dict()["layer"]


def test_pca_axes_carry_explained_variance():
    points = _points(gph.cluster_chart(DF))
    pcs = [c for c in points.columns if c.startswith("PC")]
    assert len(pcs) == 2 and all(c.endswith("%)") for c in pcs)
    assert set(points.columns) & {"income", "age", "debt", "score"} == set()


def test_pca_matches_sklearn_up_to_sign():
    decomposition = pytest.importorskip("sklearn.decomposition")
    values = DF[["income", "age", "debt", "score"]].to_numpy()
    scores, _, ratio = _pca(values, standardize=False)
    reference = decomposition.PCA(2).fit(values)
    expected = reference.transform(values)
    for i in range(2):
        assert np.allclose(np.abs(scores[:, i]), np.abs(expected[:, i]))
    assert np.allclose(ratio, reference.explained_variance_ratio_)


def test_two_features_are_drawn_as_is():
    points = _points(gph.cluster_chart(DF, features=["income", "age"]))
    assert {"income", "age"} <= set(points.columns)
    assert np.allclose(points["income"].sort_values(), DF["income"].sort_values())


def test_labels_from_array_model_and_predict():
    from_column = _points(gph.cluster_chart(DF))
    from_array = _points(gph.cluster_chart(DF.drop(columns="cluster"), LABELS))
    fitted = SimpleNamespace(labels_=LABELS)
    from_model = _points(gph.cluster_chart(DF.drop(columns="cluster"), fitted))
    predictor = SimpleNamespace(predict=lambda x: (x["income"] > 3).astype(int).to_numpy())
    from_predict = _points(gph.cluster_chart(DF.drop(columns="cluster"), predictor,
                                             features=["income", "age", "debt"]))
    assert from_column["Cluster"].tolist() == from_array["Cluster"].tolist()
    assert from_model["Cluster"].tolist() == from_array["Cluster"].tolist()
    assert set(from_predict["Cluster"]) == {"0", "1"}


def test_noise_goes_last_without_centroid():
    labels = LABELS.copy()
    labels[:5] = -1
    chart = gph.cluster_chart(DF.drop(columns="cluster"), labels)
    spec = chart.to_dict()
    noise, points = spec["layer"][0], spec["layer"][1]
    assert noise["mark"]["color"] == theme.NEUTRAL and "color" not in noise["encoding"]
    assert chart.layer[0].data["Cluster"].tolist() == ["Noise"] * 5
    assert points["encoding"]["color"]["scale"]["domain"] == ["0", "1", "2"]
    assert "Noise" in json.dumps(points["transform"])
    centroids = next(l for l in chart.layer if getattr(l.mark, "shape", None) == "cross")
    assert centroids.data["Cluster"].tolist() == ["0", "1", "2"]
    assert centroids.data["_gph_count"].tolist() == [25, 30, 30]


def test_all_noise():
    chart = gph.cluster_chart(DF.drop(columns="cluster"), np.full(90, -1))
    vlc = pytest.importorskip("vl_convert")
    assert vlc.vegalite_to_svg(chart.to_dict()).startswith("<svg")


def test_string_labels_keep_order_of_appearance():
    names = np.where(LABELS == 0, "Gold", np.where(LABELS == 1, "Basic", "Silver"))
    points = _points(gph.cluster_chart(DF.drop(columns="cluster"), names))
    assert pd.unique(points["Cluster"]).tolist() == ["Gold", "Basic", "Silver"]


def test_index_is_kept_for_the_click():
    shuffled = DF.sample(frac=1, random_state=0).set_index("name")
    points = _points(gph.cluster_chart(shuffled, selection_name="pick"))
    assert set(points["index"]) == set(shuffled.index)


def test_loadings_stay_inside_the_points():
    chart = gph.cluster_chart(DF, show_loadings=True)
    points = _points(chart)
    x, y = [c for c in points.columns if c.startswith("PC")]
    tips = next(l for l in chart.layer if getattr(l.mark, "type", None) == "rule").data
    assert len(tips) == 4
    assert tips["_gph_label_x"].between(points[x].min(), points[x].max()).all()
    assert tips["_gph_label_y"].between(points[y].min(), points[y].max()).all()


def test_robust_data():
    nan = DF.copy()
    nan.loc[[0, 1], "income"] = np.nan
    nan.loc[2, "cluster"] = np.nan
    assert len(_points(gph.cluster_chart(nan))) == 87
    assert gph.cluster_chart(DF.iloc[:0]).to_dict()
    assert gph.cluster_chart(DF.iloc[:1], show_loadings=True).to_dict()
    constant = DF.assign(debt=1.0)
    assert gph.cluster_chart(constant, show_loadings=True).to_dict()
    assert gph.cluster_chart(DF[["income", "cluster"]]).to_dict()  # a single variable
    assert gph.cluster_chart(DF[["income", "age", "debt"]].to_numpy(), LABELS).to_dict()
    assert gph.cluster_chart(DF, None).to_dict()  # no clusters


def test_does_not_modify_df():
    before = DF.copy()
    gph.cluster_chart(DF, show_loadings=True, label="name", tooltip_fields=["debt"])
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"labels": "missing"}, ValueError),
    ({"labels": LABELS[:10]}, ValueError),
    ({"labels": object()}, TypeError),
    ({"projection": "tsne"}, ValueError),
    ({"projection": "none"}, ValueError),
    ({"features": ["income", "age"], "projection": "none", "show_loadings": True},
     ValueError),
    ({"features": ["nope"]}, ValueError),
    ({"max_loadings": -1}, ValueError),
])
def test_errors(kwargs, error):
    with pytest.raises(error):
        gph.cluster_chart(DF, **kwargs)


def test_compiles_in_vega_lite():
    vlc = pytest.importorskip("vl_convert")
    for kwargs in ({}, {"show_loadings": True, "selection_name": "pick", "zoom": True}):
        assert vlc.vegalite_to_svg(gph.cluster_chart(DF, **kwargs).to_dict()).startswith("<svg")


# ---------- Reference lines, bands and notes ----------

TWO = DF[["income", "age"]]


def _with_data(chart, column: str) -> list[tuple[dict, dict]]:
    """(layer, its first row) of the layers whose data has `column`."""
    spec = chart.to_dict()
    found = []
    for layer in _layers(spec):
        rows = spec["datasets"][layer.get("data", spec.get("data"))["name"]]
        if rows and column in rows[0]:
            found.append((layer, rows[0]))
    return found


def test_annotations_keep_the_order_of_the_layers():
    noisy = np.where(np.arange(90) % 10 == 0, -1, LABELS)
    plain = gph.cluster_chart(TWO, noisy).to_dict()["layer"]
    chart = gph.cluster_chart(
        TWO, noisy, ref_bands=[gph.RefBand(1, 2, label="Range")], ref_lines=[gph.RefLine(3)],
        notes=[gph.Note("n", 3, 3)], zoom=True)
    layers = chart.to_dict()["layer"]
    assert [layer["mark"]["type"] for layer in layers[:2]] == ["rect", "rule"]
    assert [layer["mark"] | {"clip": None} for layer in layers[2:2 + len(plain)]] == [
        layer["mark"] | {"clip": None} for layer in plain]
    assert [layer["mark"]["type"] for layer in layers[2 + len(plain):]] == ["text", "point", "text"]


def test_statistic_of_a_cluster_goes_through_its_centroid():
    for series in (1, "1"):
        (rule, row), = _with_data(gph.cluster_chart(
            TWO, LABELS, ref_lines=[gph.RefLine("mean", axis="x", series=series)]), "_gph_ref")
        assert row["_gph_ref"] == pytest.approx(TWO["income"][LABELS == 1].mean())
        assert rule["mark"]["color"] == {"expr": "scale('color', \"1\")"}


@pytest.mark.parametrize("series", [-1, "Noise"])
def test_noise_annotations_are_gray(series):
    noisy = np.where(np.arange(90) % 10 == 0, -1, LABELS)
    chart = gph.cluster_chart(TWO, noisy, ref_bands=[gph.RefBand(1, 2, series=series)],
                              ref_lines=[gph.RefLine("mean", series=series)],
                              notes=[gph.Note("n", 3, 3, series=series)])
    colors = {layer["mark"]["color"] for column in ("_gph_band_start", "_gph_ref", "_gph_note_x")
              for layer, _ in _with_data(chart, column)}
    assert colors == {theme.NEUTRAL}


def test_note_on_a_centroid_goes_after_its_cross():
    x, y = TWO[LABELS == 2].mean().round(1)
    notes = [gph.Note("Here", x, y, distance=30, series=2), gph.Note("Other", 1, 1)]

    def marks(**kwargs):
        chart = gph.cluster_chart(TWO, LABELS, notes=notes, **kwargs)
        return [(layer["mark"]["type"], layer["mark"].get("dy", layer["mark"].get("yOffset")))
                for layer, _ in _with_data(chart, "_gph_note_x")]

    assert marks() == [("rule", -9), ("text", -39), ("point", None), ("text", -10)]
    assert marks(centroid_size=100)[:2] == [("rule", -5), ("text", -35)]
    assert marks(show_centroids=False)[:3] == [("rule", -4), ("point", None), ("text", -30)]
    layer, _ = _with_data(gph.cluster_chart(TWO, LABELS, notes=notes), "_gph_note_x")[0]
    assert layer["mark"]["color"] == {"expr": "scale('color', \"2\")"}
    assert layer["encoding"]["x"]["scale"]["domain"]  # the one fixed by scatter_chart


def test_annotations_with_pca_and_without_data():
    kwargs = {"ref_bands": [gph.RefBand(0, 1, axis="x", label="PC1")],
              "ref_lines": [gph.RefLine(0), gph.RefLine("max", axis="x", label="Max")],
              "notes": [gph.Note("n", 1, 1)]}
    for df, labels in ((DF, "cluster"), (DF.iloc[:0], "cluster"), (DF.iloc[:1], None)):
        chart = gph.cluster_chart(df, labels, show_loadings=True, **kwargs)
        pytest.importorskip("vl_convert").vegalite_to_vega(chart.to_dict())
