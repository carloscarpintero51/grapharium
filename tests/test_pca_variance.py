"""Smoke tests for pca_variance_chart (with fake models: no scikit-learn)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.ml.pca_variance import _extract

RNG = np.random.default_rng(0)
# Five variables: two near copies of others and one in much larger units
BASE = RNG.normal(size=(120, 3))
DF = pd.DataFrame({
    "a": BASE[:, 0], "b": BASE[:, 0] + RNG.normal(0, 0.1, 120), "c": BASE[:, 1],
    "d": BASE[:, 2] * 1000, "e": BASE[:, 1] - BASE[:, 2],
})
DF["name"] = [f"r{i}" for i in range(120)]


def _data(chart) -> pd.DataFrame:
    """Table of the bars (the first layer)."""
    return chart.layer[0].data


@pytest.mark.parametrize("kwargs", [
    {},
    {"threshold": None, "show_legend": False},
    {"show_cumulative": False, "show_labels": True},
    {"show_labels": True, "max_components": 3, "selection_name": "pick"},
    {"standardize": False, "features": ["a", "b", "c"]},
    {"show_value_axis": False, "show_grid": False, "title": "Scree", "x_title": "PC",
     "y_title": "Share", "width": 500, "axis_format": None, "value_format": ".2%"},
])
def test_builds(kwargs):
    assert gph.pca_variance_chart(DF, **kwargs).to_dict()["layer"]


def test_matches_sklearn():
    decomposition = pytest.importorskip("sklearn.decomposition")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    values = DF.drop(columns="name").to_numpy()
    for standardize in (True, False):
        fitted = values
        if standardize:
            fitted = preprocessing.StandardScaler().fit_transform(values)
        reference = decomposition.PCA().fit(fitted)
        ratio, variance = _extract(DF, None, standardize)
        assert np.allclose(ratio, reference.explained_variance_ratio_)
        assert np.allclose(variance, reference.explained_variance_)


def test_inputs_agree():
    ratio, variance = _extract(DF, None, True)
    model = SimpleNamespace(explained_variance_ratio_=ratio, explained_variance_=variance)
    pipeline = SimpleNamespace(steps=[("scale", object()), ("pca", model),
                                      ("clf", object())])
    tables = [_data(gph.pca_variance_chart(s))
              for s in (DF, model, pipeline, ratio, list(variance), pd.Series(ratio))]
    for table in tables:
        assert np.allclose(table["explained"], ratio)
        assert np.allclose(table["cumulative"], np.cumsum(ratio))
    assert tables[0]["component"].tolist() == ["PC1", "PC2", "PC3", "PC4", "PC5"]
    assert tables[0]["n_components"].tolist() == [1, 2, 3, 4, 5]
    assert tables[3]["variance"].isna().all()  # proportions: no variance
    assert np.allclose(tables[4]["variance"], variance)


def test_threshold_marks_first_component_reaching_it():
    table = _data(gph.pca_variance_chart([0.5, 0.3, 0.15, 0.05], threshold=0.8))
    assert table["_gph_at_threshold"].tolist() == [False, True, False, False]
    nothing = _data(gph.pca_variance_chart([0.5, 0.2], threshold=0.9))
    assert not nothing["_gph_at_threshold"].any()  # the cumulative one doesn't get there


def test_max_components_keeps_the_total():
    table = _data(gph.pca_variance_chart([0.4, 0.3, 0.2, 0.1], max_components=2))
    assert table["cumulative"].tolist() == pytest.approx([0.4, 0.7])


def test_axis_domain():
    def y_scale(chart):
        return chart.to_dict()["layer"][0]["encoding"]["y"].get("scale", {})
    assert y_scale(gph.pca_variance_chart([0.6, 0.4]))["domain"] == [0, 1]
    assert "domain" not in y_scale(gph.pca_variance_chart([0.6, 0.4],
                                                          show_cumulative=False))


def test_click_returns_component_and_count():
    spec = gph.pca_variance_chart(DF, selection_name="pick").to_dict()
    param = next(p for p in spec["params"] if p["name"] == "pick")
    assert param["select"]["fields"] == ["component", "n_components"]


def test_robust_data():
    nan = DF.copy()
    nan.loc[[0, 1], "a"] = np.nan
    assert len(_data(gph.pca_variance_chart(nan))) == 5
    assert gph.pca_variance_chart(DF.iloc[:0]).to_dict()
    assert gph.pca_variance_chart(DF.iloc[:1]).to_dict()
    assert gph.pca_variance_chart(DF.assign(a=1.0)).to_dict()  # a constant variable
    assert gph.pca_variance_chart(DF[["a"]]).to_dict()  # one variable
    assert gph.pca_variance_chart([]).to_dict()
    assert gph.pca_variance_chart([0.0, 0.0]).to_dict()
    with_nan = _data(gph.pca_variance_chart([0.5, np.nan, 0.2]))
    assert with_nan["component"].tolist() == ["PC1", "PC3"]  # it keeps its number
    assert gph.pca_variance_chart(DF.drop(columns="name").to_numpy()).to_dict()


def test_does_not_modify_df():
    before = DF.copy()
    gph.pca_variance_chart(DF, show_labels=True)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize(("source", "kwargs", "error"), [
    (DF, {"features": ["nope"]}, ValueError),
    (DF, {"max_components": 0}, ValueError),
    (DF, {"threshold": 1.5}, ValueError),
    (DF, {"threshold": 0}, ValueError),
    ([0.5, -0.1], {}, ValueError),
    ({"PC1": 0.5}, {}, TypeError),
    ("variance", {}, TypeError),
    (object(), {}, TypeError),
    (SimpleNamespace(steps=[("clf", object())]), {}, ValueError),
])
def test_errors(source, kwargs, error):
    with pytest.raises(error):
        gph.pca_variance_chart(source, **kwargs)


def test_compiles_in_vega_lite():
    vlc = pytest.importorskip("vl_convert")
    for kwargs in ({}, {"show_labels": True, "selection_name": "pick"},
                   {"show_cumulative": False}):
        svg = vlc.vegalite_to_svg(gph.pca_variance_chart(DF, **kwargs).to_dict())
        assert svg.startswith("<svg")
