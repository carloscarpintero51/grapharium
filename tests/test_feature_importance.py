"""Smoke tests for feature_importance_chart (with fake models: no scikit-learn)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

NAMES = ["age", "income", "debt", "tenure", "region"]
IMPORTANCE = np.array([0.1, 0.4, 0.25, 0.05, 0.2])  # they add up to 1, like impurity
COEF = np.array([0.8, -1.4, 2.1, -0.3, 0.5])


def _tree(values) -> SimpleNamespace:
    return SimpleNamespace(feature_importances_=np.asarray(values))


def _forest() -> SimpleNamespace:
    """Ensemble: mean importance of its trees and the trees in estimators_."""
    trees = [_tree(IMPORTANCE + d) for d in (-0.02, 0.0, 0.02)]
    return SimpleNamespace(feature_importances_=IMPORTANCE, estimators_=trees,
                           feature_names_in_=np.array(NAMES, dtype=object))


def _linear(coef, classes=None, names=NAMES) -> SimpleNamespace:
    model = SimpleNamespace(coef_=np.asarray(coef))
    if classes is not None:
        model.classes_ = np.asarray(classes)
    if names is not None:
        model.feature_names_in_ = np.array(names, dtype=object)
    return model


class _Bunch(dict):
    """Like scikit-learn's Bunch: a dict with attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


PERMUTATION = _Bunch(importances_mean=np.array([0.02, 0.15, -0.01, 0.08, 0.0]),
                     importances_std=np.array([0.01, 0.03, 0.01, 0.02, 0.0]))


class _Pipeline:
    """Like a scikit-learn Pipeline: steps, slicing and get_feature_names_out."""

    def __init__(self, model, names):
        self.steps = [("prep", None), ("model", model)]
        self._names = names

    def __getitem__(self, item):
        return SimpleNamespace(get_feature_names_out=lambda: np.array(self._names))


def _table(chart) -> pd.DataFrame:
    """Table bar_chart received (the data of the hover strip, the last layer)."""
    spec = chart.to_dict()
    source = spec["layer"][-1].get("data", spec.get("data"))
    return pd.DataFrame(spec["datasets"][source["name"]])


def _value_column(table: pd.DataFrame) -> str:
    return next(c for c in table.columns if c not in ("feature", "std")
                and not c.startswith("_gph"))


@pytest.mark.parametrize("importances", [
    _forest(),
    _tree(IMPORTANCE),
    _linear(COEF),
    _linear([COEF], classes=[0, 1]),
    _linear([COEF, -COEF, COEF / 2], classes=["a", "b", "c"]),
    PERMUTATION,
    _Pipeline(_linear(COEF, names=None), NAMES),
    dict(zip(NAMES, IMPORTANCE)),
    pd.Series(COEF, index=NAMES),
    list(IMPORTANCE),
    IMPORTANCE.reshape(1, -1),
])
@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel", "show_labels": True},
    {"top_n": 3, "others": True, "normalize": True},
    {"absolute": True, "style": "lollipop", "orientation": "vertical"},
    {"show_error": True, "sign_colors": "semantic", "show_value_axis": False,
     "show_grid": False, "title": "T", "x_title": "Feature", "y_title": "Weight"},
])
def test_builds_valid_spec(importances, kwargs):
    assert gph.feature_importance_chart(importances, **kwargs).to_dict()["layer"]


def test_forest_names_order_and_label():
    table = _table(gph.feature_importance_chart(_forest()))
    assert table["feature"].tolist() == ["income", "debt", "region", "age", "tenure"]
    assert _value_column(table) == "Importance"


def test_forest_error_only_on_request():
    spec = gph.feature_importance_chart(_forest()).to_dict()
    assert not any(l["mark"]["type"] == "tick" for l in spec["layer"])
    table = _table(gph.feature_importance_chart(_forest(), show_error=True))
    assert table["std"].round(4).tolist() == [0.0163] * 5  # std of -0.02, 0, 0.02


def test_permutation_error_by_default_and_order():
    chart = gph.feature_importance_chart(PERMUTATION, NAMES)
    spec = chart.to_dict()
    assert sum(l["mark"]["type"] == "tick" for l in spec["layer"]) == 2
    table = _table(chart)
    # By its value, not the absolute one: the negative one (debt) goes at the end
    assert table["feature"].tolist() == ["income", "tenure", "age", "region", "debt"]
    assert _value_column(table) == "Permutation importance"
    no_error = gph.feature_importance_chart(PERMUTATION, NAMES, show_error=False).to_dict()
    assert not any(l["mark"]["type"] == "tick" for l in no_error["layer"])


def test_coefficients_sorted_by_absolute_value_with_sign_colors():
    chart = gph.feature_importance_chart(_linear(COEF))
    table = _table(chart)
    assert table["feature"].tolist() == ["debt", "income", "age", "region", "tenure"]
    assert _value_column(table) == "Coefficient"
    # sign_colors="diverging" by default: the theme's diverging scale on the sign
    assert chart.to_dict()["layer"][0]["encoding"]["color"]["field"] == "_gph_sign"


def test_no_sign_colors_without_negatives():
    color = gph.feature_importance_chart(_forest()).to_dict()["layer"][0]["encoding"]["color"]
    assert "condition" not in color


def test_absolute():
    table = _table(gph.feature_importance_chart(_linear(COEF), absolute=True))
    assert _value_column(table) == "|Coefficient|"
    assert (table["|Coefficient|"] >= 0).all()


def test_binary_coef_flips_for_the_negative_class():
    model = _linear([COEF], classes=["no", "yes"])
    positive = _table(gph.feature_importance_chart(model)).set_index("feature")
    negative = _table(gph.feature_importance_chart(model, class_label="no")).set_index("feature")
    assert negative.loc["debt", "Coefficient"] == -positive.loc["debt", "Coefficient"]


def test_multiclass_coef_mean_or_one_class():
    model = _linear([COEF, -COEF, COEF / 2], classes=["a", "b", "c"])
    mean = _table(gph.feature_importance_chart(model)).set_index("feature")
    assert mean.loc["debt", "Mean |Coefficient|"] == pytest.approx(2.1 * 2.5 / 3)
    one = _table(gph.feature_importance_chart(model, class_label="b")).set_index("feature")
    assert one.loc["debt", "Coefficient"] == pytest.approx(-2.1)
    with pytest.raises(ValueError, match="class_label"):
        gph.feature_importance_chart(model, class_label="z")


def test_multioutput_coef_by_position():
    model = _linear([COEF, -COEF])  # without classes_: regression with two outputs
    table = _table(gph.feature_importance_chart(model, class_label=1)).set_index("feature")
    assert table.loc["debt", "Coefficient"] == pytest.approx(-2.1)


def test_pipeline_names_come_from_the_previous_steps():
    pipe = _Pipeline(_linear(COEF, names=None), [f"num__{n}" for n in NAMES])
    assert _table(gph.feature_importance_chart(pipe))["feature"].iloc[0] == "num__debt"


def test_names_default_and_override():
    assert set(_table(gph.feature_importance_chart(IMPORTANCE))["feature"]) == {
        "x0", "x1", "x2", "x3", "x4"}
    custom = [n.upper() for n in NAMES]
    assert _table(gph.feature_importance_chart(_forest(), custom))["feature"].iloc[0] == "INCOME"
    with pytest.raises(ValueError, match="feature_names"):
        gph.feature_importance_chart(IMPORTANCE, NAMES[:2])


def test_top_n_others_and_normalize():
    table = _table(gph.feature_importance_chart(_forest(), top_n=2, others=True,
                                                normalize=True))
    assert table["feature"].tolist() == ["income", "debt", "Other (3 features)"]
    assert table["Share of importance"].tolist() == pytest.approx([0.4, 0.25, 0.35])
    one_left = _table(gph.feature_importance_chart(_forest(), top_n=4, others=True))
    assert one_left["feature"].iloc[-1] == "Other (1 feature)"
    no_others = _table(gph.feature_importance_chart(_forest(), top_n=2))
    assert len(no_others) == 2


def test_normalize_uses_absolute_total():
    table = _table(gph.feature_importance_chart(_linear(COEF), normalize=True))
    assert table["Share of importance"].abs().sum() == pytest.approx(1)
    assert table.set_index("feature").loc["income", "Share of importance"] < 0


def test_value_format_defaults():
    def formats(**kwargs):
        tooltip = gph.feature_importance_chart(_forest(), **kwargs).to_dict()[
            "layer"][-1]["encoding"]["tooltip"]
        return tooltip[1]["format"]
    assert formats() == ",.3f"
    assert formats(normalize=True) == ".1%"
    assert formats(normalize=True, value_format=".2%") == ".2%"


@pytest.mark.parametrize("importances", [
    [], np.array([np.nan, np.nan]), {"only": 0.5}, [0.0, 0.0], [0.3, 0.3, 0.3],
])
def test_robust_inputs(importances):
    assert gph.feature_importance_chart(importances, normalize=True,
                                        show_labels=True).to_dict()["layer"]


def test_nan_values_are_dropped():
    table = _table(gph.feature_importance_chart({"a": 0.5, "b": np.nan, "c": 0.2}))
    assert table["feature"].tolist() == ["a", "c"]


@pytest.mark.parametrize(("importances", "error"), [
    (SimpleNamespace(), TypeError),  # a model that isn't fitted lacks the attributes
    ("abc", TypeError),
    (np.ones((3, 2)), ValueError),
])
def test_invalid_inputs_raise(importances, error):
    with pytest.raises(error):
        gph.feature_importance_chart(importances)


def test_invalid_top_n_raises():
    with pytest.raises(ValueError, match="top_n"):
        gph.feature_importance_chart(IMPORTANCE, top_n=-1)


def test_with_scikit_learn():
    """The real scikit-learn models (if it is installed) are recognized the same way."""
    pytest.importorskip("sklearn")
    from sklearn.datasets import load_iris
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_iris(return_X_y=True, as_frame=True)
    forest = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    perm = permutation_importance(forest, X, y, n_repeats=3, random_state=0)
    for chart in [
        gph.feature_importance_chart(forest, show_error=True),
        gph.feature_importance_chart(pipe, class_label=0),
        gph.feature_importance_chart(perm, X.columns),
    ]:
        assert set(_table(chart)["feature"]) == set(X.columns)


@pytest.mark.parametrize("kwargs", [
    {"show_labels": True},
    {"style": "lollipop", "selection_name": "sel", "orientation": "vertical"},
])
def test_compiles_in_vega_lite(kwargs):
    vlc = pytest.importorskip("vl_convert")
    for importances, names in [(PERMUTATION, NAMES), (_linear(COEF), None)]:
        vlc.vegalite_to_vega(
            gph.feature_importance_chart(importances, names, **kwargs).to_dict(),
        )


# ---------- Reference lines, bands and notes ----------

def _annotation_rows(chart, column: str, mark: str) -> list[dict]:
    spec = chart.to_dict()
    data = [spec["datasets"][layer.get("data", spec.get("data"))["name"]]
            for layer in spec["layer"] if layer["mark"]["type"] == mark]
    return [rows[0] for rows in data if rows and column in rows[0]]


def _lines(chart) -> list[float]:
    return [row["_gph_ref"] for row in _annotation_rows(chart, "_gph_ref", "rule")]


STATS = [gph.RefLine(stat) for stat in ("mean", "median", "min", "max")]


@pytest.mark.parametrize("kwargs", [
    {}, {"top_n": 2}, {"top_n": 2, "others": True}, {"orientation": "vertical"},
    {"style": "lollipop"},
])
def test_statistics_are_of_all_the_features(kwargs):
    chart = gph.feature_importance_chart(_tree(IMPORTANCE), NAMES, ref_lines=STATS, **kwargs)
    assert _lines(chart) == pytest.approx([0.2, 0.2, 0.05, 0.4])


def test_statistics_follow_the_units_of_the_chart():
    mean = [{"value": "mean"}, {"value": 0.1}]
    model = _linear(COEF)
    assert _lines(gph.feature_importance_chart(model, ref_lines=mean)) == pytest.approx(
        [COEF.mean(), 0.1])
    assert _lines(gph.feature_importance_chart(model, absolute=True, ref_lines=mean)) == (
        pytest.approx([np.abs(COEF).mean(), 0.1]))
    assert _lines(gph.feature_importance_chart(_tree(IMPORTANCE * 7), NAMES, normalize=True,
                                               ref_lines=mean)) == pytest.approx([0.2, 0.1])
    assert mean == [{"value": "mean"}, {"value": 0.1}]


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_bands_and_notes_use_the_name_of_the_feature(orientation):
    chart = gph.feature_importance_chart(
        _tree(IMPORTANCE), NAMES, top_n=3, others=True, orientation=orientation,
        ref_bands=[gph.RefBand("income", "debt", axis="x", label="Top"), gph.RefBand(0, 0.05)],
        notes=[gph.Note("n", "debt", 0.25), gph.Note("hidden", "tenure", 0.05),
               gph.Note("rest", "Other (2 features)", 0.15)],
    )
    vlc.vegalite_to_vega(chart.to_dict())
    assert len(_annotation_rows(chart, "_gph_band_start", "rect")) == 2
    texts = [row["_gph_annotation_text"] for row in _annotation_rows(chart, "_gph_note_x", "text")]
    assert texts == ["n", "rest"]  # tenure is left out by top_n


def test_line_of_a_series_is_not_available():
    with pytest.raises(ValueError, match="RefLine.series"):
        gph.feature_importance_chart(_tree(IMPORTANCE), NAMES,
                                     ref_lines=[gph.RefLine("mean", series="x")])
