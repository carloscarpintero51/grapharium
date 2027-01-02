"""Smoke tests for learning_curve_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

EPOCHS = 20
LOSS = 1 / np.arange(1, EPOCHS + 1) + 0.1
VAL_LOSS = LOSS + 0.002 * np.arange(EPOCHS) ** 2  # it goes down and back up
BEST = int(np.argmin(VAL_LOSS)) + 1  # epochs from 1
HISTORY = {"loss": LOSS, "val_loss": VAL_LOSS,
           "accuracy": 1 - LOSS / 2, "val_accuracy": 1 - VAL_LOSS / 2}
RNG = np.random.default_rng(0)
SIZES = np.array([50, 100, 200, 400])
CURVE = (SIZES, RNG.uniform(0.9, 1.0, (4, 5)), RNG.uniform(0.6, 0.8, (4, 5)))


def _spec(history=HISTORY, *args, **kwargs) -> dict:
    return gph.learning_curve_chart(history, *args, **kwargs).to_dict()


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    name = layer.get("data", spec.get("data"))["name"]
    return pd.DataFrame(spec["datasets"][name])


def _lines(spec: dict) -> pd.DataFrame:
    """Data of the line layer of line_chart."""
    layer = next(l for l in spec["layer"] if l["mark"]["type"] == "line")
    return _data(spec, layer)


def _series(spec: dict) -> list:
    return list(pd.unique(_lines(spec)["_gph_series"]))


def _marks(spec: dict, kind: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == kind]


def _best_text(spec: dict) -> str | None:
    texts = [l for l in _marks(spec, "text") if "_gph_text" in _data(spec, l)]
    return _data(spec, texts[0])["_gph_text"][0] if texts else None


@pytest.mark.parametrize("kwargs", [
    {},
    {"metric": "accuracy", "axis_format": ".0%", "value_format": ".1%"},
    {"splits": ["validation"]},
    {"show_gap": True},
    {"show_best": False},
    {"selection_name": "sel", "zoom": True, "pan": True},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": True},
    {"auto_scale_y": False, "interpolate": "monotone", "show_points": True},
    {"show_legend": False, "legend_highlight": False, "line_width": 3},
    {"title": "Training", "x_title": "Epoch", "y_title": "Loss", "width": 500},
])
def test_builds(kwargs):
    _spec(**kwargs)


def test_default_metric_and_splits():
    spec = _spec()
    assert _series(spec) == ["Train", "Validation"]
    data = _lines(spec)
    assert "loss" in data and len(data) == 2 * EPOCHS
    assert data["Epoch"].min() == 1  # epochs from 1
    # Without "loss", the first metric of the history
    spec = _spec({"acc": [0.5, 0.7], "val_acc": [0.4, 0.6]})
    assert "acc" in _lines(spec)


def test_unknown_metric_lists_the_available():
    with pytest.raises(ValueError, match="accuracy"):
        _spec(metric="f1")


def test_bad_splits():
    with pytest.raises(ValueError, match="splits"):
        _spec(splits="validation")
    with pytest.raises(ValueError, match="splits"):
        _spec(splits=["dev"])


@pytest.mark.parametrize(("key", "split", "metric"), [
    ("loss", "Train", "loss"),
    ("train_loss", "Train", "loss"),
    ("val_loss", "Validation", "loss"),
    ("valid/loss", "Validation", "loss"),
    ("loss_val", "Validation", "loss"),
    ("eval-loss", "Validation", "loss"),
    ("validation_loss", "Validation", "loss"),
    ("test_loss", "Test", "loss"),
    ("val_loss_epoch", "Validation", "loss"),  # PyTorch Lightning
])
def test_key_names(key, split, metric):
    spec = _spec({key: [1.0, 0.5]})
    assert _series(spec) == [split]
    assert metric in _lines(spec)


def test_best_epoch():
    spec = _spec()
    assert _best_text(spec) == f"Best epoch: {BEST}"
    ring = next(l for l in _marks(spec, "point") if l["mark"].get("filled") is False)
    assert _data(spec, ring)["Epoch"][0] == BEST
    # With accuracy (higher is better) the same epoch: the maximum
    assert _best_text(_spec(metric="accuracy")) == f"Best epoch: {BEST}"
    assert _best_text(_spec(higher_is_better=True)) == "Best epoch: 1"
    assert _best_text(_spec(show_best=False)) is None
    # Without validation there is no best epoch
    assert _best_text(_spec({"loss": LOSS})) is None


def test_best_text_stays_inside():
    # In the right half, the text goes to the left of the rule
    late = {"loss": LOSS, "val_loss": LOSS + 0.05}  # always going down: best = the last one
    text = next(l for l in _marks(_spec(late), "text") if l["mark"].get("align"))
    assert text["mark"]["align"] == "right"
    text = next(l for l in _marks(_spec(), "text") if l["mark"].get("align"))
    assert text["mark"]["align"] == "left"


def test_keras_history_object():
    class History:  # the same that Keras's model.fit returns
        history = HISTORY
        epoch = list(range(EPOCHS))

    assert _lines(_spec(History())).equals(_lines(_spec()))


def test_dataframe_with_epoch_column():
    # A logger that writes train and validation in different rows
    df = pd.DataFrame({"epoch": [0, 0, 1, 1, 2, 2],
                       "train_loss": [1.0, None, 0.6, None, 0.4, None],
                       "val_loss": [None, 1.1, None, 0.8, None, 0.9],
                       "note": ["a"] * 6})
    spec = _spec(df)
    data = _lines(spec)
    assert _series(spec) == ["Train", "Validation"]
    assert sorted(data["Epoch"].unique()) == [0, 1, 2]  # the column, as it is
    assert data["loss"].notna().all()
    assert _best_text(spec) == "Best epoch: 1"
    # Without an epoch column: one row per epoch from 1
    spec = _spec(pd.DataFrame(HISTORY))
    assert _lines(spec)["Epoch"].tolist()[:2] == [1, 2]


def test_runs():
    runs = {"Adam": HISTORY, "SGD": {k: v * 1.2 for k, v in HISTORY.items()}}
    spec = _spec(runs)
    assert _series(spec) == ["Adam · Train", "Adam · Validation", "SGD · Train",
                             "SGD · Validation"]
    assert _best_text(spec) is None  # no rule with several trainings
    rings = [l for l in _marks(spec, "point") if l["mark"].get("filled") is False]
    assert len(rings) == 2  # one ring per validation
    line = _marks(spec, "line")[0]
    assert "strokeDash" in line["encoding"]  # train dashed
    spec = _spec(runs, splits=["validation"])
    assert _series(spec) == ["Adam", "SGD"]


def test_runs_with_different_axes():
    with pytest.raises(ValueError, match="x axes"):
        _spec({"A": HISTORY, "B": CURVE})


def test_evals_result():
    evals = {"validation_0": {"rmse": list(LOSS)}, "validation_1": {"rmse": list(VAL_LOSS)}}
    spec = _spec(evals)
    assert _series(spec) == ["validation_0", "validation_1"]

    class XGB:
        def evals_result(self):
            return evals

    class LGBM:
        evals_result_ = {"training": {"l2": list(LOSS)}, "valid_1": {"l2": list(VAL_LOSS)}}

    assert _series(_spec(XGB())) == ["validation_0", "validation_1"]
    spec = _spec(LGBM())
    assert _series(spec) == ["training", "valid_1"]
    assert _best_text(spec) == f"Best epoch: {BEST}"  # valid_1 is validation


def test_sklearn_mlp_and_pipeline():
    pytest.importorskip("sklearn")
    from sklearn.datasets import load_iris
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_iris(return_X_y=True)
    model = make_pipeline(StandardScaler(), MLPClassifier(
        max_iter=30, early_stopping=True, random_state=0)).fit(X, y)
    assert _series(_spec(model)) == ["Train"]  # loss_curve_
    assert _series(_spec(model, "score")) == ["Validation"]  # validation_scores_
    with pytest.raises(ValueError, match="Pipeline"):
        _spec(make_pipeline(StandardScaler()).fit(X))


def test_sklearn_learning_curve():
    spec = _spec(CURVE)
    data = _lines(spec)
    assert _series(spec) == ["Train", "Validation"]
    assert sorted(data["Training examples"].unique()) == SIZES.tolist()
    assert np.allclose(data[data["_gph_series"] == "Train"]["score"], CURVE[1].mean(axis=1))
    assert _best_text(spec) is None  # no best epoch by size
    bands = _marks(spec, "area")
    assert len(bands) == 2  # ± one deviation per curve
    # The y axis includes the bands
    y = _marks(spec, "line")[0]["encoding"]["y"]["scale"]["domain"]
    low = (CURVE[2].mean(axis=1) - CURVE[2].std(axis=1)).min()
    assert y[0] == pytest.approx(low)
    assert not _marks(_spec(CURVE, show_std=False), "area")
    # With fit_times and score_times (return_times=True)
    _spec((*CURVE, np.ones((4, 5)), np.ones((4, 5))))


def test_gap():
    spec = _spec(show_gap=True)
    band = _marks(spec, "area")[0]
    assert band["mark"]["fill"] == gph.core.theme.NEUTRAL
    assert "Gap" in _data(spec, spec["layer"][-1])  # in the tooltip
    # Without validation, or with several trainings, there is no gap
    assert not _marks(_spec({"loss": LOSS}, show_gap=True), "area")
    assert not _marks(_spec({"A": HISTORY, "B": HISTORY}, show_gap=True), "area")


def test_bands_keep_the_legend_on_the_lines():
    # The first layer with color must be that of the lines (legend_highlight)
    spec = _spec(CURVE, show_gap=True)
    first = next(l for l in spec["layer"] if "color" in l.get("encoding", {}))
    assert first["mark"]["type"] == "line"


def test_robust_data():
    _spec({})  # empty
    _spec(pd.DataFrame())
    _spec({"loss": [1.0]})  # one epoch
    _spec({"loss": [np.nan, np.nan], "val_loss": [np.nan, 1.0]})  # NaN
    _spec({"loss": [1.0, None, "x"], "val_loss": [2.0, 2.0, 2.0]})  # repeated, text
    _spec({"loss": [1.0, 0.5], "lr": 0.01})  # a scalar in the dict is ignored
    _spec((SIZES, np.full((4, 5), np.nan), RNG.random((4, 5))))  # folds without a score


def test_rejects_unknown_input():
    with pytest.raises(TypeError, match="history"):
        _spec(42)
    with pytest.raises(TypeError, match="history"):
        _spec(object())


# ---------- Reference lines, bands and notes (also in test_annotations.py) ----------

def test_annotations_go_on_the_epochs_and_the_metric():
    spec = _spec(ref_lines=[gph.RefLine(0.5, label="Baseline"), gph.RefLine(10, axis="x")],
                 ref_bands=[gph.RefBand(1, 5, axis="x", label="Warm-up")],
                 notes=[gph.Note("Overfits", 15, 0.5)])
    columns = {column: layer["encoding"] for layer in spec["layer"] for column in _data(spec, layer)
               if column in ("_gph_band_start", "_gph_note_x") and "x" in layer["encoding"]}
    assert set(columns) == {"_gph_band_start", "_gph_note_x"}
    refs = [_data(spec, rule)["_gph_ref"][0] for rule in _marks(spec, "rule")
            if "_gph_ref" in _data(spec, rule)]
    assert refs == [0.5, 10]


def test_statistic_of_a_curve():
    def value(**line):
        spec = _spec(ref_lines=[line])
        rule = next(r for r in _marks(spec, "rule") if "_gph_ref" in _data(spec, r))
        return _data(spec, rule)["_gph_ref"][0], rule["mark"]["color"]

    lowest, color = value(value="min", series="Validation")
    assert lowest == pytest.approx(VAL_LOSS.min())
    assert color == {"expr": "scale('color', \"Validation\")"}
    assert value(value="mean")[0] == pytest.approx(np.concatenate([LOSS, VAL_LOSS]).mean())
    with pytest.raises(ValueError, match="Validation"):  # it lists the curves
        value(value="min", series="val_loss")


def test_bands_go_below_those_of_the_chart():
    spec = _spec(show_gap=True, ref_bands=[gph.RefBand(2, 3, label="High")])
    assert [layer["mark"]["type"] for layer in spec["layer"][:3]] == ["rect", "area", "rule"]
    domain = next(layer["encoding"]["y"]["scale"]["domain"] for layer in spec["layer"]
                  if layer["mark"]["type"] == "line")
    assert max(domain) >= 3  # the axis reaches the band


def test_text_of_the_best_epoch_goes_below_the_other_texts():
    def text_at(**kwargs):
        spec = _spec(**kwargs)
        return next(layer["mark"]["dy"] for layer in _marks(spec, "text")
                    if "_gph_text" in _data(spec, layer))

    band, line = gph.RefBand(1, 5, axis="x", label="Warm-up"), gph.RefLine(9, axis="x", label="LR")
    assert text_at() == 2
    assert text_at(ref_bands=[band]) == 16 and text_at(ref_bands=[band], ref_lines=[line]) == 30
    assert text_at(ref_lines=[gph.RefLine(9, axis="x"), gph.RefLine(0.5, label="L")]) == 2
    # Higher is better: at the bottom, away from them
    assert text_at(metric="accuracy", ref_bands=[band]) == text_at(metric="accuracy") == -2
