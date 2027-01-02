"""Smoke tests for waterfall_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme

DF = pd.DataFrame({
    "step": ["Revenue", "COGS", "Q1", "Marketing", "Refunds", "Other"],
    "amount": [1000.0, -400.0, np.nan, -150.0, np.nan, 50.0],
    "note": ["a", "b", "c", "d", "e", "f"],
})


def _bars(spec: dict) -> dict:
    """Layer of the bars (the one that has y2 or x2)."""
    return next(l for l in spec["layer"] if "y2" in l["encoding"] or "x2" in l["encoding"])


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


@pytest.mark.parametrize("kwargs", [
    {},
    {"totals": ["Q1"]},
    {"totals": ["Q1"], "selection_name": "sel"},
    {"show_labels": False, "show_connectors": False, "legend_highlight": False},
    {"max_labels": 1, "total_label": None, "invert_colors": True},
    {"tooltip_fields": ["note"], "total_label": "Net"},
    {"width": 500, "title": "T", "x_title": "Step", "y_title": "USD",
     "value_format": "$,.0f", "axis_format": "$.2s"},
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.waterfall_chart(
        DF, x="step", y="amount", orientation=orientation, **kwargs,
    ).to_dict()
    assert spec["layer"]


def test_running_totals_and_types():
    spec = gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"]).to_dict()
    data = _data(spec, _bars(spec))
    # "Refunds" (NaN, it isn't a total) is dropped; "Q1" (NaN) takes the running total
    assert data["step"].tolist() == ["Revenue", "COGS", "Q1", "Marketing", "Other", "Total"]
    assert data["_gph_start"].tolist() == [0, 1000, 0, 600, 450, 0]
    assert data["_gph_end"].tolist() == [1000, 600, 600, 450, 500, 500]
    assert data["_gph_type"].tolist() == [
        "Increase", "Decrease", "Total", "Decrease", "Increase", "Total",
    ]


def test_explicit_subtotal_resets_running_total():
    df = pd.DataFrame({"step": ["Start", "A", "B"], "amount": [100.0, 20.0, -5.0]})
    spec = gph.waterfall_chart(df, x="step", y="amount", totals=["Start"]).to_dict()
    data = _data(spec, _bars(spec))
    assert data["_gph_end"].tolist() == [100, 120, 115, 115]


def test_total_label_already_in_data_raises():
    df = pd.DataFrame({"step": ["A", "Total"], "amount": [1.0, 1.0]})
    with pytest.raises(ValueError, match="total_label"):
        gph.waterfall_chart(df, x="step", y="amount")
    # With the total in `totals` and no final bar, it works
    gph.waterfall_chart(df, x="step", y="amount", totals=["Total"], total_label=None).to_dict()


def test_totals_always_labeled_with_max_labels():
    spec = gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"], max_labels=1).to_dict()
    data = _data(spec, _bars(spec))
    labeled = data.loc[data["_gph_show_label"], "step"].tolist()
    assert labeled == ["Revenue", "Q1", "Total"]


def test_legend_only_lists_present_types():
    df = pd.DataFrame({"step": ["A", "B"], "amount": [1.0, 2.0]})
    spec = gph.waterfall_chart(df, x="step", y="amount").to_dict()
    assert _bars(spec)["encoding"]["color"]["scale"]["domain"] == ["Increase", "Total"]


def test_colors_come_from_theme():
    from grapharium.core import theme

    spec = gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"]).to_dict()
    scale = _bars(spec)["encoding"]["color"]["scale"]
    assert dict(zip(scale["domain"], scale["range"])) == {
        "Increase": theme.POSITIVE, "Decrease": theme.NEGATIVE, "Total": theme.NEUTRAL,
    }


def test_params_are_not_duplicated():
    spec = gph.waterfall_chart(DF, x="step", y="amount", selection_name="sel").to_dict()
    params = spec["params"]
    names = [p["name"] for p in params]
    assert len(names) == len(set(names)) == 3  # hover, click, legend
    assert all(len(p["views"]) == 1 for p in params)


def test_connectors_join_consecutive_bars():
    spec = gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"]).to_dict()
    conn = spec["layer"][0]
    assert conn["mark"]["type"] == "line"
    data = _data(spec, conn)
    assert data["_gph_pair"].nunique() == 5  # 6 bars (5 steps + total) -> 5 connectors
    # Each connector is at the height of the end of its first bar
    assert data.groupby("_gph_pair")["_gph_level"].first().tolist() == [1000, 600, 600, 450, 500]


def test_dates_are_formatted():
    df = pd.DataFrame({
        "month": pd.to_datetime(["2026-01-01", "2026-02-01"]), "amount": [5.0, -2.0],
    })
    spec = gph.waterfall_chart(df, x="month", y="amount", date_format="%b").to_dict()
    assert _data(spec, _bars(spec))["month"].tolist() == ["Jan", "Feb", "Total"]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(amount=np.nan),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(amount=-DF["amount"].abs()),  # all negative (running total below 0)
])
@pytest.mark.parametrize("total_label", ["Total", None])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_edge_cases(df, total_label, orientation):
    gph.waterfall_chart(df, x="step", y="amount", totals=["Q1"], total_label=total_label,
                        orientation=orientation, tooltip_fields=["note"]).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"], tooltip_fields=["note"])
    pd.testing.assert_frame_equal(DF, before)


def test_horizontal_swaps_channels():
    spec = gph.waterfall_chart(DF, x="step", y="amount", orientation="horizontal").to_dict()
    bars = _bars(spec)["encoding"]
    assert bars["y"]["field"] == "step" and bars["y"]["type"] == "nominal"
    assert bars["x"]["type"] == "quantitative" and "x2" in bars
    hover = spec["layer"][-1]
    assert hover["encoding"]["y"]["field"] == "step"
    assert "height" in hover["mark"] and "width" not in hover["mark"]


@pytest.mark.parametrize("invert", [False, True])
def test_invert_colors_swaps_increase_and_decrease(invert):
    spec = gph.waterfall_chart(DF, x="step", y="amount", totals=["Q1"],
                               invert_colors=invert).to_dict()
    scale = _bars(spec)["encoding"]["color"]["scale"]
    colors = dict(zip(scale["domain"], scale["range"]))
    up, down = (theme.NEGATIVE, theme.POSITIVE) if invert else (theme.POSITIVE, theme.NEGATIVE)
    assert colors == {"Increase": up, "Decrease": down, "Total": theme.NEUTRAL}


STEPS = pd.DataFrame({"category": ["Start", "Sales", "Costs", "Tax"],
                      "value": [100.0, 80.0, -90.0, -1.0]})  # 100, 180, 90, 89


def _note(step: str, value: float, **kwargs) -> dict:
    """Mark of the text of a note."""
    spec = gph.waterfall_chart(STEPS, totals=["Start"], width=400, height=300,
                               notes=[gph.Note("note", step, value)], **kwargs).to_dict()
    return next(layer["mark"] for layer in spec["layer"] if layer["mark"]["type"] == "text"
                and "_gph_note_x" in spec["datasets"][layer["data"]["name"]][0])


def test_note_goes_beyond_the_end_of_its_step():
    plain = {"show_labels": False}
    assert _note("Sales", 180, **plain)["dy"] == -10  # it goes up: above
    assert _note("Costs", 90, **plain)["dy"] == 10  # it goes down to there: below
    assert _note("Costs", 180, **plain)["dy"] == -10
    assert _note("Costs", 130, **plain)["dx"] == 10  # inside: to one side
    assert _note("Costs", 90, orientation="horizontal", **plain)["dx"] == -10


def test_note_leaves_the_label_of_its_step_in_between():
    assert _note("Sales", 180)["dy"] == -26  # the label is above the bar
    assert _note("Costs", 90)["dy"] == 10  # and not below
    # A bar below 0 has its label below, also if it is so short that both ends are close
    down = pd.DataFrame({"category": ["a", "b"], "value": [-100.0, 1.0]})
    spec = gph.waterfall_chart(down, width=400, height=300,
                               notes=[gph.Note("note", "b", -99)]).to_dict()
    text = next(layer["mark"] for layer in spec["layer"] if layer["mark"]["type"] == "text"
                and "_gph_note_x" in spec["datasets"][layer["data"]["name"]][0])
    assert text["dy"] == -10
