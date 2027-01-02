"""Smoke tests for target_bar_chart."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme

DF = pd.DataFrame({
    "category": ["Housing", "Food", "Transport", "Gifts", "Finance"],
    "spent": [593.0, 451.0, 354.0, 78.0, 3.0],
    "limit": [580.0, 520.0, 220.0, 78.0, 10.0],
    "note": ["a", "b", "c", "d", "e"],
})
KW = {"x": "category", "y": "spent", "target": "limit"}


def _layer(spec: dict, mark: str) -> dict:
    """First layer with that type of mark."""
    return next(l for l in spec["layer"] if l["mark"]["type"] == mark)


def _value_bar(spec: dict) -> dict:
    """Layer of the value bar (positives): the first bar colored by status."""
    return next(l for l in spec["layer"]
                if l["mark"]["type"] == "bar" and "color" in l.get("encoding", {}))


def _data(spec: dict) -> pd.DataFrame:
    """
    Data of the chart. All the layers use the same table, so Altair puts it only once at the top
    level (spec["data"]) and stores it in spec["datasets"].
    """
    return pd.DataFrame(spec["datasets"][spec["data"]["name"]])


@pytest.mark.parametrize("kwargs", [
    {},
    {"over_target": "good"},
    {"target_style": "bar"},
    {"target_style": "line", "selection_name": "sel"},
    {"selection_name": "sel"},
    {"show_labels": False, "legend_highlight": False},
    {"label_parts": ("percent",)},
    {"label_parts": ("target", "value"), "percent_format": ".1%"},
    {"label_parts": ()},
    {"status_labels": ("OK", "Over budget"), "tooltip_fields": ["note"]},
    {"show_value_axis": False, "show_grid": False},
    {"width": 500, "height": 300, "title": "T", "x_title": "Category", "y_title": "USD",
     "value_format": "$,.0f", "axis_format": "$.2s"},
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.target_bar_chart(DF, orientation=orientation, **KW, **kwargs).to_dict()
    assert spec["layer"]


def test_status_when_over_is_bad():
    data = _data(gph.target_bar_chart(DF, **KW).to_dict())
    # Matching the limit (Gifts) isn't going over
    assert data["_gph_status"].tolist() == [
        "Over limit", "Within limit", "Over limit", "Within limit", "Within limit",
    ]


def test_status_when_over_is_good():
    data = _data(gph.target_bar_chart(DF, over_target="good", **KW).to_dict())
    # Reaching the goal (Gifts) counts as met
    assert data["_gph_status"].tolist() == [
        "Target met", "Below target", "Target met", "Target met", "Below target",
    ]


@pytest.mark.parametrize(("over_target", "color"), [
    ("bad", theme.NEGATIVE), ("good", theme.POSITIVE),
])
def test_colors_come_from_theme(over_target, color):
    spec = gph.target_bar_chart(DF, over_target=over_target, **KW).to_dict()
    bar = next(l for l in spec["layer"] if "color" in l.get("encoding", {}))
    assert bar["encoding"]["color"]["scale"]["range"] == [theme.NEUTRAL, color]


def test_legend_always_lists_both_states():
    df = DF.assign(spent=1.0)  # nobody goes over
    spec = gph.target_bar_chart(df, **KW).to_dict()
    bar = next(l for l in spec["layer"] if "color" in l.get("encoding", {}))
    assert bar["encoding"]["color"]["scale"]["domain"] == ["Within limit", "Over limit"]


def test_percent_and_difference():
    data = _data(gph.target_bar_chart(DF, **KW).to_dict())
    assert data["_gph_pct"].round(3).tolist() == [1.022, 0.867, 1.609, 1.0, 0.3]
    assert data["_gph_diff"].tolist() == [13, -69, 134, 0, -7]
    # The label goes at the farthest end of the two bars
    assert data["_gph_label_at"].tolist() == [593, 520, 354, 78, 10]


def test_missing_or_zero_target():
    df = pd.DataFrame({"category": ["A", "B"], "spent": [5.0, 5.0], "limit": [np.nan, 0.0]})
    data = _data(gph.target_bar_chart(df, **KW).to_dict())
    assert data["_gph_pct"].isna().all()  # without a target > 0 there is no percentage
    # Without a target it never goes over; with a target of 0, any spending goes over
    assert data["_gph_status"].tolist() == ["Within limit", "Over limit"]


def test_label_expression_skips_missing_parts():
    spec = gph.target_bar_chart(DF, value_format="$,.0f", **KW).to_dict()
    text = _layer(spec, "text")["mark"]["text"]["expr"]
    assert 'format(datum._gph_value, "$,.0f")' in text
    assert "isValid(datum._gph_target)" in text and '" / "' in text and '" · "' in text


def test_vertical_labels_use_line_breaks():
    spec = gph.target_bar_chart(DF, orientation="vertical", **KW).to_dict()
    mark = _layer(spec, "text")["mark"]
    expr = mark["text"]["expr"]
    assert mark["lineBreak"] == "\n" and "\\n" in expr
    # Value and target on the same line ("20/22"); the percentage, on the next one
    assert '"/" + format(datum._gph_target' in expr and '" / "' not in expr
    assert mark["dy"] == -4 - 13  # two lines: one moves up


def test_vertical_label_lines():
    from grapharium.part_of_whole.target_bar import _label_lines
    assert _label_lines(["value", "target", "percent"]) == 2
    assert _label_lines(["percent"]) == 1
    assert _label_lines(["target", "value"]) == 2  # target first: they aren't joined


def test_no_labels_layer_without_parts():
    spec = gph.target_bar_chart(DF, label_parts=(), **KW).to_dict()
    assert all(l["mark"]["type"] != "text" for l in spec["layer"])


def _domain_max(spec: dict, width: float) -> float:
    """Evaluates in Python the domainMax expression of the value axis with that width."""
    expr = spec["layer"][0]["encoding"]["x"]["scale"]["domainMax"]["expr"]
    return eval(expr.replace("width", str(width)))  # max/min/numbers: valid in Python


def test_horizontal_label_room_follows_real_width():
    # The axis stretches with the real width (Vega's `width` signal), not an assumed one
    spec = gph.target_bar_chart(DF, **KW).to_dict()
    narrow, wide = _domain_max(spec, 300), _domain_max(spec, 1600)
    assert narrow > wide > 593
    assert wide < 593 * 1.2  # in a wide chart the label barely needs room
    # The hover strip covers the label area and is clipped to the data area
    assert _data(spec)["_gph_ymax"].iloc[0] > narrow
    assert spec["layer"][-1]["mark"]["clip"] is True


def test_label_room_skips_rows_that_cannot_decide():
    from grapharium.part_of_whole.target_bar import _label_room_expr, _prepare
    data = _prepare(DF, "category", "spent", "limit", "bad", "a", "b", "%b %Y")
    expr = _label_room_expr(data, 593.0, ["value", "target", "percent"], ",.0f", ".0%")
    # Gifts (78 / 78) and Finance (3 / 10) have shorter labels than larger rows
    assert expr.count("max(width, 1)") < len(DF)


def test_no_label_room_without_labels():
    spec = gph.target_bar_chart(DF, show_labels=False, **KW).to_dict()
    assert "scale" not in spec["layer"][0]["encoding"]["x"]
    assert _data(spec)["_gph_ymax"].iloc[0] == 593


def test_vertical_label_room_is_computed_in_python():
    spec = gph.target_bar_chart(DF, orientation="vertical", **KW).to_dict()
    assert "scale" not in spec["layer"][0]["encoding"]["y"]
    assert _data(spec)["_gph_ymax"].iloc[0] > 593


def test_repeated_categories_are_summed():
    data = _data(gph.target_bar_chart(pd.concat([DF, DF]), **KW).to_dict())
    assert data["category"].tolist() == DF["category"].tolist()
    assert data["_gph_value"].tolist() == (DF["spent"] * 2).tolist()
    assert data["_gph_target"].tolist() == (DF["limit"] * 2).tolist()


def test_dates_are_formatted():
    df = pd.DataFrame({
        "month": pd.to_datetime(["2026-01-01", "2026-02-01"]),
        "spent": [5.0, 2.0], "limit": [4.0, 4.0],
    })
    spec = gph.target_bar_chart(df, x="month", y="spent", target="limit",
                                date_format="%b").to_dict()
    assert _data(spec)["month"].tolist() == ["Jan", "Feb"]


def test_params_are_not_duplicated():
    spec = gph.target_bar_chart(DF, selection_name="sel", **KW).to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 3  # hover, click, legend
    assert all(len(p["views"]) == 1 for p in spec["params"])


@pytest.mark.parametrize(("style", "track", "tick"), [
    ("both", True, True), ("bar", True, False), ("line", False, True),
])
def test_target_style_picks_layers(style, track, tick):
    spec = gph.target_bar_chart(DF, target_style=style, **KW).to_dict()
    bars = [l for l in spec["layer"] if l["mark"]["type"] == "bar" and "transform" in l]
    has_track = any("color" not in l.get("encoding", {}) for l in bars)
    has_tick = any(l["mark"]["type"] == "tick" for l in spec["layer"])
    assert (has_track, has_tick) == (track, tick)
    # The value axis (and its room for the labels) is always on some layer
    axes = [l["encoding"]["x"] for l in spec["layer"] if "axis" in l["encoding"].get("x", {})]
    assert axes and all("domainMax" in a["scale"] for a in axes)


def test_invalid_target_style_raises():
    with pytest.raises(ValueError, match="target_style"):
        gph.target_bar_chart(DF, target_style="none", **KW)


@pytest.mark.parametrize("style", ["bar", "line"])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_target_style_compiles_in_vega_lite(style, orientation):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.target_bar_chart(DF, target_style=style, orientation=orientation,
                                              selection_name="sel", **KW).to_dict())


def test_invalid_over_target_raises():
    with pytest.raises(ValueError, match="over_target"):
        gph.target_bar_chart(DF, over_target="neutral", **KW)


def test_horizontal_swaps_channels():
    spec = gph.target_bar_chart(DF, **KW).to_dict()  # horizontal by default
    track = spec["layer"][0]["encoding"]
    assert track["y"]["field"] == "category" and track["x"]["type"] == "quantitative"
    assert "height" in _value_bar(spec)["mark"]  # thin bar: thickness relative to the band
    spec = gph.target_bar_chart(DF, orientation="vertical", **KW).to_dict()
    assert spec["layer"][0]["encoding"]["x"]["field"] == "category"
    assert "width" in _value_bar(spec)["mark"]


@pytest.mark.parametrize(("orientation", "end", "base"), [
    ("horizontal", {"cornerRadiusTopRight", "cornerRadiusBottomRight"},
     {"cornerRadiusTopLeft", "cornerRadiusBottomLeft"}),
    ("vertical", {"cornerRadiusTopLeft", "cornerRadiusTopRight"},
     {"cornerRadiusBottomLeft", "cornerRadiusBottomRight"}),
])
def test_only_the_end_away_from_zero_is_rounded(orientation, end, base):
    spec = gph.target_bar_chart(DF, orientation=orientation, **KW).to_dict()
    bars = [l for l in spec["layer"] if l["mark"]["type"] == "bar" and "transform" in l]
    assert len(bars) == 4  # background and value, each one in positives and negatives
    positive, negative = bars[0]["mark"], bars[1]["mark"]
    assert end <= positive.keys() and not base & positive.keys()
    assert base <= negative.keys() and not end & negative.keys()
    assert all("cornerRadius" not in l["mark"] for l in bars)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(spent=np.nan),  # all NaN in the value
    DF.assign(limit=np.nan),  # no targets
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(spent=-DF["spent"]),  # negative values
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_edge_cases(df, orientation):
    gph.target_bar_chart(df, orientation=orientation, tooltip_fields=["note"], **KW).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.target_bar_chart(DF, tooltip_fields=["note"], **KW)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_compiles_in_vega_lite(orientation):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.target_bar_chart(DF, orientation=orientation,
                                              selection_name="sel", **KW).to_dict())


# ---------- Reference lines, bands and notes (also in test_annotations_bars.py) ----------

SIZE = {"width": 600, "height": 400}
ORIENTATIONS = ["horizontal", "vertical"]


def _texts(chart) -> dict[str, tuple[float, float]]:
    """Position of each text of the drawing."""
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>(.*?)</text>',
                       vlc.vegalite_to_svg(chart.to_dict()))
    return {re.sub("<[^>]*>", "", text): (float(x), float(y)) for x, y, text in found}


def _note_data(chart, mark: str) -> list[dict]:
    """Row and mark of each layer of the notes with that type of mark."""
    spec = chart.to_dict()
    rows = [(spec["datasets"][layer.get("data", spec.get("data"))["name"]], layer["mark"])
            for layer in spec["layer"] if layer["mark"]["type"] == mark]
    return [data[0] | {"mark": mark} for data, mark in rows if data and "_gph_note_x" in data[0]]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("show_labels", [True, False])
def test_note_before_the_end_goes_past_the_label(orientation, show_labels):
    """Food: 451 of 520. The ring stays at 451 and the text goes beyond the target and the label."""
    chart = gph.target_bar_chart(DF, **KW, **SIZE, orientation=orientation, show_labels=show_labels,
                                 value_format=",.0f", notes=[gph.Note("Cooking", "Food", 451)])
    field = "_gph_note_x" if orientation == "horizontal" else "_gph_note_y"
    ring, = _note_data(chart, "point")
    text, = _note_data(chart, "text")
    assert ring[field] == 451 and text[field] == 520 and text["_gph_annotation_text"] == "Cooking"
    at = _texts(chart)
    if show_labels and orientation == "horizontal":
        assert at["Cooking"][0] > at["451 / 520 · 87%"][0] + 5 * len("451 / 520 · 87%")
    elif show_labels:
        assert at["Cooking"][1] < at["451/52087%"][1] - 10


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_note_with_a_position_stays_at_its_point(orientation):
    chart = gph.target_bar_chart(DF, **KW, orientation=orientation,
                                 notes=[gph.Note("n", "Food", 200, position="left")])
    field = "_gph_note_x" if orientation == "horizontal" else "_gph_note_y"
    text, = _note_data(chart, "text")
    assert text[field] == 200 and text["mark"]["dx"] == -10


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_note_of_a_negative_bar_goes_past_its_target(orientation):
    df = pd.DataFrame({"category": ["a", "b"], "value": [100.0, -40.0], "target": [90.0, -80.0]})
    chart = gph.target_bar_chart(df, **SIZE, orientation=orientation,
                                 notes=[gph.Note("Worst", "b", -40)])
    field = "_gph_note_x" if orientation == "horizontal" else "_gph_note_y"
    assert _note_data(chart, "point")[0][field] == -40
    assert _note_data(chart, "text")[0][field] == -80
    x, y = _texts(chart)["Worst"]
    assert y <= 400 if orientation == "vertical" else x - 6 * len("Worst") >= 0


def test_note_before_the_end_without_ring():
    chart = gph.target_bar_chart(DF, **KW, notes=[gph.Note("n", "Food", 451, marker=False)])
    assert not _note_data(chart, "point") and len(_note_data(chart, "text")) == 1


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("show_labels", [True, False])
@pytest.mark.parametrize("options", [{}, {"distance": 40}])
def test_notes_fit_in_the_data_area(orientation, show_labels, options):
    df = pd.DataFrame({"category": ["a", "b"], "value": [100.0, -40.0], "target": [90.0, np.nan]})
    notes = [gph.Note("Best of all", "a", 100, **options), gph.Note("Worst", "b", -40, **options)]
    at = _texts(gph.target_bar_chart(df, **SIZE, orientation=orientation, show_labels=show_labels,
                                     notes=notes))
    (x1, y1), (x2, y2) = at["Best of all"], at["Worst"]
    if orientation == "vertical":
        assert y1 >= 10 and y2 <= 400
    else:
        assert x1 + 6 * len("Best of all") <= 600 and x2 - 6 * len("Worst") >= 0


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("show_labels", [True, False])
def test_axis_reaches_the_lines_and_bands_beyond_the_bars(orientation, show_labels):
    chart = gph.target_bar_chart(
        DF, **KW, **SIZE, orientation=orientation, show_labels=show_labels,
        ref_lines=[gph.RefLine(900, label="Cap")],
        ref_bands=[gph.RefBand(-200, None, label="All")],
    )
    x, y = _texts(chart)["Cap"]  # next to its line
    assert (0 < x <= 610 and y < 0) if orientation == "horizontal" else (0 < y < 400 and x > 600)
    spec = chart.to_dict()
    strip = pd.DataFrame(spec["datasets"][spec["layer"][-1]["data"]["name"]])
    assert strip["_gph_ymin"].iloc[0] == -200 and strip["_gph_ymax"].iloc[0] >= 900


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("values", [[100.0, -40.0], [-100.0, -40.0]])
def test_labels_fit_with_negative_values(orientation, values):
    df = pd.DataFrame({"category": ["a", "b"], "value": values,
                       "target": [values[0] * 0.9, -80.0]})
    at = _texts(gph.target_bar_chart(df, width=400, height=300, orientation=orientation,
                                     value_format=",.0f"))
    for text, (x, y) in at.items():
        if "%" in text:
            assert y >= 0 if orientation == "vertical" else x + 5.5 * len(text) <= 400


def test_annotations_do_not_change_the_rest():
    plain = gph.target_bar_chart(DF, **KW).to_dict()
    empty = gph.target_bar_chart(DF, **KW, ref_lines=[], ref_bands=None, notes=[]).to_dict()
    assert plain == empty
