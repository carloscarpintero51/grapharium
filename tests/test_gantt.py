"""Smoke tests for gantt_chart."""

import json
import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core.theme import NEGATIVE
from grapharium.custom.gantt import _LAST, _NEXT, _SEP, _SLOT, _START, _P, _period, _prepare

DF = pd.DataFrame({
    "task": ["Research", "Design", "Build", "Test", "Launch"],
    "start": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-10", "2026-01-20",
                             "2026-02-01"]),
    "end": pd.to_datetime(["2026-01-07", "2026-01-15", "2026-01-31", "2026-02-05",
                           "2026-02-03"]),
    "owner": ["Ana", "Ana", "Luis", "Ana", "Luis"],
    "team": ["Design", "Design", "Dev", "QA", "Dev"],
    "progress": [1.0, 0.6, 0.3, 0.0, 0.0],
    "icon": ["menu_book", "star", "computer", None, "bolt"],
    "note": list("abcde"),
})


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


@pytest.mark.parametrize("kwargs", [
    {},
    {"row": "owner"},
    {"row": "owner", "color": "team", "progress": "progress", "icon": "icon"},
    {"progress": "progress", "today": "2026-01-18"},
    {"today": True, "selection_name": "sel"},
    {"zoom": True, "pan": True, "selection_name": "sel", "progress": "progress"},
    {"show_labels": False, "color": "team", "show_legend": False},
    {"label": "note", "icon": "icon", "show_grid": False},
    {"color": "team", "legend_highlight": False},
    {"color": "team", "legend_zoom": True, "progress": "progress", "icon": "icon",
     "today": "2026-01-18", "selection_name": "sel", "zoom": True},
    {"color": "team", "row": "owner", "legend_zoom": True, "show_legend": False},
    {"legend_zoom": True},  # without color: it does nothing
    {"progress": "progress", "show_progress": True},
    {"progress": "progress", "show_progress": True, "progress_format": ".1%",
     "row": "owner", "color": "team", "icon": "icon", "legend_zoom": True, "zoom": True},
    {"progress": "progress", "show_progress": True, "show_labels": False},
    {"show_progress": True},  # without progress: it does nothing
    {"color": "team", "palette": {"Design": "#00A972", "Dev": "#C28800", "QA": "#FF3621"}},
    {"color": "team", "palette": {"Dev": "#C28800"}, "legend_zoom": True,
     "progress": "progress", "show_progress": True},
    {"color": "team", "palette": ["#111111", "#222222"]},
    {"color": "team", "palette": "set2", "legend_zoom": True},
    {"palette": {"a": "#000000"}},  # without color: it has no effect
    {"tooltip_fields": ["note"], "row": "owner", "row_title": "Owner"},
    {"width": 600, "height": 300, "row_height": 28, "title": "Plan",
     "date_format": "%d %b", "axis_format": "%b %d"},
    {"time_unit": "month", "color": "team", "legend_zoom": True, "today": "2026-04-18",
     "zoom": True, "selection_name": "sel"},
    {"corner_radius": 0, "progress": "progress"},
    {"corner_radius": 99, "progress": "progress", "icon": "icon"},  # cap: pill
])
def test_builds_valid_spec(kwargs):
    spec = gph.gantt_chart(DF, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"row": "owner", "color": "team", "progress": "progress", "icon": "icon",
     "today": "2026-01-18", "zoom": True, "pan": True, "selection_name": "sel"},
    {"progress": "progress", "corner_radius": 8},
])
def test_compiles_in_vega_lite(kwargs):
    vlc = pytest.importorskip("vl_convert")
    spec = gph.gantt_chart(DF, width=700, **kwargs).to_dict()
    assert vlc.vegalite_to_svg(spec).startswith("<svg")


def test_does_not_modify_df():
    before = DF.copy()
    gph.gantt_chart(DF, row="owner", progress="progress", icon="icon", color="team")
    pd.testing.assert_frame_equal(DF, before)


def test_end_is_inclusive_and_dates_drop_the_time():
    df = pd.DataFrame({"task": ["A"], "start": ["2026-01-01 15:30"], "end": ["2026-01-03"]})
    data, _ = _prepare(df, "task", "start", "end", None, None, None, None, [])
    assert data["_gph_days"].tolist() == [3]
    assert data[_START].iloc[0] == pd.Timestamp("2026-01-01")


def test_swaps_reversed_dates_and_drops_incomplete_rows():
    df = pd.DataFrame({"task": ["A", "B", None, "D"],
                       "start": ["2026-01-05", "2026-01-01", "2026-01-01", None],
                       "end": ["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-02"]})
    data, _ = _prepare(df, "task", "start", "end", None, None, None, None, [])
    assert data["task"].tolist() == ["A", "B"]
    assert data[_START].iloc[0] == pd.Timestamp("2026-01-01")
    assert data[_LAST].iloc[0] == pd.Timestamp("2026-01-05")


def test_progress_is_clipped_to_0_1():
    df = DF.assign(progress=[2.0, -1.0, np.nan, 0.5, "x"])
    data, _ = _prepare(df, "task", "start", "end", None, "progress", None, None, [])
    assert data[_P].tolist() == [1.0, 0.0, 0.0, 0.5, 0.0]


def test_overlapping_tasks_of_a_row_get_their_own_lanes():
    data, slots = _prepare(DF, "task", "start", "end", "owner", None, None, None, [])
    lanes = {t: s.split(_SEP)[1] for t, s in zip(data["task"], data[_SLOT])}
    # Ana: Research (1-7) and Design (5-15) overlap; Test (20-) fits in the first one
    assert lanes["Research"] != lanes["Design"]
    assert lanes["Test"] == lanes["Research"]
    # Luis: Build (10-31) and Launch (1-3 Feb) don't overlap: a single sub-row
    assert lanes["Build"] == lanes["Launch"] == "0"
    assert len(slots) == 3  # Ana x2 + Luis x1
    # each row names only one of its sub-rows
    named = [s.split(_SEP)[0] for s in slots if s.split(_SEP)[2] == "1"]
    assert named == ["Ana", "Luis"]


def test_one_row_per_task_without_row():
    _, slots = _prepare(DF, "task", "start", "end", None, None, None, None, [])
    assert [s.split(_SEP)[0] for s in slots] == DF["task"].tolist()


def test_repeated_task_names_and_index_are_kept():
    df = pd.concat([DF, DF])  # repeated index and tasks with the same name
    data, slots = _prepare(df, "task", "start", "end", None, None, None, None, [])
    assert len(data) == len(slots) == 10


def test_today_line_uses_the_semantic_color():
    spec = json.dumps(gph.gantt_chart(DF, today="2026-01-18").to_dict())
    assert NEGATIVE in spec and "Today" in spec
    assert NEGATIVE not in json.dumps(gph.gantt_chart(DF).to_dict())


def test_row_labels_hidden_when_titles_are_in_the_bars():
    def label_expr(**kw):
        spec = gph.gantt_chart(DF, **kw).to_dict()
        return spec["layer"][0]["encoding"]["y"]["axis"]["labelExpr"]

    assert label_expr() == "''"
    assert label_expr(show_labels=False) != "''"
    assert label_expr(row="owner") != "''"


def test_icons_become_svg_paths():
    spec = gph.gantt_chart(DF, icon="icon").to_dict()
    points = [l for l in spec["layer"] if l["mark"]["type"] == "point"]
    assert len(points) == 1
    icons = _data(spec, points[0])["_gph_icon"].dropna()
    assert len(icons) == 4 and all(p.startswith("M") for p in icons)


@pytest.mark.parametrize("df", [
    DF.iloc[0:0],
    DF.iloc[:1],
    DF.assign(start=pd.NaT),
])
def test_robust_data(df):
    spec = gph.gantt_chart(df, row="owner", progress="progress", icon="icon",
                           color="team", today="2026-01-10").to_dict()
    assert spec["layer"]


def _legend_params(spec: dict) -> list[dict]:
    """Selections bound to the legend (Altair moves the params of the layers up to the spec)."""
    params = spec.get("params", []) + [p for l in spec["layer"] for p in l.get("params", [])]
    return [p for p in params if "legend" in json.dumps(p.get("bind", ""))]


def test_legend_highlight_by_default_with_color():
    spec = gph.gantt_chart(DF, color="team").to_dict()
    assert len(_legend_params(spec)) == 1
    assert _legend_params(gph.gantt_chart(DF).to_dict()) == []  # no color, no legend
    assert _legend_params(gph.gantt_chart(DF, color="team", show_legend=False).to_dict()) == []


def test_legend_zoom_filters_every_task_layer():
    spec = gph.gantt_chart(DF, color="team", progress="progress", icon="icon",
                           today="2026-01-18", legend_zoom=True).to_dict()
    (param,) = _legend_params(spec)
    assert param["name"] == "gph_gantt_legend"  # fixed: an expression names it
    tasks = spec["layer"][0]["data"]  # the today layers carry other data
    task_layers = [l for l in spec["layer"] if l["data"] == tasks]
    other = [l for l in spec["layer"] if l["data"] != tasks]
    assert len(task_layers) == 6 and len(other) == 3  # today: line, box and text
    legend_filter = {"filter": {"param": "gph_gantt_legend"}}
    assert all(legend_filter in l["transform"] for l in task_layers)
    assert not any(legend_filter in l.get("transform", []) for l in other)
    # the legend keeps all the groups
    color = spec["layer"][0]["encoding"]["color"]
    assert color["scale"]["domain"] == ["Design", "Dev", "QA"]


def test_legend_zoom_keeps_rows_only_with_row():
    def y_domain(**kw):
        spec = gph.gantt_chart(DF, color="team", legend_zoom=True, **kw).to_dict()
        return spec["layer"][0]["encoding"]["y"]["scale"].get("domain")

    assert y_domain() is None  # one row per task: the empty ones are removed
    assert len(y_domain(row="owner")) == 3  # Ana x2 + Luis


def _texts(spec: dict) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == "text"]


def test_show_progress_writes_the_formatted_percentage():
    spec = gph.gantt_chart(DF, progress="progress", show_progress=True,
                           progress_format=".1%").to_dict()
    (pct,) = [l for l in _texts(spec) if l["encoding"]["text"]["field"] == "_gph_pct"]
    assert _data(spec, pct)["_gph_pct"].tolist() == ["100.0%", "60.0%", "30.0%", "0.0%", "0.0%"]
    assert pct["encoding"]["x"]["field"] == "_gph_end"  # at the end of the bar
    # outside, left-aligned (align left), or, if it doesn't fit, inside on the right
    assert "'left' : 'right'" in pct["mark"]["align"]["expr"]


def test_show_progress_needs_progress():
    spec = gph.gantt_chart(DF, show_progress=True).to_dict()
    assert all(l["encoding"]["text"]["field"] != "_gph_pct" for l in _texts(spec))


def test_next_start_in_the_same_lane():
    # the percentage outside reaches up to the start of the next task of its sub-row
    data, _ = _prepare(DF, "task", "start", "end", "owner", None, None, None, [])
    nxt = dict(zip(data["task"], data[_NEXT]))
    assert nxt["Research"] == pd.Timestamp("2026-01-20")  # Test, in the same sub-row
    assert nxt["Build"] == pd.Timestamp("2026-02-01")  # Launch
    assert pd.isna(nxt["Design"]) and pd.isna(nxt["Launch"])


def _color_scale(spec: dict) -> dict:
    return spec["layer"][0]["encoding"]["color"].get("scale", {})


def test_palette_dict_maps_each_group_to_its_color():
    # traffic light: the order of the dict rules in the legend, not that of the data
    lights = {"QA": "#FF3621", "Design": "#00A972", "Dev": "#C28800"}
    scale = _color_scale(gph.gantt_chart(DF, color="team", palette=lights).to_dict())
    assert scale == {"domain": ["QA", "Design", "Dev"],
                     "range": ["#FF3621", "#00A972", "#C28800"]}


def test_palette_dict_unmapped_groups_go_grey_at_the_end():
    from grapharium.core.theme import NEUTRAL

    scale = _color_scale(gph.gantt_chart(DF, color="team", palette={"Dev": "#C28800",
                                                                   "Other": "#000000"}).to_dict())
    assert scale["domain"] == ["Dev", "Design", "QA"]  # "Other" isn't in the data
    assert scale["range"] == ["#C28800", NEUTRAL, NEUTRAL]


def test_palette_list_and_scheme():
    assert _color_scale(gph.gantt_chart(DF, color="team", palette=["#111111", "#222222"])
                        .to_dict()) == {"range": ["#111111", "#222222"]}
    scale = _color_scale(gph.gantt_chart(DF, color="team", palette="set2",
                                         legend_zoom=True).to_dict())
    assert scale == {"scheme": "set2", "domain": ["Design", "Dev", "QA"]}


@pytest.mark.parametrize("palette", ["not_a_scheme", ["#111111"], {"Dev": None}])
def test_palette_rejects_bad_values(palette):
    with pytest.raises(ValueError):
        gph.gantt_chart(DF, color="team", palette=palette)


@pytest.mark.parametrize("show_grid, grid_lines, vertical, horizontal", [
    (True, "both", True, True),
    (True, "vertical", True, False),
    (True, "horizontal", False, True),
    (False, "both", False, False),
    (False, "vertical", False, False),
])
def test_grid_lines(show_grid, grid_lines, vertical, horizontal):
    spec = gph.gantt_chart(DF, row="owner", show_grid=show_grid,
                           grid_lines=grid_lines).to_dict()
    encoding = spec["layer"][0]["encoding"]
    assert encoding["x"]["axis"]["grid"] is vertical
    assert encoding["y"]["axis"]["grid"] is horizontal


def test_grid_lines_rejects_bad_values():
    with pytest.raises(ValueError, match="grid_lines"):
        gph.gantt_chart(DF, grid_lines="x")


def test_corner_radius_is_fixed_and_done_segment_matches():
    """The radius doesn't depend on the height of the bar and the completed stretch is a path with
    that radius (a rect with corners doesn't fit: Vega caps its radius at half its width)."""
    layers = gph.gantt_chart(DF, progress="progress", corner_radius=5).to_dict()["layer"]
    bar = next(layer["mark"] for layer in layers if layer["mark"]["type"] == "bar")
    assert bar["cornerRadius"] == 5
    done = next(layer["mark"] for layer in layers if layer["mark"]["type"] == "point"
                and "shape" in layer["mark"])
    assert "min(5, " in done["shape"]["expr"] and "'A'" in done["shape"]["expr"]


@pytest.mark.parametrize("width", [80, 700])
def test_done_path_renders(width):
    """The path of the completed stretch is valid for Vega: short stretches, almost complete ones
    and bars narrower than their height (with 80 px)."""
    vlc = pytest.importorskip("vl_convert")
    df = DF.assign(progress=[0.02, 0.5, 0.98, 0.3, 0.0])
    spec = gph.gantt_chart(df, progress="progress", width=width).to_dict()
    assert "<svg" in vlc.vegalite_to_svg(spec)


def test_default_corner_radius_is_a_pill():
    """By default, radius = half the height of the bar (row_height * _BAR_RATIO)."""
    layers = gph.gantt_chart(DF, row_height=40).to_dict()["layer"]
    bar = next(layer["mark"] for layer in layers if layer["mark"]["type"] == "bar")
    assert bar["cornerRadius"] == bar["height"] / 2


def test_negative_corner_radius_raises():
    with pytest.raises(ValueError, match="corner_radius"):
        gph.gantt_chart(DF, corner_radius=-1)


def _axis_labels(**kwargs) -> list[str]:
    """Texts of the date axis, as Vega draws them (without the ones it hides)."""
    vlc = pytest.importorskip("vl_convert")
    svg = vlc.vegalite_to_svg(gph.gantt_chart(DF, width=900, **kwargs).to_dict())
    axis = next(g for g in re.findall(r'<g class="mark-text role-axis-label".*?</g>', svg, re.S)
                if re.search(r">[^<]*\d[^<]*</text>", g))
    texts = re.findall(r"<text([^>]*)>([^<]*)</text>", axis)
    return [text for attrs, text in texts if text and 'opacity="0"' not in attrs]


@pytest.mark.parametrize("time_unit, labels", [
    ("month", ["Jan 2026", "Feb 2026"]),
    ("quarter", ["Q1 2026"]),
    ("year", ["2026"]),
    # from the Sunday before the first task (Thursday, January 1)
    ("week", ["Dec 28", "Jan 04", "Jan 11", "Jan 18", "Jan 25", "Feb 01"]),
])
def test_time_unit_names_every_period(time_unit, labels):
    """Also the first one, although the tasks don't start on its first day."""
    assert _axis_labels(time_unit=time_unit) == labels


def test_time_unit_includes_the_period_of_today():
    assert _axis_labels(time_unit="month", today="2026-04-18") == [
        "Jan 2026", "Feb 2026", "Mar 2026", "Apr 2026"]


def test_time_unit_uses_axis_format():
    assert _axis_labels(time_unit="month", axis_format="%m/%y") == ["01/26", "02/26"]


@pytest.mark.parametrize("time_unit, start, end", [
    ("day", "2026-05-14", "2026-05-16"),
    ("week", "2026-05-10", "2026-05-17"),
    ("month", "2026-05-01", "2026-06-01"),
    ("quarter", "2026-04-01", "2026-07-01"),
    ("year", "2026-01-01", "2027-01-01"),
])
def test_period_covers_whole_units(time_unit, start, end):
    first, last = _period(pd.Series(pd.to_datetime(["2026-05-14"])),
                          pd.Series(pd.to_datetime(["2026-05-15"])), time_unit)
    assert (first[0], last[0]) == (pd.Timestamp(start), pd.Timestamp(end))


def test_time_unit_keeps_the_legend_filter_and_auto_adds_nothing():
    auto = gph.gantt_chart(DF, color="team", legend_zoom=True).to_dict()
    spec = gph.gantt_chart(DF, color="team", legend_zoom=True, time_unit="month").to_dict()
    assert len(spec["layer"]) == len(auto["layer"]) + 1
    assert spec["layer"][-1]["transform"] == [{"filter": {"param": "gph_gantt_legend"}}]
    assert "_gph_from" not in json.dumps(auto)


@pytest.mark.parametrize("df", [DF.iloc[0:0], DF.iloc[:1], DF.assign(start=pd.NaT)])
def test_time_unit_robust_data(df):
    assert gph.gantt_chart(df, time_unit="quarter", today="2026-01-10").to_dict()["layer"]


def test_time_unit_rejects_bad_values():
    with pytest.raises(ValueError, match="time_unit"):
        gph.gantt_chart(DF, time_unit="decade")
