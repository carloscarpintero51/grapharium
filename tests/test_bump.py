"""Smoke tests for bump_chart."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.ranking import bump as bm

# Ranks already computed: two teams that cross and one missing in 2023
DF = pd.DataFrame({
    "year": [2022, 2023, 2024] * 3,
    "team": ["Lions"] * 3 + ["Tigers"] * 3 + ["Bears"] * 3,
    "rank": [1, 2, 1, 2, 1, 3, 3, np.nan, 2],
    "points": [80, 70, 90, 75, 85, 60, 50, 40, 65],
})
KW = {"x": "year", "y": "rank", "series": "team"}
# Values for bump_chart to compute the ranks
SALES = pd.DataFrame({
    "quarter": ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2", "Q3", "Q3", "Q3"],
    "product": ["A", "B", "C"] * 3,
    "sales": [10.0, 30.0, 20.0, 25.0, 15.0, 20.0, 5.0, 40.0, 30.0],
})
SVG = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 3 2'>"
       "<rect width='3' height='2' fill='#0055A4'/></svg>")


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


def _selectors(spec: dict) -> dict:
    """The invisible hover / click / tooltip layer (the last one)."""
    return spec["layer"][-1]


def _all_params(spec: dict) -> list[dict]:
    """Parameters of the spec: those of each layer and the top ones (Altair moves some up)."""
    return spec.get("params", []) + [p for l in spec["layer"] for p in l.get("params", [])]


def _params(spec: dict) -> list[str]:
    return [p["name"] for p in _all_params(spec)]


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"zoom": True, "end_labels": "both"},
    {"show_points": False},
    {"interpolate": "linear"},
    {"interpolate": "monotone"},
    {"interpolate": "step"},
    {"highlight": ["Tigers"]},
    {"highlight": "Tigers"},
    {"highlight_top": 1, "show_legend": True},
    {"highlight": ["nobody"]},  # nothing in color: all in gray
    {"show_legend": True, "legend_highlight": False},
    {"hover_highlight": False, "selection_name": "sel"},
    {"end_labels": None},
    {"end_labels": "left"},
    {"palette": "tableau10"},
    {"palette": ["#000000", "#ff0000"], "reverse_palette": True},
    {"max_rank": 2},
    {"tooltip_fields": ["points"]},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": True},
    {"axis_format": ".0f", "x_axis_format": ".0f", "y_title": "Rank", "x_title": "Year"},
    {"icons": {"Lions": "pets", "Tigers": SVG, "Bears": "https://example.com/b.png"}},
    {"icons": {"Lions": ":material/star:"}, "icon_side": "all", "zoom": True},
    {"icons": {"Lions": "star", "Tigers": SVG}, "icon_side": "left", "end_labels": "both"},
    {"title": "League", "width": 500, "height": 300},
])
def test_builds_and_compiles(kwargs):
    chart = gph.bump_chart(DF, **KW, **kwargs)
    vlc.vegalite_to_vega(chart.to_dict())


@pytest.mark.parametrize("x", [
    ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2", "Q3", "Q3", "Q3"],  # categories
    pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 3 + ["2024-03-01"] * 3),
    pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 3 + ["2024-03-01"] * 3)
    .tz_localize("UTC"),
    [1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5],
])
@pytest.mark.parametrize("interpolate", ["bump", "linear"])
def test_x_types(x, interpolate):
    df = SALES.assign(quarter=x)
    chart = gph.bump_chart(df, x="quarter", y="sales", series="product",
                           ranking="descending", interpolate=interpolate, zoom=True)
    vlc.vegalite_to_vega(chart.to_dict())


@pytest.mark.parametrize("df", [
    pd.DataFrame({"year": [], "rank": [], "team": []}),
    pd.DataFrame({"year": pd.Series([], dtype="datetime64[ns]"), "rank": [], "team": []}),
    DF.iloc[:1],
    DF.assign(rank=np.nan),
    DF.assign(team=None),
    pd.concat([DF, DF]),  # repeated
])
def test_robust_data(df):
    for kwargs in ({}, {"ranking": "descending"}, {"end_labels": "both", "zoom": True}):
        vlc.vegalite_to_vega(gph.bump_chart(df, **KW, **kwargs).to_dict())


def test_does_not_modify_df():
    before = DF.copy()
    gph.bump_chart(DF, **KW, ranking="ascending", tooltip_fields=["points"]).to_dict()
    pd.testing.assert_frame_equal(DF, before)


def test_ranking_from_values():
    data, _, periods = bm._prepare(SALES, "quarter", "sales", "product", "descending",
                                   None, None)
    assert periods == ["Q1", "Q2", "Q3"]
    ranks = data.set_index(["product", "quarter"])[bm._RANK]
    assert ranks["B", "Q1"] == 1 and ranks["C", "Q1"] == 2 and ranks["A", "Q1"] == 3
    # Q2: A=25 -> 1, C=20 -> 2, B=15 -> 3
    assert ranks["A", "Q2"] == 1 and ranks["B", "Q2"] == 3
    low = bm._prepare(SALES, "quarter", "sales", "product", "ascending", None, None)[0]
    assert low.set_index(["product", "quarter"])[bm._RANK]["A", "Q1"] == 1


def test_ties_are_broken_by_input_order():
    df = pd.DataFrame({"t": [1, 1, 1], "s": ["x", "y", "z"], "v": [5.0, 5.0, 5.0]})
    data = bm._prepare(df, "t", "v", "s", "descending", None, None)[0]
    assert data.set_index("s")[bm._RANK].to_dict() == {"x": 1, "y": 2, "z": 3}


def test_duplicates_are_averaged_before_ranking():
    df = pd.DataFrame({"t": [1, 1, 1], "s": ["x", "x", "y"], "v": [1.0, 9.0, 4.0]})
    data = bm._prepare(df, "t", "v", "s", "descending", None, None)[0]
    assert data.set_index("s")[bm._RANK].to_dict() == {"x": 1, "y": 2}  # x = mean 5


def test_categories_keep_input_order_even_if_first_row_is_empty():
    df = pd.DataFrame({"q": ["a", "b", "c"] * 2, "s": ["A"] * 3 + ["B"] * 3,
                       "r": [1, np.nan, 2, 2, 1, 1]})
    _, kind, periods = bm._prepare(df, "q", "r", "s", None, None, None)
    assert kind == "N" and periods == ["a", "b", "c"]


def test_max_rank_and_gaps_break_the_line():
    spec = gph.bump_chart(DF, **KW, max_rank=2).to_dict()
    points = _data(spec, _selectors(spec))
    assert points["rank"].max() <= 2
    # Bears is missing in 2023 (NaN) and in 2022 it is outside the top 2: only its 2024
    assert points[points["team"] == "Bears"]["_gph_t"].tolist() == [2]
    gap = gph.bump_chart(DF, **KW).to_dict()
    lines = _data(gap, _layers(gap, "line")[0])
    bears = lines[lines["_gph_series"] == "Bears"]
    assert bears["_gph_rank"].isna().sum() == 1  # the 2023 gap breaks the line


def test_bump_curve_is_flat_at_the_points():
    spec = gph.bump_chart(DF, **KW).to_dict()
    lines = _data(spec, _layers(spec, "line")[0])
    lions = lines[lines["_gph_series"] == "Lions"]["_gph_rank"].to_numpy()
    # Stretch 2022 (1) -> 2023 (2): intermediate points between the two, closer to the ends at the
    # start and at the end (smoothstep)
    segment = lions[:bm._BUMP_SAMPLES]
    assert segment[0] == 1 and segment[-1] == 2
    assert np.all(np.diff(segment) >= 0)
    assert segment[1] - segment[0] < segment[8] - segment[7]
    linear = gph.bump_chart(DF, **KW, interpolate="linear").to_dict()
    assert len(_data(linear, _layers(linear, "line")[0])) < len(lines)
    assert _layers(linear, "line")[0]["mark"]["interpolate"] == "linear"


def test_rank_change_in_tooltip():
    spec = gph.bump_chart(DF, **KW).to_dict()
    points = _data(spec, _selectors(spec)).set_index(["team", "year"])["_gph_change"]
    assert points["Lions", 2022] == "-"
    assert points["Lions", 2023] == "▼ 1"
    assert points["Tigers", 2023] == "▲ 1"
    assert points["Bears", 2024] == "New"  # it wasn't there in 2023
    titles = [t["title"] for t in _selectors(spec)["encoding"]["tooltip"]]
    assert titles == ["team", "year", "Rank", "Change"]
    ranked = gph.bump_chart(SALES, x="quarter", y="sales", series="product",
                            ranking="descending", value_format=",.0f").to_dict()
    assert [t["title"] for t in _selectors(ranked)["encoding"]["tooltip"]][-1] == "sales"
    values = _data(ranked, _selectors(ranked))["_gph_value"]
    assert set(values) <= {"5", "10", "15", "20", "25", "30", "40"}


def test_highlight_and_top():
    spec = gph.bump_chart(DF, **KW, highlight=["Bears"], highlight_top=1).to_dict()
    color = next(l for l in spec["layer"] if "color" in l["encoding"]
                 and "field" in l["encoding"]["color"])["encoding"]["color"]
    # Bears (requested) and Lions (1st in 2024), in order of appearance
    assert color["scale"]["domain"] == ["Lions", "Bears"]
    gray = [l for l in spec["layer"] if l["mark"].get("color") == gph.core.theme.NEUTRAL]
    assert gray  # Tigers goes in gray
    everyone = gph.bump_chart(DF, **KW).to_dict()
    assert not [l for l in everyone["layer"]
                if l["mark"].get("color") == gph.core.theme.NEUTRAL]


def test_labels_only_at_the_first_and_last_period():
    df = DF.copy()
    df.loc[(df["team"] == "Tigers") & (df["year"] == 2024), "rank"] = np.nan  # it leaves earlier
    spec = gph.bump_chart(df, **KW, end_labels="both").to_dict()
    texts = [_data(spec, l) for l in _layers(spec, "text")]
    labels = pd.concat(texts)
    right = labels[labels["year"] == 2024]["_gph_label"].tolist()
    left = labels[labels["year"] == 2022]["_gph_label"].tolist()
    assert sorted(right) == ["Bears", "Lions"]  # Tigers isn't there in 2024
    assert sorted(left) == ["Bears", "Lions", "Tigers"]
    assert set(labels["year"]) == {2022, 2024}
    aligns = {l["mark"]["align"] for l in _layers(spec, "text")}
    assert aligns == {"left", "right"}


def test_zoom_puts_labels_inside_the_plot():
    spec = gph.bump_chart(DF, **KW, zoom=True, pan=True).to_dict()
    scale = spec["layer"][0]["encoding"]["x"]["scale"]
    assert "padding" not in scale
    assert scale["rangeMax"]["expr"].startswith("width - ")
    bound = [p for p in _all_params(spec) if p.get("bind") == "scales"]
    assert bound and set(bound[0]["select"]["encodings"]) == {"x", "y"}


def test_click_selection_returns_the_series_column():
    spec = gph.bump_chart(DF, **KW, selection_name="sel").to_dict()
    sel = next(p for p in _all_params(spec) if p["name"] == "sel")
    assert sel["select"]["fields"] == ["team"]
    assert sel["select"]["on"].startswith("click[")


def test_hover_highlight_dims_other_series():
    spec = json.dumps(gph.bump_chart(DF, **KW).to_dict())
    assert "gph_bump_hover" in spec
    off = gph.bump_chart(DF, **KW, hover_highlight=False).to_dict()
    lines = _layers(off, "line")[0]
    assert lines["encoding"]["opacity"] == {"value": 1.0}  # no dimming
    # The hover still works: it enlarges the point and gives the tooltip
    assert set(_params(off)) >= {"gph_bump_hover", "gph_bump_point"}


def test_y_axis_has_rank_one_on_top():
    spec = gph.bump_chart(DF, **KW).to_dict()
    y = spec["layer"][0]["encoding"]["y"]
    assert y["scale"]["reverse"] is True
    assert y["scale"]["domain"] == [0.5, 3.5]
    assert y["axis"]["values"] == [1, 2, 3]
    assert y["axis"]["format"] == "d"
    many = gph.bump_chart(DF, **KW, height=30).to_dict()["layer"][0]["encoding"]["y"]
    assert "values" not in many["axis"] and many["axis"]["tickMinStep"] == 1


def test_x_axis_one_tick_per_period():
    spec = gph.bump_chart(DF, **KW).to_dict()
    axis = spec["layer"][0]["encoding"]["x"]["axis"]
    assert axis["values"] == [2022.0, 2023.0, 2024.0]
    assert axis["format"] == "d"
    # Vega 6 drops ticks if tickMinStep (which Vega-Lite sets to 1 with "d") isn't smaller than the
    # gap between periods
    assert axis["tickMinStep"] < 1
    cats = gph.bump_chart(SALES, x="quarter", y="sales", series="product",
                          ranking="descending").to_dict()["layer"][0]["encoding"]["x"]
    assert cats["type"] == "quantitative"
    assert cats["axis"]["values"] == [0, 1, 2]
    assert '"Q1", "Q2", "Q3"' in cats["axis"]["labelExpr"]


@pytest.mark.parametrize(("periods", "fmt"), [
    (["2020-01-01", "2021-01-01"], "%Y"),
    (["2020-01-01 08:00", "2020-02-01 08:00"], "%b %Y"),
    (["2020-01-05", "2020-01-12"], "%b %d, %Y"),
])
def test_auto_date_format(periods, fmt):
    assert bm._auto_date_format(list(pd.to_datetime(periods))) == fmt


def test_icons():
    icons = bm._parse_icons({"a": "pets", "b": ":material/star:", "c": SVG,
                             "d": "https://x.org/a.png", "e": "data:image/png;base64,AA==",
                             "f": "M0 0L10 10Z"})
    assert icons["a"][0] == icons["b"][0] == icons["f"][0] == "shape"
    assert icons["c"] == ("image", icons["c"][1])
    assert icons["c"][1].startswith("data:image/svg+xml;base64,")
    assert icons["d"] == ("image", "https://x.org/a.png")
    assert icons["e"][1].startswith("data:image/png")


def test_icon_from_file(tmp_path):
    path = tmp_path / "flag.svg"
    path.write_text(SVG, encoding="utf-8")
    assert bm._parse_icons({"a": str(path)})["a"][1].startswith("data:image/svg+xml")


@pytest.mark.parametrize("icon", ["not an icon", "", "missing.png", 3])
def test_icon_errors(icon):
    with pytest.raises(ValueError):
        bm._parse_icons({"a": icon})


def test_icons_replace_markers():
    spec = gph.bump_chart(DF, **KW, icons={"Lions": SVG}, icon_side="right").to_dict()
    images = _layers(spec, "image")
    assert len(images) == 1
    img = _data(spec, images[0])
    assert img["team"].tolist() == ["Lions"] and img["year"].tolist() == [2024]
    points = _data(spec, _selectors(spec)).set_index(["team", "year"])["_gph_marker"]
    assert not points["Lions", 2024] and points["Lions", 2022]


@pytest.mark.parametrize(("name", "value"), [
    ("ranking", "up"), ("interpolate", "basis"), ("end_labels", "top"),
    ("icon_side", "middle"), ("palette", "nope"),
])
def test_invalid_options(name, value):
    with pytest.raises(ValueError):
        gph.bump_chart(DF, **KW, **{name: value})


@pytest.mark.parametrize("kwargs", [
    {}, {"show_legend": True}, {"selection_name": "sel", "zoom": True},
])
def test_params_survive_streamlit_renaming(kwargs):
    """
    The predicates name the selections (hover and legend): they must have a fixed name, because
    Streamlit renames the automatic ones ("param_<hash>") and the chart would come out empty. Each
    parameter cited in the spec must exist after the stabilization.
    """
    vega_charts = pytest.importorskip("streamlit.elements.vega_charts")
    raw = gph.bump_chart(DF, **KW, **kwargs).to_json()
    spec = json.loads(vega_charts._stabilize_vega_json_spec(raw))
    names = set(_params(spec))
    cited = set(re.findall(r'"param": "([^"]+)"', json.dumps(spec)))
    assert cited and cited <= names
    vlc.vegalite_to_vega(spec)


# ---------- Reference lines, bands and notes ----------

SIZE = {"width": 600, "height": 400}
RANKS = pd.DataFrame([  # five series in four years that swap their ranks
    (year, name, (i + year) % 5 + 1) for year in range(2020, 2024) for i, name in enumerate("ABCDE")
], columns=["year", "team", "rank"])
SEASONS = RANKS.assign(year=RANKS["year"].map({2020: "Q3", 2021: "Q4", 2022: "Q1", 2023: "Q2"}))


def _bands(chart) -> list[tuple[float, float, float, float]]:
    """(left, top, right, bottom) of each band in the drawing."""
    found = re.findall(r'd="M([-\d.]+),([-\d.]+)h([-\d.]+)v([-\d.]+)h[^>]*opacity="0.15"',
                       vlc.vegalite_to_svg(chart.to_dict()))
    return [(float(x), float(y), float(x) + float(w), float(y) + float(h)) for x, y, w, h in found]


def _annotations(chart, column: str, mark: str) -> list[tuple[dict, dict]]:
    """(first row, mark) of the layers of the annotations with that column."""
    spec = chart.to_dict()
    return [(_data(spec, layer).iloc[0].to_dict(), layer["mark"]) for layer in _layers(spec, mark)
            if column in _data(spec, layer)]


@pytest.mark.parametrize("df", [RANKS, SEASONS])
@pytest.mark.parametrize("kwargs", [
    {}, {"zoom": True, "pan": True, "end_labels": "both"},
    {"highlight": ["A"], "icons": {"A": "star"}},
    {"show_points": False, "show_legend": True, "max_rank": 3},
])
def test_annotations_build_and_compile(df, kwargs):
    first, second = df["year"].unique()[:2].tolist()
    chart = gph.bump_chart(
        df, **KW, **kwargs,
        ref_lines=[gph.RefLine(2.5, label="Top 2"), gph.RefLine("mean", series="A", label="Mean"),
                   gph.RefLine(second, axis="x", label="Event", show_value=True)],
        ref_bands=[gph.RefBand(1, 2, label="Podium"), {"start": first, "end": second, "axis": "x"}],
        notes=[gph.Note("n", first, 1, series="A"), {"text": "m", "x": second, "y": 2}],
    )
    vlc.vegalite_to_vega(chart.to_dict())
    spec = chart.to_dict()
    assert [layer["mark"]["type"] for layer in spec["layer"][:5]] == ["rect", "rect", *["rule"] * 3]
    assert _selectors(spec)["mark"]["opacity"] == 0


@pytest.mark.parametrize(("limits", "rows"), [
    ((1, 3), (0, 3)), ((3, 1), (0, 3)), ((2, 2), (1, 2)), ((4, None), (3, 5)), ((None, 2), (0, 2)),
    ((4, 99), (3, 5)),
])
def test_band_over_ranks_includes_them_whole(limits, rows):
    (left, top, right, bottom), = _bands(gph.bump_chart(
        RANKS, **KW, **SIZE, ref_bands=[gph.RefBand(*limits)]))
    assert (left, right) == (0, 600)
    assert [top / 80, bottom / 80] == pytest.approx(rows)


@pytest.mark.parametrize("zoom", [False, True])
def test_band_over_categories_includes_them_whole(zoom):
    def span(*limits):
        chart = gph.bump_chart(SEASONS, **KW, **SIZE, zoom=zoom, end_labels=None,
                               ref_bands=[gph.RefBand(*limits, axis="x")])
        (left, top, right, bottom), = _bands(chart)
        assert (top, bottom) == (0, 400)
        return [left / 600, right / 600]

    assert span("Q4", "Q1") == pytest.approx([1 / 6, 5 / 6], abs=0.02)
    assert span("Q3", "Q3") == pytest.approx([0, 1 / 6], abs=0.02)
    assert span("Q1") == pytest.approx([1 / 2, 1], abs=0.02)
    assert span("Q2", "Q3") == span("Q3") == [0, 1]  # all of them, up to the edges


def test_band_over_numbers_goes_from_one_to_the_other():
    (left, _, right, _), = _bands(gph.bump_chart(RANKS, **KW, **SIZE, ref_bands=[
        gph.RefBand(2021, 2022, axis="x")]))
    assert [left / 600, right / 600] == pytest.approx([1 / 3, 2 / 3], abs=0.02)


@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand(4, 5)]}, {"ref_lines": [gph.RefLine(4.5, label="L")]},
    {"notes": [gph.Note("n", "Q3", 5)]}, {"notes": [gph.Note("n", "Q9", 1)]},
    {"ref_bands": [gph.RefBand("Q9", axis="x")]}, {"ref_lines": [gph.RefLine("Q9", axis="x")]},
])
def test_annotations_outside_the_chart_are_not_drawn(kwargs):
    chart = gph.bump_chart(SEASONS, **KW, max_rank=3, **kwargs)
    assert chart.to_dict() == gph.bump_chart(SEASONS, **KW, max_rank=3).to_dict()


def test_ref_line_of_a_series():
    def line(series, **kwargs):
        chart = gph.bump_chart(RANKS, **KW, **kwargs, ref_lines=[
            gph.RefLine("mean", series=series, show_value=True)])
        (row, mark), = _annotations(chart, "_gph_ref", "rule")
        return row["_gph_ref"], row["_gph_ref_text"], mark["color"]

    ranks = RANKS[RANKS["team"] == "A"]["rank"]
    value, text, color = line("A")
    assert value == ranks.mean() and text == f"{ranks.mean():g}"
    assert color == gph.core.theme.scale_color("A").to_dict()
    assert line("A", highlight=["B"])[2] == gph.core.theme.NEUTRAL  # a gray line


@pytest.mark.parametrize(("df", "period", "text"), [
    (RANKS, 2021, "Event: 2021"), (SEASONS, "Q4", "Event: Q4"),
    (RANKS.assign(year=pd.to_datetime(RANKS["year"].astype(str))), "2021-01-01", "Event: 2021"),
])
def test_text_of_a_vertical_line_writes_its_period(df, period, text):
    chart = gph.bump_chart(df, **KW, ref_lines=[
        gph.RefLine(period, axis="x", label="Event", show_value=True)])
    (row, _), = _annotations(chart, "_gph_ref", "text")
    assert row["_gph_ref_text"] == text


def test_ring_of_a_note_goes_around_the_marker():
    def ring(**kwargs):
        chart = gph.bump_chart(RANKS, **KW, notes=[gph.Note("n", 2020, 1)], **kwargs)
        return [mark["size"] for _, mark in _annotations(chart, "_gph_note_x", "point")]

    assert ring()[0] > 70 and ring(point_size=200)[0] > 200
    assert ring(show_points=False)[0] < 70
    first = RANKS[(RANKS["year"] == 2020) & (RANKS["rank"] == 1)]["team"].iloc[0]
    assert ring(icons={first: "star"}) == []  # the icon takes its place


def test_texts_of_the_horizontal_ones_leave_the_first_and_last_points():
    chart = gph.bump_chart(RANKS, **KW, ref_bands=[gph.RefBand(1, 2, label="Podium")],
                           ref_lines=[gph.RefLine(3.5, label="Cut")])
    (_, band), = _annotations(chart, "_gph_band_start", "text")
    (_, line), = _annotations(chart, "_gph_ref", "text")
    assert band["x"] == 0 and band["dx"] > 12
    assert line["x"] == "width" and line["dx"] < -12


@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand()]}, {"ref_bands": [gph.RefBand("top", "low")]},
    {"ref_bands": [gph.RefBand(1, 2, series="Z")]}, {"notes": [gph.Note("n", 2020, "first")]},
    {"notes": [gph.Note("n", "soon", 1)]}, {"ref_lines": [gph.RefLine("mean", series="Z")]},
])
def test_annotation_errors(kwargs):
    with pytest.raises(ValueError, match="RefBand|Note|RefLine"):
        gph.bump_chart(RANKS, **KW, **kwargs)


def test_annotations_with_empty_data():
    chart = gph.bump_chart(RANKS.iloc[:0], **KW, ref_bands=[gph.RefBand(1, 1, label="First")],
                           ref_lines=[gph.RefLine("mean")], notes=[gph.Note("n", 2020, 1)])
    vlc.vegalite_to_vega(chart.to_dict())


def test_legend_stays_with_annotations():
    spec = gph.bump_chart(RANKS, **KW, show_legend=True, ref_bands=[gph.RefBand(1, 2)],
                          notes=[gph.Note("n", 2020, 1, series="A")]).to_dict()
    # Vega-Lite only makes the legend of the first layer with color interactive
    first = next(layer for layer in spec["layer"] if "color" in layer.get("encoding", {}))
    assert first["mark"]["type"] == "line"
    assert set(_params(spec)) == set(_params(gph.bump_chart(RANKS, **KW,
                                                            show_legend=True).to_dict()))
