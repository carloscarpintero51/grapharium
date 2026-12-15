"""Smoke tests for forecast_chart: actual, forecast, intervals, join and split."""

import json

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

_DATES = pd.date_range("2026-01-05", periods=8, freq="W-MON")
DF = pd.DataFrame({
    "date": _DATES,
    "actual": [10.0, 12.0, 11.0, 13.0, np.nan, np.nan, np.nan, np.nan],
    "forecast": [np.nan] * 4 + [14.0, 15.0, 15.5, 16.0],
    "lower_80": [np.nan] * 4 + [12.0, 12.5, 12.0, 11.5],
    "upper_80": [np.nan] * 4 + [16.0, 17.5, 19.0, 20.5],
    "lower_50": [np.nan] * 4 + [13.0, 14.0, 14.0, 14.0],
    "upper_50": [np.nan] * 4 + [15.0, 16.0, 17.0, 18.0],
    "last_year": [9.0, 10.0, 10.5, 12.0, 13.0, 13.5, 15.0, 14.0],
    "note": list("abcdefgh"),
})
TWO = {"80%": ("lower_80", "upper_80"), "50%": ("lower_50", "upper_50")}


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _selectors(spec: dict) -> dict:
    """The invisible hover / click / tooltip layer (the last one)."""
    return spec["layer"][-1]


def _compile(chart) -> None:
    vlc.vegalite_to_vega(json.loads(json.dumps(chart.to_dict(), default=str)))


@pytest.mark.parametrize("kwargs", [
    {},
    {"intervals": TWO, "compare": "last_year"},
    {"intervals": TWO, "interval_style": "lines", "forecast_dash": "dashed"},
    {"intervals": {}, "connect": False, "forecast_start": None, "split_label": None},
    {"actual": None, "intervals": TWO},
    {"forecast_start": "2026-02-02", "split_label": "Cutoff"},
    {"selection_name": "sel", "zoom": True, "pan": True},
    {"auto_scale_y": True, "interpolate": "monotone", "band_opacity": 0.4},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": True},
    {"palette": ["#333333", "#E4572E", "#999999"], "reverse_palette": True,
     "compare": "last_year"},
    {"palette": {"Actual": "#333333"}, "show_legend": False},
    {"ref_lines": [gph.RefLine(18, label="Supply"), gph.RefLine("max", series="Actual")]},
    {"tooltip_fields": ["note"], "compare": "last_year", "compare_dash": "dotted"},
    {"width": 500, "height": 300, "title": "T", "x_title": "Week", "y_title": "Units",
     "value_format": ",.0f", "axis_format": ".2s", "date_format": "%b %d",
     "x_axis_format": "%b"},
])
def test_builds_valid_spec(kwargs):
    defaults = {"intervals": {"80%": ("lower_80", "upper_80")}}
    _compile(gph.forecast_chart(DF, **{**defaults, **kwargs}))


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[[5]],  # one row (forecast only)
    DF.iloc[[3, 3, 4, 4]],  # repeated
    DF.assign(actual=np.nan),  # no actual values
    DF.assign(forecast=np.nan),  # no forecast
])
def test_robust_data(df):
    _compile(gph.forecast_chart(df, intervals=TWO, compare="last_year"))


def test_does_not_modify_df():
    before = DF.copy()
    gph.forecast_chart(DF, intervals=TWO, compare="last_year")
    pd.testing.assert_frame_equal(DF, before)


def test_connect_joins_forecast_to_last_actual():
    spec = gph.forecast_chart(DF, intervals=TWO).to_dict()
    lines = _data(spec, _layers(spec, "line")[0])
    fc = lines[lines["_gph_series"] == "Forecast"].dropna(subset=["_gph_value"])
    assert fc["_gph_value"].tolist() == [13.0, 14.0, 15.0, 15.5, 16.0]
    # The intervals start at the last actual value, with a width of 0
    band = _data(spec, _layers(spec, "area")[0])
    assert band.iloc[0][["_gph_low", "_gph_high"]].tolist() == [13.0, 13.0]
    # The tooltip gives no forecast at the join point
    rows = _data(spec, _selectors(spec))
    assert rows["_gph_v1"].tolist()[3:5] == ["-", "14.00"]


def test_without_connect():
    spec = gph.forecast_chart(DF, connect=False, intervals=TWO).to_dict()
    lines = _data(spec, _layers(spec, "line")[0])
    fc = lines[lines["_gph_series"] == "Forecast"].dropna(subset=["_gph_value"])
    assert fc["_gph_value"].tolist() == [14.0, 15.0, 15.5, 16.0]
    assert len(_data(spec, _layers(spec, "area")[0])) == 4


def test_overlap_is_not_connected():
    # Backtest: actual and forecast overlap on some dates -> two lines, no join
    df = DF.assign(forecast=[np.nan, 11.5, 11.0, 12.5, 14.0, 15.0, 15.5, 16.0])
    spec = gph.forecast_chart(df, intervals={}).to_dict()
    lines = _data(spec, _layers(spec, "line")[0])
    fc = lines[lines["_gph_series"] == "Forecast"].dropna(subset=["_gph_value"])
    assert len(fc) == 7


def test_split_line_at_last_actual():
    spec = gph.forecast_chart(DF).to_dict()
    texts = [_data(spec, l) for l in _layers(spec, "text")]
    assert any(t["_gph_ref_text"].tolist() == ["Today"] for t in texts)
    rules = [_data(spec, l) for l in _layers(spec, "rule")]
    values = [r["_gph_ref"].iloc[0] for r in rules if "_gph_ref" in r]
    assert pd.Timestamp(values[0]) == _DATES[3]


@pytest.mark.parametrize("kwargs", [
    {"forecast_start": None}, {"actual": None},
    {"forecast": "actual", "actual": "last_year"},  # the "forecast" doesn't go past the actual one
])
def test_no_split_line(kwargs):
    spec = gph.forecast_chart(DF, **kwargs).to_dict()
    assert not [l for l in _layers(spec, "rule")
                if "_gph_ref" in _data(spec, l).columns]


def test_default_interval_columns():
    df = DF.rename(columns={"lower_80": "lower", "upper_80": "upper"})
    spec = gph.forecast_chart(df).to_dict()
    assert len(_layers(spec, "area")) == 1
    titles = [t["title"] for t in _selectors(spec)["encoding"]["tooltip"]]
    assert titles == ["date", "Actual", "Forecast", "Interval"]
    # Without those columns, no intervals
    assert not _layers(gph.forecast_chart(DF).to_dict(), "area")


def test_bands_widest_first_and_forecast_color():
    spec = gph.forecast_chart(DF, intervals={"50%": TWO["50%"], "80%": TWO["80%"]}).to_dict()
    areas = _layers(spec, "area")
    widths = [(_data(spec, a)["_gph_high"] - _data(spec, a)["_gph_low"]).mean() for a in areas]
    assert widths == sorted(widths, reverse=True)
    assert all(a["mark"]["fill"] == {"expr": "scale('color', \"Forecast\")"} for a in areas)
    assert all("color" not in a["encoding"] for a in areas)  # the legend is that of the lines


def test_interval_lines():
    spec = gph.forecast_chart(DF, intervals=TWO, interval_style="lines").to_dict()
    assert not _layers(spec, "area")
    bounds = [l for l in _layers(spec, "line") if "stroke" in l["mark"]]
    assert len(bounds) == 4
    opacity = [l["mark"]["strokeOpacity"] for l in bounds]
    assert opacity[0] < opacity[-1]  # the widest interval, the faintest


def test_tooltip_order_and_interval_text():
    spec = gph.forecast_chart(DF, intervals=TWO, compare="last_year",
                              value_format=",.1f").to_dict()
    tooltip = _selectors(spec)["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip] == ["date", "Actual", "Forecast", "80%", "50%",
                                             "Last year"]
    rows = _data(spec, _selectors(spec))
    assert rows["_gph_iv0"].tolist()[3:5] == ["-", "12.0 – 16.0"]


def test_labels_and_dash():
    spec = gph.forecast_chart(DF, compare="last_year", actual_label="Sales",
                              forecast_label="Plan", compare_label="2025",
                              forecast_dash="dotted").to_dict()
    line = _layers(spec, "line")[0]
    assert line["encoding"]["color"]["scale"]["domain"] == ["Sales", "Plan", "2025"]
    dash = line["encoding"]["strokeDash"]["scale"]["range"]
    assert dash[0] == [1.0, 0.0] and dash[1] != [1.0, 0.0] and dash[2] != [1.0, 0.0]


def test_x_kinds():
    by_week = DF.assign(date=[f"W{i}" for i in range(8)])
    by_step = DF.assign(date=range(8))
    for kind, df in {"temporal": DF, "nominal": by_week, "quantitative": by_step}.items():
        chart = gph.forecast_chart(df, intervals=TWO)
        line = _layers(chart.to_dict(), "line")[0]
        assert line["encoding"]["x"]["type"] == kind
        _compile(chart)


def test_y_domain_includes_intervals():
    spec = gph.forecast_chart(DF, intervals=TWO, auto_scale_y=True).to_dict()
    domain = _layers(spec, "line")[0]["encoding"]["y"]["scale"]["domain"]
    assert domain == [10.0, 20.5]


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"interval_style": "dots"}, "interval_style"),
    ({"band_opacity": 2}, "band_opacity"),
    ({"intervals": {"80%": ("lower_80", "nope")}}, "not found"),
    ({"intervals": {"80%": "lower_80"}}, "pair"),
    ({"intervals": [("lower_80", "upper_80")]}, "dict"),
    ({"compare": "missing"}, "not found"),
    ({"actual_label": "Forecast"}, "distinct"),
    ({"palette": "nope"}, "Vega color scheme"),
])
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gph.forecast_chart(DF, **kwargs)
