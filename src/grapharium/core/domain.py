"""
Static domains: write into the spec the domain Vega-Lite would compute from the data.

Why: a layer filtered by a selection (e.g. the point under the cursor, drawn on top) also
contributes its field to the domain of the shared scales. Every time the selection
changes, Vega recomputes that domain and, even if it comes out the same, re-encodes ALL
the marks that use the scale (position, color, tooltip...). With 10,000 points that took
~175 ms per cursor move; with the domain fixed, ~5 ms.

static_domains replicates what Vega-Lite would do: the union of the data of every layer,
with `zero` and `nice` at their default values (Vega-Lite turns them off when it gets an
explicit domain, so they are written by hand). A channel it can't replicate safely
(aggregated, binned, stacked, data that isn't a DataFrame, domain already set...) is left
as it was.
"""

from __future__ import annotations

import re

import altair as alt
import numpy as np
import pandas as pd

# Channel -> channels that share its scale (x2 uses the one of x)
_SHARED = {"x": ("x", "x2"), "y": ("y", "y2"), "color": ("color",), "size": ("size",)}
_POSITION = ("x", "y")
_STACKABLE = {"bar", "area", "arc"}
_BACKSLASH = chr(92)  # the escape of core.escape_field


def static_domains(
    chart: alt.LayerChart, channels=("x", "y", "color", "size"), *, copy: bool = True,
):
    """
    Copy of the chart with the domain of `channels` fixed: the same one Vega-Lite would
    compute from the data of every layer. Channels that can't be replicated safely stay as
    they were.

    Only for layers whose data are already prepared DataFrames. Don't use it if a selection
    filter has to change the domain (e.g. legend_zoom, which fits the axes to the selected
    series).

    copy=False modifies the chart it receives (for one just built inside a chart function: the
    deep copy costs ~10 ms with large layers).
    """
    if copy:
        chart = chart.copy(deep=True)
    _freeze(chart, alt.Undefined, tuple(channels))
    return chart


def _freeze(chart, data, channels: tuple) -> None:
    """Fixes the domains of `channels` in place. A channel with an independent scale
    (resolve_scale(y="independent")) is resolved separately in each child layer."""
    resolve = _get(_get(chart, "resolve"), "scale")
    independent = {c for c in channels if _get(resolve, c) == "independent"}
    own = _get(chart, "data")
    data = own if own is not alt.Undefined else data
    if independent:
        for child in _get(chart, "layer") or []:
            _freeze(child, data, tuple(independent))
    units = list(_units(chart, data))
    for channel in channels:
        if channel in independent:
            continue
        defs = []  # (encoding def, DataFrame, mark)
        unsafe = False  # a fixed value (datum) is part of the domain too
        for unit, unit_data in units:
            encoding = _get(unit, "encoding")
            if encoding is alt.Undefined:
                continue
            for name in _SHARED[channel]:
                enc = _get(encoding, name)
                if enc is alt.Undefined:
                    continue
                if _get(enc, "datum") is not alt.Undefined:
                    unsafe = True
                elif _field(enc) is not None:
                    defs.append((enc, unit_data, _mark_type(unit)))
        domain = None if unsafe else _domain(channel, defs)
        if domain is None:
            continue
        values, extra = domain
        for enc, _, _ in defs:
            if _is_secondary(enc):
                continue
            scale = _get(enc, "scale")
            scale = alt.Scale() if scale is alt.Undefined else scale.copy(deep=True)
            scale._kwds["domain"] = values
            for key, value in extra.items():
                if _get(scale, key) is alt.Undefined:
                    scale._kwds[key] = value
            enc._kwds["scale"] = scale


def _get(obj, key):
    """Property of an Altair object. On channels (alt.X...) getattr returns the chainable method
    with the same name, not the value: it is read from _kwds."""
    kwds = getattr(obj, "_kwds", None)
    return kwds.get(key, alt.Undefined) if isinstance(kwds, dict) else alt.Undefined


def _units(chart, data):
    """(layer with a mark, its data) of a chart, walking through nested layers."""
    own = _get(chart, "data")
    data = own if own is not alt.Undefined else data
    layers = _get(chart, "layer")
    if isinstance(layers, list):
        for layer in layers:
            yield from _units(layer, data)
    elif _get(chart, "mark") is not alt.Undefined:
        yield chart, data


def _mark_type(unit) -> str:
    mark = _get(unit, "mark")
    return mark if isinstance(mark, str) else _get(mark, "type")


def _info(enc) -> dict:
    """field, type, aggregate, bin and timeUnit of an encoding, also when given as shorthand
    ("field:Q"), which Altair only parses when serializing."""
    info = {}
    shorthand = _get(enc, "shorthand")
    if isinstance(shorthand, str):
        info.update(alt.utils.parse_shorthand(shorthand))
    for key in ("field", "type", "aggregate", "bin", "timeUnit"):
        value = _get(enc, key)
        if value is not alt.Undefined:
            info[key] = value
    return info


def _field(enc) -> str | None:
    """Column name (without the escapes of core.escape_field)."""
    field = _info(enc).get("field")
    if isinstance(field, str):
        return re.sub(re.escape(_BACKSLASH) + "(.)", lambda m: m.group(1), field)
    return None


def _is_secondary(enc) -> bool:
    """x2 / y2: they have no scale of their own (they use the one of x / y)."""
    return type(enc).__name__.endswith(("2", "2Value"))


def _domain(channel: str, defs: list) -> tuple[list, dict] | None:
    """Domain of a channel (and the properties that have to be written), or None."""
    main = [enc for enc, _, _ in defs if not _is_secondary(enc)]
    if not main:
        return None
    kinds = {_info(enc).get("type") for enc in main}
    if len(kinds) != 1 or None in kinds:
        return None
    kind = kinds.pop()
    for enc, data, mark in defs:
        if not isinstance(data, pd.DataFrame) or _field(enc) not in data.columns:
            return None
        info = _info(enc)
        for key in ("aggregate", "bin", "timeUnit"):
            if info.get(key) not in (alt.Undefined, None, False):
                return None
        stack = _get(enc, "stack")
        # x2 / y2 don't stack: an area with y2 (a band) goes where its data says
        if (channel in _POSITION and mark in _STACKABLE and not _is_secondary(enc)
                and stack not in (None, False)):
            return None
    scales = [_get(enc, "scale") for enc in main]
    if any(s is None for s in scales):
        return None
    scales = [s for s in scales if s is not alt.Undefined]
    for scale in scales:
        for key in ("domain", "domainMin", "domainMax", "domainRaw", "type"):
            value = _get(scale, key)
            if key == "type" and value in (alt.Undefined, "linear", "log", "time", "utc"):
                continue
            if value is not alt.Undefined:
                return None
    log = any(_get(s, "type") == "log" for s in scales)
    columns = [data[_field(enc)] for enc, data, _ in defs]

    if kind == "quantitative":
        values = pd.concat([pd.to_numeric(c, errors="coerce") for c in columns])
        values = values[np.isfinite(values)]
        if log:
            values = values[values > 0]
        if values.empty:
            return None
        extra: dict = {}
        if channel in _POSITION:
            extra["nice"] = True
        if channel in (*_POSITION, "size") and not log:
            extra["zero"] = True
        return [float(values.min()), float(values.max())], extra

    if kind == "temporal":
        values = pd.concat([pd.to_datetime(c, errors="coerce") for c in columns]).dropna()
        if values.empty or getattr(values.dt, "tz", None) is not None:
            return None
        return [_datetime(values.min()), _datetime(values.max())], {}

    if kind == "nominal":
        present = set()
        for column in columns:
            present.update(column.dropna().tolist())
        sorts = [_get(enc, "sort") for enc in main]
        order = next((s for s in sorts if isinstance(s, list)), None)
        if order is not None:
            return ([v for v in order if v in present], {}) if present <= set(order) else None
        # Without an explicit order Vega-Lite sorts in ascending order. Only for text: that way
        # Python and JavaScript compare the same (except for rare characters outside the BMP)
        directions = {s for s in sorts if s is not alt.Undefined}
        if not present or not all(isinstance(v, str) for v in present):
            return None
        if directions <= {"ascending"}:
            return sorted(present), {}
        if directions == {"descending"}:
            return sorted(present, reverse=True), {}
        return None
    return None


def _datetime(ts: pd.Timestamp) -> alt.DateTime:
    """Local date (no time zone), the way Vega reads the dates in the data."""
    return alt.DateTime(year=ts.year, month=ts.month, date=ts.day, hours=ts.hour,
                        minutes=ts.minute, seconds=ts.second,
                        milliseconds=ts.microsecond // 1000)
