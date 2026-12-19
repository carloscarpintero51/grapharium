"""
Choropleth map: geographic regions (countries, states, municipalities...) colored by the value of a
numeric variable. It shows how a magnitude changes across a territory and where the high and low
values are concentrated.

It comes with two ready-made maps (all the countries of the world and the US states, from Natural
Earth) and supports any other one in GeoJSON or TopoJSON (a dict, a file or a geopandas
GeoDataFrame): provinces of a country, neighborhoods of a city, sales areas... The rows of the
DataFrame are joined to the regions by name or by code.

All the preparation is done in Python: joining the data with the geometries, the color classes, the
point of each label and the extent. Vega-Lite receives the regions already joined (without
transform_lookup) inside the spec, so the chart doesn't depend on external files and can be
exported to an image offline.

Layers, from bottom to top: regions without data (gray), regions with data (they carry the color,
the tooltip, the hover, which marks the region with an outline, and the click) and labels
(show_labels).
"""

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    ValueFormat,
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    hover_selection,
    with_renderer,
)
from grapharium.core import theme
from grapharium.core.bins import bin_format, bin_index
from grapharium.core.formatting import Palette
from grapharium.core.labels import top_n_mask
from grapharium.core.theme import palette_scale
from grapharium.map import _geo
from grapharium.map._geo import Region

GeographyName = Literal["world", "us_states"]
Continent = Literal["Africa", "Asia", "Europe", "North America", "Oceania",
                    "South America"]
Projection = Literal[
    "auto", "equalEarth", "naturalEarth1", "mercator", "equirectangular", "albersUsa",
    "albers", "conicEqualArea", "conicConformal", "azimuthalEqualArea", "orthographic",
]
MapColorScheme = Literal["auto", "sequential", "diverging"]
Aggregate = Literal["mean", "sum", "median", "min", "max", "count"]
LegendPosition = Literal["bottom", "right"]
# Rectangle of the map in degrees: (west, south, east, north)
Extent = tuple[float, float, float, float]
# Range of the color scale: (start, end); None at one end = automatic
ColorDomain = tuple[float | None, float | None]


@runtime_checkable
class SupportsGeoInterface(Protocol):
    """Object with __geo_interface__ (geopandas GeoDataFrame, shapely...)."""

    @property
    def __geo_interface__(self) -> Mapping[str, Any]: ...


Geography = (GeographyName | Mapping[str, Any] | Sequence[Mapping[str, Any]] | Path
             | SupportsGeoInterface)

_PROJECTIONS = (
    "auto", "equalEarth", "naturalEarth1", "mercator", "equirectangular", "albersUsa",
    "albers", "conicEqualArea", "conicConformal", "azimuthalEqualArea", "orthographic",
)
_CONTINENTS = ("Africa", "Asia", "Europe", "North America", "Oceania", "South America")
_COLOR_SCHEMES = ("auto", "sequential", "diverging")
_AGGREGATES = ("mean", "sum", "median", "min", "max", "count")
_LEGEND_POSITIONS = ("bottom", "right")

# Extent of each continent (west, south, east, north). Without it, the map would fit everything it
# draws, and some countries have territories far from their continent (France reaches French
# Guiana, Russia the Pacific, the US Hawaii and the Aleutians).
CONTINENT_EXTENTS: dict[str, Extent] = {
    "Africa": (-26.0, -36.0, 58.0, 38.0),
    "Asia": (25.0, -12.0, 150.0, 56.0),
    "Europe": (-25.0, 34.0, 45.0, 72.0),
    "North America": (-170.0, 6.0, -50.0, 84.0),
    "Oceania": (110.0, -48.0, 180.0, 0.0),
    "South America": (-82.0, -56.0, -34.0, 13.0),
}

_DIM = 0.3  # opacity of the regions not selected with a click
_BORDER = theme.HALO  # border between regions: white, like the gap between cells
_MISSING_OPACITY = 0.35  # gray of the regions without data (NEUTRAL with transparency)
_HOVER_STROKE = 2  # thickness of the outline of the region under the cursor
_LABEL_SIZE = 10  # size of the label text
_NO_DATA = "No data"  # tooltip value of the regions without data
# Length of the legend gradient: at the bottom, a fraction of the width; on the right, the height
# minus the title (px, between these limits)
_GRADIENT_WIDTH_SHARE = 0.35
_GRADIENT_MIN, _GRADIENT_MAX = 100, 300
_LEGEND_TITLE_SPACE = 36
# Horizontal gradient: Vega only hides the numbers that overlap, so the ones that barely fit
# ("$100,000" every 68 px) would touch. This hides the ones that leave a smaller gap (px).
_SPACED_LABELS = {"labelOverlap": "greedy", "labelSeparation": 10}
_RESERVED = ("type", "geometry")  # keys of a GeoJSON Feature

# Internal columns (prefixed so they don't clash with the user's)
_NAME = "_gph_name"  # name of the region in the tooltip
_VALUE = "_gph_value"  # value of the region (aggregated)
_COLOR = "_gph_color"  # what the color scale reads: the value or the index of its class
_HAS_DATA = "_gph_has_data"
_MISSING = "_gph_missing"  # "No data" text of the tooltip
_LON, _LAT = "_gph_lon", "_gph_lat"  # label point
_SHOW_LABEL = "_gph_show_label"


def choropleth_chart(
    df: pd.DataFrame,
    region: str = "region",
    value: str = "value",
    *,
    geography: Geography = "world",
    feature_key: str | None = None,
    topojson_object: str | None = None,
    continent: Continent | list[Continent] | None = None,
    extent: Extent | None = None,
    projection: Projection = "auto",
    aggregate: Aggregate = "mean",
    show_missing: bool = True,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    region_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    color_scheme: MapColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_domain: ColorDomain | None = None,
    color_bins: int | None = None,
    color_breaks: Sequence[float] | None = None,
    color_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "bottom",
    missing_color: str | None = None,
    border_width: float = 0.5,
    show_labels: bool = False,
    label: str | None = None,
    label_format: ValueFormat | str | None = None,
    max_labels: int | None = None,
    simplify: bool | float = True,
) -> alt.LayerChart:
    """
    Choropleth map: each region of `geography` colored by its `value`. Hovering over a region marks
    it with an outline and the tooltip gives its name and its value; regions without data are gray
    ("No data").

    Sample data (one row per region; the name or the code, as you prefer)::

        | country | life_expect |
        | Spain   | 83.3        |
        | FRA     | 82.5        |
        | Brazil  | 75.9        |

    Join with the map: in the package maps each region is recognized by its name in English or in
    Spanish and their usual variants ("United States", "USA", "US"; "Korea, Rep." or "South
    Korea"), by its ISO 3166-1 code (alpha-3, alpha-2 or numeric) and, in the states, by their
    postal abbreviation ("CA"), ISO 3166-2 ("US-CA") or FIPS (6 or "06"). Case, accents and
    punctuation are ignored. The regions of the DataFrame that are not in the map are reported with
    a warning.

    Parameters
    ----------
    df : DataFrame with one row per region (or several, see `aggregate`). It is not modified.
    region : column with the name or the code of each region. Rows without a region are dropped.
    value : numeric column that gives the color. Rows without a value (NaN or text that is not a
        number) count as a region without data.
    geography : the map:
        "world" (default): the countries of the world (without Antarctica), from Natural Earth at
        scale 1:110m, plus the microstates and islands of scale 1:50m.
        "us_states": the 50 US states and Washington, D.C.
        Any other map: GeoJSON (a FeatureCollection dict, a list of Features), TopoJSON (a dict
        with "type": "Topology"), the path of a .json / .geojson / .topojson file (Path or text)
        or an object with __geo_interface__, such as a geopandas GeoDataFrame (in EPSG:4326,
        lon/lat). Only polygons are drawn and their coordinates are rounded to 4 decimals (~10 m).
    feature_key : with a custom map, the property of each region that matches the `region` column
        ("id" = the id of the Feature). None = the property that matches the most rows. It doesn't
        apply to the package maps.
    topojson_object : with a TopoJSON, the object to draw (e.g. "counties" or "states" in
        us-10m.json). None = the first one.
    continent : with geography="world", draws only that continent (or several, in a list) and
        frames the map on it (CONTINENT_EXTENTS): distant territories (French Guiana, eastern
        Russia...) are left out of the frame. Rows of countries in other continents are ignored
        without a warning. None = the whole world.
    extent : extent of the map as (west, south, east, north), in degrees; anything outside is
        clipped. E.g. (-10, 35, 30, 60) for Western Europe. It takes precedence over the extent of
        `continent`. None = it fits what is drawn.
    projection : Vega projection. "auto" (default): "albersUsa" with geography="us_states" (Alaska
        and Hawaii in insets, below the rest) and "equalEarth" with the others (it preserves areas,
        which is what a choropleth needs), centered on the map. "mercator" is that of web maps;
        "orthographic", a globe.
    aggregate : how several rows of the same region are combined: "mean" (default), "sum",
        "median", "min", "max" or "count" (number of rows with a value). With one row per region it
        has no effect.
    show_missing : draws the regions without data in gray. False = only the regions with data, and
        the map is framed on them (e.g. passing only the countries of South America gives a map of
        South America).
    width : "container" fits the container; an int sets the width in px. The map fits the width and
        height keeping its shape, centered.
    height : height in px.
    title : chart title (None = no title).
    region_title : title of the region in the tooltip. None = the name of `region`.
    value_format : d3 format of the value in the tooltip (and in the labels, unless there is a
        label_format).
    tooltip_fields : extra columns in the tooltip. If several rows belong to the same region, the
        first one is shown.
    selection_name : name of the click selection: it picks the region (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as event.selection[selection_name] ->
        [{region: value}], with the value of the `region` column exactly as it is in the DataFrame.
        Regions without data can't be selected. None = no selection.
    color_scheme : color palette:
        "auto" (default): diverging if the values fall on both sides of `color_midpoint` (e.g.
        changes with rises and falls), sequential otherwise;
        "sequential": from light to dark, for a magnitude;
        "diverging": two colors that move apart from `color_midpoint`.
        Without `palette`, the colors come from the theme (in Streamlit, from config.toml; the
        sequential one is reversed in dark mode).
    palette : custom colors instead of the theme's. `color_scheme` still decides how they are
        spread:
        the name of a Vega scheme: sequential ones such as "blues", "greens", "viridis", "oranges";
        diverging ones such as "redblue", "blueorange", "purplegreen" (the editor suggests them
        all; list at https://vega.github.io/vega/docs/schemes/);
        a list of CSS colors from the lowest to the highest value, e.g. ["#fff5eb", "#7f2704"]
        (sequential) or ["#2166ac", "#f7f7f7", "#b2182b"] (diverging: the one at the center is that
        of color_midpoint). Vega interpolates between them.
        Unlike the theme's, a custom palette looks the same in Streamlit's light and dark modes.
        None = the theme's palette.
    reverse_palette : reverses the order of the colors.
    color_midpoint : center of the diverging palette (the neutral color).
    color_domain : range of the color scale as (start, end); None at one end leaves it automatic.
        Values outside the range take the color of the end. With color_bins, it is the range split
        into classes. None = from the lowest to the highest value.
    color_bins : colors by classes instead of a continuous gradient: ~color_bins intervals of equal
        width with round limits (0-10, 10-20...; the number of classes closest to color_bins that
        those limits allow), one color each, and a legend with one box per class. It reads better
        than a gradient when what matters is which range each region falls in. None = continuous
        gradient.
    color_breaks : classes with custom limits, from lowest to highest: [0, 10, 20, 40, 50] gives 4
        classes (0-10, 10-20, 20-40, 40-50). Values below the first one fall in the first class and
        those above the last one, in the last. It can't be combined with color_bins.
    color_title : legend title. None = the name of `value`; "" = no title. It also titles the value
        in the tooltip.
    legend_format : d3 format of the legend numbers (and of the class limits). None = automatic
        (with classes, the decimals their limits need).
    show_legend : shows the color legend.
    legend_position : "bottom" (default; horizontal, below the map) or "right" (vertical, on the
        right).
    missing_color : CSS color of the regions without data. None = semi-transparent gray (readable
        on light and dark backgrounds).
    border_width : thickness of the white border between regions, in px (0 = no border; with many
        small regions, such as the counties of a country, 0.1-0.2).
    show_labels : writes in each region with data its value (with label_format) or its `label`, at
        its label point (the center of its main part). The text color (light or dark) is chosen
        according to the color of the region.
    label : column with the text of each region (e.g. a short code: "ES", "CA") instead of the
        value.
    label_format : d3 format of the value written in the regions. None = value_format.
    max_labels : with show_labels, labels only the max_labels largest regions (by area) among those
        within the extent, so they don't pile up in the small ones. None = all of them.

    simplify : removes from the borders of a custom map the vertices that aren't visible, without
        opening gaps between neighboring regions (shared borders are simplified once for both).
        GeoJSON files of administrative boundaries have detail down to meters; with thousands of
        vertices per region the map is heavy and the hover slow. True (default): tolerance of half
        a pixel according to the extent, width and height; a number: tolerance in degrees (0.001 ≈
        100 m); False: the geometry as is. The package maps are already simplified.

    No zoom or pan: Vega-Lite doesn't support them in maps (the projection is not a scale); to get
    closer, use `continent`, `extent` or show_missing=False. No axes or grid, so there is no
    x_title, y_title, axis_format, show_value_axis or show_grid.
    """
    _validate(region, value, geography, feature_key, topojson_object, continent,
              extent, projection, aggregate, color_scheme, color_domain, color_bins,
              color_breaks, legend_position, border_width, max_labels, label,
              tooltip_fields)
    _geo.check_simplify("choropleth_chart", simplify)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN

    regions = (_geo.builtin_regions(geography) if builtin
               else _geo.custom_regions(geography, topojson_object))
    key_names = _key_names(regions, df, region, feature_key, builtin)
    values = _aggregate_by_region(df, region, value, aggregate, label, tooltip_fields,
                                  regions, key_names)

    shown = _visible(regions, continent, show_missing, values.index)
    with_data = [i for i in shown if i in values.index]
    classes = _classes(values.loc[with_data, _VALUE], color_bins, color_breaks,
                       color_domain, legend_format, value_format)
    frame = _frame(extent, continent)
    box = frame or _geo.bounds([regions[i] for i in shown])
    geometries = [regions[i].geometry for i in shown]
    if not builtin:
        geometries = _geo.simplify_geometries(
            geometries, _geo.simplify_tolerance(simplify, box, width, height))
    data = _records(regions, shown, values, region, builtin, classes, show_labels,
                    max_labels, label, frame, geometries)

    scheme = _resolve_scheme(color_scheme, values.loc[with_data, _VALUE], color_midpoint,
                             color_domain, classes)
    value_title = value if color_title is None else color_title
    color_enc = alt.Color(
        field=_COLOR, type="quantitative", title=value_title,
        scale=_color_scale(scheme, color_midpoint, color_domain, palette, reverse_palette,
                           classes),
        legend=_legend(show_legend and bool(with_data), legend_position, legend_format,
                       classes),
    )

    key = escape_field(region)
    hover = hover_selection(key, nearest=False)
    click = click_selection(selection_name, key)
    opacity = (
        alt.when(click).then(alt.value(1)).otherwise(alt.value(_DIM))
        if click is not None else alt.value(1)
    )
    name_tip = alt.Tooltip(field=_NAME, type="nominal", title=region_title or region)
    value_tip_title = value_title or "Value"
    extra = _typed_fields(df, [f for f in (tooltip_fields or []) if f not in (region, value)])
    clip = frame is not None
    has_data = f"datum['{_HAS_DATA}']"

    # 1. Regions without data: gray, with only their name in the tooltip
    missing = (
        alt.Chart()
        .transform_filter(f"!{has_data}")
        .mark_geoshape(
            fill=missing_color or theme.NEUTRAL,
            fillOpacity=1 if missing_color else _MISSING_OPACITY,
            stroke=_BORDER, strokeWidth=border_width, clip=clip,
        )
        .encode(tooltip=[name_tip, alt.Tooltip(field=_MISSING, type="nominal",
                                               title=value_tip_title)])
    )
    # 2. Regions with data: color, tooltip and selections
    tooltip = build_tooltip(
        [name_tip, alt.Tooltip(field=_VALUE, type="quantitative", title=value_tip_title,
                               format=value_format)],
        extra,
    )
    # The region under the cursor is marked with a gray outline on its own mark and drawn above its
    # neighbors (order = zindex), so all of it shows. Not in a separate layer: that layer would sit
    # above the region, take the pointer (no tooltip) and the hover would flicker when leaving and
    # entering again.
    hovered = alt.when(hover)
    filled = (
        alt.Chart()
        .transform_filter(has_data)
        .mark_geoshape(clip=clip)
        .encode(
            color=color_enc, opacity=opacity, tooltip=tooltip,
            stroke=hovered.then(alt.value(theme.NEUTRAL)).otherwise(alt.value(_BORDER)),
            strokeWidth=hovered.then(alt.value(_HOVER_STROKE))
            .otherwise(alt.value(border_width)),
            order=hovered.then(alt.value(1)).otherwise(alt.value(0)),
        )
    )
    layers = [missing, add_params(filled, hover, click)]

    # 3. Labels: light or dark according to the real color of the region (Vega reads it from the
    #    scale; in Streamlit the palette changes with the light/dark mode)
    if show_labels:
        text_enc = (
            alt.Text(field=escape_field(label), type="nominal") if label
            else alt.Text(field=_VALUE, type="quantitative",
                          format=label_format or value_format)
        )
        on_light = (
            f"luminance(scale('color', datum['{_COLOR}'])) > {theme.DARK_TEXT_LUMINANCE}"
        )
        text_color = (
            alt.when(on_light).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
            .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
        )
        layers.append(
            alt.Chart()
            .transform_filter(f"datum['{_SHOW_LABEL}']")
            .mark_text(fontSize=_LABEL_SIZE, clip=clip)
            .encode(longitude=alt.Longitude(field=_LON, type="quantitative"),
                    latitude=alt.Latitude(field=_LAT, type="quantitative"),
                    text=text_enc, color=text_color, opacity=opacity, tooltip=tooltip)
        )

    chart = alt.layer(*layers, data=_geo.inline_data(data)).project(
        **_projection(projection, geography if builtin else None, frame, box)
    )
    # Canvas and not SVG: the `order` of the hover changes the zindex of the region and, in SVG,
    # Vega moves it to the end of the DOM; the browser stops sending the pointerout and the tooltip
    # stays stuck when the cursor leaves the map. finalize respects a renderer that is already set
    # (it doesn't choose it by the amount of data).
    chart = with_renderer(chart, "canvas")
    return finalize(chart, width=width, height=height, title=title)


def _validate(
    region: str,
    value: str,
    geography: Any,
    feature_key: str | None,
    topojson_object: str | None,
    continent: Any,
    extent: Extent | None,
    projection: str,
    aggregate: str,
    color_scheme: str,
    color_domain: ColorDomain | None,
    color_bins: int | None,
    color_breaks: Sequence[float] | None,
    legend_position: str,
    border_width: float,
    max_labels: int | None,
    label: str | None,
    tooltip_fields: list[str] | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    name = "choropleth_chart"
    if region == value:
        raise ValueError(f"{name}: region and value must be different columns; "
                         f"got {region!r}.")
    for col in (region, value, label, *(tooltip_fields or [])):
        if col in _RESERVED:
            raise ValueError(f"{name}: the column name {col!r} is reserved by GeoJSON; "
                             "rename it in the DataFrame.")
    choices = (("projection", projection, _PROJECTIONS),
               ("aggregate", aggregate, _AGGREGATES),
               ("color_scheme", color_scheme, _COLOR_SCHEMES),
               ("legend_position", legend_position, _LEGEND_POSITIONS))
    for param, given, options in choices:
        if given not in options:
            raise ValueError(f"{name}: {param} must be one of {list(options)}; "
                             f"got {given!r}.")
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN
    if builtin and feature_key is not None:
        raise ValueError(f"{name}: feature_key only applies to your own geography; the "
                         "built-in maps match names and codes on their own.")
    if builtin and topojson_object is not None:
        raise ValueError(f"{name}: topojson_object only applies to a TopoJSON geography.")
    if continent is not None:
        if geography != "world":
            raise ValueError(f"{name}: continent only applies to geography='world'.")
        for c in ([continent] if isinstance(continent, str) else list(continent)):
            if c not in _CONTINENTS:
                raise ValueError(f"{name}: continent must be one of {list(_CONTINENTS)} "
                                 f"(or a list of them); got {c!r}.")
    if extent is not None:
        try:
            west, south, east, north = (float(v) for v in extent)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: extent must be (west, south, east, north) in "
                             f"degrees; got {extent!r}.") from None
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError(f"{name}: extent must be (west, south, east, north) with "
                             "west < east (-180 to 180) and south < north (-90 to 90); "
                             f"got {extent!r}.")
    if color_domain is not None and len(color_domain) != 2:
        raise ValueError(f"{name}: color_domain must be (start, end); "
                         f"got {color_domain!r}.")
    if color_bins is not None and color_breaks is not None:
        raise ValueError(f"{name}: use color_bins or color_breaks, not both.")
    if color_bins is not None and (not isinstance(color_bins, int) or color_bins < 1):
        raise ValueError(f"{name}: color_bins must be a positive int; got {color_bins!r}.")
    if color_breaks is not None:
        breaks = list(color_breaks)
        if len(breaks) < 2 or any(b <= a for a, b in zip(breaks, breaks[1:])):
            raise ValueError(f"{name}: color_breaks must be at least 2 numbers from low "
                             f"to high, without repeats; got {color_breaks!r}.")
    if border_width < 0:
        raise ValueError(f"{name}: border_width must be >= 0; got {border_width!r}.")
    if max_labels is not None and (not isinstance(max_labels, int) or max_labels < 0):
        raise ValueError(f"{name}: max_labels must be an int >= 0; got {max_labels!r}.")


def _typed_fields(df: pd.DataFrame, fields: list[str]) -> list[str]:
    """
    Extra tooltip columns with their type ("col:Q"): the data goes inline as GeoJSON and not as a
    DataFrame, so Altair can't infer the type on its own.
    """
    out = []
    for f in fields:
        dtype = df[f].dtype
        if pd.api.types.is_bool_dtype(dtype):
            code = "N"
        elif pd.api.types.is_numeric_dtype(dtype):
            code = "Q"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            code = "T"
        else:
            code = "N"
        out.append(f"{escape_field(f)}:{code}")
    return out


def _key_names(
    regions: list[Region],
    df: pd.DataFrame,
    region: str,
    feature_key: str | None,
    builtin: bool,
    name: str = "choropleth_chart",
) -> list[str]:
    """
    Keys of the regions the rows are joined with: in the package maps, all their aliases; in a
    custom one, `feature_key` or the property that matches the most rows (on a tie, "id"). `name`
    is the chart named in the error.
    """
    if builtin:
        return sorted({k for r in regions for k in r.keys})
    available = list(dict.fromkeys(k for r in regions for k in r.keys))
    if feature_key is not None:
        if feature_key not in available:
            raise ValueError(f"{name}: feature_key {feature_key!r} is not a "
                             f"property of the geography; choose one of {available}.")
        return [feature_key]
    wanted = {_geo.normalize_key(v) for v in df[region].dropna().unique()} - {""}

    def hits(name: str) -> int:
        return len(wanted & {r.keys.get(name) for r in regions})

    return [max(available, key=lambda k: (hits(k), k == "id"))]


def _aggregate_by_region(
    df: pd.DataFrame,
    region: str,
    value: str,
    aggregate: Aggregate,
    label: str | None,
    tooltip_fields: list[str] | None,
    regions: list[Region],
    key_names: list[str],
) -> pd.DataFrame:
    """
    One row per map region with data, indexed by its position in `regions`: the aggregated value,
    the value of `region` as it comes (the first one) and the extra columns (label, tooltip_fields;
    the first row of the region). Warns about the regions of the DataFrame that are not in the map.
    """
    extra = [c for c in dict.fromkeys([label, *(tooltip_fields or [])])
             if c is not None and c not in (region, value)]
    data = df[list(dict.fromkeys([region, value, *extra]))].copy()
    data = data[data[region].notna()]

    index: dict[str, int] = {}
    for i, r in enumerate(regions):
        for name in key_names:
            k = r.keys.get(name)
            if k:
                index.setdefault(k, i)
    keys = data[region].map(_geo.normalize_key)
    data["_gph_region"] = keys.map(index)
    unknown = data.loc[data["_gph_region"].isna(), region]
    if not unknown.empty:
        names = list(dict.fromkeys(unknown.astype(str)))
        shown = ", ".join(repr(n) for n in names[:10])
        more = f" and {len(names) - 10} more" if len(names) > 10 else ""
        warnings.warn(f"choropleth_chart: {len(names)} regions are not in the map and "
                      f"were left out: {shown}{more}.", stacklevel=3)
    data = data[data["_gph_region"].notna()]
    data[_VALUE] = pd.to_numeric(data[value], errors="coerce").astype(float)
    data = data.dropna(subset=[_VALUE])
    data["_gph_region"] = data["_gph_region"].astype(int)

    grouped = data.groupby("_gph_region", sort=True)
    if aggregate == "count":
        out = grouped.size().astype(float).rename(_VALUE).to_frame()
    else:
        out = grouped[_VALUE].agg(aggregate).to_frame()
    out = out.join(grouped[[region, *extra]].first())
    return out


def _visible(
    regions: list[Region],
    continent: Any,
    show_missing: bool,
    with_data: pd.Index,
) -> list[int]:
    """Positions of the regions that are drawn."""
    wanted = None if continent is None else (
        {continent} if isinstance(continent, str) else set(continent))
    has_data = set(with_data)
    return [i for i, r in enumerate(regions)
            if (wanted is None or r.continent in wanted)
            and (show_missing or i in has_data)]


class _Classes:
    """Color classes: limits, class index of each region and text of each one."""

    def __init__(self, edges: list[float], index: pd.Series, labels: list[str]) -> None:
        self.edges = edges
        self.index = index
        self.labels = labels

    @property
    def count(self) -> int:
        return len(self.labels)

    def position(self, value: float) -> float:
        """Position of `value` on the axis of the classes (class i covers i ± 0.5)."""
        edges = self.edges
        if value <= edges[0]:
            return -0.5
        if value >= edges[-1]:
            return self.count - 0.5
        i = int(np.searchsorted(edges, value, side="right")) - 1
        return i - 0.5 + (value - edges[i]) / (edges[i + 1] - edges[i])


def _classes(
    values: pd.Series,
    bins: int | None,
    breaks: Sequence[float] | None,
    domain: ColorDomain | None,
    legend_format: str | None,
    value_format: str,
) -> _Classes | None:
    """Color classes (color_bins / color_breaks); None = continuous gradient."""
    if bins is None and breaks is None:
        return None
    if breaks is not None:
        edges = [float(b) for b in breaks]
        fmt = legend_format or value_format
        index = np.searchsorted(edges, values.to_numpy(dtype=float), side="right") - 1
        index = np.clip(index, 0, len(edges) - 2)
    else:
        low, high = (domain or (None, None))
        low = values.min() if low is None else low
        high = values.max() if high is None else high
        if pd.isna(low) or pd.isna(high):
            low, high = 0.0, 1.0
        step, start, count = _nice_classes(float(low), float(high), bins)
        edges = [round(start + i * step, 10) for i in range(count + 1)]
        fmt = legend_format or bin_format(step)
        index = bin_index(values.to_numpy(dtype=float), start, step, count)
    labels = [f"{format_value(a, fmt)} – {format_value(b, fmt)}"
              for a, b in zip(edges, edges[1:])]
    return _Classes(edges, pd.Series(index, index=values.index, dtype=float), labels)


def _nice_classes(low: float, high: float, wanted: int) -> tuple[float, float, int]:
    """
    (width, start, number of classes) with round limits: the width from the series 1, 2, 2.5, 5
    times a power of 10 that gives the number of classes closest to `wanted` (on a tie, fewer
    classes). Unlike core.bins.bin_layout (at most max_bins), here getting close matters: asking
    for 5 classes and getting 3 is surprising.
    """
    span = high - low
    if span <= 0:  # a single value: one class of width 1 that contains it
        return 1.0, float(np.floor(low)), 1
    base = 10 ** np.floor(np.log10(span / wanted))
    best = None
    for factor in (0.5, 1, 2, 2.5, 5, 10, 20):
        step = float(factor * base)
        start = float(np.floor(low / step + 1e-9) * step)
        count = max(1, int(np.ceil((high - start) / step - 1e-9)))
        score = (abs(count - wanted), count)
        if best is None or score < best[0]:
            best = (score, (step, start, count))
    return best[1]


def _records(
    regions: list[Region],
    shown: list[int],
    values: pd.DataFrame,
    region: str,
    builtin: bool,
    classes: _Classes | None,
    show_labels: bool,
    max_labels: int | None,
    label: str | None,
    frame: Extent | None,
    geometries: list[dict],
) -> list[dict]:
    """
    One GeoJSON Feature per drawn region, with its data as top-level properties (as Altair does
    with a GeoDataFrame): Vega-Lite reads the geometry from the datum itself. `geometries`: that of
    each region in `shown` (already simplified).
    """
    rows = pd.DataFrame(index=pd.Index(shown, dtype=int))
    rows = rows.join(values)
    has_data = rows[_VALUE].notna()
    names = pd.Series([regions[i].name for i in shown], index=rows.index, dtype=object)
    if not builtin:
        # Custom map: the name in the DataFrame (the one the user knows), if there is one
        names = rows[region].astype(object).where(has_data, names).astype(str)
    rows[_NAME] = names
    rows[_HAS_DATA] = has_data
    rows[_MISSING] = np.where(has_data, None, _NO_DATA)
    rows[_COLOR] = classes.index.reindex(rows.index) if classes else rows[_VALUE]
    rows[_LON] = [regions[i].label[0] for i in shown]
    rows[_LAT] = [regions[i].label[1] for i in shown]
    if show_labels:
        # Candidates: regions with data, with area and with their label within the extent
        # (otherwise, max_labels would count countries clipped out of the map)
        inside = pd.Series([_in_frame(regions[i].label, frame) for i in shown],
                           index=rows.index)
        area = pd.Series([regions[i].area for i in shown], index=rows.index)
        area = area.where(has_data & inside & (area > 0))
        show = area.notna() & top_n_mask(area, max_labels)
        if label is not None:
            show &= rows[label].notna()
        rows[_SHOW_LABEL] = show

    records = json.loads(rows.reset_index(drop=True).to_json(orient="records",
                                                             date_format="iso"))
    for record, geometry in zip(records, geometries):
        record["type"] = "Feature"
        record["geometry"] = geometry
    return records


def _resolve_scheme(
    scheme: MapColorScheme,
    values: pd.Series,
    midpoint: float,
    domain: ColorDomain | None,
    classes: _Classes | None,
) -> str:
    """Final palette: "auto" picks diverging if the values cross `midpoint`."""
    if scheme != "auto":
        return scheme
    if classes is not None:
        low, high = classes.edges[0], classes.edges[-1]
    else:
        low, high = (domain or (None, None))
        low = values.min() if low is None else low
        high = values.max() if high is None else high
    if pd.isna(low) or pd.isna(high):
        return "sequential"
    return "diverging" if low < midpoint < high else "sequential"


def _color_scale(
    scheme: str,
    midpoint: float,
    domain: ColorDomain | None,
    palette: Palette | None,
    reverse: bool,
    classes: _Classes | None,
) -> alt.Scale:
    """
    Color scale: the colors of `palette` or the theme's and, if it is diverging, the center at
    `midpoint` (domainMid).

    With classes, the scale is still continuous (this way it takes the theme's palette, also in
    Streamlit), but it reads the index of the class (0, 1, 2...): each class gets a color of the
    palette, spread from end to end.
    """
    diverging = scheme == "diverging"
    kwargs = palette_scale(palette, diverging=diverging, reverse=reverse)
    if classes is not None:
        kwargs["domain"] = [0, max(classes.count - 1, 1)]
        if diverging:
            kwargs["domainMid"] = classes.position(midpoint)
        return alt.Scale(**kwargs)
    if diverging:
        kwargs["domainMid"] = midpoint
    if domain is not None:
        start, end = domain
        if start is not None and end is not None:
            kwargs["domain"] = [start, end]
        elif start is not None:
            kwargs["domainMin"] = start
        elif end is not None:
            kwargs["domainMax"] = end
        kwargs["clamp"] = True
    return alt.Scale(**kwargs)


def _legend(
    show: bool,
    position: LegendPosition,
    number_format: str | None,
    classes: _Classes | None,
) -> alt.Legend | None:
    """
    Color legend: a gradient or, with classes, one box per class with its interval. At the bottom
    it is horizontal; on the right, vertical (with the high classes at the top). The length of the
    gradient is computed in Vega (width / height signals) because with width="container" the width
    isn't known until it is drawn.
    """
    if not show:
        return None
    horizontal = position == "bottom"
    kwargs: dict = {"orient": position,
                    "direction": "horizontal" if horizontal else "vertical"}
    if classes is not None:
        order = list(range(classes.count))
        kwargs.update(
            type="symbol", values=order if horizontal else order[::-1],
            symbolType="square", symbolSize=140, symbolStrokeWidth=0,
            labelExpr=f"{json.dumps(classes.labels, ensure_ascii=False)}[datum.value]",
        )
        return alt.Legend(**kwargs)
    if number_format:
        kwargs["format"] = number_format
    length = (f"width * {_GRADIENT_WIDTH_SHARE}" if horizontal
              else f"height - {_LEGEND_TITLE_SPACE}")
    kwargs["gradientLength"] = alt.expr(
        f"clamp({length}, {_GRADIENT_MIN}, {_GRADIENT_MAX})")
    if horizontal:
        kwargs.update(_SPACED_LABELS)
    return alt.Legend(**kwargs)


def _frame(extent: Extent | None, continent: Any) -> Extent | None:
    """Extent of the map: `extent` or, otherwise, that of the continents (their union)."""
    if extent is not None:
        return tuple(float(v) for v in extent)
    if continent is None:
        return None
    boxes = [CONTINENT_EXTENTS[c]
             for c in ([continent] if isinstance(continent, str) else continent)]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _in_frame(point: Sequence[float], frame: Extent | None) -> bool:
    """The point [lon, lat] falls within the extent (without an extent, always)."""
    if frame is None:
        return True
    west, south, east, north = frame
    return west <= point[0] <= east and south <= point[1] <= north


def _projection(
    projection: Projection,
    builtin: str | None,
    extent: Extent | None,
    box: Extent | None,
) -> dict:
    """
    Arguments of .project(): the type, the extent (fit with the rectangle of `extent`, see _frame)
    and the rotation that centers the map on `box`, the rectangle of what is drawn (except in the
    whole world and in albersUsa, which is already centered).
    """
    kind = projection
    if kind == "auto":
        kind = "albersUsa" if builtin == "us_states" else "equalEarth"
    kwargs: dict = {"type": kind}
    if kind != "albersUsa" and box is not None and box[2] - box[0] < 180:
        center = (box[0] + box[2]) / 2
        kwargs["rotate"] = [round(-center, 4), 0, 0]
        if kind in ("orthographic", "azimuthalEqualArea"):
            kwargs["rotate"][1] = round(-(box[1] + box[3]) / 2, 4)
    if extent is not None:
        kwargs["fit"] = _geo.extent_feature(extent)
    return kwargs
