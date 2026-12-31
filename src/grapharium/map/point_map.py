"""
Point map: a marker of the same size at each place (stores, airports, earthquakes, branches...)
over a gray base map. It answers where things are: how they are spread, where they are concentrated
and where they are missing. Unlike the bubble map, the size encodes nothing: each point is a place,
not an amount (for that, bubble_map_chart).

Two ways of placing the points:

- by coordinates (`lon`, `lat`): one point per row;
- by region (`region`, name or code): one point at the center of each region (that of its main
  part), with the data of its first row.

The color is a single one from the theme, tells groups apart (one color per series, from the
categorical palette) or reads a numeric column (sequential or diverging). The marker is a Vega
shape (circle, square, triangle...), a pin with its tip at the place or any SVG path.

It shares with bubble_map_chart the join with the regions, the base map, the extent, the projection
and the legends. All the preparation is done in Python; Vega-Lite receives the finished data.

Layers, from bottom to top: base map, points (color, tooltip, hover and click), the point under the
cursor (redrawn with the thick outline) and labels (show_labels), above each point.
"""

import math
from functools import reduce
from operator import and_
from typing import Any, Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    ValueFormat,
    add_params,
    build_tooltip,
    click_radius,
    click_selection,
    escape_field,
    finalize,
    hover_selection,
    static_domains,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.labels import top_n_mask
from grapharium.core.legend import LEGEND_POSITIONS, LegendPosition, legend_direction
from grapharium.core.theme import palette_scale
from grapharium.map import _geo
from grapharium.map._geo import Region
from grapharium.map.bubble_map import (
    _COLOR,
    _COLOR_SCHEMES,
    _DIM,
    _LAND_OPACITY,
    _LAT,
    _LON,
    _REGION_NAME,
    _ROW,
    _SHOW_LABEL,
    BubbleColorScheme,
    _color_kind,
    _color_legend,
    _color_order,
    _color_values,
    _data_bounds,
    _in_albers_usa,
    _is_number,
    _match_regions,
    _projection_type,
    _resolve_frame,
    _validate_geo,
)
from grapharium.map.choropleth import (
    _PROJECTIONS,
    ColorDomain,
    Continent,
    Extent,
    Geography,
    Projection,
    _color_scale,
    _in_frame,
    _key_names,
    _projection,
    _resolve_scheme,
    _typed_fields,
)

PointMarker = Literal[
    "circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "pin",
]
PointColorScheme = BubbleColorScheme

_NAME = "point_map_chart"
_MARKERS = ("circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "pin")

# Pin: a drop with its tip at (0, 0), the place, and its head (a circle of radius 1) above. Vega
# scales custom paths to sqrt(size) / 2 px per unit, so it is 1.5 * sqrt(size) high. In the legend
# it is centered (moved 1.5 down): the legend symbol is drawn around its center.
_PIN = "M0,0L-0.866,-1.5A1,1,0,1,1,0.866,-1.5Z"
_PIN_LEGEND = "M0,1.5L-0.866,0A1,1,0,1,1,0.866,0Z"
_PIN_TOP = 3.0  # units of the path from the tip to the top edge

_STROKE = 1.5  # outline of hollow markers (filled=False)
_FILLED_STROKE = 0.5  # gray outline of the filled ones
_HOVER_STROKE = 2  # outline of the marker under the cursor (and +1.5 in the hollow ones)
_LABEL_SIZE = 10
_LABEL_GAP = 2  # px between the marker and its label


def point_map_chart(
    df: pd.DataFrame,
    lon: str = "lon",
    lat: str = "lat",
    *,
    region: str | None = None,
    color: str | None = None,
    label: str | None = None,
    geography: Geography | None = "world",
    feature_key: str | None = None,
    topojson_object: str | None = None,
    continent: Continent | list[Continent] | None = None,
    extent: Extent | Literal["data"] | None = None,
    projection: Projection = "auto",
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    region_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    color_scheme: PointColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_domain: ColorDomain | None = None,
    color_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_highlight: bool = True,
    legend_position: LegendPosition = "right",
    marker: PointMarker | str = "circle",
    marker_size: float = 30,
    filled: bool = True,
    opacity: float = 0.8,
    land_color: str | None = None,
    border_width: float = 0.5,
    show_labels: bool = False,
    max_labels: int | None = None,
    simplify: bool | float = True,
) -> alt.LayerChart:
    """
    Point map: a marker of the same size at each place, over a gray base map. Hovering marks the
    closest point and the tooltip gives its name (or its coordinates). The color tells groups apart
    (`color` with categories: e.g. the type of store), reads a numeric column (`color` with
    numbers: e.g. the magnitude of an earthquake) or is a single one from the theme. For the size
    to show an amount, bubble_map_chart.

    Sample data by coordinates (one point per row)::

        | store     | lon     | lat   | format   |
        | Seattle   | -122.33 | 47.61 | Flagship |
        | Denver    | -104.99 | 39.74 | Mall     |
        | Atlanta   | -84.39  | 33.75 | Outlet   |

    or by region (one point at the center of each region)::

        | country | status |
        | Spain   | Open   |
        | FRA     | Soon   |

    Parameters
    ----------
    df : DataFrame with one row per place. It is not modified.
    lon, lat : columns with the longitude and latitude in degrees (WGS84) of each point. Rows
        without coordinates or out of range are dropped. Not used with `region`.
    region : column with the name or the code of a region of the map: one point at the center of
        the main part of each region, instead of `lon` / `lat`. It is joined to the regions as in
        choropleth_chart (names in English or Spanish with their variants, ISO codes; in the
        states, postal and FIPS); those that are not in the map are reported with a warning. If a
        region is repeated, its first row counts. None = by coordinates.
    color : column that gives the color of each point:
        categories (text, booleans): one color per group or series, in the order in which they
        appear in `df`, with its legend;
        numeric: a sequential or diverging palette (see color_scheme), with a gradient legend.
        Rows without a color are dropped. None = a single color from the theme, without a legend.
    label : column with the name of each point: it goes first in the tooltip and is the text of the
        labels (show_labels). With `region`, the region already gives the name.
    geography : the base map: "world" (default; the countries of the world, from Natural Earth),
        "us_states" (the 50 states and Washington, D.C.), any GeoJSON / TopoJSON (dict, file or a
        GeoDataFrame in lon/lat) or None (no base map, only the points; it can't be combined with
        `region`).
    feature_key : with a custom map and `region`, the property of each region that matches the
        `region` column ("id" = the id of the Feature). None = the property that matches the most
        rows.
    topojson_object : with a TopoJSON, the object to draw (e.g. "states" in us-10m.json). None =
        the first one.
    continent : with geography="world", draws only that continent (or several, in a list) and
        frames the map on it; anything outside is clipped. With `region`, the rows of other
        continents are ignored without a warning. None = the whole world.
    extent : extent as (west, south, east, north) in degrees; anything outside is clipped. "data" =
        the rectangle of the points, with a margin (e.g. the stores of a single state over the US
        map). It takes precedence over the extent of `continent`. None = it fits the base map
        (without a base map, the points).
    projection : Vega projection. "auto" (default): "albersUsa" with geography="us_states" (Alaska
        and Hawaii in insets) and "equalEarth" with the others, centered on the map. "mercator" is
        that of web maps. With "albersUsa" the points outside the 50 states (Puerto Rico, Guam...)
        are dropped: the projection can't place them.
    width : "container" fits the container; an int sets the width in px. The map fits the width and
        height keeping its shape, centered.
    height : height in px.
    title : chart title (None = no title).
    region_title : title of the name in the tooltip (that of the region or of `label`). None = the
        name of the column.
    value_format : d3 format of the numeric color in the tooltip.
    tooltip_fields : extra columns in the tooltip.
    selection_name : name of the click selection: it picks the closest point (the others are
        dimmed; shift+click for several; a click far from the points, on an empty space, or another
        click on the only chosen one clears it). Use it with st.altair_chart(on_select="rerun");
        the event arrives as event.selection[selection_name] -> with `region`, [{region: value}]
        with the value exactly as it is in the DataFrame; by coordinates, [{"index": value}] with
        the index of the row in `df` ("_gph_index" if `df` has an "index" column). None = no
        selection.
    color_scheme : color of the points:
        "auto" (default): without `color`, a single one; categorical if `color` is not numeric; if
        it is, diverging if the values fall on both sides of `color_midpoint` and sequential
        otherwise;
        "sequential": from light to dark, for a magnitude;
        "diverging": two colors that move apart from `color_midpoint`;
        "categorical": one color per value of `color`, also if they are numbers (e.g. a zone code);
        "single": a single color (the first of the theme's palette), without a legend, even if
        `color` is passed. Without `palette`, the colors come from the theme (in Streamlit, from
        config.toml).
    palette : custom colors instead of the theme's: a Vega scheme by name (categorical ones such as
        "tableau10", "set2", "dark2"; sequential ones such as "blues", "viridis", "plasma";
        diverging ones such as "redblue", "blueorange"; list at
        https://vega.github.io/vega/docs/schemes/) or a list of CSS colors: in a categorical one,
        one per group (in the order of the groups, cycling if there are more groups than colors);
        in a continuous one, from the lowest to the highest value (in a diverging one, the one at
        the center is that of color_midpoint). It looks the same in light and dark modes. None =
        the theme's palette. Without `color` (or with color_scheme="single") it has no effect.
        A dict {category: color} sets the color of each category, whatever their order (the missing
        ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the colors.
    color_midpoint : center of the diverging palette (the neutral color).
    color_domain : range of the numeric color scale as (start, end); None at one end leaves it
        automatic. Values outside the range take the color of the end.
    color_title : title of the color legend and of `color` in the tooltip. None = the name of the
        column; "" = no title in the legend.
    legend_format : d3 format of the numbers of the gradient legend. None = automatic.
    show_legend : shows the color legend (with `color`).
    legend_highlight : with colors per group, clicking the legend highlights that group and dims
        the others (shift+click for several; double click clears).
    legend_position : "right" (default) or "left" (vertical), or "bottom" or "top"
        (horizontal).
    marker : shape of the marker: "circle" (default), "square", "diamond", "triangle-up",
        "triangle-down", "cross", "pin" (a drop with its tip at the place, as in web maps) or a
        custom SVG path (e.g. "M0,-1L1,1L-1,1Z"), with its center, the place, at (0, 0) and within
        the square from -1 to 1.
    marker_size : area of the marker in px² (30 ≈ 6 px in diameter for a circle; the pin is 1.5 *
        √marker_size high). With many points, a small one keeps them from covering each other.
    filled : filled markers (True) or only the outline (False), which lets overlapping ones show.
    opacity : opacity of the points (0-1): with overlapping points, it shows where they pile up.
    land_color : CSS color of the base map. None = semi-transparent gray (readable on light and
        dark backgrounds).
    border_width : thickness of the white border between regions of the base map, in px (0 = no
        border).
    show_labels : writes above each point its `label` (with `region` and no label, the name of the
        region). Points with an empty label don't get one.
    max_labels : with show_labels, labels only the first max_labels points, in the order of `df`,
        among those within the extent (sort `df` first to choose which ones, e.g. by sales). None =
        all of them.

    simplify : removes from the borders of a custom base map the vertices that aren't visible,
        without opening gaps between neighboring regions. GeoJSON files of administrative
        boundaries have detail down to meters, which makes the map heavy. True (default): tolerance
        of half a pixel according to the extent, width and height; a number: tolerance in degrees
        (0.001 ≈ 100 m); False: the geometry as is. The package maps are already simplified.

    No zoom or pan: Vega-Lite doesn't support them in maps (the projection is not a scale); to get
    closer, use `continent` or `extent`. No axes or grid, so there is no x_title, y_title,
    axis_format, show_value_axis or show_grid.
    """
    color_kind = (None if color is None or color_scheme == "single"
                  else _color_kind(df, color, color_scheme))  # "N", "Q" or None
    _validate(df, lon, lat, region, color, label, geography, feature_key,
              topojson_object, continent, extent, projection, color_scheme,
              color_domain, legend_position, marker, marker_size, opacity,
              border_width, show_labels, max_labels, tooltip_fields)
    _geo.check_simplify("point_map_chart", simplify)
    if color_kind is not None:
        palette_scale(palette, diverging=False)  # validates the palette before preparing data
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN
    regions = (
        [] if geography is None
        else _geo.builtin_regions(geography) if builtin
        else _geo.custom_regions(geography, topojson_object)
    )
    wanted = None if continent is None else (
        {continent} if isinstance(continent, str) else set(continent))
    base = [r for r in regions if wanted is None or r.continent in wanted]

    # Columns that travel as they are (the label can be that of color: e.g. the group)
    extras = [c for c in dict.fromkeys([label, *(tooltip_fields or [])]) if c is not None]
    index_key = "_gph_index" if "index" in df.columns else "index"
    if region is not None:
        data = _by_region(df, region, color, color_kind, extras, regions,
                          _key_names(regions, df, region, feature_key, builtin, _NAME),
                          builtin, wanted)
    else:
        data = _by_point(df, lon, lat, color, color_kind, extras, index_key)

    if _projection_type(projection, geography) == "albersUsa":
        data = data[_in_albers_usa(data[_LON], data[_LAT])]
    frame = _resolve_frame(extent, continent, data, has_base=bool(base))
    data = _finish(data, show_labels, max_labels, label, region, frame)
    has_data = not data.empty

    scheme = (
        "single" if color_kind is None
        else "categorical" if color_kind == "N"
        else _resolve_scheme(color_scheme, data[_COLOR], color_midpoint, color_domain,
                             None)
    )
    legend_on = show_legend and has_data
    color_name = color if color_title is None else color_title

    legend = None  # selection of the group legend (legend_highlight)
    if scheme == "single":
        color_enc = theme.theme_color()
    elif scheme == "categorical":
        color_order = _color_order(df[color], data[_COLOR])
        scale = palette_scale(palette, diverging=False, reverse=reverse_palette,
                              domain=color_order)
        color_enc = alt.Color(
            field=_COLOR, type="nominal", title=color_name,
            sort=color_order,
            legend=(_category_legend(legend_position, marker, filled, opacity)
                    if legend_on else None),
            **({"scale": alt.Scale(**scale)} if scale else {}),
        )
        if legend_on and legend_highlight:
            legend = alt.selection_point(fields=[_COLOR], bind="legend")
    else:
        color_enc = alt.Color(
            field=_COLOR, type="quantitative", title=color_name,
            scale=_color_scale(scheme, color_midpoint, color_domain, palette,
                               reverse_palette, None),
            legend=_color_legend(legend_position, legend_format) if legend_on else None,
        )

    key = escape_field(region) if region is not None else index_key
    hover = hover_selection(_ROW)  # nearest: the point closest to the cursor
    # A click far from all the points clears the selection (the pin grows upwards)
    click = click_selection(
        selection_name, key, nearest=True,
        radius=(_marker_top(marker, marker_size) + 10 if marker == "pin"
                else click_radius(marker_size)),
    )
    # Opacity: full unless the click or the legend leave the point out
    filters = [p for p in (click, legend) if p is not None]
    point_opacity = (
        alt.when(reduce(and_, filters)).then(alt.value(opacity))
        .otherwise(alt.value(min(_DIM, opacity)))
        if filters else alt.value(opacity)
    )
    tooltip = _tooltip(df, region, label, color, color_kind, color_name, value_format,
                       tooltip_fields, region_title)
    clip = frame is not None
    shape = _PIN if marker == "pin" else marker

    box = frame or _geo.bounds(base) or _data_bounds(data)
    layers = []
    # 1. Base map: gray, without a tooltip or selections
    if base:
        geometries = [r.geometry for r in base]
        if not builtin:
            geometries = _geo.simplify_geometries(
                geometries, _geo.simplify_tolerance(simplify, box, width, height))
        land = [{"type": "Feature", "geometry": g} for g in geometries]
        layers.append(
            alt.Chart(alt.NamedData(name=_geo.BASE_DATA)).mark_geoshape(
                fill=land_color or theme.NEUTRAL,
                fillOpacity=1 if land_color else _LAND_OPACITY,
                stroke=theme.HALO, strokeWidth=border_width, clip=clip,
            )
        )
    # 2. Points, in the order of df. The filled ones have a thin gray outline (it marks those with
    #    a light color, which the sequential palette brings close to the gray of the base map); in
    #    the hollow ones, the outline is already their color
    position = {"longitude": alt.Longitude(field=_LON, type="quantitative"),
                "latitude": alt.Latitude(field=_LAT, type="quantitative")}
    mark = {"shape": shape, "size": marker_size, "filled": filled, "clip": clip}
    stroke = {"stroke": theme.NEUTRAL} if filled else {}
    points = (
        alt.Chart(data)
        .mark_point(**mark, **stroke, strokeWidth=_FILLED_STROKE if filled else _STROKE)
        .encode(**position, color=color_enc, opacity=point_opacity, tooltip=tooltip)
        .properties(name=_geo.POINTS_VIEW)  # the extent names it (_geo.points_fit)
    )
    # The legend selection goes here, the first layer with color (the base map doesn't have it): on
    # another one, the legend wouldn't respond to clicks
    layers.append(add_params(points, hover, click, legend))
    # The point under the cursor, redrawn on top with the thickest outline. In a filtered layer and
    # not with a conditional strokeWidth, which would re-encode all the points (and the voronoi of
    # the hover) on each cursor movement
    layers.append(
        alt.Chart(data)
        .transform_filter({"param": hover.name, "empty": False})
        .mark_point(**mark, **stroke,
                    strokeWidth=_HOVER_STROKE if filled else _STROKE + _HOVER_STROKE)
        .encode(**position, color=color_enc, opacity=point_opacity)
    )

    # 3. Labels above each point (the size is fixed: so is the offset)
    if show_labels:
        text_field = escape_field(label) if label is not None else _REGION_NAME
        layers.append(
            alt.Chart(data)
            .transform_filter(f"datum['{_SHOW_LABEL}']")
            .mark_text(
                fontSize=_LABEL_SIZE, baseline="bottom", color=theme.NEUTRAL, clip=clip,
                dy=-(_marker_top(marker, marker_size) + _LABEL_GAP),
            )
            .encode(**position, text=alt.Text(field=text_field, type="nominal"),
                    opacity=point_opacity, tooltip=tooltip)
        )

    project = _projection(projection, geography if builtin else None, frame, box)
    project.setdefault("fit", _geo.points_fit(has_base=bool(base)))
    chart = alt.layer(*layers).project(**project)
    if base:
        chart = chart.properties(datasets={_geo.BASE_DATA: land})
    # Fixed domains (the color scale): the hover layer doesn't recompute them
    return finalize(static_domains(chart, copy=False), width=width, height=height,
                    title=title)


def _validate(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    region: str | None,
    color: str | None,
    label: str | None,
    geography: Any,
    feature_key: str | None,
    topojson_object: str | None,
    continent: Any,
    extent: Any,
    projection: str,
    color_scheme: str,
    color_domain: ColorDomain | None,
    legend_position: str,
    marker: str,
    marker_size: float,
    opacity: float,
    border_width: float,
    show_labels: bool,
    max_labels: int | None,
    tooltip_fields: list[str] | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    choices = (("projection", projection, _PROJECTIONS),
               ("color_scheme", color_scheme, _COLOR_SCHEMES),
               ("legend_position", legend_position, LEGEND_POSITIONS))
    for param, given, options in choices:
        if given not in options:
            raise ValueError(f"{_NAME}: {param} must be one of {list(options)}; "
                             f"got {given!r}.")
    if not isinstance(marker, str) or not (
            marker in _MARKERS or marker.lstrip()[:1] in ("M", "m")):
        raise ValueError(f"{_NAME}: marker must be one of {list(_MARKERS)} or an SVG "
                         f"path starting with 'M'; got {marker!r}.")
    if region is None and not {lon, lat} <= set(df.columns):
        raise ValueError(f"{_NAME}: the DataFrame has no {lon!r} and {lat!r} columns; pass "
                         "lon= and lat= with the coordinates of each point, or region= "
                         "with the name or code of a region.")
    position = [region] if region is not None else [lon, lat]
    used = [*position, color, label, *(tooltip_fields or [])]
    missing = [c for c in dict.fromkeys(used) if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"{_NAME}: these columns are not in the DataFrame: {missing}.")
    if color is None and color_scheme in ("categorical", "sequential", "diverging"):
        raise ValueError(f"{_NAME}: color_scheme={color_scheme!r} needs a color column.")
    if (color is not None and color_scheme in ("sequential", "diverging")
            and not _is_number(df[color])):
        raise ValueError(f"{_NAME}: color_scheme={color_scheme!r} needs a numeric color "
                         f"column; {color!r} is not numeric (use 'categorical' or 'auto' "
                         "for groups).")
    if show_labels and label is None and region is None:
        raise ValueError(f"{_NAME}: show_labels needs label= (the column with the text "
                         "of each point).")
    _validate_geo(_NAME, region, geography, feature_key, topojson_object, continent,
                  extent)
    if color_domain is not None and len(color_domain) != 2:
        raise ValueError(f"{_NAME}: color_domain must be (start, end); "
                         f"got {color_domain!r}.")
    if not marker_size > 0:
        raise ValueError(f"{_NAME}: marker_size must be > 0; got {marker_size!r}.")
    if not 0 <= opacity <= 1:
        raise ValueError(f"{_NAME}: opacity must be between 0 and 1; got {opacity!r}.")
    if border_width < 0:
        raise ValueError(f"{_NAME}: border_width must be >= 0; got {border_width!r}.")
    if max_labels is not None and (not isinstance(max_labels, int) or max_labels < 0):
        raise ValueError(f"{_NAME}: max_labels must be an int >= 0; got {max_labels!r}.")


def _by_point(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    color: str | None,
    color_kind: str | None,
    extras: list[str],
    index_key: str,
) -> pd.DataFrame:
    """One point per row with valid coordinates (and color, if any); the index of `df` in
    `index_key`, for the click."""
    data = df[list(dict.fromkeys(extras))].copy()
    index = df.index.to_series()
    if pd.api.types.is_datetime64_any_dtype(index):
        # As ISO text: Streamlit sends the data in Arrow and a datetime would reach the click as
        # milliseconds in the browser's time
        index = index.map(pd.Timestamp.isoformat).astype(object)
    data[index_key] = index.to_numpy()
    data[_LON] = pd.to_numeric(df[lon], errors="coerce").astype(float)
    data[_LAT] = pd.to_numeric(df[lat], errors="coerce").astype(float)
    required = [_LON, _LAT]
    if color_kind is not None:
        data[_COLOR] = _color_values(df, color, color_kind, data[_LON])
        required.append(_COLOR)
    data = data.dropna(subset=required)
    inside = data[_LON].between(-180, 180) & data[_LAT].between(-90, 90)
    return data[inside]


def _by_region(
    df: pd.DataFrame,
    region: str,
    color: str | None,
    color_kind: str | None,
    extras: list[str],
    regions: list[Region],
    key_names: list[str],
    builtin: bool,
    continents: set[str] | None,
) -> pd.DataFrame:
    """
    One point per region, at its label point (the center of its main part), with the data of the
    first row of the region that has a color. Warns about the regions of the DataFrame that are not
    in the map.
    """
    data = df[list(dict.fromkeys([region, *extras]))].copy()
    if color_kind is not None:
        data[_COLOR] = _color_values(df, color, color_kind, df[region])
        data = data.dropna(subset=[_COLOR])
    data = data[data[region].notna()]
    data["_gph_region"] = _match_regions(data[region], regions, key_names, _NAME)
    data = data.dropna(subset=["_gph_region"])
    data["_gph_region"] = data["_gph_region"].astype(int)
    if continents is not None:
        data = data[[regions[i].continent in continents for i in data["_gph_region"]]]
    out = data.drop_duplicates("_gph_region").copy()
    # Custom map: the name in the DataFrame (the one the user knows)
    out[_REGION_NAME] = ([regions[i].name for i in out["_gph_region"]] if builtin
                         else out[region].astype(str))
    out[_LON] = [regions[i].label[0] for i in out["_gph_region"]]
    out[_LAT] = [regions[i].label[1] for i in out["_gph_region"]]
    return out.drop(columns="_gph_region").reset_index(drop=True)


def _finish(
    data: pd.DataFrame,
    show_labels: bool,
    max_labels: int | None,
    label: str | None,
    region: str | None,
    frame: Extent | None,
) -> pd.DataFrame:
    """
    Common columns: identifier of each point (hover) and which points have a label (the first
    max_labels, in the order of df, among those within the extent that have text).
    """
    data = data.reset_index(drop=True)
    data[_ROW] = np.arange(len(data))
    if show_labels:
        show = pd.Series([_in_frame((x, y), frame)
                          for x, y in zip(data[_LON], data[_LAT])],
                         index=data.index, dtype=bool)
        if label is not None:
            show &= data[label].notna()
        # top_n_mask picks the highest ones: a decreasing range leaves the first ones
        rank = pd.Series(np.arange(len(data), 0, -1, dtype=float), index=data.index)
        data[_SHOW_LABEL] = show & top_n_mask(rank.where(show), max_labels)
    return theme.with_theme_color(data)  # the color without `color`


def _marker_top(marker: str, size: float) -> float:
    """Px from the place to the top edge of the marker (the pin grows upwards)."""
    if marker == "pin":
        return _PIN_TOP * math.sqrt(size) / 2
    if marker == "circle":
        return math.sqrt(size / math.pi)
    return math.sqrt(size) / 2


def _tooltip(
    df: pd.DataFrame,
    region: str | None,
    label: str | None,
    color: str | None,
    color_kind: str | None,
    color_title: str | None,
    value_format: str,
    tooltip_fields: list[str] | None,
    region_title: str | None,
) -> list[alt.Tooltip]:
    """Name (region or label; without either, the coordinates), color and extras."""
    if region is not None:
        base = [alt.Tooltip(field=_REGION_NAME, type="nominal",
                            title=region_title or region)]
    elif label is not None:
        base = [alt.Tooltip(field=escape_field(label), type="nominal",
                            title=region_title or label)]
    else:
        base = [alt.Tooltip(field=_LAT, type="quantitative", title="Latitude",
                            format=".2f"),
                alt.Tooltip(field=_LON, type="quantitative", title="Longitude",
                            format=".2f")]
    if color_kind == "N":
        base.append(alt.Tooltip(field=_COLOR, type="nominal", title=color_title or "Group"))
    elif color_kind == "Q":
        base.append(alt.Tooltip(field=_COLOR, type="quantitative",
                                title=color_title or "Value", format=value_format))
    # The label already goes first by coordinates; with a region it doesn't appear unless requested
    fields = [f for f in dict.fromkeys(tooltip_fields or [])
              if f not in (region, color) and (f != label or region is not None)]
    return build_tooltip(base, _typed_fields(df, fields))


def _category_legend(
    position: LegendPosition,
    marker: str,
    filled: bool,
    opacity: float,
) -> alt.Legend:
    """Group legend: one symbol per group, with the marker of the points (the pin, centered in its
    place in the legend)."""
    kwargs: dict = {
        "orient": position,
        "direction": legend_direction(position),
        "symbolType": _PIN_LEGEND if marker == "pin" else marker,
        "symbolOpacity": opacity,
    }
    if filled:
        kwargs.update(symbolStrokeColor=theme.NEUTRAL, symbolStrokeWidth=_FILLED_STROKE)
    else:
        kwargs["symbolStrokeWidth"] = _STROKE
    return alt.Legend(**kwargs)
