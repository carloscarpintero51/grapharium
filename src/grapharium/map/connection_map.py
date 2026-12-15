"""
Connection map: routes drawn as lines that go through several places in order (the lines of a
metro, the path of a delivery, the stops of a trip, a flight network) over a gray base map. It
answers where each route goes, which places it joins and where routes cross or concentrate.

Three ways of describing the routes:

- by coordinates (`lon`, `lat`): one row per stop, in long format; `path` says which route each
  stop belongs to and `order` in which order it is visited (without `order`, that of the rows);
- by region (`region`): the same, but each stop goes at the center of a region of the map (its name
  or its code);
- one connection per row (`source` / `target`): a two-point stretch per row, by coordinates
  (`source_lon`...) or by region. It is a shortcut for origin-destination networks.

The stretches are straight on screen (as Vega-Lite traces them) or smoothed (`interpolate`). A
route that crosses the edge of the map (the antimeridian) is cut in two.

All the preparation is done in Python: the join with the regions, the order of the stops, the cut
at the edge of the map, the hover points, the labels and the extent. Vega-Lite receives the
finished data.

Layers, from bottom to top: base map, lines (color by series, click and legend), highlighted line
(the one under the cursor, thicker), stop points (show_points), labels (show_labels) and invisible
points along each route that carry the hover (voronoi: the route closest to the cursor) and the
tooltip.
"""

import hashlib
import json
import math
from functools import reduce
from operator import and_
from typing import Any, Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    hover_selection,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.labels import top_n_mask
from grapharium.core.theme import palette_scale
from grapharium.map import _geo
from grapharium.map._geo import Region
from grapharium.map.bubble_map import (
    _LAT,
    _LON,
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
    Continent,
    Extent,
    Geography,
    Projection,
    _in_frame,
    _key_names,
    _projection,
    _typed_fields,
)

LegendPosition = Literal["right", "bottom"]
LineInterpolate = Literal["linear", "catmull-rom", "basis"]

_NAME = "connection_map_chart"
_LEGEND_POSITIONS = ("right", "bottom")
_INTERPOLATIONS = ("linear", "catmull-rom", "basis")

_DIM = 0.15  # opacity of the dimmed routes (click or legend)
_HOVER_EXTRA = 2.0  # px gained by the route under the cursor
_CLICK_RADIUS = 15  # px: a click farther than this from every route clears the selection
_LAND_OPACITY = 0.2  # gray of the base map (NEUTRAL with transparency): light and dark
_POINT_STROKE = 1.0  # white outline of the stop points
_LABEL_SIZE = 10
_LABEL_GAP = 3  # px between the point and its label
_HOVER_SPACING = 1 / 80  # one hover point every so often (fraction of the diagonal)
_HOVER_MAX = 60  # hover points per stretch, at most (farther apart, the click doesn't reach)
_EDGE = 179.999  # longitude (relative to the center) of the point where a line is cut

# Internal columns (prefixed so they don't clash with the user's)
_PATH = "_gph_path"  # number of each route (hover and detail)
_PART = "_gph_part"  # piece of the route (it is cut if it crosses the edge of the map)
_STEP = "_gph_step"  # order of the points of each route
_ULON = "_gph_ulon"  # longitude not wrapped to -180..180 (shortest way between stops)
_STOP = "_gph_stop"  # name of the stop (tooltip and labels)
_FROM, _TO = "_gph_from", "_gph_to"  # ends of a connection (source / target)
_ROW = "_gph_row"  # row of df of each stop (its extra columns in the tooltip)
_SHOW_LABEL = "_gph_show_label"


def connection_map_chart(
    df: pd.DataFrame,
    lon: str = "lon",
    lat: str = "lat",
    *,
    path: str | None = None,
    order: str | None = None,
    stop: str | None = None,
    region: str | None = None,
    source: str | None = None,
    target: str | None = None,
    source_lon: str | None = None,
    source_lat: str | None = None,
    target_lon: str | None = None,
    target_lat: str | None = None,
    series: str | None = None,
    geography: Geography | None = "world",
    feature_key: str | None = None,
    topojson_object: str | None = None,
    continent: Continent | list[Continent] | None = None,
    extent: Extent | Literal["data"] | None = None,
    projection: Projection = "auto",
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    path_title: str | None = None,
    stop_title: str | None = None,
    source_title: str | None = None,
    target_title: str | None = None,
    series_title: str | None = None,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    show_legend: bool = True,
    legend_highlight: bool = True,
    legend_position: LegendPosition = "right",
    interpolate: LineInterpolate = "linear",
    line_width: float = 2.0,
    opacity: float = 0.9,
    show_points: bool = True,
    point_size: float = 30,
    show_labels: bool = False,
    max_labels: int | None = None,
    land_color: str | None = None,
    border_width: float = 0.5,
    simplify: bool | float = True,
) -> alt.LayerChart:
    """
    Connection map: each route is a line that goes through its stops in order, over a gray base
    map. Hovering highlights the closest route and the tooltip gives its name, its series and the
    closest stop. The color tells series apart (`series`: the metro line, the van, the airline).

    Sample data by coordinates (one row per stop)::

        | van   | stop      | lon   | lat   |
        | Van A | Depot     | -0.13 | 51.50 |
        | Van A | Camden    | -0.14 | 51.54 |
        | Van A | Islington | -0.10 | 51.54 |
        | Van B | Depot     | -0.13 | 51.50 |
        | Van B | Greenwich | 0.00  | 51.48 |

    by region (each stop at the center of its region)::

        | trip    | country |
        | Tour    | Spain   |
        | Tour    | FRA     |
        | Tour    | Italy   |

    or one connection per row (source / target)::

        | origin | destination | o_lon  | o_lat | d_lon  | d_lat |
        | ATL    | ORD         | -84.43 | 33.64 | -87.90 | 41.98 |
        | ATL    | DFW         | -84.43 | 33.64 | -97.04 | 32.90 |

    For the lines of a GeoJSON / TopoJSON (those of a metro, roads, rivers), see geo_lines: it
    converts them to this format.

    Parameters
    ----------
    df : DataFrame with one row per stop (or per connection, with source / target). It is not
        modified.
    lon, lat : columns with the longitude and latitude in degrees (WGS84) of each stop. Rows
        without coordinates or out of range are dropped (the route joins the others). Not used with
        `region` or with source / target.
    path : column that says which route each stop belongs to (one line per value, in the order in
        which they appear). None = one route per series (with `series`) or, without series, all the
        rows are a single route.
    order : column with the order of each stop within its route (numbers, dates or sortable text).
        None = the order of the rows of `df`. Rows without an order are dropped.
    stop : column with the name of each stop: it appears in the tooltip (the stop closest to the
        cursor) and in the labels (show_labels). With `region`, the region already gives the name.
    region : column with the name or the code of a region of the map: each stop goes at the center
        of its region, instead of `lon` / `lat`. It is joined to the regions as in choropleth_chart
        (names in English or Spanish with their variants, ISO codes; in the states, postal and
        FIPS); those that are not in the map are reported with a warning and the route joins the
        others.
    source, target : one connection (a straight two-point stretch) per row, from the origin to the
        destination, instead of routes with stops. With coordinates (source_lon...), they only give
        a name (tooltip, labels, click); without coordinates, they are the name or the code of a
        region of the map and each end goes at its center. They can't be combined with path, order,
        stop or region.
    source_lon, source_lat, target_lon, target_lat : columns with the longitude and latitude of
        each end of the connections. All four or none (None = by region). Rows without coordinates
        or out of range are dropped.
    series : column with the group of each route: one color per series (categorical palette), in
        the order in which they appear in `df`, with its legend. It can be the same as `path` (one
        color per route). Rows without a series are dropped. None = a single color (the first of
        the palette).
    geography : the base map: "world" (default; the countries of the world, from Natural Earth),
        "us_states" (the 50 states and Washington, D.C.), any GeoJSON / TopoJSON (dict, file or a
        GeoDataFrame in lon/lat; e.g. the neighborhoods of a city) or None (no base map, only the
        routes; it can't be combined with the join by region).
    feature_key : with a custom map and a join by region, the property of each region that matches
        the column ("id" = the id of the Feature). None = the property that matches the most rows.
    topojson_object : with a TopoJSON, the object to draw. None = the first one.
    continent : with geography="world", draws only that continent (or several, in a list) and
        frames the map on it; routes that leave the extent are clipped. None = the whole world.
    extent : extent as (west, south, east, north) in degrees; anything outside is clipped. "data" =
        the rectangle of the routes, with a margin (e.g. a delivery within a city over the world
        map). It takes precedence over the extent of `continent`. None = it fits the base map
        (without a base map, the routes).
    projection : Vega projection. "auto" (default): "albersUsa" with geography="us_states" (Alaska
        and Hawaii in insets) and "equalEarth" with the others, centered on the map. "mercator" is
        that of web maps (the best one for a city). With "albersUsa" the stops outside the 50
        states are dropped: the projection can't place them.
    width : "container" fits the container; an int sets the width in px. The map fits the width and
        height keeping its shape, centered.
    height : height in px.
    title : chart title (None = no title).
    path_title : title of `path` in the tooltip. None = the name of the column; "" = the route
        doesn't appear in the tooltip (e.g. the stretch number from geo_lines).
    stop_title : title of the stop in the tooltip. None = the name of the column (`stop` or
        `region`).
    source_title, target_title : titles of the origin and the destination in the tooltip. None =
        the name of the column (without names, "From" and "To").
    series_title : title of `series` in the tooltip and in the legend. None = the name of the
        column; "" = legend without a title.
    tooltip_fields : extra columns in the tooltip, with the values of the stop closest to the
        cursor (with source / target, those of the connection).
    selection_name : name of the click selection: it picks the closest route (the others are
        dimmed; shift+click for several; a click far from the routes, on the empty map, or another
        click on the only chosen one clears it). Use it with st.altair_chart(on_select="rerun");
        the event arrives as event.selection[selection_name] -> [{path: value}] with the value
        exactly as it is in the DataFrame (without `path`, that of `series`); with source / target,
        [{source: value, target: value}] or, without names, [{"index": value}] with the index of
        the row ("_gph_index" if `df` has an "index" column); with a single route, without path or
        series, [{"_gph_path": 0}]. None = no selection.
    palette : custom colors instead of the theme's: a categorical Vega scheme by name ("tableau10",
        "set2", "dark2"...; list at https://vega.github.io/vega/docs/schemes/) or a list of CSS
        colors, one per series (in the order of the series, cycling if there are more series than
        colors; e.g. the official colors of each metro line). Without `series`, the first one is
        the color of all the routes. It looks the same in light and dark modes. None = the theme's
        palette (in Streamlit, from config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the missing
        ones, in gray).
    reverse_palette : reverses the order of the colors.
    show_legend : shows the legend of the series (with `series`).
    legend_highlight : with `series`, clicking the legend highlights that series and dims the
        others (shift+click for several; double click clears).
    legend_position : "right" (default; vertical) or "bottom" (horizontal, below the map).
    interpolate : how the stops are joined:
        "linear" (default): straight stretches on screen;
        "catmull-rom": a smooth curve that goes through each stop;
        "basis": an even smoother curve that doesn't go exactly through the intermediate stops (for
        hand-drawn paths).
    line_width : thickness of the routes in px.
    opacity : opacity of the routes (0-1): where many overlap, it shows where they concentrate.
    show_points : draws a point at each stop, in the color of its series (with many vertices that
        aren't stops, such as the path of a GeoJSON, better False).
    point_size : area of the stop points in px².
    show_labels : writes the name of each stop above its point (it needs `stop`, `region` or source
        / target with names).
    max_labels : with show_labels, labels only the max_labels stops with the most routes going
        through them (on a tie, the first ones in `df`) within the extent. None = all of them.
    land_color : CSS color of the base map. None = semi-transparent gray (readable on light and
        dark backgrounds).
    border_width : thickness of the white border between regions of the base map, in px (0 = no
        border).

    simplify : removes from the borders of a custom base map the vertices that aren't visible,
        without opening gaps between neighboring regions. GeoJSON files of administrative
        boundaries have detail down to meters, which makes the map heavy. True (default): tolerance
        of half a pixel according to the extent, width and height; a number: tolerance in degrees
        (0.001 ≈ 100 m); False: the geometry as is. The package maps are already simplified.

    No zoom or pan: Vega-Lite doesn't support them in maps (the projection is not a scale); to get
    closer, use `continent` or `extent`. No axes or grid, so there is no x_title, y_title,
    axis_format, show_value_axis or show_grid; without numeric values of its own, there is no
    value_format (the columns in tooltip_fields are shown as they are).
    """
    coords = [source_lon, source_lat, target_lon, target_lat]
    links = source is not None or target is not None or any(c is not None for c in coords)
    by_region = region is not None or (links and all(c is None for c in coords))
    _validate(df, lon, lat, path, order, stop, region, source, target, coords, links,
              series, geography, feature_key, topojson_object, continent, extent,
              projection, legend_position, interpolate, line_width, opacity,
              point_size, show_labels, max_labels, border_width, tooltip_fields)
    _geo.check_simplify("connection_map_chart", simplify)
    scale = palette_scale(palette, diverging=False, reverse=reverse_palette)
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN
    regions = (
        [] if geography is None
        else _geo.builtin_regions(geography) if builtin
        else _geo.custom_regions(geography, topojson_object)
    )
    wanted = None if continent is None else (
        {continent} if isinstance(continent, str) else set(continent))
    base = [r for r in regions if wanted is None or r.continent in wanted]
    albers_usa = _projection_type(projection, geography) == "albersUsa"
    index_key = "_gph_index" if "index" in df.columns else "index"

    # Click keys: what identifies a route in df
    if links:
        keys = [c for c in (source, target) if c is not None] or [index_key]
    else:
        keys = [path or series or _PATH]
    extras = [c for c in dict.fromkeys(tooltip_fields or [])
              if c not in (path, series, stop, region, source, target)]
    carried = list(dict.fromkeys([k for k in keys if k != _PATH]
                                 + ([series] if series else [])))

    if links:
        stops = _links(df, source, target, coords, series, carried, index_key, by_region,
                       regions, feature_key, builtin)
    else:
        stops = _stops(df, lon, lat, path, order, stop, region, series, carried,
                       regions, feature_key, builtin, wanted)
    if albers_usa:  # without the stops the projection can't place
        inside = _in_albers_usa(stops[_LON], stops[_LAT])
        if links:  # a connection with one end outside is dropped entirely
            inside = inside.groupby(stops[_PATH]).transform("all")
        stops = stops[inside].reset_index(drop=True)
    stops = _unwrap(stops, albers_usa)

    frame = _resolve_frame(extent, continent, stops, has_base=bool(base))
    box = frame or _merge_boxes(_geo.bounds(base), _data_bounds(stops))
    project = _projection(projection, geography if builtin else None, frame, box)
    has_data = not stops.empty
    legend_on = show_legend and has_data and series is not None
    # Without series, the layers with color read the column with the theme's color (theme_color)
    paint = theme.with_theme_color if series is None else (lambda d: d)
    line_columns = [*carried, _PATH, _STEP, _LON, _LAT]
    datasets: dict[str, list] = {}
    lines_data = _inline(paint(
        stops[line_columns].assign(**{_PART: 0}) if albers_usa
        else _split_at_edge(stops[[*line_columns, _ULON]],
                            project.get("rotate", [0])[0]).drop(columns=[_ULON])
    ), datasets)
    series_name = (series or "") if series_title is None else series_title

    # Color: one color per series or, without series, the first of the palette (theme_color: in
    # Streamlit, the theme's)
    legend = None  # selection of the series legend (legend_highlight)
    if series is not None:
        series_order = list(pd.unique(stops[series])) if has_data else None
        if series_order:
            scale = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                  domain=series_order)
        color_enc = alt.Color(
            field=escape_field(series), type="nominal", title=series_name,
            sort=series_order,
            legend=_series_legend(legend_position) if legend_on else None,
            **({"scale": alt.Scale(**scale)} if scale else {}),
        )
        if legend_on and legend_highlight:
            legend = alt.selection_point(fields=[escape_field(series)], bind="legend")
    else:
        color_enc = theme.theme_color()
        if scale:
            color_enc = alt.Color(f"{theme.THEME_COLOR}:N", legend=None,
                                  scale=alt.Scale(**scale))

    hover = hover_selection(_PATH)  # nearest: the route closest to the cursor
    # The click picks the closest route only if it lands near it; far away, it clears
    click = click_selection(selection_name, [escape_field(k) for k in keys], nearest=True,
                            radius=_CLICK_RADIUS)
    filters = [p for p in (click, legend) if p is not None]
    line_opacity = (
        alt.when(reduce(and_, filters)).then(alt.value(opacity))
        .otherwise(alt.value(min(_DIM, opacity)))
        if filters else alt.value(opacity)
    )
    clip = frame is not None
    position = {"longitude": alt.Longitude(field=_LON, type="quantitative"),
                "latitude": alt.Latitude(field=_LAT, type="quantitative")}
    line_mark = {"interpolate": interpolate, "strokeCap": "round",
                 "strokeJoin": "round", "clip": clip}

    layers = []
    # 1. Base map: gray, without a tooltip or selections
    if base:
        geometries = [r.geometry for r in base]
        if not builtin:
            geometries = _geo.simplify_geometries(
                geometries, _geo.simplify_tolerance(simplify, box, width, height))
        land = [{"type": "Feature", "geometry": g} for g in geometries]
        layers.append(
            alt.Chart(_geo.inline_data(land)).mark_geoshape(
                fill=land_color or theme.NEUTRAL,
                fillOpacity=1 if land_color else _LAND_OPACITY,
                stroke=theme.HALO, strokeWidth=border_width, clip=clip,
            )
        )
    # 2. Routes: one line per route and piece (detail), with its points in order (order)
    line_encoding = {
        **position,
        "detail": [alt.Detail(field=_PATH, type="nominal"),
                   alt.Detail(field=_PART, type="nominal")],
        "order": alt.Order(field=_STEP, type="quantitative"),
        "color": color_enc,
    }
    lines = (
        alt.Chart(lines_data)
        .mark_line(strokeWidth=line_width, **line_mark)
        .encode(**line_encoding, opacity=line_opacity)
    )
    # The legend selection goes here, the first layer with color (the base map doesn't have it): on
    # another one, the legend wouldn't respond to clicks
    layers.append(add_params(lines, legend))
    # 3. The route under the cursor, on top and thicker (invisible if there is no hover)
    layers.append(
        alt.Chart(lines_data)
        .mark_line(strokeWidth=line_width + _HOVER_EXTRA, **line_mark)
        .encode(**line_encoding,
                opacity=alt.when(hover).then(alt.value(1)).otherwise(alt.value(0)))
    )
    # 4. Stop points (one per place and series) and their labels
    # Outside connections, each point has the click key of its route: it is dimmed with it (a
    # shared stop appears once per route)
    point_click = click if not links else None
    point_keys = [k for k in keys if k != series] if point_click is not None else []
    places = paint(_places(stops, [series, *point_keys] if series else point_keys,
                           show_labels, max_labels, frame))
    if show_points:
        point_filters = [p for p in (point_click, legend) if p is not None]
        point_opacity = (
            alt.when(reduce(and_, point_filters)).then(alt.value(1))
            .otherwise(alt.value(_DIM))
            if point_filters else alt.value(1)
        )
        layers.append(
            alt.Chart(_inline(places, datasets))
            .mark_circle(size=point_size, stroke=theme.HALO, strokeWidth=_POINT_STROKE,
                         clip=clip)
            .encode(**position, color=color_enc, opacity=point_opacity)
        )
    if show_labels:
        offset = (math.sqrt(point_size / math.pi) if show_points else 0) + _LABEL_GAP
        labels = places.drop_duplicates(subset=[_STOP, _LON, _LAT])
        layers.append(
            alt.Chart(_inline(labels, datasets))
            .transform_filter(f"datum['{_SHOW_LABEL}']")
            .mark_text(fontSize=_LABEL_SIZE, color=theme.NEUTRAL, clip=clip,
                       baseline="bottom", dy=-offset)
            .encode(**position, text=alt.Text(field=_STOP, type="nominal"))
        )
    # 5. Hover and click: invisible points along each route (the voronoi picks the route closest to
    #    the cursor, not only when it is right on top)
    tooltip = _tooltip(df, links, path, series, stop, region, source, target,
                       path_title, stop_title, source_title, target_title, series_name,
                       extras)
    selectors = (
        alt.Chart(_inline(_hover_points(stops, df, extras, box), datasets))
        .mark_point(opacity=0, clip=clip)
        .encode(**position, tooltip=tooltip)
    )
    layers.append(add_params(selectors, hover, click))

    chart = alt.layer(*layers, datasets=datasets).project(**project)
    return finalize(chart, width=width, height=height, title=title)


def _validate(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    path: str | None,
    order: str | None,
    stop: str | None,
    region: str | None,
    source: str | None,
    target: str | None,
    coords: list[str | None],
    links: bool,
    series: str | None,
    geography: Any,
    feature_key: str | None,
    topojson_object: str | None,
    continent: Any,
    extent: Any,
    projection: str,
    legend_position: str,
    interpolate: str,
    line_width: float,
    opacity: float,
    point_size: float,
    show_labels: bool,
    max_labels: int | None,
    border_width: float,
    tooltip_fields: list[str] | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    choices = (("projection", projection, _PROJECTIONS),
               ("legend_position", legend_position, _LEGEND_POSITIONS),
               ("interpolate", interpolate, _INTERPOLATIONS))
    for param, given, options in choices:
        if given not in options:
            raise ValueError(f"{_NAME}: {param} must be one of {list(options)}; "
                             f"got {given!r}.")
    if links:
        mixed = [n for n, v in (("path", path), ("order", order), ("stop", stop),
                                ("region", region)) if v is not None]
        if mixed:
            raise ValueError(f"{_NAME}: source / target draw one connection per row; "
                             f"don't combine them with {', '.join(mixed)} (for routes "
                             "with several stops, use one row per stop with path=).")
        by_region = all(c is None for c in coords)
        if not by_region and any(c is None for c in coords):
            raise ValueError(f"{_NAME}: pass all four of source_lon, source_lat, "
                             "target_lon and target_lat (coordinates), or none of them "
                             "(source and target are then region names).")
        if by_region and (source is None or target is None):
            raise ValueError(f"{_NAME}: without coordinates, source and target must be "
                             "columns with the name or code of a region.")
        position = [source, target, *coords]
        region_like = source if by_region else None
    else:
        if region is None and not {lon, lat} <= set(df.columns):
            raise ValueError(f"{_NAME}: the DataFrame has no {lon!r} and {lat!r} "
                             "columns; pass lon= and lat= with the coordinates of each "
                             "stop, region= with the name or code of a region, or "
                             "source= and target= for one connection per row.")
        position = [region] if region is not None else [lon, lat]
        region_like = region
    used = [*position, path, order, stop, series, *(tooltip_fields or [])]
    missing = [c for c in dict.fromkeys(used) if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"{_NAME}: these columns are not in the DataFrame: {missing}.")
    if links and source is not None and source == target:
        raise ValueError(f"{_NAME}: source and target must be different columns.")
    _validate_geo(_NAME, region_like, geography, feature_key, topojson_object,
                  continent, extent)
    if show_labels and (stop is None and region is None if not links
                        else source is None or target is None):
        raise ValueError(f"{_NAME}: show_labels needs the name of each stop: stop= or "
                         "region= (or source= and target= for connections).")
    if not (isinstance(line_width, (int, float)) and line_width > 0):
        raise ValueError(f"{_NAME}: line_width must be > 0; got {line_width!r}.")
    if not 0 <= opacity <= 1:
        raise ValueError(f"{_NAME}: opacity must be between 0 and 1; got {opacity!r}.")
    if point_size < 0:
        raise ValueError(f"{_NAME}: point_size must be >= 0; got {point_size!r}.")
    if max_labels is not None and (not isinstance(max_labels, int) or max_labels < 0):
        raise ValueError(f"{_NAME}: max_labels must be an int >= 0; got {max_labels!r}.")
    if border_width < 0:
        raise ValueError(f"{_NAME}: border_width must be >= 0; got {border_width!r}.")


def _inline(data: pd.DataFrame, store: dict[str, list]) -> alt.Data:
    """
    The data of a layer as a named dataset (in `store`, which goes at the top level of the spec):
    the path of a network (the lines of a metro from a GeoJSON) easily goes over the 5000 rows
    Altair allows in a DataFrame (MaxRowsError), and this way the layers that share data (the route
    and its highlight) carry it only once. The name is the hash of the content, like Altair's. The
    types go in each encoding (they aren't inferred from the values).
    """
    values = json.loads(data.to_json(orient="records", date_format="iso"))
    name = "data-" + hashlib.md5(json.dumps(values, sort_keys=True).encode()).hexdigest()
    store[name] = values
    return alt.Data(name=name)


def _as_text(values: pd.Series) -> pd.Series:
    """Groups as text (except numbers and booleans), so a column of mixed types doesn't have two
    series "1" and 1."""
    if _is_number(values) or pd.api.types.is_bool_dtype(values):
        return values
    return values.where(values.isna(), values.astype(str))


def _names(values: pd.Series) -> pd.Series:
    """Stop names as text (NaN stays as None)."""
    return values.astype(str).where(values.notna(), None)


def _region_lookup(
    keys: pd.Series,
    regions: list[Region],
    feature_key: str | None,
    builtin: bool,
) -> pd.Series:
    """Position in `regions` of the region of each value (NaN if it isn't there; with a
    warning)."""
    frame = pd.DataFrame({"_k": keys})
    key_names = _key_names(regions, frame, "_k", feature_key, builtin, _NAME)
    present = keys.notna()
    found = pd.Series(np.nan, index=keys.index)
    if present.any():
        found[present] = _match_regions(keys[present], regions, key_names, _NAME)
    return found


def _place(found: pd.Series, regions: list[Region], keys: pd.Series,
           builtin: bool) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Longitude, latitude and name (that of the package map or, in a custom one, that of the
    DataFrame) of each region found."""
    def pick(f):
        return found.map(lambda i: f(regions[int(i)]) if pd.notna(i) else np.nan)
    name = (pick(lambda r: r.name) if builtin else _names(keys)).where(found.notna())
    return (pick(lambda r: r.label[0]).astype(float),
            pick(lambda r: r.label[1]).astype(float), name)


def _stops(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    path: str | None,
    order: str | None,
    stop: str | None,
    region: str | None,
    series: str | None,
    carried: list[str],
    regions: list[Region],
    feature_key: str | None,
    builtin: bool,
    continents: set[str] | None,
) -> pd.DataFrame:
    """
    One row per valid stop, in the order of its route: route number (_PATH, in order of
    appearance), order (_STEP), position, name (_STOP), row of df (_ROW) and the columns that
    travel with the route (click keys and series).
    """
    data = df[list(dict.fromkeys(carried))].copy()
    if series is not None:
        data[series] = _as_text(df[series])
    data[_ROW] = np.arange(len(df))
    key = df[path] if path is not None else (df[series] if series is not None
                                             else pd.Series(0, index=df.index))
    if region is not None:
        found = _region_lookup(df[region], regions, feature_key, builtin)
        if continents is not None:
            found = found.where(found.map(
                lambda i: pd.notna(i) and regions[int(i)].continent in continents))
        data[_LON], data[_LAT], data[_STOP] = _place(found, regions, df[region], builtin)
    else:
        data[_LON] = pd.to_numeric(df[lon], errors="coerce").astype(float)
        data[_LAT] = pd.to_numeric(df[lat], errors="coerce").astype(float)
        data[_STOP] = None
    if stop is not None:
        data[_STOP] = _names(df[stop])
    keep = (key.notna().to_numpy() & data[_LON].between(-180, 180).to_numpy()
            & data[_LAT].between(-90, 90).to_numpy())
    if series is not None:
        keep &= data[series].notna().to_numpy()
    if order is not None:
        keep &= df[order].notna().to_numpy()
    data = data[keep]
    data[_PATH] = pd.factorize(key[keep], sort=False)[0]
    if order is not None:
        data["_gph_order"] = df[order][keep]
        data = data.sort_values([_PATH, "_gph_order", _ROW], kind="stable").drop(
            columns="_gph_order")
    else:
        data = data.sort_values([_PATH, _ROW], kind="stable")
    data[_STEP] = data.groupby(_PATH).cumcount()
    return data.reset_index(drop=True)


def _links(
    df: pd.DataFrame,
    source: str | None,
    target: str | None,
    coords: list[str | None],
    series: str | None,
    carried: list[str],
    index_key: str,
    by_region: bool,
    regions: list[Region],
    feature_key: str | None,
    builtin: bool,
) -> pd.DataFrame:
    """
    Two stops per valid connection (origin, _STEP 0, and destination, _STEP 1), with the names of
    the ends for the tooltip (_FROM, _TO) and the click columns.
    """
    data = df[[c for c in carried if c != index_key]].copy()
    if index_key in carried:
        index = df.index.to_series()
        if pd.api.types.is_datetime64_any_dtype(index):
            # As ISO text: Streamlit sends the data in Arrow and a datetime would reach the click
            # as milliseconds in the browser's time
            index = index.map(pd.Timestamp.isoformat).astype(object)
        data[index_key] = index.to_numpy()
    if series is not None:
        data[series] = _as_text(df[series])
    data[_ROW] = np.arange(len(df))
    ends = {}
    if by_region:
        both = pd.concat([df[source], df[target]], ignore_index=True)
        found = _region_lookup(both, regions, feature_key, builtin)
        n = len(df)
        for end, column, part in (("s", source, found.iloc[:n]),
                                  ("t", target, found.iloc[n:])):
            ends[end] = _place(part.set_axis(df.index), regions, df[column], builtin)
    else:
        for end, column, (x, y) in (("s", source, coords[:2]), ("t", target, coords[2:])):
            lons = pd.to_numeric(df[x], errors="coerce").astype(float)
            lats = pd.to_numeric(df[y], errors="coerce").astype(float)
            names = (_names(df[column]) if column is not None else pd.Series(
                [f"{b:.2f}, {a:.2f}" for a, b in zip(lons, lats)], index=df.index))
            ends[end] = (lons, lats, names)
    data[_FROM], data[_TO] = ends["s"][2], ends["t"][2]
    keep = pd.Series(True, index=df.index)
    for lons, lats, names in ends.values():
        keep &= lons.between(-180, 180) & lats.between(-90, 90) & names.notna()
    if series is not None:
        keep &= data[series].notna()
    data = data[keep.to_numpy()]
    data[_PATH] = np.arange(len(data))
    rows = []
    for step, (lons, lats, names) in enumerate((ends["s"], ends["t"])):
        rows.append(data.assign(**{_STEP: step, _LON: lons[keep].to_numpy(),
                                   _LAT: lats[keep].to_numpy(),
                                   _STOP: names[keep].to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values([_PATH, _STEP], kind="stable").reset_index(drop=True)


def _wrap(lon: Any) -> Any:
    """Longitude wrapped to -180..180."""
    return (np.asarray(lon) + 180) % 360 - 180


def _unwrap(stops: pd.DataFrame, albers_usa: bool) -> pd.DataFrame:
    """
    Longitude of each stop not wrapped to -180..180 (_ULON): each stretch takes the shortest way
    (from Asia to the Pacific islands, across the Pacific). It is used for the hover points and to
    cut the route at the edge of the map (_split_at_edge). With albersUsa it isn't needed (the
    projection places each stop in its inset).
    """
    stops = stops.copy()
    if albers_usa or stops.empty:
        stops[_ULON] = stops[_LON] if not stops.empty else pd.Series(dtype=float)
        return stops
    step = stops.groupby(_PATH)[_LON].diff().fillna(0.0)
    step = (step + 180) % 360 - 180  # the shortest jump
    stops[_ULON] = stops.groupby(_PATH)[_LON].transform("first") + step.groupby(
        stops[_PATH]).cumsum()
    return stops


def _split_at_edge(path: pd.DataFrame, rotate: float) -> pd.DataFrame:
    """
    Cuts each route where a stretch crosses the edge of the map (the meridian opposite the center
    of the projection, 180 in the world map): without the cut, Vega would join the two sides with a
    straight line across the whole map. Each part (_PART) ends right at the edge, with a point
    added at the latitude of the crossing.
    """
    path = path.assign(**{_PART: 0})
    if path.empty:
        return path
    pieces = []
    for _, group in path.groupby(_PATH, sort=False):
        ulon = group[_ULON].to_numpy(dtype=float) + rotate
        # Crossing: the stretch goes from one side of the edge to the other (180 + k·360 from the
        # center)
        side = np.floor((ulon + 180) / 360)
        jumps = set(np.nonzero(np.diff(side) != 0)[0].tolist())
        if not jumps:
            pieces.append(group)
            continue
        rows, part = [], 0
        records = group.to_dict("records")
        for i, row in enumerate(records):
            rows.append({**row, _PART: part})
            if i not in jumps:
                continue
            nxt = records[i + 1]
            sign = 1.0 if side[i + 1] > side[i] else -1.0  # leaves through the east (+) or west
            edge = 360 * max(side[i], side[i + 1]) - 180  # the edge it crosses (relative)
            share = (edge - ulon[i]) / (ulon[i + 1] - ulon[i])
            lat = row[_LAT] + share * (nxt[_LAT] - row[_LAT])
            for s, piece in ((sign, part), (-sign, part + 1)):
                rows.append({**row, _PART: piece, _STEP: row[_STEP] + 0.5,
                             _LAT: round(lat, 4),
                             _LON: round(float(_wrap(s * _EDGE - rotate)), 4)})
            part += 1
        pieces.append(pd.DataFrame(rows))
    return pd.concat(pieces, ignore_index=True)


def _hover_points(stops: pd.DataFrame, df: pd.DataFrame, extras: list[str],
                  box: Extent | None) -> pd.DataFrame:
    """
    Hover points: the stops (except those shared by several routes, where the voronoi would pick
    one at random) and intermediate points in the long stretches, one every _HOVER_SPACING of the
    diagonal of the map. Each point carries the route and the data of the closest stop of the
    stretch (name and tooltip_fields).
    """
    info = [c for c in stops.columns if c not in (_ULON, _LON, _LAT, _STEP)]
    if stops.empty:
        return pd.DataFrame(columns=[*info, _LON, _LAT, *extras])
    shared = stops.groupby([_LON, _LAT])[_PATH].transform("nunique") > 1
    points = [stops.loc[~shared, [*info, _ULON, _LAT]]]
    if box is not None:
        diagonal = math.hypot(box[2] - box[0], box[3] - box[1])
    else:
        diagonal = 360.0
    spacing = max(diagonal * _HOVER_SPACING, 1e-6)
    nxt = stops.groupby(_PATH)[[_ULON, _LAT]].shift(-1)
    seg = stops.assign(_x1=nxt[_ULON], _y1=nxt[_LAT]).dropna(subset=["_x1"])
    length = np.hypot(seg["_x1"] - seg[_ULON], seg["_y1"] - seg[_LAT])
    count = np.minimum(np.floor(length / spacing), _HOVER_MAX).astype(int)
    seg = seg[count > 0]
    count = count[count > 0]
    if not seg.empty:
        rep = seg.loc[seg.index.repeat(count + 1)]
        k = rep.groupby(level=0).cumcount().to_numpy() + 1
        t = k / (count.loc[rep.index].to_numpy() + 2)  # without the ends: t in (0, 1)
        inner = rep.assign(**{
            _ULON: rep[_ULON] + t * (rep["_x1"] - rep[_ULON]),
            _LAT: rep[_LAT] + t * (rep["_y1"] - rep[_LAT]),
        })
        # The second half of the stretch carries the data of the next stop
        after = stops.groupby(_PATH)[[_STOP, _ROW]].shift(-1).loc[rep.index]
        later = t >= 0.5
        inner.loc[later, _STOP] = after[_STOP].to_numpy()[later]
        inner.loc[later, _ROW] = after[_ROW].to_numpy()[later]
        points.append(inner[[*info, _ULON, _LAT]])
    out = pd.concat(points, ignore_index=True)
    out[_LON] = np.round(_wrap(out[_ULON].astype(float)), 4)
    out[_LAT] = np.round(out[_LAT].astype(float), 4)
    out = out.drop(columns=_ULON)
    if extras:  # the extra columns, from the row of df of the stop
        values = df[extras].reset_index(drop=True)
        rows = out[_ROW].astype(int).to_numpy()
        for c in extras:
            if c not in out.columns:
                out[c] = values[c].to_numpy()[rows]
    return out.drop(columns=_ROW)


def _places(
    stops: pd.DataFrame,
    group: list[str],
    show_labels: bool,
    max_labels: int | None,
    frame: Extent | None,
) -> pd.DataFrame:
    """
    The stops: one per place and group (`group`: the series, which gives the point its color, and
    the click key, if any). With show_labels it marks which places have a name: the max_labels with
    the most routes going through them (on a tie, the first ones in df) within the extent.
    """
    columns = [_STOP, _LON, _LAT, *group]
    if stops.empty:
        return pd.DataFrame(columns=[*columns, *([_SHOW_LABEL] if show_labels else [])])
    first = stops.sort_values(_ROW, kind="stable")
    places = first.drop_duplicates(subset=[_LON, _LAT, *group])[columns].reset_index(
        drop=True)
    if show_labels:
        named = first[first[_STOP].notna()]
        totals = named.groupby([_STOP, _LON, _LAT], sort=False).agg(
            _n=(_PATH, "nunique"), _first=(_ROW, "min")).reset_index()
        inside = pd.Series([_in_frame((x, y), frame)
                            for x, y in zip(totals[_LON], totals[_LAT])],
                           index=totals.index, dtype=bool)
        # More routes first; on a tie, the one that comes first in df (fraction in (0, 1))
        rank = totals["_first"].rank(method="first")
        score = totals["_n"] + 1 - rank / (len(totals) + 1)
        totals[_SHOW_LABEL] = top_n_mask(score.where(inside), max_labels) & inside
        places = places.merge(totals[[_STOP, _LON, _LAT, _SHOW_LABEL]],
                              on=[_STOP, _LON, _LAT], how="left")
        places[_SHOW_LABEL] = places[_SHOW_LABEL].fillna(False).astype(bool)
    return places


def _merge_boxes(*boxes: Extent | None) -> Extent | None:
    """The rectangle that contains them all (None doesn't count)."""
    present = [b for b in boxes if b is not None]
    if not present:
        return None
    return (min(b[0] for b in present), min(b[1] for b in present),
            max(b[2] for b in present), max(b[3] for b in present))


def _tooltip(
    df: pd.DataFrame,
    links: bool,
    path: str | None,
    series: str | None,
    stop: str | None,
    region: str | None,
    source: str | None,
    target: str | None,
    path_title: str | None,
    stop_title: str | None,
    source_title: str | None,
    target_title: str | None,
    series_title: str,
    extras: list[str],
) -> list[alt.Tooltip]:
    """Route (or origin and destination), series, closest stop and the extra columns."""
    base = []
    if links:
        base += [alt.Tooltip(field=_FROM, type="nominal",
                             title=source_title or source or "From"),
                 alt.Tooltip(field=_TO, type="nominal",
                             title=target_title or target or "To")]
    elif path is not None and path != series and path_title != "":
        base.append(alt.Tooltip(field=escape_field(path), type="nominal",
                                title=path_title or path))
    if series is not None:
        base.append(alt.Tooltip(field=escape_field(series), type="nominal",
                                title=series_title or "Series"))
    if not links:
        if stop is not None or region is not None:
            base.append(alt.Tooltip(field=_STOP, type="nominal",
                                    title=stop_title or stop or region))
        elif not base:  # without names: the position
            base += [alt.Tooltip(field=_LAT, type="quantitative", title="Latitude",
                                 format=".2f"),
                     alt.Tooltip(field=_LON, type="quantitative", title="Longitude",
                                 format=".2f")]
    return build_tooltip(base, _typed_fields(df, extras))


def _series_legend(position: LegendPosition) -> alt.Legend:
    """Series legend: one stroke per series, like the lines."""
    return alt.Legend(orient=position,
                      direction="vertical" if position == "right" else "horizontal",
                      symbolType="stroke", symbolStrokeWidth=3)
