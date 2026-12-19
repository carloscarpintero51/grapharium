"""
Bubble map: one circle per place over a map, with an area proportional to a numeric value
(population, sales, number of cases...). It shows where a magnitude is concentrated and lets you
compare places, without the size of each region weighing on the reading (in a choropleth, a large
country with a low value dominates the view).

Two ways of placing the bubbles:

- by coordinates (`lon`, `lat`): one bubble per row (cities, stores, earthquakes...);
- by region (`region`, name or code): one bubble per region, at its center (that of its main part),
  with the rows of the same region aggregated (`aggregate`).

Below goes a gray base map (the package maps or any GeoJSON / TopoJSON, as in choropleth_chart).
The color repeats the value (sequential or diverging), reads another numeric column, tells groups
apart (one color per series, from the categorical palette) or is a single one from the theme.

All the preparation is done in Python: the join with the regions, the value of each bubble, its
size (absolute value), the drawing order (the large ones below), the labels and the extent.
Vega-Lite receives the finished data.

Layers, from bottom to top: base map, bubbles (color, size, tooltip, hover and click), the bubble
under the cursor (redrawn with the thick outline) and labels (show_labels), above each bubble.
"""

import warnings
from collections.abc import Sequence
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
from grapharium.core.theme import palette_scale
from grapharium.map import _geo
from grapharium.map._geo import Region
from grapharium.map.choropleth import (
    _AGGREGATES,
    _CONTINENTS,
    _PROJECTIONS,
    _SPACED_LABELS,
    Aggregate,
    ColorDomain,
    Continent,
    Extent,
    Geography,
    Projection,
    _color_scale,
    _frame,
    _in_frame,
    _key_names,
    _projection,
    _resolve_scheme,
    _typed_fields,
)

BubbleColorScheme = Literal["auto", "sequential", "diverging", "categorical", "single"]
LegendPosition = Literal["right", "bottom"]

_NAME = "bubble_map_chart"
_COLOR_SCHEMES = ("auto", "sequential", "diverging", "categorical", "single")
_LEGEND_POSITIONS = ("right", "bottom")

_DIM = 0.15  # opacity of the dimmed bubbles (click or legend)
_LAND_OPACITY = 0.2  # gray of the base map (NEUTRAL with transparency): light and dark
_BORDER = theme.HALO  # border between regions of the base map
# Thin gray outline of each bubble: it separates the overlapping ones and marks those with the
# lightest color (or the darkest, in Streamlit's dark mode), which the theme's sequential palette
# brings close to the color of the base map or the background
_BUBBLE_STROKE = 0.5
_HOVER_STROKE = 2  # outline of the bubble under the cursor
_LABEL_SIZE = 10
_LABEL_GAP = 2  # px between the bubble and its label
# extent="data": margin around the data, as a fraction of the longest side of the rectangle (the
# same on all four sides), and at least, in degrees (~5 km: a single point). Relative and not
# fixed, so a route within a city keeps its scale.
_DATA_MARGIN = 0.1
_DATA_MARGIN_MIN = 0.05

# Internal columns (prefixed so they don't clash with the user's)
_REGION_NAME = "_gph_name"  # name of the region in the tooltip
_VALUE = "_gph_value"  # value of the bubble (aggregated, signed)
_SIZE = "_gph_size"  # what the size scale reads: |value|
_COLOR = "_gph_color"  # what the color scale reads
_LON, _LAT = "_gph_lon", "_gph_lat"
_ROW = "_gph_row"  # identifier of each bubble (hover)
_SHOW_LABEL = "_gph_show_label"

# Globe: sphere, graticule and rotation
_SPHERE_OPACITY = 0.07  # ocean: softer than the base map, which goes above
_SPHERE_STROKE = 1
_SPHERE_STROKE_OPACITY = 0.6
_GRATICULE_WIDTH = 0.5
_GRATICULE_OPACITY = 0.35
# Extent of the whole sphere: it doesn't depend on what is visible, so the map doesn't change scale
# when rotated (in an expression: Altair doesn't accept {"type": "Sphere"} as GeoJSON)
_SPHERE_FIT = {"expr": "{type: 'Sphere'}"}
# Projections that also rotate in latitude (in the others, rotating in latitude distorts the map
# without bringing anything closer to the view)
_LAT_ROTATION = ("orthographic", "azimuthalEqualArea")
# Fixed names of the sliders: the expression of the projection names them (Streamlit renames
# "param_...", but not inside expressions)
_LON_PARAM = "gph_center_lon"
_BACKGROUND = "gph_background"  # property of the background land (Antarctica)
_LAT_PARAM = "gph_center_lat"


def bubble_map_chart(
    df: pd.DataFrame,
    value: str = "value",
    *,
    lon: str = "lon",
    lat: str = "lat",
    region: str | None = None,
    color: str | None = None,
    label: str | None = None,
    geography: Geography | None = "world",
    feature_key: str | None = None,
    topojson_object: str | None = None,
    continent: Continent | list[Continent] | None = None,
    extent: Extent | Literal["data"] | None = None,
    projection: Projection = "auto",
    aggregate: Aggregate = "sum",
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    region_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    color_format: ValueFormat | str | None = None,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    color_scheme: BubbleColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_domain: ColorDomain | None = None,
    size_title: str | None = None,
    color_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_highlight: bool = True,
    legend_position: LegendPosition = "right",
    size_range: tuple[float, float] = (8, 1600),
    opacity: float = 0.7,
    land_color: str | None = None,
    border_width: float = 0.5,
    show_labels: bool = False,
    label_format: ValueFormat | str | None = None,
    max_labels: int | None = None,
    simplify: bool | float = True,
    show_sphere: bool = False,
    show_graticule: bool = False,
    center: tuple[float, float] | None = None,
    rotation_sliders: bool = False,
) -> alt.LayerChart:
    """
    Bubble map: one circle per place, with an area proportional to `value`, over a gray base map.
    Hovering marks the closest bubble and the tooltip gives its name and its value. The color
    repeats the value, reads another numeric column or tells groups apart (`color` with categories:
    one color per series, e.g. the continent of each country or the channel of each store).

    Sample data by coordinates (one bubble per row)::

        | city   | lon   | lat   | population |
        | Madrid | -3.70 | 40.42 | 3.3        |
        | Paris  | 2.35  | 48.86 | 2.1        |
        | Berlin | 13.40 | 52.52 | 3.6        |

    or by region (one bubble per region, at its center)::

        | country | population |
        | Spain   | 48.6       |
        | FRA     | 68.2       |

    Parameters
    ----------
    df : DataFrame with one row per place (or several per region, see `aggregate`). It is not
        modified.
    value : numeric column that gives the area of each bubble (and its color, unless there is a
        `color` or color_scheme="single"). The area is proportional to the absolute value: 0 = the
        smallest bubble (size_range[0]); negatives are drawn by their magnitude and the diverging
        color shows the sign. Rows without a value are dropped.
    lon, lat : columns with the longitude and latitude in degrees (WGS84) of each bubble. Rows
        without coordinates or out of range are dropped. Not used with `region`.
    region : column with the name or the code of a region of the map: one bubble per region, at the
        center of its main part, instead of `lon` / `lat`. It is joined to the regions as in
        choropleth_chart (names in English or Spanish with their variants, ISO codes; in the
        states, postal and FIPS); those that are not in the map are reported with a warning. None =
        by coordinates.
    color : column that gives the color instead of `value`:
        numeric: a second variable in a sequential or diverging palette (e.g. size = population,
        color = life expectancy); with `region`, it is aggregated with the mean;
        categories (text, booleans): one color per group or series, in the order in which they
        appear in `df` (e.g. the continent of each country or the channel of each store), with its
        legend; with `region`, that of the first row of the region.
        Rows without a color are dropped.
        None = the color repeats `value` and, if there are no negatives, the two legends are merged
        into one (circles with size and color).
    label : column with the name of each bubble: it goes first in the tooltip and is the text of
        the labels (show_labels). With `region` the region already gives the name and, if it is
        repeated, the first row of the region counts. It can be the same column as `color` (e.g.
        the group); that of `value` writes the value of each bubble (with `region`, the aggregated
        one) with label_format.
    geography : the base map: "world" (default; the countries of the world, from Natural Earth),
        "us_states" (the 50 states and Washington, D.C.), any GeoJSON / TopoJSON (dict, file or a
        GeoDataFrame in lon/lat) or None (no base map, only the bubbles; it can't be combined with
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
        the rectangle of the bubbles, with a margin (e.g. points of a single country over the world
        map). It takes precedence over the extent of `continent`. None = it fits the base map
        (without a base map, the bubbles).
    projection : Vega projection. "auto" (default): "albersUsa" with geography="us_states" (Alaska
        and Hawaii in insets) and "equalEarth" with the others, centered on the map. "mercator" is
        that of web maps. With "albersUsa" the bubbles outside the 50 states (Puerto Rico, Guam...)
        are dropped: the projection can't place them.
    aggregate : with `region`, how several rows of the same region are combined: "sum" (default:
        bubbles are usually totals), "mean", "median", "min", "max" or "count" (number of rows with
        a value). By coordinates nothing is aggregated: each row is a bubble.
    width : "container" fits the container; an int sets the width in px. The map fits the width and
        height keeping its shape, centered.
    height : height in px.
    title : chart title (None = no title).
    region_title : title of the name in the tooltip (that of the region or of `label`). None = the
        name of the column.
    value_format : d3 format of the value in the tooltip (and in the labels, unless there is a
        label_format).
    color_format : d3 format of the (numeric) `color` column in the tooltip. None = value_format.
    tooltip_fields : extra columns in the tooltip. With `region`, the first row of each region.
    selection_name : name of the click selection: it picks the closest bubble (the others are
        dimmed; shift+click for several; a click far from the bubbles, on an empty space, or
        another click on the only chosen one clears it). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as event.selection[selection_name] ->
        with `region`, [{region: value}] with the value exactly as it is in the DataFrame; by
        coordinates, [{"index": value}] with the index of the row in `df` ("_gph_index" if `df` has
        an "index" column). None = no selection.
    color_scheme : color of the bubbles:
        "auto" (default): categorical if `color` is not numeric; if it is (or without `color`),
        diverging if the values fall on both sides of `color_midpoint` (changes with rises and
        falls) and sequential otherwise;
        "sequential": from light to dark, for a magnitude;
        "diverging": two colors that move apart from `color_midpoint`;
        "categorical": one color per value of `color`, also if they are numbers (e.g. a zone code);
        "single": a single color (the first of the theme's palette), without a color legend.
        Without `palette`, the colors come from the theme (in Streamlit, from config.toml).
    palette : custom colors instead of the theme's: a Vega scheme by name (categorical ones such as
        "tableau10", "set2", "dark2"; sequential ones such as "blues", "viridis", "plasma";
        diverging ones such as "redblue", "blueorange"; list at
        https://vega.github.io/vega/docs/schemes/) or a list of CSS colors: in a categorical one,
        one per group (in the order of the groups, cycling if there are more groups than colors);
        in a continuous one, from the lowest to the highest value (in a diverging one, the one at
        the center is that of color_midpoint). It looks the same in light and dark modes. None =
        the theme's palette. It doesn't apply with color_scheme="single".
        A dict {category: color} sets the color of each category, whatever their order (the missing
        ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the colors.
    color_midpoint : center of the diverging palette (the neutral color).
    color_domain : range of the numeric color scale as (start, end); None at one end leaves it
        automatic. Values outside the range take the color of the end.
    size_title : title of the size legend and of the value in the tooltip. None = the name of
        `value`; "" = no title.
    color_title : title of the color legend and of `color` in the tooltip. None = the name of the
        column.
    legend_format : d3 format of the legend numbers. None = automatic.
    show_legend : shows the legends (size and color).
    legend_highlight : with colors per group, clicking the legend highlights that group and dims
        the others (shift+click for several; double click clears).
    legend_position : "right" (default; vertical) or "bottom" (horizontal, below the map).
    size_range : minimum and maximum area of the bubbles in px²: 0 takes the minimum and the
        highest absolute value, the maximum (1600 ≈ 45 px in diameter).
    opacity : opacity of the bubbles (0-1): with overlapping bubbles, the ones below are still
        visible.
    land_color : CSS color of the base map. None = semi-transparent gray (readable on light and
        dark backgrounds).
    border_width : thickness of the white border between regions of the base map, in px (0 = no
        border).
    show_labels : writes above each bubble its `label` (or, without a label, its value with
        label_format; with `region`, the name of the region).
    label_format : d3 format of the value in the labels. None = value_format.
    max_labels : with show_labels, labels only the max_labels largest bubbles among those within
        the extent. None = all of them.

    simplify : removes from the borders of a custom base map the vertices that aren't visible,
        without opening gaps between neighboring regions. GeoJSON files of administrative
        boundaries have detail down to meters, which makes the map heavy. True (default): tolerance
        of half a pixel according to the extent, width and height; a number: tolerance in degrees
        (0.001 ≈ 100 m); False: the geometry as is. The package maps are already simplified.
    show_sphere : draws the sphere of the Earth below the map (the ocean, in a very soft gray, with
        its outline). Without an extent (`continent`, `extent`), the map fits the whole sphere.
        With geography="world" (without `continent`), the base map adds Antarctica, as in the
        globe. It doesn't apply with "albersUsa".
    show_graticule : draws the graticule of meridians and parallels (every 10°) below the base map.
        It doesn't apply with "albersUsa".
    center : (longitude, latitude) in degrees of the point at the center of the map: the projection
        is rotated to put it there (e.g. (-100, 40) looks at North America on a globe). The
        latitude only counts with "orthographic" and "azimuthalEqualArea"; in the other
        projections, only the longitude. None = the center of the extent (in the whole world, (0,
        0)). It doesn't apply with "albersUsa".
    rotation_sliders : adds two sliders below the map (longitude and latitude; only longitude in
        the projections that don't rotate in latitude) that rotate the map in the browser, starting
        at `center`. With projection="orthographic" it is a globe you rotate by hand. It doesn't
        apply with "albersUsa".

    With projection="orthographic" (a globe) only the side of the Earth facing the reader is
    visible: the bubbles on the hidden side are not drawn (with rotation_sliders, they appear when
    the globe is rotated; the labels of max_labels are chosen among all of them, so those on the
    hidden side aren't visible). The map fits the whole globe unless there is an extent. With
    geography="world" (without `continent`), the base map includes Antarctica, which is left out in
    flat maps.

    Dragging the globe with the mouse (as in the Vega examples) isn't possible: Vega-Lite doesn't
    let a parameter listen to the drag; hence the sliders.

    No zoom or pan: Vega-Lite doesn't support them in maps (the projection is not a scale); to get
    closer, use `continent` or `extent`. No axes or grid, so there is no x_title, y_title,
    axis_format, show_value_axis or show_grid.
    """
    color_kind = _color_kind(df, color, color_scheme)  # "N", "Q" or None (one color)
    _validate(df, value, lon, lat, region, color, label, geography, feature_key,
              topojson_object, continent, extent, projection, aggregate, color_scheme,
              color_domain, legend_position, size_range, opacity, border_width,
              max_labels, tooltip_fields)
    kind = _projection_type(projection, geography)
    _validate_globe(kind, show_sphere, show_graticule, center, rotation_sliders)
    _geo.check_simplify("bubble_map_chart", simplify)
    if color_scheme != "single":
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

    # label = value: the labels write the value of the bubble (the aggregated one, with `region`),
    # not the column as is
    value_label = label is not None and label == value
    if value_label:
        label = None
    # Columns that travel as they are: always the label (it can be that of color, lon...); the
    # tooltip extras, if they aren't already in it
    extras = [c for c in dict.fromkeys([label, *(tooltip_fields or [])])
              if c is not None and (c == label or c not in (region, value, color, lon, lat))]
    index_key = "_gph_index" if "index" in df.columns else "index"
    if region is not None:
        data = _by_region(df, region, value, color, color_kind, extras, aggregate,
                          regions,
                          _key_names(regions, df, region, feature_key, builtin, _NAME),
                          builtin, wanted)
    else:
        data = _by_point(df, value, lon, lat, color, color_kind, extras, index_key)

    if kind == "albersUsa":
        data = data[_in_albers_usa(data[_LON], data[_LAT])]
    frame = _resolve_frame(extent, continent, data, has_base=bool(base))
    box = frame or _geo.bounds(base) or _data_bounds(data)
    project = _projection(projection, geography if builtin else None, frame, box)
    view_center = _rotate(project, kind, center, rotation_sliders)
    globe = kind == "orthographic"
    if globe and not rotation_sliders:
        # Only the visible side: Vega places the points of the hidden side on top of the globe
        data = data[_facing(data[_LON], data[_LAT], view_center)]
    data = _finish(data, show_labels, max_labels, label, frame)
    has_data = not data.empty

    scheme = (
        "single" if color_kind is None
        else "categorical" if color_kind == "N"
        else _resolve_scheme(color_scheme, data[_COLOR], color_midpoint, color_domain,
                             None)
    )
    # A single legend (circles with their color) if the color repeats the size
    merged = (scheme != "single" and color is None and bool((data[_VALUE] >= 0).all()))
    legend_on = show_legend and has_data
    value_title = value if size_title is None else size_title
    color_name = (color or value) if color_title is None else color_title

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
            legend=_category_legend(legend_position, opacity) if legend_on else None,
            **({"scale": alt.Scale(**scale)} if scale else {}),
        )
        if legend_on and legend_highlight:
            legend = alt.selection_point(fields=[_COLOR], bind="legend")
    else:
        color_enc = alt.Color(
            field=_COLOR, type="quantitative", title=color_name if color else value_title,
            scale=_color_scale(scheme, color_midpoint, color_domain, palette,
                               reverse_palette, None),
            legend=(None if merged or not legend_on
                    else _color_legend(legend_position, legend_format)),
        )
    max_size = float(data[_SIZE].max()) if has_data else 0.0
    min_size = float(data[_SIZE].min()) if has_data else 0.0
    size_enc = alt.Size(
        field=_SIZE, type="quantitative", title=value_title,
        scale=alt.Scale(domain=[0, max_size if max_size > 0 else 1],
                        range=[float(s) for s in size_range]),
        legend=(_size_legend(legend_position, legend_format,
                             _size_legend_values(min_size, max_size), opacity,
                             colored=merged) if legend_on else None),
    )

    key = escape_field(region) if region is not None else index_key
    hover = hover_selection(_ROW)  # nearest: the bubble closest to the cursor
    # A click far from all the bubbles (more than the radius of the largest one) clears
    click = click_selection(selection_name, key, nearest=True,
                            radius=click_radius(size_range[1]))
    # Opacity: full unless the click or the legend leave the bubble out
    filters = [p for p in (click, legend) if p is not None]
    bubble_opacity = (
        alt.when(reduce(and_, filters)).then(alt.value(opacity))
        .otherwise(alt.value(min(_DIM, opacity)))
        if filters else alt.value(opacity)
    )
    tooltip = _tooltip(df, region, label, color, color_kind, value_title, color_name,
                       value_format, color_format, tooltip_fields, region_title,
                       skip=(region, value, color, lon, lat))
    clip = frame is not None
    # With sliders, the visible side is decided in the browser (it changes when rotating)
    facing = (_facing_expr(kind) if globe and rotation_sliders else None)

    layers = []
    # 0. Sphere (ocean and outline) and graticule, below the base map
    if show_sphere:
        layers.append(
            alt.Chart(alt.sphere()).mark_geoshape(
                fill=theme.NEUTRAL, fillOpacity=_SPHERE_OPACITY, stroke=theme.NEUTRAL,
                strokeWidth=_SPHERE_STROKE, strokeOpacity=_SPHERE_STROKE_OPACITY,
                clip=clip,
            )
        )
    if show_graticule:
        layers.append(
            alt.Chart(alt.graticule()).mark_geoshape(
                filled=False, stroke=theme.NEUTRAL, strokeWidth=_GRATICULE_WIDTH,
                strokeOpacity=_GRATICULE_OPACITY, clip=clip,
            )
        )
    # 1. Base map: gray, without a tooltip or selections
    if base:
        geometries = [r.geometry for r in base]
        if not builtin:
            geometries = _geo.simplify_geometries(
                geometries, _geo.simplify_tolerance(simplify, box, width, height))
        land = [{"type": "Feature", "geometry": g} for g in geometries]
        # The whole sphere: with it, the gap of Antarctica would show (it isn't a region: no data
        # or tooltip, only background land). Without a border: Natural Earth cuts it along the
        # antimeridian and the border would draw a line from the pole.
        background = (_geo.builtin_background(geography)
                      if builtin and continent is None and (globe or show_sphere)
                      else [])
        land += [{"type": "Feature", "properties": {_BACKGROUND: True}, "geometry": g}
                 for g in background]
        land_layer = alt.Chart(alt.NamedData(name=_geo.BASE_DATA)).mark_geoshape(
            fill=land_color or theme.NEUTRAL,
            fillOpacity=1 if land_color else _LAND_OPACITY,
            stroke=_BORDER, strokeWidth=border_width, clip=clip,
        )
        if background:
            land_layer = land_layer.encode(strokeWidth=(
                alt.when(f"datum.properties && datum.properties.{_BACKGROUND}")
                .then(alt.value(0)).otherwise(alt.value(border_width))))
        layers.append(land_layer)
    # 2. Bubbles, from largest to smallest (the small ones stay on top and can be pointed at)
    position = {"longitude": alt.Longitude(field=_LON, type="quantitative"),
                "latitude": alt.Latitude(field=_LAT, type="quantitative")}
    bubbles = (
        _facing_filter(alt.Chart(data), facing)
        .mark_circle(clip=clip, stroke=theme.NEUTRAL, strokeWidth=_BUBBLE_STROKE)
        .encode(**position, size=size_enc, color=color_enc, opacity=bubble_opacity,
                tooltip=tooltip)
        .properties(name=_geo.POINTS_VIEW)  # the extent names it (_geo.points_fit)
    )
    # The legend selection goes here, the first layer with color (the base map doesn't have it): on
    # another one, the legend wouldn't respond to clicks
    layers.append(add_params(bubbles, hover, click, legend))
    # The bubble under the cursor, redrawn on top with the thickest outline. In a filtered layer
    # and not with a conditional strokeWidth, which would re-encode all the bubbles (and the
    # voronoi of the hover) on each cursor movement
    layers.append(
        _facing_filter(alt.Chart(data), facing)
        .transform_filter({"param": hover.name, "empty": False})
        .mark_circle(clip=clip, stroke=theme.NEUTRAL, strokeWidth=_HOVER_STROKE)
        .encode(**position, size=size_enc, color=color_enc, opacity=bubble_opacity)
    )

    # 3. Labels above each bubble: the offset is its radius, which Vega reads from the size scale
    #    (area = π r²)
    if show_labels:
        if label is not None:
            text = alt.Text(field=escape_field(label), type="nominal")
        elif region is not None and not value_label:
            text = alt.Text(field=_REGION_NAME, type="nominal")
        else:
            text = alt.Text(field=_VALUE, type="quantitative",
                            format=label_format or value_format)
        layers.append(
            _facing_filter(alt.Chart(data), facing)
            .transform_filter(f"datum['{_SHOW_LABEL}']")
            .mark_text(
                fontSize=_LABEL_SIZE, baseline="bottom", color=theme.NEUTRAL, clip=clip,
                dy=alt.expr(f"-sqrt(scale('size', datum['{_SIZE}']) / PI) - {_LABEL_GAP}"),
            )
            .encode(**position, text=text, opacity=bubble_opacity, tooltip=tooltip)
        )

    if frame is None and (globe or show_sphere):
        project["fit"] = _SPHERE_FIT  # the whole globe (or world), fixed when rotating
    project.setdefault("fit", _geo.points_fit(has_base=bool(base)))
    chart = alt.layer(*layers).project(**project)
    if rotation_sliders:
        chart = chart.add_params(*_rotation_params(kind, view_center))
    if base:
        chart = chart.properties(datasets={_geo.BASE_DATA: land})
    # Fixed domains (color and size): the hover layer doesn't recompute them
    return finalize(static_domains(chart, copy=False), width=width, height=height,
                    title=title)


def _validate(
    df: pd.DataFrame,
    value: str,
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
    aggregate: str,
    color_scheme: str,
    color_domain: ColorDomain | None,
    legend_position: str,
    size_range: tuple[float, float],
    opacity: float,
    border_width: float,
    max_labels: int | None,
    tooltip_fields: list[str] | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    choices = (("projection", projection, _PROJECTIONS),
               ("aggregate", aggregate, _AGGREGATES),
               ("color_scheme", color_scheme, _COLOR_SCHEMES),
               ("legend_position", legend_position, _LEGEND_POSITIONS))
    for param, given, options in choices:
        if given not in options:
            raise ValueError(f"{_NAME}: {param} must be one of {list(options)}; "
                             f"got {given!r}.")
    position = [region] if region is not None else [lon, lat]
    if value in position:
        raise ValueError(f"{_NAME}: value must be a different column from "
                         f"{' and '.join(position)}; got {value!r}.")
    if region is None and not {lon, lat} <= set(df.columns):
        raise ValueError(f"{_NAME}: the DataFrame has no {lon!r} and {lat!r} columns; pass "
                         "lon= and lat= with the coordinates of each bubble, or region= "
                         "with the name or code of a region.")
    used = [value, *position, color, label, *(tooltip_fields or [])]
    missing = [c for c in dict.fromkeys(used) if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"{_NAME}: these columns are not in the DataFrame: {missing}.")
    if color is None and color_scheme == "categorical":
        raise ValueError(f"{_NAME}: color_scheme='categorical' needs a color column "
                         "(the group of each bubble).")
    if (color is not None and color_scheme in ("sequential", "diverging")
            and not _is_number(df[color])):
        raise ValueError(f"{_NAME}: color_scheme={color_scheme!r} needs a numeric color "
                         f"column; {color!r} is not numeric (use 'categorical' or 'auto' "
                         "for groups).")
    _validate_geo(_NAME, region, geography, feature_key, topojson_object, continent,
                  extent)
    if color_domain is not None and len(color_domain) != 2:
        raise ValueError(f"{_NAME}: color_domain must be (start, end); "
                         f"got {color_domain!r}.")
    if len(size_range) != 2 or not 0 <= size_range[0] <= size_range[1]:
        raise ValueError(f"{_NAME}: size_range must be (min, max) with 0 <= min <= max; "
                         f"got {size_range!r}.")
    if not 0 <= opacity <= 1:
        raise ValueError(f"{_NAME}: opacity must be between 0 and 1; got {opacity!r}.")
    if border_width < 0:
        raise ValueError(f"{_NAME}: border_width must be >= 0; got {border_width!r}.")
    if max_labels is not None and (not isinstance(max_labels, int) or max_labels < 0):
        raise ValueError(f"{_NAME}: max_labels must be an int >= 0; got {max_labels!r}.")


def _validate_geo(
    name: str,
    region: str | None,
    geography: Any,
    feature_key: str | None,
    topojson_object: str | None,
    continent: Any,
    extent: Any,
) -> None:
    """Errors of the base map and the extent, common to the point maps (`name`, the function that
    was called, starts the message)."""
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN
    if region is not None and geography is None:
        raise ValueError(f"{name}: region needs a geography to find the regions in.")
    if feature_key is not None and (builtin or region is None):
        raise ValueError(f"{name}: feature_key only applies with region and your own "
                         "geography.")
    if builtin and topojson_object is not None:
        raise ValueError(f"{name}: topojson_object only applies to a TopoJSON geography.")
    if continent is not None:
        if geography != "world":
            raise ValueError(f"{name}: continent only applies to geography='world'.")
        for c in ([continent] if isinstance(continent, str) else list(continent)):
            if c not in _CONTINENTS:
                raise ValueError(f"{name}: continent must be one of {list(_CONTINENTS)} "
                                 f"(or a list of them); got {c!r}.")
    if extent is not None and extent != "data":
        try:
            west, south, east, north = (float(v) for v in extent)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: extent must be 'data' or (west, south, east, "
                             f"north) in degrees; got {extent!r}.") from None
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError(f"{name}: extent must be (west, south, east, north) with "
                             "west < east (-180 to 180) and south < north (-90 to 90); "
                             f"got {extent!r}.")


def _is_number(values: pd.Series) -> bool:
    """Numeric column (booleans don't count)."""
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _color_kind(df: pd.DataFrame, color: str | None, scheme: str) -> str | None:
    """
    Type of the color scale: "N" (one color per group), "Q" (sequential or diverging) or None
    (color_scheme="single": a single color, without a scale).
    """
    if scheme == "single":
        return None
    if color is None or color not in df.columns:
        return "Q"  # the color repeats the value (the errors, in _validate)
    if scheme == "categorical" or (scheme == "auto" and not _is_number(df[color])):
        return "N"
    return "Q"


def _color_values(
    df: pd.DataFrame,
    color: str | None,
    kind: str | None,
    values: pd.Series,
) -> pd.Series:
    """
    What the color scale reads: the value (without `color`), the `color` column as a number or,
    with groups, its values (as text unless they are numbers or booleans, so a column of mixed
    types doesn't have two groups "1" and 1).
    """
    if color is None:
        return values
    if kind == "N":
        groups = df[color]
        if _is_number(groups) or pd.api.types.is_bool_dtype(groups):
            return groups
        return groups.where(groups.isna(), groups.astype(str))
    return pd.to_numeric(df[color], errors="coerce").astype(float)


def _color_order(column: pd.Series, drawn: pd.Series) -> list:
    """
    Order of the groups in the legend and in the palette: from lowest to highest if they are
    numbers; otherwise, that of appearance in `df` (rule 4). Only those that remain in the map.
    """
    present = list(pd.unique(drawn.dropna()))
    if _is_number(column):
        return sorted(present)
    first = {v: i for i, v in enumerate(pd.unique(_color_values(
        column.to_frame(), column.name, "N", column).dropna()))}
    return sorted(present, key=lambda v: first.get(v, len(first)))


def _by_point(
    df: pd.DataFrame,
    value: str,
    lon: str,
    lat: str,
    color: str | None,
    color_kind: str | None,
    extras: list[str],
    index_key: str,
) -> pd.DataFrame:
    """One bubble per row with valid coordinates and value (the index of `df` in `index_key`, for
    the click)."""
    data = df[list(dict.fromkeys([*extras, *([color] if color else [])]))].copy()
    index = df.index.to_series()
    if pd.api.types.is_datetime64_any_dtype(index):
        # As ISO text: Streamlit sends the data in Arrow and a datetime would reach the click as
        # milliseconds in the browser's time
        index = index.map(pd.Timestamp.isoformat).astype(object)
    data[index_key] = index.to_numpy()
    data[_LON] = pd.to_numeric(df[lon], errors="coerce").astype(float)
    data[_LAT] = pd.to_numeric(df[lat], errors="coerce").astype(float)
    data[_VALUE] = pd.to_numeric(df[value], errors="coerce").astype(float)
    data[_COLOR] = _color_values(df, color, color_kind, data[_VALUE])
    data = data.dropna(subset=[_LON, _LAT, _VALUE, _COLOR])
    inside = data[_LON].between(-180, 180) & data[_LAT].between(-90, 90)
    return data[inside]


def _by_region(
    df: pd.DataFrame,
    region: str,
    value: str,
    color: str | None,
    color_kind: str | None,
    extras: list[str],
    aggregate: Aggregate,
    regions: list[Region],
    key_names: list[str],
    builtin: bool,
    continents: set[str] | None,
) -> pd.DataFrame:
    """
    One bubble per region with data, at its label point (the center of its main part): `value`
    aggregated with `aggregate`, `color` with the mean (with groups, the first one), and from the
    other columns (`region` itself, extras) the first row. Warns about the regions of the DataFrame
    that are not in the map.
    """
    data = df[list(dict.fromkeys([region, *extras]))].copy()
    data[_VALUE] = pd.to_numeric(df[value], errors="coerce").astype(float)
    data[_COLOR] = _color_values(df, color, color_kind, data[_VALUE])
    data = data[data[region].notna()]

    data["_gph_region"] = _match_regions(data[region], regions, key_names, _NAME)
    data = data.dropna(subset=["_gph_region", _VALUE])
    data["_gph_region"] = data["_gph_region"].astype(int)
    if continents is not None:
        data = data[[regions[i].continent in continents for i in data["_gph_region"]]]

    grouped = data.groupby("_gph_region", sort=True)
    if aggregate == "count":
        out = grouped.size().astype(float).rename(_VALUE).to_frame()
    else:
        out = grouped[_VALUE].agg(aggregate).to_frame()
    if color is None:
        out[_COLOR] = out[_VALUE]
    elif color_kind == "N":
        out[_COLOR] = grouped[_COLOR].first()
    else:
        out[_COLOR] = grouped[_COLOR].mean()
    out = out.join(grouped[list(dict.fromkeys([region, *extras]))].first())
    out = out.dropna(subset=[_COLOR])
    names = [regions[i].name for i in out.index]
    # Custom map: the name in the DataFrame (the one the user knows)
    out[_REGION_NAME] = names if builtin else out[region].astype(str)
    out[_LON] = [regions[i].label[0] for i in out.index]
    out[_LAT] = [regions[i].label[1] for i in out.index]
    return out.reset_index(drop=True)


def _match_regions(
    keys: pd.Series,
    regions: list[Region],
    key_names: list[str],
    name: str,
) -> pd.Series:
    """
    Position in `regions` of the region of each row (by any of the keys `key_names`: name,
    codes...); NaN if it isn't in the map. Warns about the missing ones with a warning that starts
    with `name`.
    """
    index: dict[str, int] = {}
    for i, r in enumerate(regions):
        for key_name in key_names:
            k = r.keys.get(key_name)
            if k:
                index.setdefault(k, i)
    found = keys.map(_geo.normalize_key).map(index)
    unknown = keys[found.isna()]
    if not unknown.empty:
        names = list(dict.fromkeys(unknown.astype(str)))
        shown = ", ".join(repr(n) for n in names[:10])
        more = f" and {len(names) - 10} more" if len(names) > 10 else ""
        warnings.warn(f"{name}: {len(names)} regions are not in the map and were left "
                      f"out: {shown}{more}.", stacklevel=4)
    return found


# Insets of albersUsa (west, south, east, north): the 48 contiguous states, Alaska (with the
# Aleutians on the other side of the antimeridian) and Hawaii. Outside them the projection gives no
# position and Vega would draw the bubble at the corner of the map.
_ALBERS_USA_BOXES = ((-125.0, 24.0, -66.0, 50.0), (-180.0, 50.0, -129.0, 72.0),
                     (172.0, 50.0, 180.0, 56.0), (-161.0, 18.0, -154.0, 23.0))


def _validate_globe(
    kind: str,
    show_sphere: bool,
    show_graticule: bool,
    center: Any,
    rotation_sliders: bool,
) -> None:
    """Errors of the sphere, the graticule and the rotation."""
    if center is not None:
        try:
            lon, lat = (float(v) for v in center)
        except (TypeError, ValueError):
            raise ValueError(f"{_NAME}: center must be (lon, lat) in degrees; "
                             f"got {center!r}.") from None
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError(f"{_NAME}: center must be (lon, lat) with lon from -180 to "
                             f"180 and lat from -90 to 90; got {center!r}.")
    if kind == "albersUsa":
        used = [name for name, on in (("show_sphere", show_sphere),
                                      ("show_graticule", show_graticule),
                                      ("center", center is not None),
                                      ("rotation_sliders", rotation_sliders)) if on]
        if used:
            raise ValueError(f"{_NAME}: {', '.join(used)} do not apply to the "
                             "'albersUsa' projection (pass another projection=).")


def _rotate(
    project: dict,
    kind: str,
    center: tuple[float, float] | None,
    sliders: bool,
) -> tuple[float, float]:
    """
    Applies `center` and the sliders to the rotation of the projection (in `project`, the arguments
    of .project()) and returns the point at the center (lon, lat).
    """
    if kind == "albersUsa":
        return (0.0, 0.0)
    rotate = project.get("rotate", [0, 0, 0])
    lon, lat = (-float(rotate[0]), -float(rotate[1])) if center is None else center
    if kind not in _LAT_ROTATION:
        lat = 0.0
    lon, lat = round(float(lon), 4) + 0.0, round(float(lat), 4) + 0.0  # without -0.0
    if sliders:
        lat_expr = f"-{_LAT_PARAM}" if kind in _LAT_ROTATION else "0"
        project["rotate"] = {"expr": f"[-{_LON_PARAM}, {lat_expr}, 0]"}
    elif center is not None:
        project["rotate"] = [-lon + 0.0, -lat + 0.0, 0]
    return (lon, lat)


def _rotation_params(kind: str, view_center: tuple[float, float]) -> list[alt.Parameter]:
    """Longitude slider (and latitude, if the projection rotates in it)."""
    params = [alt.param(name=_LON_PARAM, value=view_center[0],
                        bind=alt.binding_range(min=-180, max=180, step=1,
                                               name="Longitude "))]
    if kind in _LAT_ROTATION:
        params.append(alt.param(name=_LAT_PARAM, value=view_center[1],
                                bind=alt.binding_range(min=-90, max=90, step=1,
                                                       name="Latitude ")))
    return params


def _facing(lon: pd.Series, lat: pd.Series, view_center: tuple[float, float]) -> pd.Series:
    """True for the points on the side of the globe facing the reader (less than 90° from the
    center of the view)."""
    lon0, lat0 = np.radians(view_center[0]), np.radians(view_center[1])
    phi, lam = np.radians(lat), np.radians(lon)
    cos_dist = (np.sin(phi) * np.sin(lat0)
                + np.cos(phi) * np.cos(lat0) * np.cos(lam - lon0))
    return cos_dist > 0


def _facing_expr(kind: str) -> str:
    """_facing as a Vega expression, with the center given by the sliders."""
    rad = "PI / 180"
    lat0 = f"{_LAT_PARAM} * {rad}" if kind in _LAT_ROTATION else "0"
    phi = f"datum['{_LAT}'] * {rad}"
    return (f"sin({phi}) * sin({lat0}) + cos({phi}) * cos({lat0}) * "
            f"cos((datum['{_LON}'] - {_LON_PARAM}) * {rad}) > 0")


def _facing_filter(chart: alt.Chart, facing: str | None) -> alt.Chart:
    """The layer with only the bubbles of the visible side (without `facing`, all of them)."""
    return chart if facing is None else chart.transform_filter(facing)


def _projection_type(projection: str, geography: Any) -> str:
    """Final projection type ("auto" resolved as in choropleth_chart)."""
    if projection != "auto":
        return projection
    return "albersUsa" if geography == "us_states" else "equalEarth"


def _in_albers_usa(lon: pd.Series, lat: pd.Series) -> pd.Series:
    """True for the points albersUsa can place (within one of its insets)."""
    inside = pd.Series(False, index=lon.index)
    for west, south, east, north in _ALBERS_USA_BOXES:
        inside |= lon.between(west, east) & lat.between(south, north)
    return inside


def _resolve_frame(
    extent: Any,
    continent: Any,
    data: pd.DataFrame,
    has_base: bool,
) -> Extent | None:
    """
    Extent of the map: `extent`, the rectangle of the bubbles (extent="data", or without a base
    map) or that of `continent`. None = Vega fits the map to what it draws.
    """
    if extent == "data" or (extent is None and continent is None and not has_base):
        box = _data_bounds(data)
        if box is None:
            return None
        west, south, east, north = box
        pad_x = pad_y = max(max(east - west, north - south) * _DATA_MARGIN,
                            _DATA_MARGIN_MIN)
        return (max(west - pad_x, -180.0), max(south - pad_y, -90.0),
                min(east + pad_x, 180.0), min(north + pad_y, 90.0))
    return _frame(extent, continent)


def _data_bounds(data: pd.DataFrame) -> Extent | None:
    """(west, south, east, north) of the bubbles; None if there are none."""
    if data.empty:
        return None
    return (float(data[_LON].min()), float(data[_LAT].min()),
            float(data[_LON].max()), float(data[_LAT].max()))


def _finish(
    data: pd.DataFrame,
    show_labels: bool,
    max_labels: int | None,
    label: str | None,
    frame: Extent | None,
) -> pd.DataFrame:
    """
    Common columns: size (|value|), order from largest to smallest (the large ones are drawn first,
    below), identifier of each bubble and which bubbles have a label (the max_labels largest ones
    within the extent).
    """
    data = data.copy()
    data[_SIZE] = data[_VALUE].abs()
    data = data.sort_values(_SIZE, ascending=False, kind="stable").reset_index(drop=True)
    data[_ROW] = np.arange(len(data))
    if show_labels:
        inside = pd.Series([_in_frame((x, y), frame)
                            for x, y in zip(data[_LON], data[_LAT])],
                           index=data.index, dtype=bool)
        size = data[_SIZE].where(inside)
        show = size.notna() & top_n_mask(size, max_labels)
        if label is not None:
            show &= data[label].notna()
        data[_SHOW_LABEL] = show
    return theme.with_theme_color(data)  # the color of color_scheme="single"


def _tooltip(
    df: pd.DataFrame,
    region: str | None,
    label: str | None,
    color: str | None,
    color_kind: str | None,
    value_title: str,
    color_title: str,
    value_format: str,
    color_format: str | None,
    tooltip_fields: list[str] | None,
    region_title: str | None,
    skip: tuple,
) -> list[alt.Tooltip]:
    """Name (region or label; without either, the coordinates), value, color and extras (without
    the columns in `skip`, which are already in it)."""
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
    base.append(alt.Tooltip(field=_VALUE, type="quantitative",
                            title=value_title or "Value", format=value_format))
    if color is not None and color_kind == "N":
        base.append(alt.Tooltip(field=_COLOR, type="nominal", title=color_title or "Group"))
    elif color is not None:
        base.append(alt.Tooltip(field=_COLOR, type="quantitative",
                                title=color_title or "Color",
                                format=color_format or value_format))
    # The label already goes first by coordinates; with a region it doesn't appear unless requested
    fields = [f for f in dict.fromkeys(tooltip_fields or [])
              if f not in skip
              and (f != label or region is not None)]
    return build_tooltip(base, _typed_fields(df, fields))


def _size_legend(
    position: LegendPosition,
    number_format: str | None,
    values: list[float],
    opacity: float,
    colored: bool,
) -> alt.Legend:
    """
    Size legend: a few circles with round values. With `colored`, each circle has the color that
    the color scale gives to its value (a single legend for size and color); otherwise, gray.
    """
    # Vega evaluates the expression in each legend entry (datum.value = its value)
    fill = alt.expr("scale('color', datum.value)") if colored else theme.NEUTRAL
    kwargs: dict = {
        "orient": position,
        "direction": "vertical" if position == "right" else "horizontal",
        "symbolType": "circle", "symbolStrokeColor": theme.NEUTRAL,
        "symbolStrokeWidth": _BUBBLE_STROKE, "symbolFillColor": fill,
        "symbolOpacity": opacity,
    }
    if values:
        kwargs["values"] = values
    if number_format:
        kwargs["format"] = number_format
    return alt.Legend(**kwargs)


def _size_legend_values(low: float, high: float) -> list[float]:
    """
    Round values for the size legend, from lowest to highest and within the data (from `low` to
    `high`, the smallest and largest size): outside that range the legend would show circles that
    don't exist and, with a single legend, colors from outside the scale. Empty without data.

    By default, the highest value rounded down to one significant figure, its third and its tenth
    (up to 1,370: 100, 300 and 1,000). If the data doesn't go that low (from 2.5 to 6.4), multiples
    of a round step (1, 2, 2.5, 5 times a power of 10) between the two, three at most (4 and 6).
    """
    if not high > 0:
        return []

    def one_digit(x: float) -> float:
        power = 10 ** np.floor(np.log10(x))
        return float(round(np.floor(x / power + 1e-9) * power, 10))

    top = one_digit(high)
    values = [v for v in sorted({one_digit(top / 10), one_digit(top / 3), top})
              if v >= low - 1e-9]
    if len(values) >= 2 or high <= low:
        return values or [top]
    base = 10 ** np.floor(np.log10(high - low))
    for factor in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10):
        step = float(factor * base)
        first = int(np.ceil(low / step - 1e-9))
        last = int(np.floor(high / step + 1e-9))
        if last - first + 1 <= 3:
            break
    ticks = [round(i * step, 10) for i in range(first, last + 1) if i > 0]
    return ticks if len(ticks) >= 2 else [top]


def _category_legend(position: LegendPosition, opacity: float) -> alt.Legend:
    """Group legend: one circle per group, like the bubbles."""
    return alt.Legend(
        orient=position, direction="vertical" if position == "right" else "horizontal",
        symbolType="circle", symbolOpacity=opacity, symbolStrokeColor=theme.NEUTRAL,
        symbolStrokeWidth=_BUBBLE_STROKE,
    )


def _color_legend(position: LegendPosition, number_format: str | None) -> alt.Legend:
    """Color legend (gradient), in the same position as the size one."""
    kwargs: dict = {"orient": position,
                    "direction": "vertical" if position == "right" else "horizontal"}
    if position == "bottom":
        kwargs.update(_SPACED_LABELS)
    if number_format:
        kwargs["format"] = number_format
    return alt.Legend(**kwargs)
