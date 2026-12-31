"""
Surface map: a value measured at scattered points (housing prices, rain, temperature, pollution...)
interpolated over the whole territory and drawn as color bands (isobands), like a heatmap over the
map. It answers how a magnitude changes in space between the points where it was measured.

The interpolation is IDW (Inverse Distance Weighting, the one in QGIS): the value of each cell of a
grid is the mean of the points weighted by 1 / distance^power. The grid is converted into polygons,
one per color class, which are clipped to the outline of `geography` (the districts, the
country...). Vega-Lite receives the finished polygons: a few dozen shapes instead of thousands of
cells, so the chart is light and the hover smooth.

All the preparation is done in Python (rule 2 of the contract) and needs the optional dependency
`[geo]` (`pip install "grapharium[geo]"`), imported inside the function:

- contourpy: the isobands of the grid (matplotlib's contour engine, in C++);
- shapely: clips the bands to the outline and simplifies them without opening gaps;
- scipy: only with `neighbors` (IDW with the k closest points, with a KD-tree).

Layers, from bottom to top: bands (color, tooltip with their interval, hover, which marks the band
with an outline, and click), borders of the regions of `geography` (tooltip with their name),
measured points (show_points; tooltip with their value) and names of the regions (show_labels).
"""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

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
    hover_selection,
    with_renderer,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.labels import top_n_mask
from grapharium.core.legend import LEGEND_POSITIONS, LegendPosition
from grapharium.core.theme import palette_scale
from grapharium.map import _geo
from grapharium.map._geo import Region
from grapharium.map.bubble_map import _validate_geo
from grapharium.map.choropleth import (
    _COLOR_SCHEMES,
    _PROJECTIONS,
    _RESERVED,
    ColorDomain,
    Extent,
    Geography,
    MapColorScheme,
    Projection,
    _classes,
    _color_scale,
    _legend,
    _projection,
    _resolve_scheme,
    _typed_fields,
)

_NAME = "surface_map_chart"
_DIM = 0.3  # opacity of the bands not selected with a click
_HOVER_STROKE = 2  # outline of the band under the cursor
_BORDER_OPACITY = 0.8  # borders of the regions of `geography`
_POINT_SIZE = 14  # area (px²) of the measured points
_LABEL_SIZE = 11
_DATA_MARGIN = 0.05  # margin around the points (without a custom map), as a share of the side
_DATA_MARGIN_MIN = 0.01  # in degrees
_MAX_CELLS = 4_000_000  # cells x points per block of the dense IDW (bounded memory)
_RESOLUTION_RANGE = (10, 2000)

# Internal columns (prefixed so they don't clash with the user's)
_BAND = "_gph_band"  # index of the band = of its color class (read by the scale)
_RANGE = "_gph_range"  # text of the interval of the band ("200 – 275")
_REGION = "_gph_region"  # name of the region (borders and labels)
_VALUE = "_gph_value"
_LON, _LAT = "_gph_lon", "_gph_lat"
# Data of each layer (in the `datasets` of the spec)
_DATA_BANDS = "gph_surface_bands"
_DATA_BORDERS = "gph_surface_borders"
_DATA_POINTS = "gph_surface_points"
_DATA_LABELS = "gph_surface_labels"
# Visible fields of the click selection: the limits of the chosen band
FROM, TO = "from", "to"


def surface_map_chart(
    df: pd.DataFrame,
    lon: str = "lon",
    lat: str = "lat",
    value: str = "value",
    *,
    geography: Geography | None = None,
    topojson_object: str | None = None,
    extent: Extent | Literal["data"] | None = None,
    clip: bool = True,
    projection: Projection = "auto",
    power: float = 2,
    neighbors: int | None = None,
    resolution: int = 200,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    color_scheme: MapColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_domain: ColorDomain | None = None,
    color_bins: int = 8,
    color_breaks: list[float] | None = None,
    color_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    show_borders: bool = True,
    border_width: float = 0.8,
    show_points: bool = False,
    show_labels: bool = False,
    label: str | None = None,
    max_labels: int | None = None,
    simplify: bool | float = True,
) -> alt.LayerChart:
    """
    Surface map: the value of `value`, measured at the points (`lon`, `lat`), interpolated over the
    territory with IDW and drawn as color bands, one per class (color_bins or color_breaks).
    Hovering over a band marks it with an outline and the tooltip gives its interval.

    Sample data (one row per measured point)::

        | lon    | lat   | price  |
        | -89.22 | 13.69 | 185000 |
        | -89.19 | 13.70 | 240000 |
        | -89.28 | 13.67 | 610000 |

    It needs the optional dependency `[geo]`: pip install "grapharium[geo]"
    (contourpy and shapely; scipy only with `neighbors`).

    Parameters
    ----------
    df : DataFrame with one row per point. It is not modified. Rows without coordinates or without
        a value are dropped; repeated points (same coordinates) are averaged.
    lon : column with the longitude of each point, in degrees (-180 to 180).
    lat : column with the latitude of each point, in degrees (-90 to 90).
    value : numeric column to interpolate (text that is not a number counts as empty).
    geography : the outline of the surface and the borders drawn above it:
        None (default): no map; the surface is the rectangle of the points.
        "world" or "us_states": the countries of the world or the US states of the package; the
        extent is that of the points (or `extent`).
        A custom map: GeoJSON (a FeatureCollection dict, a list of Features), TopoJSON (a dict with
        "type": "Topology"), the path of a .json / .geojson / .topojson file or an object with
        __geo_interface__, such as a geopandas GeoDataFrame (in EPSG:4326, lon/lat). The districts
        of a city, the provinces of a country... The extent is that of the whole map.
    topojson_object : with a TopoJSON, the object to draw. None = the first one.
    extent : extent as (west, south, east, north), in degrees; the surface is computed within it
        and anything outside is clipped. "data" = the rectangle of the points, with a margin. None
        = that of the custom map or, if there is none, that of the points.
    clip : clips the surface to the outline of `geography` (the union of its regions): nothing is
        painted outside it (the sea, another country). False = the surface covers the whole extent
        and the borders go above. Without geography it has no effect.
    projection : Vega projection. "auto" (default): "albersUsa" with geography="us_states" and
        "equalEarth" with the others, centered on the map. At city scale they all look almost the
        same; "mercator" is that of web maps.
    power : exponent of the distance in IDW (QGIS's "distance coefficient"). 2 (default) gives a
        smooth surface; high values (4-6) make each point rule over its surroundings (patches
        around each point, sharp transitions between them); close to 1, everything tends to the
        mean.
    neighbors : uses only the `neighbors` points closest to each cell (with a scipy KD-tree): much
        faster with thousands of points, and the surface responds to local values. None (default) =
        all the points, the classic IDW.
    resolution : cells of the grid along the longest side of the extent (the other side, in
        proportion). More cells = finer bands, in exchange for more computation and more vertices.
        200 (default) is enough for a screen; between 10 and 2000.
    width : "container" fits the container; an int sets the width in px. The map fits the width and
        height keeping its shape, centered.
    height : height in px.
    title : chart title (None = no title).
    value_format : d3 format of the values: the limits of the bands in the tooltip and the value of
        the points.
    tooltip_fields : extra columns in the tooltip of the points (show_points).
    selection_name : name of the click selection: it picks a band (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as event.selection[selection_name] ->
        [{"from": start, "to": end}], the limits of the class of the band. None = no selection.
    color_scheme : "auto" (default): diverging if the classes fall on both sides of
        `color_midpoint`, sequential otherwise; "sequential"; "diverging". Without `palette`, the
        colors come from the theme (in Streamlit, from config.toml).
    palette : custom colors instead of the theme's: a Vega scheme by name ("viridis", "spectral",
        "redyellowblue"...; list at https://vega.github.io/vega/docs/schemes/) or a list of CSS
        colors from the lowest to the highest value. It looks the same in light and dark modes.
        None = the theme's.
    reverse_palette : reverses the order of the colors.
    color_midpoint : center of the diverging palette (the neutral color).
    color_domain : range split into classes as (start, end); None at one end leaves it automatic.
        None = from the lowest to the highest value of the points.
    color_bins : approximate number of classes of equal width, with round limits (0-10, 10-20...).
        8 by default.
    color_breaks : classes with custom limits, from lowest to highest: [0, 100, 250, 500] gives 3
        classes. It takes precedence over color_bins. Values below the first one fall in the first
        class and those above the last one, in the last.
    color_title : title of the legend and of the interval in the tooltip. None = the name of
        `value`; "" = no title.
    legend_format : d3 format of the class limits in the legend. None = automatic (the decimals
        needed by the limits or value_format).
    show_legend : shows the legend (one box per class).
    legend_position : "right" (default) or "left" (vertical, high classes at the top), or
        "bottom" or "top" (horizontal).
    show_borders : draws the borders of the regions of `geography` on top.
    border_width : thickness of those borders, in px.
    show_points : draws the measured points (with their value in the tooltip), to see where the
        surface comes from.
    show_labels : writes the name of each region of `geography` at its center (light or dark
        according to the band below). Only the regions with surface below them.
    label : property of the regions with the text of the label. None = their name (the "name"
        property or a similar one) or their id.
    max_labels : with show_labels, only the max_labels largest regions (by area). None = all of
        them.
    simplify : removes from the regions of `geography` (the borders and the clipping outline) the
        vertices that aren't visible, without opening gaps between neighbors. GeoJSON files of
        administrative boundaries have detail down to meters, and clipping to a detailed outline is
        the slowest part of the computation. True (default): tolerance of half a pixel according to
        the extent, width and height; a number: tolerance in degrees (0.001 ≈ 100 m); False: the
        geometry as is.

    No zoom or pan: Vega-Lite doesn't support them in maps; to get closer, use `extent`. No axes or
    grid, so there is no x_title, y_title, axis_format, show_value_axis or show_grid.
    """
    _validate(df, lon, lat, value, geography, topojson_object, extent, projection,
              power, neighbors, resolution, color_scheme, color_domain, color_bins,
              color_breaks, legend_position, border_width, max_labels, label,
              tooltip_fields)
    _geo.check_simplify(_NAME, simplify)
    palette_scale(palette, diverging=False)  # validates the palette before computing
    shapely, contourpy = _imports()

    points = _points(df, lon, lat, value, tooltip_fields)
    builtin = isinstance(geography, str) and geography in _geo.BUILTIN
    regions: list[Region] = []
    if geography is not None:
        regions = (_geo.builtin_regions(geography) if builtin
                   else _geo.custom_regions(geography, topojson_object))
    box = _box(extent, points, regions if not builtin else [])
    if box is not None and regions:
        regions = [r for r in regions if _touches(r, box)]

    classes = _classes(points[_VALUE] if not points.empty
                       else pd.Series([0.0, 1.0]),
                       None if color_breaks is not None else color_bins, color_breaks,
                       color_domain, legend_format, value_format)
    tolerance = _geo.simplify_tolerance(simplify, box, width, height)
    borders = ([r.geometry for r in regions] if tolerance <= 0
               else _geo.simplify_geometries([r.geometry for r in regions], tolerance))

    bands: list = []
    if box is not None and not points.empty:
        area = _area(shapely, box, borders if (clip and regions) else None)
        grid_x, grid_y, z = _grid(points, box, resolution, power, neighbors)
        bands = _bands(shapely, contourpy, grid_x, grid_y, z, classes.edges, area)

    scheme = _resolve_scheme(color_scheme, points[_VALUE], color_midpoint, color_domain,
                             classes)
    value_title = value if color_title is None else color_title
    color_enc = alt.Color(
        field=_BAND, type="quantitative", title=value_title,
        scale=_color_scale(scheme, color_midpoint, color_domain, palette,
                           reverse_palette, classes),
        legend=_legend(show_legend and not points.empty, legend_position, legend_format,
                       classes),
    )
    range_title = value_title or "Value"

    # 1. Bands: color, tooltip with their interval, hover and click
    hover = hover_selection(_BAND, nearest=False)
    click = click_selection(selection_name, [FROM, TO])
    opacity = (alt.when(click).then(alt.value(1)).otherwise(alt.value(_DIM))
               if click is not None else alt.value(1))
    hovered = alt.when(hover)
    band_layer = (
        alt.Chart(alt.NamedData(_DATA_BANDS))
        .mark_geoshape(clip=True, strokeJoin="round")
        .encode(
            color=color_enc, opacity=opacity,
            tooltip=[alt.Tooltip(field=_RANGE, type="nominal", title=range_title)],
            # Outline on the mark itself, above its neighbors (order = zindex): a separate layer
            # would take the pointer (see choropleth_chart)
            stroke=hovered.then(alt.value(theme.NEUTRAL)).otherwise(alt.value(None)),
            strokeWidth=hovered.then(alt.value(_HOVER_STROKE)).otherwise(alt.value(0)),
            order=hovered.then(alt.value(1)).otherwise(alt.value(0)),
        )
    )
    layers = [add_params(band_layer, hover, click)]
    datasets = {_DATA_BANDS: _band_records(bands, classes)}

    # 2. Borders of the regions: without a fill, so the pointer only touches them on the line and
    #    the bands below keep their tooltip. filled=False isn't enough: Vega-Lite sets fill
    #    "transparent", which Vega counts when looking for what is under the cursor (the border
    #    would take the hover of the whole region); fill null doesn't count.
    if show_borders and regions:
        datasets[_DATA_BORDERS] = [{"type": "Feature", "geometry": g, _REGION: r.name}
                                   for r, g in zip(regions, borders)]
        layers.append(
            alt.Chart(alt.NamedData(_DATA_BORDERS))
            .mark_geoshape(filled=False, clip=True, stroke=theme.NEUTRAL,
                           strokeWidth=border_width, strokeOpacity=_BORDER_OPACITY)
            .encode(fill=alt.value(None),
                    tooltip=[alt.Tooltip(field=_REGION, type="nominal", title="Region")])
        )

    # 3. Measured points
    if show_points and not points.empty:
        extra = _typed_fields(df, [f for f in (tooltip_fields or [])
                                   if f not in (lon, lat, value)])
        datasets[_DATA_POINTS] = _point_records(points, tooltip_fields, lon, lat, value)
        tooltip = build_tooltip(
            [alt.Tooltip(field=_VALUE, type="quantitative", title=range_title,
                         format=value_format)],
            extra,
        )
        layers.append(
            alt.Chart(alt.NamedData(_DATA_POINTS))
            .mark_circle(size=_POINT_SIZE, fill=theme.HALO, fillOpacity=1,
                         stroke=theme.NEUTRAL, strokeWidth=0.8, clip=True)
            .encode(longitude=alt.Longitude(field=_LON, type="quantitative"),
                    latitude=alt.Latitude(field=_LAT, type="quantitative"),
                    tooltip=tooltip)
        )

    # 4. Names of the regions: light or dark according to the color of the band below (Vega reads
    #    it from the scale; in Streamlit the palette changes with the theme)
    if show_labels and regions and bands:
        datasets[_DATA_LABELS] = _label_records(shapely, regions, bands, label,
                                                max_labels)
        on_light = (f"luminance(scale('color', datum['{_BAND}'])) > "
                    f"{theme.DARK_TEXT_LUMINANCE}")
        layers.append(
            alt.Chart(alt.NamedData(_DATA_LABELS))
            .mark_text(fontSize=_LABEL_SIZE, clip=True)
            .encode(
                longitude=alt.Longitude(field=_LON, type="quantitative"),
                latitude=alt.Latitude(field=_LAT, type="quantitative"),
                text=alt.Text(field=_REGION, type="nominal"),
                color=alt.when(on_light).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
                .otherwise(alt.value(theme.TEXT_ON_DARK_FILL)),
                tooltip=[alt.Tooltip(field=_REGION, type="nominal", title="Region")],
            )
        )

    chart = alt.layer(*layers)
    if box is not None:
        chart = chart.project(**_projection(projection, geography if builtin else None,
                                            box, box))
    else:
        chart = chart.project(type="equalEarth" if projection == "auto" else projection)
    # Canvas and not SVG, like choropleth_chart: the `order` of the hover moves the band to the end
    # of the DOM in SVG and the tooltip would stay stuck when leaving the map
    chart = with_renderer(chart, "canvas")
    chart = finalize(chart, width=width, height=height, title=title)
    # The data, by name and at the end: each .project() / .properties() copies the whole chart, and
    # with the geometries inside that was a third of the time
    chart.datasets = datasets
    return chart


# ---------- validation ----------

def _validate(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    value: str,
    geography: Any,
    topojson_object: str | None,
    extent: Any,
    projection: str,
    power: float,
    neighbors: int | None,
    resolution: int,
    color_scheme: str,
    color_domain: ColorDomain | None,
    color_bins: int,
    color_breaks: list[float] | None,
    legend_position: str,
    border_width: float,
    max_labels: int | None,
    label: str | None,
    tooltip_fields: list[str] | None,
) -> None:
    """Parameter errors with a clear message (before computing anything)."""
    if len({lon, lat, value}) < 3:
        raise ValueError(f"{_NAME}: lon, lat and value must be different columns; "
                         f"got {lon!r}, {lat!r}, {value!r}.")
    missing = [c for c in (lon, lat, value, *(tooltip_fields or [])) if c not in df]
    if missing:
        raise ValueError(f"{_NAME}: columns not in the DataFrame: {missing}.")
    for col in tooltip_fields or []:
        if col in _RESERVED:
            raise ValueError(f"{_NAME}: the column name {col!r} is reserved by "
                             "GeoJSON; rename it in the DataFrame.")
    choices = (("projection", projection, _PROJECTIONS),
               ("color_scheme", color_scheme, _COLOR_SCHEMES),
               ("legend_position", legend_position, LEGEND_POSITIONS))
    for param, given, options in choices:
        if given not in options:
            raise ValueError(f"{_NAME}: {param} must be one of {list(options)}; "
                             f"got {given!r}.")
    _validate_geo(_NAME, None, geography, None, topojson_object, None, extent)
    if geography is None and (label is not None or topojson_object is not None):
        raise ValueError(f"{_NAME}: label and topojson_object need a geography.")
    if not isinstance(power, (int, float)) or isinstance(power, bool) or not power > 0:
        raise ValueError(f"{_NAME}: power must be a number > 0; got {power!r}.")
    if neighbors is not None and (not isinstance(neighbors, int)
                                  or isinstance(neighbors, bool) or neighbors < 1):
        raise ValueError(f"{_NAME}: neighbors must be None or an int >= 1; "
                         f"got {neighbors!r}.")
    low, high = _RESOLUTION_RANGE
    if (not isinstance(resolution, int) or isinstance(resolution, bool)
            or not low <= resolution <= high):
        raise ValueError(f"{_NAME}: resolution must be an int from {low} to {high}; "
                         f"got {resolution!r}.")
    if color_domain is not None and len(color_domain) != 2:
        raise ValueError(f"{_NAME}: color_domain must be (start, end); "
                         f"got {color_domain!r}.")
    if not isinstance(color_bins, int) or isinstance(color_bins, bool) or color_bins < 1:
        raise ValueError(f"{_NAME}: color_bins must be a positive int; "
                         f"got {color_bins!r}.")
    if color_breaks is not None:
        breaks = list(color_breaks)
        if len(breaks) < 2 or any(b <= a for a, b in zip(breaks, breaks[1:])):
            raise ValueError(f"{_NAME}: color_breaks must be at least 2 numbers from "
                             f"low to high, without repeats; got {color_breaks!r}.")
    if border_width < 0:
        raise ValueError(f"{_NAME}: border_width must be >= 0; got {border_width!r}.")
    if max_labels is not None and (not isinstance(max_labels, int) or max_labels < 0):
        raise ValueError(f"{_NAME}: max_labels must be an int >= 0; "
                         f"got {max_labels!r}.")


def _imports() -> tuple[Any, Any]:
    """shapely and contourpy (optional dependency [geo]), with an error that says what to
    install."""
    try:
        import contourpy
        import shapely
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{_NAME} needs contourpy and shapely: "
            "pip install \"grapharium[geo]\"") from error
    return shapely, contourpy


# ---------- points and extent ----------

def _points(
    df: pd.DataFrame,
    lon: str,
    lat: str,
    value: str,
    tooltip_fields: list[str] | None,
) -> pd.DataFrame:
    """
    The valid points: numeric coordinates and value within range; repeated ones (same coordinates)
    in one row, with the mean of the value and the first of the extra columns.
    """
    extra = [c for c in dict.fromkeys(tooltip_fields or []) if c not in (lon, lat, value)]
    data = pd.DataFrame({
        _LON: pd.to_numeric(df[lon], errors="coerce").astype(float),
        _LAT: pd.to_numeric(df[lat], errors="coerce").astype(float),
        _VALUE: pd.to_numeric(df[value], errors="coerce").astype(float),
    })
    for c in extra:
        data[c] = df[c]
    data = data.dropna(subset=[_LON, _LAT, _VALUE])
    data = data[data[_LON].between(-180, 180) & data[_LAT].between(-90, 90)
                & np.isfinite(data[_VALUE])]
    if data.empty:
        return data.reset_index(drop=True)
    grouped = data.groupby([_LON, _LAT], sort=False, as_index=False)
    out = grouped[_VALUE].mean()
    if extra:
        out = out.merge(grouped[extra].first(), on=[_LON, _LAT])
    return out


def _box(
    extent: Any,
    points: pd.DataFrame,
    regions: list[Region],
) -> Extent | None:
    """
    Extent (west, south, east, north) in which the surface is computed: `extent`, that of the
    custom map or that of the points with a margin. None = there is nothing to draw.
    """
    if extent is not None and extent != "data":
        return tuple(float(v) for v in extent)
    if extent is None and regions:
        return _geo.bounds(regions)
    if points.empty:
        return _geo.bounds(regions) if regions else None
    west, south = float(points[_LON].min()), float(points[_LAT].min())
    east, north = float(points[_LON].max()), float(points[_LAT].max())
    pad = max(max(east - west, north - south) * _DATA_MARGIN, _DATA_MARGIN_MIN)
    return (max(west - pad, -180.0), max(south - pad, -90.0),
            min(east + pad, 180.0), min(north + pad, 90.0))


def _touches(region: Region, box: Extent) -> bool:
    """The region falls, at least in part, within the extent (by its rectangle)."""
    bounds = _geo.bounds([region])
    if bounds is None:
        return False
    west, south, east, north = box
    return not (bounds[2] < west or bounds[0] > east or bounds[3] < south
                or bounds[1] > north)


# ---------- interpolation ----------

def _grid(
    points: pd.DataFrame,
    box: Extent,
    resolution: int,
    power: float,
    neighbors: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    IDW grid over the extent: (longitudes, latitudes, values ny x nx). Distances are measured on a
    local plane (the longitude by the cosine of the mean latitude), which at city or country scale
    matches the real distance.
    """
    west, south, east, north = box
    shrink = math.cos(math.radians(min(abs(south + north) / 2, 85)))
    span_x, span_y = (east - west) * shrink, north - south
    longest = max(span_x, span_y)
    nx = max(2, round(resolution * span_x / longest) + 1)
    ny = max(2, round(resolution * span_y / longest) + 1)
    grid_x = np.linspace(west, east, nx)
    grid_y = np.linspace(south, north, ny)

    px = points[_LON].to_numpy() * shrink
    py = points[_LAT].to_numpy()
    pv = points[_VALUE].to_numpy()
    cx, cy = np.meshgrid(grid_x * shrink, grid_y)
    cells = np.column_stack([cx.ravel(), cy.ravel()])
    z = _idw(np.column_stack([px, py]), pv, cells, power, neighbors)
    return grid_x, grid_y, z.reshape(ny, nx)


def _idw(
    known: np.ndarray,
    values: np.ndarray,
    cells: np.ndarray,
    power: float,
    neighbors: int | None,
) -> np.ndarray:
    """
    IDW value of each cell: sum(w * v) / sum(w), w = 1 / d^power. A cell that falls on a point
    takes its value. The weights are scaled by the minimum distance of each cell ((d_min /
    d)^power) so a high power doesn't overflow.
    """
    if neighbors is not None and neighbors < len(values):
        from scipy.spatial import cKDTree

        dist, index = cKDTree(known).query(cells, k=neighbors)
        dist *= dist
        return _weighted(dist, values[index], power)
    # Everything in float32 (half the memory, twice as fast) and in blocks of cells. d² as dx² +
    # dy² (not
    # |a|² + |b|² - 2ab, which loses precision right next to the points) over centered coordinates
    center = known.mean(axis=0)
    kx, ky = (known - center).astype(np.float32).T
    cells = (cells - center).astype(np.float32)
    out = np.empty(len(cells))
    step = max(1, _MAX_CELLS // max(len(values), 1))
    for start in range(0, len(cells), step):
        part = cells[start:start + step]
        dist = np.subtract(part[:, :1], kx)
        dist *= dist
        dy = np.subtract(part[:, 1:], ky)
        dy *= dy
        dist += dy
        del dy
        out[start:start + step] = _weighted(dist, values, power)
    return out


def _weighted(dist_sq: np.ndarray, values: np.ndarray, power: float) -> np.ndarray:
    """
    IDW mean per row (one row per cell) from the squared distances: weights (d_min / d)^power, in
    the array itself (no copies). `values`: one per column (1D) or one per element (2D, with k
    neighbors).
    """
    nearest = dist_sq.min(axis=1)
    exact = nearest == 0
    if exact.any():  # the cell falls on a point: only that point counts
        hit = dist_sq[exact] == 0
        exact_values = np.where(hit, values if values.ndim == 1 else values[exact], 0)
        exact_result = exact_values.sum(axis=1) / hit.sum(axis=1)
        nearest = np.where(exact, 1, nearest).astype(dist_sq.dtype)
        dist_sq[exact] = 1.0
    dist_sq /= nearest[:, None]
    # Weights (d_min / d)^power = ratio^(-power/2), in float32 (more than enough precision for
    # weights and twice as fast). np.power is slow: with an integer exponent the inverse and
    # multiplying are enough; with another one, exp(log), which flies in float32.
    weights = dist_sq.astype(np.float32, copy=False)
    half = power / 2
    if float(half).is_integer() and half <= 8:
        np.reciprocal(weights, out=weights)
        base = weights.copy() if half > 1 else None
        for _ in range(int(half) - 1):
            weights *= base
    else:
        np.log(weights, out=weights)
        weights *= -half
        np.exp(weights, out=weights)
    values = values.astype(np.float32)
    if values.ndim == 1:
        result = (weights @ values) / weights.sum(axis=1)
    else:
        result = np.einsum("ij,ij->i", weights, values) / weights.sum(axis=1)
    result = result.astype(float)
    if exact.any():
        result[exact] = exact_result
    return result


# ---------- bands ----------

def _area(shapely: Any, box: Extent, regions: list[dict] | None) -> Any:
    """
    Outline the surface is clipped to: the union of the regions within the extent. None = no
    clipping (the grid already covers exactly the extent).
    """
    if regions is None:
        return None
    shapes = [shapely.make_valid(shapely.geometry.shape(g)) for g in regions
              if g.get("coordinates")]
    if not shapes:
        return None
    return shapely.intersection(shapely.union_all(shapes), shapely.box(*box))


def _bands(
    shapely: Any,
    contourpy: Any,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    z: np.ndarray,
    edges: list[float],
    area: Any,
) -> list[tuple[int, Any]]:
    """
    Polygons of each class: [(class index, shapely geometry)], without the empty ones.

    contourpy gives each band (edges[i] < z <= edges[i + 1]) with the same vertices on the border
    as its neighbor: they fit without gaps or overlaps. The first one keeps anything below the
    first limit and the last one, anything above the last. They aren't simplified: at the
    resolution of the grid they already have the detail of a pixel.

    Clipping to the outline (`area`) is the slowest part with a detailed outline (a coast, hundreds
    of districts); shapely releases the GIL, so it is split among threads.
    """
    levels = [float(e) for e in edges]
    levels[0] = min(levels[0], float(np.nanmin(z))) - 1.0
    levels[-1] = max(levels[-1], float(np.nanmax(z))) + 1.0
    generator = contourpy.contour_generator(
        grid_x, grid_y, z, fill_type=contourpy.FillType.OuterOffset)
    raw = [(i, _polygons(shapely, *generator.filled(low, high)))
           for i, (low, high) in enumerate(zip(levels[:-1], levels[1:]))]
    raw = [(i, g) for i, g in raw if not g.is_empty]
    if area is None or not raw:
        return raw

    def clip(geometry: Any) -> Any:
        return _only_polygons(shapely, shapely.intersection(geometry, area))

    with ThreadPoolExecutor(max_workers=min(len(raw), os.cpu_count() or 1)) as pool:
        clipped = list(pool.map(clip, [g for _, g in raw]))
    return [(i, g) for (i, _), g in zip(raw, clipped) if not g.is_empty]


def _polygons(shapely: Any, points: list, offsets: list) -> Any:
    """contourpy polygons (FillType.OuterOffset: outer ring and holes of each one) as a valid
    shapely geometry."""
    polygons = []
    for pts, offs in zip(points, offsets):
        rings = [pts[a:b] for a, b in zip(offs[:-1], offs[1:])]
        if rings and len(rings[0]) >= 4:
            polygons.append(shapely.Polygon(rings[0], [r for r in rings[1:]
                                                       if len(r) >= 4]))
    if not polygons:
        return shapely.Polygon()
    return shapely.make_valid(shapely.MultiPolygon(polygons))


def _only_polygons(shapely: Any, geometry: Any) -> Any:
    """Only the parts with area (clipping can leave loose lines or points)."""
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    parts = [g for g in shapely.get_parts(geometry)
             if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else shapely.Polygon()


# ---------- records of each layer ----------

def _band_records(bands: list[tuple[int, Any]], classes: Any) -> list[dict]:
    """One GeoJSON Feature per band, with its class, its interval and its limits."""
    import shapely.geometry

    records = []
    for i, band in bands:
        geometry = _geo.clean_geometry(shapely.geometry.mapping(band))
        if geometry is None:
            continue
        records.append({
            "type": "Feature", "geometry": geometry, _BAND: i,
            _RANGE: classes.labels[i],
            FROM: classes.edges[i], TO: classes.edges[i + 1],
        })
    return records


def _point_records(
    points: pd.DataFrame,
    tooltip_fields: list[str] | None,
    lon: str,
    lat: str,
    value: str,
) -> list[dict]:
    """One record per measured point (coordinates, value and tooltip columns)."""
    columns = [_LON, _LAT, _VALUE, *[c for c in dict.fromkeys(tooltip_fields or [])
                                     if c not in (lon, lat, value)]]
    return json.loads(points[columns].to_json(orient="records", date_format="iso"))


def _label_records(
    shapely: Any,
    regions: list[Region],
    bands: list[tuple[int, Any]],
    label: str | None,
    max_labels: int | None,
) -> list[dict]:
    """
    Label of each region at its label point, with the class of the band below it (to choose the
    text color). Without a band below, no label.
    """
    rows = []
    for r in regions:
        text = r.properties.get(label) if label is not None else r.name
        if text is None or (isinstance(text, float) and math.isnan(text)):
            continue
        point = shapely.Point(r.label)
        band = next((i for i, g in bands if g.covers(point)), None)
        if band is not None:
            rows.append({_LON: r.label[0], _LAT: r.label[1], _REGION: str(text),
                         _BAND: band, "area": r.area})
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    frame = frame[top_n_mask(frame["area"], max_labels).to_numpy()]
    return frame.drop(columns="area").to_dict(orient="records")
