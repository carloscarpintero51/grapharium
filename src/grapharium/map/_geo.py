"""
Geometries for the maps: those that come with the package (map/data/*.json) and those passed by
the user (GeoJSON, TopoJSON, a file or an object with __geo_interface__, such as a geopandas
GeoDataFrame), brought to the same shape:

    Region(id, name, keys, label, area, geometry, continent)

All in Python and numpy (no geopandas or shapely): the data is prepared in pandas/Python and
Vega-Lite receives the finished geometries (rule 2 of the contract).
"""

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).parent / "data"
BUILTIN = ("world", "us_states")
_EARTH_RADIUS_KM = 6371.0
_DECIMALS = 4  # coordinates of the user's geometries (~10 m)


@dataclass
class Region:
    """
    A region of the map (a country, a state, a municipality...).

    id : identifier of the region (ISO code, postal code or the `id` of the GeoJSON).
    name : name for the tooltip when the region has no data.
    keys : values by which the region is recognized, already normalized (normalize_key).
    label : [lon, lat] of the point where its label goes.
    area : approximate area in km² (to label the largest ones).
    geometry : GeoJSON Polygon or MultiPolygon, with the rings as d3 requires them.
    continent : continent (only in the "world" map).
    """

    id: Any
    name: str
    keys: dict[str, str]
    label: list[float]
    area: float
    geometry: dict
    continent: str | None = None
    properties: dict = field(default_factory=dict)


# ---------- join keys ----------

def normalize_key(value: Any) -> str:
    """
    Comparable form of a name or code: no upper case, accents, punctuation or spaces and no leading
    "the" ("Côte d'Ivoire" == "cote divoire", "The Gambia" == "Gambia"). Numbers (and digit-only
    text) lose the leading zeros and the empty decimals: 6, 6.0, "6" and "06" are the same key.
    None or NaN -> "".
    """
    if value is None:
        return ""
    if hasattr(value, "item"):  # numpy scalars
        value = value.item()
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, int):
        return str(value)
    text = str(value).strip()
    if text.isdigit():
        return str(int(text))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"^the\s+", "", text)
    return re.sub(r"[^a-z0-9]", "", text)


# ---------- package maps ----------

@lru_cache(maxsize=None)
def _builtin_json(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def builtin_regions(name: str) -> list[Region]:
    """Regions of a package map ("world" or "us_states")."""
    regions = []
    for f in _builtin_json(name)["features"]:
        keys = {f"alias{i}": normalize_key(a) for i, a in enumerate(f["aliases"])}
        regions.append(Region(
            id=f["id"], name=f["name"], keys=keys, label=f["label"], area=f["area"],
            geometry=f["geometry"], continent=f.get("continent"),
        ))
    return regions


def builtin_background(name: str) -> list[dict]:
    """
    Background geometries of a package map that are not regions: Antarctica in "world" (it has no
    data to join and in a flat map it would take up a huge strip; it is only drawn when the map
    shows the whole sphere). Empty if there are none.
    """
    return list(_builtin_json(name).get("background", []))


def continents() -> list[str]:
    """Continents of the "world" map, in alphabetical order."""
    return sorted({f["continent"] for f in _builtin_json("world")["features"]})


# ---------- user maps ----------

def custom_regions(geography: Any, topojson_object: str | None = None) -> list[Region]:
    """
    Regions of a user geography: GeoJSON (FeatureCollection, Feature, list of Features or a bare
    geometry), TopoJSON (one object of the topology: the one in `topojson_object` or, if it is
    None, the first), a .json / .geojson / .topojson file (Path or text) or an object with
    __geo_interface__ (GeoDataFrame...). Only polygons count: points and lines are ignored.
    """
    features = _features(geography, topojson_object)
    regions = []
    for i, feature in enumerate(features):
        raw = feature.get("geometry")
        geometry = clean_geometry(raw)
        if geometry is None:
            if not _is_polygonal(raw):
                continue
            # A polygon so small that it loses its area when rounded: it isn't visible, but the
            # region exists (its rows must not be reported as "outside the map")
            geometry = {"type": "MultiPolygon", "coordinates": []}
        props = dict(feature.get("properties") or {})
        fid = feature.get("id", props.get("id", i))
        keys = {"id": normalize_key(fid)}
        keys.update({k: normalize_key(v) for k, v in props.items()
                     if isinstance(v, (str, int, float)) and not isinstance(v, bool)})
        regions.append(Region(
            id=fid, name=str(_display_name(props, fid)), keys=keys,
            label=label_point(geometry), area=area_km2(geometry), geometry=geometry,
            properties=props,
        ))
    if not regions:
        raise ValueError("the geography has no polygons "
                         "(Polygon or MultiPolygon features) to draw.")
    return regions


def geo_lines(geography: Any, topojson_object: str | None = None) -> "pd.DataFrame":
    """
    The lines (LineString and MultiLineString) of a GeoJSON / TopoJSON as a DataFrame with one
    vertex per row, the format read by connection_map_chart:

        | <properties> | id | path | order | lon | lat |

    - the properties of each Feature and its `id` (if it has one), repeated at each vertex;
    - path: number of the line (0, 1, 2...); each part of a MultiLineString is a line of its own,
      with the same properties;
    - order: position of the vertex within its line (0, 1, 2...);
    - lon, lat: coordinates in degrees.

    The columns path, order, lon and lat overwrite a property with the same name.

    geography : GeoJSON (FeatureCollection, Feature, list of Features or a bare geometry),
        TopoJSON, a .json / .geojson / .topojson file (Path or text) or an object with
        __geo_interface__ (a geopandas GeoDataFrame in lon/lat).
    topojson_object : with a TopoJSON, the object to read. None = the first one.

    Points and polygons are ignored; without any line, ValueError.

    Example (a GeoJSON with one LineString per train, one color per train)::

        amtrak = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"train": "Sunset Limited"},
             "geometry": {"type": "LineString", "coordinates": [
                 [-90.07, 29.95], [-95.37, 29.76], [-106.49, 31.76], [-118.24, 34.05]]}},
        ]}
        trains = gph.geo_lines(amtrak)
        gph.connection_map_chart(trains, path="path", series="train",
                                geography="us_states", show_points=False)
    """
    import pandas as pd

    rows: list[dict] = []
    columns: dict[str, None] = {}
    number = 0
    for feature in _features(geography, topojson_object):
        geometry = feature.get("geometry") or {}
        parts = _line_parts(geometry)
        if not parts:
            continue
        props = dict(feature.get("properties") or {})
        if "id" in feature:
            props.setdefault("id", feature["id"])
        columns.update(dict.fromkeys(props))
        for part in parts:
            for k, point in enumerate(part):
                rows.append({**props, "path": number, "order": k,
                             "lon": float(point[0]), "lat": float(point[1])})
            number += 1
    if not rows:
        raise ValueError("geo_lines: the geography has no lines "
                         "(LineString or MultiLineString features).")
    order = [c for c in columns if c not in ("path", "order", "lon", "lat")]
    return pd.DataFrame(rows, columns=[*order, "path", "order", "lon", "lat"])


def _line_parts(geometry: Mapping) -> list[list]:
    """The parts of a line geometry (one per LineString), with 2 or more points."""
    kind = geometry.get("type")
    if kind == "LineString":
        parts = [geometry.get("coordinates") or []]
    elif kind == "MultiLineString":
        parts = list(geometry.get("coordinates") or [])
    elif kind == "GeometryCollection":
        parts = [p for g in geometry.get("geometries") or [] for p in _line_parts(g)]
    else:
        parts = []
    return [list(p) for p in parts if len(p) >= 2]


def _is_polygonal(geometry: Mapping | None) -> bool:
    """True if the geometry is a polygon (or a collection that contains one)."""
    if not geometry:
        return False
    if geometry.get("type") == "GeometryCollection":
        return any(_is_polygonal(g) for g in geometry.get("geometries") or [])
    return geometry.get("type") in ("Polygon", "MultiPolygon")


_NAME_PROPS = ("name", "NAME", "Name", "name_en", "NAME_EN", "NAME_LONG", "ADMIN",
               "label", "title")


def _display_name(props: Mapping, fid: Any) -> Any:
    """Name of a region: its "name" property (or a similar one) or, if there is none, its id."""
    return next((props[k] for k in _NAME_PROPS if props.get(k) not in (None, "")), fid)


def _features(geography: Any, topojson_object: str | None) -> list[dict]:
    """List of GeoJSON Features from whatever the user passes."""
    if isinstance(geography, (str, Path)):
        path = Path(geography)
        if not path.is_file():
            raise ValueError(
                f"geography must be one of {list(BUILTIN)}, GeoJSON / "
                f"TopoJSON (a dict or a file) or an object with __geo_interface__; "
                f"got {geography!r} (no such file)."
            )
        geography = json.loads(path.read_text(encoding="utf-8"))
    if hasattr(geography, "__geo_interface__"):
        geography = geography.__geo_interface__
    if isinstance(geography, Mapping):
        kind = geography.get("type")
        if kind == "Topology":
            return topojson_features(geography, topojson_object)
        if kind == "FeatureCollection":
            return list(geography.get("features") or [])
        if kind == "Feature":
            return [dict(geography)]
        if kind in ("Polygon", "MultiPolygon", "GeometryCollection", "LineString",
                    "MultiLineString"):
            return [{"type": "Feature", "geometry": dict(geography), "properties": {}}]
    elif isinstance(geography, Sequence):
        return [dict(f) for f in geography]
    raise ValueError(
        "geography must be one of "
        f"{list(BUILTIN)}, GeoJSON / TopoJSON (a dict or a file) or an object with "
        f"__geo_interface__; got {type(geography).__name__}."
    )


def topojson_features(topology: Mapping, object_name: str | None = None) -> list[dict]:
    """
    GeoJSON Features of an object of a TopoJSON topology (the equivalent of topojson.feature).
    Decodes the arcs (quantized and as deltas if the topology has a `transform`) and builds each
    ring by joining its arcs.
    """
    objects = topology.get("objects") or {}
    if not objects:
        raise ValueError("the TopoJSON has no objects.")
    if object_name is None:
        object_name = next(iter(objects))
    if object_name not in objects:
        raise ValueError(f"topojson_object must be one of "
                         f"{list(objects)}; got {object_name!r}.")
    arcs = _decode_arcs(topology)

    def arc_points(index: int) -> list:
        points = arcs[index] if index >= 0 else arcs[~index][::-1]
        return points

    def ring(indexes: list[int]) -> list:
        points: list = []
        for k, index in enumerate(indexes):
            part = arc_points(index)
            points.extend(part if k == 0 else part[1:])
        return points

    def geometry(obj: Mapping) -> dict | None:
        kind = obj.get("type")
        if kind == "Polygon":
            return {"type": "Polygon", "coordinates": [ring(r) for r in obj["arcs"]]}
        if kind == "MultiPolygon":
            return {"type": "MultiPolygon",
                    "coordinates": [[ring(r) for r in p] for p in obj["arcs"]]}
        # Lines (routes) are read by geo_lines; region maps ignore them
        if kind == "LineString":
            return {"type": "LineString", "coordinates": ring(obj["arcs"])}
        if kind == "MultiLineString":
            return {"type": "MultiLineString",
                    "coordinates": [ring(r) for r in obj["arcs"]]}
        return None  # points are of no use for a region map

    def feature(obj: Mapping) -> dict:
        out = {"type": "Feature", "properties": dict(obj.get("properties") or {}),
               "geometry": geometry(obj)}
        if "id" in obj:
            out["id"] = obj["id"]
        return out

    root = objects[object_name]
    if root.get("type") == "GeometryCollection":
        return [feature(g) for g in root.get("geometries") or []]
    return [feature(root)]


def _decode_arcs(topology: Mapping) -> list[list[list[float]]]:
    """Arcs of the topology in lon/lat (undoes the quantization, if any)."""
    transform = topology.get("transform")
    out = []
    for arc in topology.get("arcs") or []:
        if transform:
            (sx, sy), (tx, ty) = transform["scale"], transform["translate"]
            x = y = 0
            points = []
            for dx, dy, *_ in arc:
                x += dx
                y += dy
                points.append([x * sx + tx, y * sy + ty])
        else:
            points = [[p[0], p[1]] for p in arc]
        out.append(points)
    return out


def clean_geometry(geometry: Mapping | None, decimals: int = _DECIMALS) -> dict | None:
    """
    Polygon or MultiPolygon ready for Vega: rounded coordinates, no degenerate rings and the
    winding direction d3 requires (see _wind). A GeometryCollection joins its polygons. Without
    polygons -> None.
    """
    if not geometry:
        return None
    kind = geometry.get("type")
    if kind == "Polygon":
        polygons = [geometry["coordinates"]]
    elif kind == "MultiPolygon":
        polygons = list(geometry["coordinates"])
    elif kind == "GeometryCollection":
        polygons = []
        for part in geometry.get("geometries") or []:
            sub = clean_geometry(part, decimals)
            if sub is not None:
                polygons.extend([sub["coordinates"]] if sub["type"] == "Polygon"
                                else sub["coordinates"])
    else:
        return None
    cleaned = []
    for polygon in polygons:
        rings = [_clean_ring(r, decimals) for r in polygon]
        if not rings or rings[0] is None:
            continue
        cleaned.append(_wind([r for r in rings if r is not None]))
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"type": "Polygon", "coordinates": cleaned[0]}
    return {"type": "MultiPolygon", "coordinates": cleaned}


def _clean_ring(ring: Sequence, decimals: int) -> list | None:
    """Ring rounded, closed and without consecutive repeated points; None if it has no area (fewer
    than 3 distinct points)."""
    out: list = []
    for point in ring:
        p = [round(float(point[0]), decimals), round(float(point[1]), decimals)]
        if not out or p != out[-1]:
            out.append(p)
    if not out:
        return None
    if out[0] != out[-1]:
        out.append(out[0])
    return out if len(out) >= 4 else None


def _signed_area(ring: Sequence) -> float:
    """Signed area of a ring on the lon/lat plane (> 0 = counterclockwise)."""
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:])) / 2


def _wind(rings: list[list]) -> list[list]:
    """
    Winding direction required by d3 (Vega): the outer ring clockwise and the holes
    counterclockwise. GeoJSON (RFC 7946) asks for exactly the opposite, and d3 reads a
    counterclockwise outer ring as "the whole sphere minus this polygon": the map would come out
    entirely covered in one color.
    """
    out = []
    for i, ring in enumerate(rings):
        clockwise = _signed_area(ring) < 0
        if clockwise != (i == 0):
            ring = ring[::-1]
        out.append(ring)
    return out


def _polygon_list(geometry: Mapping) -> list:
    return ([geometry["coordinates"]] if geometry["type"] == "Polygon"
            else list(geometry["coordinates"]))


def area_km2(geometry: Mapping) -> float:
    """Approximate area in km² (spherical area of each ring; holes are subtracted)."""
    total = 0.0
    for polygon in _polygon_list(geometry):
        for i, ring in enumerate(polygon):
            area = 0.0
            for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
                area += math.radians(x2 - x1) * (
                    2 + math.sin(math.radians(y1)) + math.sin(math.radians(y2)))
            area = abs(area * _EARTH_RADIUS_KM ** 2 / 2)
            total += area if i == 0 else -area
    return max(total, 0.0)


def label_point(geometry: Mapping) -> list[float]:
    """
    [lon, lat] for the label of a region: the centroid of the largest polygon (in a country with
    islands, that of the main part). If the centroid falls outside (a crescent shape), the midpoint
    of the widest ring.
    """
    polygons = _polygon_list(geometry)
    if not polygons:  # no area (see custom_regions): it gets no label
        return [0.0, 0.0]
    exterior = max((p[0] for p in polygons), key=lambda r: abs(_signed_area(r)))
    area = _signed_area(exterior)
    if abs(area) < 1e-12:
        xs, ys = zip(*exterior)
        return [round(sum(xs) / len(xs), 4), round(sum(ys) / len(ys), 4)]
    cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(exterior, exterior[1:]):
        cross = x1 * y2 - x2 * y1
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    cx, cy = cx / (6 * area), cy / (6 * area)
    if not _inside(cx, cy, exterior):
        xs = [p[0] for p in exterior]
        cx = (min(xs) + max(xs)) / 2
        hits = sorted(_crossings(cx, exterior))
        if len(hits) >= 2:
            cy = (hits[0] + hits[1]) / 2
    return [round(cx, 4), round(cy, 4)]


def _crossings(x: float, ring: Sequence) -> list[float]:
    """Latitudes at which the vertical lon = x cuts the ring."""
    out = []
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (x1 <= x < x2) or (x2 <= x < x1):
            out.append(y1 + (x - x1) * (y2 - y1) / (x2 - x1))
    return out


def _inside(x: float, y: float, ring: Sequence) -> bool:
    """Point inside a ring (even-odd rule)."""
    return sum(1 for cy in _crossings(x, ring) if cy > y) % 2 == 1


# ---------- extent ----------

def bounds(regions: Sequence[Region]) -> tuple[float, float, float, float] | None:
    """(west, south, east, north) of the regions, in degrees; None if there are none."""
    xs, ys = [], []
    for region in regions:
        for polygon in _polygon_list(region.geometry):
            for x, y in polygon[0]:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def extent_feature(extent: tuple[float, float, float, float]) -> dict:
    """
    Feature with points along the edge of the rectangle (west, south, east, north), for the `fit`
    of the projection: Vega adjusts scale and center so the whole of it fits.

    Points (MultiPoint) and not a polygon: the sides of a polygon would be great circle arcs (not
    parallels) and its winding direction would decide whether it is the rectangle or the rest of
    the globe. With one point per degree the edge follows the parallels.
    """
    west, south, east, north = extent
    steps = max(2, int(abs(east - west)) + 1)
    lons = [west + (east - west) * i / (steps - 1) for i in range(steps)]
    lat_steps = max(2, int(abs(north - south)) + 1)
    lats = [south + (north - south) * i / (lat_steps - 1) for i in range(lat_steps)]
    points = ([[x, south] for x in lons] + [[x, north] for x in lons]
              + [[west, y] for y in lats] + [[east, y] for y in lats])
    points = [[round(x, 4), round(y, 4)] for x, y in points]
    return {"type": "Feature", "properties": {},
            "geometry": {"type": "MultiPoint", "coordinates": points}}


# ---------- fixed extent for the hover layer (bubble_map, point_map) ----------

# Fixed names of the base map (dataset) and of the point layer: the `fit` of the projection names
# them in an expression. Without "param_" or "view_", which Streamlit renames (and not inside
# expressions).
BASE_DATA = "gph_base_map"
POINTS_VIEW = "gph_points"


def points_fit(has_base: bool) -> dict:
    """
    `fit` of the projection equal to Vega-Lite's automatic one (the base map and the points) but
    without the layer of the point under the cursor.

    Without `fit`, Vega-Lite frames the map with the data of all the layers, including the one
    filtered by the hover: on each cursor movement it recomputes the projection and, with it, the
    position of all the points and the voronoi of the hover. It requires the base map to use
    NamedData(BASE_DATA) and the point layer to be named POINTS_VIEW (Vega-Lite stores its
    coordinates, as GeoJSON, in the signal <name>_geojson_0). Only one map like this per spec: two
    with hconcat would repeat the names.
    """
    parts = [f"data('{BASE_DATA}')"] if has_base else []
    return {"expr": "[" + ", ".join([*parts, f"{POINTS_VIEW}_geojson_0"]) + "]"}


# ---------- performance: simplification and inline data ----------

_SIMPLIFY_PX = 0.5  # maximum error of the automatic simplification, in pixels
_CONTAINER_PX = 1200  # assumed width with width="container" (wide screen)


def check_simplify(name: str, simplify: Any) -> None:
    """Validates the `simplify` parameter of the maps: True, False or a number >= 0."""
    if isinstance(simplify, bool):
        return
    if (not isinstance(simplify, (int, float)) or math.isnan(simplify)
            or simplify < 0):
        raise ValueError(f"{name}: simplify must be True, False or a tolerance in "
                         f"degrees >= 0; got {simplify!r}.")


def simplify_tolerance(
    simplify: bool | float,
    box: tuple[float, float, float, float] | None,
    width: Any,
    height: int,
) -> float:
    """
    Tolerance in degrees for simplify_geometries from the `simplify` parameter: False -> 0 (no
    simplification), a number -> that number, and True -> half a pixel of the extent `box` (west,
    south, east, north) drawn at width x height. With width="container" a wide screen is assumed
    (_CONTAINER_PX): better to fall short than to overdo it.

    The pixel is that of the axis that limits the extent (the one that fills the chart); the
    longitude is corrected by the cosine of the mean latitude, as almost all projections do at
    country scale.
    """
    if simplify is False:
        return 0.0
    if simplify is not True:
        return float(simplify)
    if box is None:
        return 0.0
    west, south, east, north = box
    px_width = width if isinstance(width, int) and width > 0 else _CONTAINER_PX
    px_height = height if height > 0 else px_width
    shrink = math.cos(math.radians(min(abs(south + north) / 2, 80)))
    degrees_per_px = max((east - west) * shrink / px_width, (north - south) / px_height)
    return degrees_per_px * _SIMPLIFY_PX


def simplify_geometries(geometries: Sequence[Mapping], tolerance: float) -> list[dict]:
    """
    The polygons with fewer vertices (Douglas-Peucker with `tolerance` in degrees), without opening
    gaps or overlaps between neighboring regions.

    GeoJSON files of administrative boundaries have detail down to meters: tens of thousands of
    vertices that fall on the same pixel on screen, but that Vega projects and draws again on each
    cursor movement (the hover). Simplifying each polygon on its own would move the border of each
    neighbor differently; here, as in TopoJSON, the rings are cut at the nodes (where a shared
    border starts, ends or meets another one) and each stretch between nodes is simplified only
    once, with its ends fixed, for all the regions that share it. A ring without nodes (an island,
    an enclave and the hole it leaves) is simplified whole from a fixed point and direction, so the
    enclave and the hole match.

    It needs the coordinates already rounded (clean_geometry), so shared points are equal. A ring
    that would lose its area is left as it was (it is smaller than the tolerance: the change isn't
    visible). tolerance <= 0 -> no changes.
    """
    if tolerance <= 0:
        return [dict(g) for g in geometries]
    polygons = [_polygon_list(g) for g in geometries]
    junctions = _junctions(ring for polys in polygons for poly in polys for ring in poly)
    cache: dict[tuple, list] = {}

    def arc(points: list[tuple]) -> list[tuple]:
        # Each stretch, in either direction, is stored once (in its "lower" direction)
        forward = tuple(points)
        backward = forward[::-1]
        key = min(forward, backward)
        out = cache.get(key)
        if out is None:
            coords = np.asarray(key, dtype=float)
            out = [tuple(p) for p in coords[_douglas_peucker(coords, tolerance)].tolist()]
            cache[key] = out
        return out if key is forward else out[::-1]

    def ring(raw: list) -> list:
        points = [tuple(p) for p in raw[:-1]]
        cuts = [i for i, p in enumerate(points) if p in junctions]
        if not cuts:  # loose ring: it starts at its lowest point
            start = points.index(min(points))
            loop = points[start:] + points[:start]
            out = arc(loop + [loop[0]])
        else:
            start = cuts[0]
            loop = points[start:] + points[:start] + [points[start]]
            ends = sorted((i - start) % len(points) for i in cuts) + [len(points)]
            out = []
            for a, b in zip(ends, ends[1:]):
                part = arc(loop[a:b + 1])
                out.extend(part if not out else part[1:])
        if len(set(out)) < 3:
            return [list(p) for p in raw]
        return [list(p) for p in out]

    result = []
    for geometry, polys in zip(geometries, polygons):
        simple = [_wind([ring(r) for r in poly]) for poly in polys]
        if geometry["type"] == "Polygon" and len(simple) == 1:
            result.append({"type": "Polygon", "coordinates": simple[0]})
        else:
            result.append({"type": "MultiPolygon", "coordinates": simple})
    return result


def _junctions(rings: Iterable[Sequence]) -> set[tuple]:
    """
    Nodes of the topology: points that appear with different neighbors (previous and next) in some
    ring. Within a shared border each point has the same two neighbors in both regions (in one
    direction or the other); where the border starts, ends or meets another one, it doesn't.
    """
    neighbors: dict[tuple, tuple] = {}
    junctions: set[tuple] = set()
    for raw in rings:
        points = [tuple(p) for p in raw[:-1]]
        n = len(points)
        for i, p in enumerate(points):
            a, b = points[i - 1], points[(i + 1) % n]
            pair = (a, b) if a <= b else (b, a)
            if neighbors.setdefault(p, pair) != pair:
                junctions.add(p)
    return junctions


def _douglas_peucker(points: np.ndarray, tolerance: float) -> np.ndarray:
    """
    Mask of the points that remain when simplifying the line `points` (n x 2) with Douglas-Peucker:
    always the ends and, in each stretch, the point farthest from the segment between its ends if
    it is more than `tolerance` away. Without recursion (a long line would overflow Python's
    stack).
    """
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    limit = tolerance * tolerance
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        inner = points[a + 1:b]
        start, step = points[a], points[b] - points[a]
        length = float(step @ step)
        # Distance to the segment (in a closed ring the ends coincide: to the point)
        t = (np.clip((inner - start) @ step / length, 0, 1) if length > 0
             else np.zeros(len(inner)))
        gap = inner - start - t[:, None] * step
        dist = np.einsum("ij,ij->i", gap, gap)
        k = int(dist.argmax())
        if dist[k] > limit:
            k += a + 1
            keep[k] = True
            stack += [(a, k), (k, b)]
    return keep


def inline_data(records: list[dict]) -> dict:
    """
    Inline data of a map layer, as a dict and not as alt.Data.

    With alt.Data, Altair walks and validates every coordinate of every geometry when creating the
    chart and again in to_dict (seconds with a map of municipalities). A dict with "values" is
    passed as is to the `datasets` of the spec, and Streamlit leaves them in the spec (it doesn't
    convert them to Arrow) because it recognizes GeoJSON Features.
    """
    return {"values": records}
