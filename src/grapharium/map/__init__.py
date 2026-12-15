"""Maps: regions colored by a variable (choropleth), bubbles with a size proportional to a
value, by coordinates or by region (bubble map), routes that join places in order (connection
map; geo_lines reads the lines of a GeoJSON / TopoJSON), markers of the same size at each place
(point map) and a value measured at points and interpolated over the territory in color bands
(surface map)."""

from grapharium.map._geo import geo_lines
from grapharium.map.bubble_map import bubble_map_chart
from grapharium.map.choropleth import choropleth_chart
from grapharium.map.connection_map import connection_map_chart
from grapharium.map.point_map import point_map_chart
from grapharium.map.surface_map import surface_map_chart

__all__ = ["bubble_map_chart", "choropleth_chart", "connection_map_chart", "geo_lines",
           "point_map_chart", "surface_map_chart"]
