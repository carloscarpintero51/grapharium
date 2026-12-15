"""
Vega's "albersUsa" projection (d3.geoAlbersUsa) in Python, to trace lines.

albersUsa is three conic equal-area projections (the 48 contiguous states, Alaska and Hawaii),
each clipped to its inset: a point outside the three has no position and Vega draws it at the
corner of the map. A line between Los Angeles and Hawaii (or an arc that dips into Canada) goes
through points like that. To avoid it, the lines are traced on the plane of the projection itself
and each point is taken back to lon/lat with the inverse of the conic of the 48 states: its inset
covers the whole map (including those of Alaska and Hawaii), so Vega returns each point exactly
where it was traced.

The coordinates of the plane are those of d3 with scale 1 and the center of the map at (0, 0),
with y pointing down (as on screen). Vega only changes the scale and the translation when fitting
the map to the size of the chart, so the relative positions don't change. Constants from d3-geo
(src/projection/albersUsa.js and albers.js).
"""

import math
from dataclasses import dataclass

_EPSILON = 1e-6


@dataclass(frozen=True)
class _Conic:
    """d3's conic equal-area projection (conicEqualArea) with its rotation, center, relative scale,
    translation and inset (west, north, east, south on the plane)."""

    parallels: tuple[float, float]
    rotate: float  # degrees added to the longitude
    center: tuple[float, float]
    scale: float
    translate: tuple[float, float]
    box: tuple[float, float, float, float]

    @property
    def _constants(self) -> tuple[float, float, float]:
        y0, y1 = (math.radians(p) for p in self.parallels)
        sy0 = math.sin(y0)
        n = (sy0 + math.sin(y1)) / 2
        c = 1 + sy0 * (2 * n - sy0)
        return n, c, math.sqrt(c) / n

    def _raw(self, lam: float, phi: float) -> tuple[float, float]:
        n, c, r0 = self._constants
        r = math.sqrt(max(c - 2 * n * math.sin(phi), 0.0)) / n
        return r * math.sin(lam * n), r0 - r * math.cos(lam * n)

    def _raw_invert(self, x: float, y: float) -> tuple[float, float]:
        n, c, r0 = self._constants
        r0y = r0 - y
        lam = math.atan2(x, abs(r0y)) * math.copysign(1, r0y)
        if r0y * n < 0:
            lam -= math.pi * math.copysign(1, x) * math.copysign(1, r0y)
        sin_phi = (c - (x * x + r0y * r0y) * n * n) / (2 * n)
        return lam / n, math.asin(min(max(sin_phi, -1.0), 1.0))

    def _origin(self) -> tuple[float, float]:
        return self._raw(*(math.radians(v) for v in self.center))

    def project(self, lon: float, lat: float) -> tuple[float, float]:
        """Point on the plane (not clipped to the inset)."""
        lam = math.radians(lon + self.rotate)
        lam = (lam + math.pi) % (2 * math.pi) - math.pi
        x, y = self._raw(lam, math.radians(lat))
        cx, cy = self._origin()
        return (self.translate[0] + self.scale * (x - cx),
                self.translate[1] - self.scale * (y - cy))

    def invert(self, x: float, y: float) -> tuple[float, float]:
        """lon/lat of a point on the plane."""
        cx, cy = self._origin()
        lam, phi = self._raw_invert(cx + (x - self.translate[0]) / self.scale,
                                    cy - (y - self.translate[1]) / self.scale)
        lon = math.degrees(lam) - self.rotate
        return (lon + 180) % 360 - 180, math.degrees(phi)

    def contains(self, x: float, y: float) -> bool:
        west, north, east, south = self.box
        return west <= x <= east and north <= y <= south


LOWER48 = _Conic((29.5, 45.5), 96, (-0.6, 38.7), 1.0, (0.0, 0.0),
                 (-0.455, -0.238, 0.455, 0.238))
ALASKA = _Conic((55, 65), 154, (-2, 58.5), 0.35, (-0.307, 0.201),
                (-0.425 + _EPSILON, 0.120 + _EPSILON, -0.214 - _EPSILON, 0.234 - _EPSILON))
HAWAII = _Conic((8, 18), 157, (-3, 19.9), 1.0, (-0.205, 0.212),
                (-0.214 + _EPSILON, 0.166 + _EPSILON, -0.115 - _EPSILON, 0.234 - _EPSILON))


def project(lon: float, lat: float) -> tuple[float, float] | None:
    """Point on the plane as albersUsa places it; None if it falls outside the three insets (the
    projection doesn't know where to put it)."""
    for conic in (LOWER48, ALASKA, HAWAII):
        x, y = conic.project(lon, lat)
        if conic.contains(x, y):
            return x, y
    return None


def invert(x: float, y: float) -> tuple[float, float]:
    """
    lon/lat that albersUsa takes to the point (x, y) of the plane: the inverse of the conic of the
    48 states, after moving the point into its inset (anything outside is clipped).
    """
    west, north, east, south = LOWER48.box
    margin = 1e-4
    x = min(max(x, west + margin), east - margin)
    y = min(max(y, north + margin), south - margin)
    return LOWER48.invert(x, y)
