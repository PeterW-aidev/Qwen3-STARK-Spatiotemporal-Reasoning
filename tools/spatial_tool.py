"""
Spatial relationship tool using Shapely.

Two-stage design (ZARA-inspired):
  Stage 1 (fast): bounding-box pre-filter — if boxes don't overlap,
                  spatial relations requiring intersection return 0 immediately.
  Stage 2 (precise): exact Shapely predicate computation.
"""

from typing import Union
from shapely.geometry import Point, LineString, Polygon
from shapely.geometry.base import BaseGeometry


# ---------------------------------------------------------------------------
# Geometry parsing
# ---------------------------------------------------------------------------

def parse_geometry(geom_str: str) -> BaseGeometry:
    """
    Parse a geometry string from STARK question text.

    Supported formats:
      Point:      "(1.0, 2.0)"  or  "[(1.0, 2.0)]"
      LineString: "[(0,0), (1,1), (2,0)]"
      Polygon:    "[(0,0), (1,0), (1,1), (0,1), (0,0)]"
                  (closed ring — first == last)
    """
    import re
    # Extract all (x, y) coordinate pairs
    coords = re.findall(r'\(?\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)?', geom_str)
    coords = [(float(x), float(y)) for x, y in coords]

    if len(coords) == 1:
        return Point(coords[0])
    elif len(coords) == 2:
        return LineString(coords)
    elif len(coords) >= 3:
        # Closed ring → Polygon, open → LineString
        if coords[0] == coords[-1]:
            return Polygon(coords)
        else:
            return LineString(coords)
    else:
        raise ValueError(f"Cannot parse geometry from: {geom_str!r}")


# ---------------------------------------------------------------------------
# Stage 1: bounding-box pre-filter
# ---------------------------------------------------------------------------

def bbox_overlap(g1: BaseGeometry, g2: BaseGeometry) -> bool:
    """Return True if bounding boxes overlap (or touch)."""
    b1 = g1.bounds  # (minx, miny, maxx, maxy)
    b2 = g2.bounds
    return not (b1[2] < b2[0] or b2[2] < b1[0] or
                b1[3] < b2[1] or b2[3] < b1[1])


# Relations that require actual intersection — can be short-circuited
# by bbox non-overlap.
_INTERSECTION_REQUIRED = {
    "intersects", "contains", "within", "crosses", "touches", "overlaps"
}


# ---------------------------------------------------------------------------
# Stage 2: exact predicate
# ---------------------------------------------------------------------------

SPATIAL_PREDICATES = {
    "equals":     lambda a, b: a.equals(b),
    "intersects": lambda a, b: a.intersects(b),
    "contains":   lambda a, b: a.contains(b),
    "within":     lambda a, b: a.within(b),
    "crosses":    lambda a, b: a.crosses(b),
    "touches":    lambda a, b: a.touches(b),
    "overlaps":   lambda a, b: a.overlaps(b),
    "disjoint":   lambda a, b: a.disjoint(b),
    "covers":     lambda a, b: a.covers(b),
    "covered_by": lambda a, b: a.covered_by(b),
}


def spatial_tool(
    geom1: Union[str, BaseGeometry],
    geom2: Union[str, BaseGeometry],
    relationship: str,
) -> int:
    """
    Compute spatial relationship between two geometries.

    Args:
        geom1, geom2: geometry strings or Shapely objects
        relationship: one of the keys in SPATIAL_PREDICATES

    Returns:
        1 if the relationship holds, 0 otherwise
    """
    relationship = relationship.strip().lower()
    if relationship not in SPATIAL_PREDICATES:
        raise ValueError(
            f"Unknown spatial relationship: {relationship!r}. "
            f"Valid: {sorted(SPATIAL_PREDICATES)}"
        )

    if isinstance(geom1, str):
        geom1 = parse_geometry(geom1)
    if isinstance(geom2, str):
        geom2 = parse_geometry(geom2)

    # Stage 1: bbox pre-filter
    if relationship in _INTERSECTION_REQUIRED and not bbox_overlap(geom1, geom2):
        return 0

    # Stage 2: exact Shapely predicate
    return int(SPATIAL_PREDICATES[relationship](geom1, geom2))


def spatial_tool_hint(
    geom1: Union[str, BaseGeometry],
    geom2: Union[str, BaseGeometry],
    relationship: str,
) -> str:
    """
    Return a human-readable hint string for LLM prompt injection.

    Example:
        "[Spatial Tool] contains(LineString_A, LineString_B) = False"
    """
    result = spatial_tool(geom1, geom2, relationship)
    label = "True" if result == 1 else "False"
    return f"[Spatial Tool] {relationship}(geom1, geom2) = {label}"
