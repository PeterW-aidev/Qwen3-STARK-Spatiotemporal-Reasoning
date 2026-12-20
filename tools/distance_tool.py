"""
Distance tool for STARK loc_range and proximity tasks.

Uses Shapely for exact geometric distance computation between
points, linestrings, and polygons.
"""

import re
from typing import Union
from shapely.geometry import Point, LineString, Polygon
from shapely.geometry.base import BaseGeometry

from tools.spatial_tool import parse_geometry


def distance_tool(
    geom1: Union[str, BaseGeometry],
    geom2: Union[str, BaseGeometry],
    threshold: float = None,
    relation: str = "within",
) -> Union[float, int]:
    """
    Distance tool with two modes:

    Mode 1 (threshold=None):
        Returns exact distance (float) between geom1 and geom2.

    Mode 2 (threshold given):
        Returns 1/0 based on distance vs threshold.
        relation="within"  → 1 if distance <= threshold
        relation="beyond"  → 1 if distance >  threshold

    Args:
        geom1, geom2: geometry strings or Shapely objects
        threshold:    optional distance threshold
        relation:     "within" or "beyond" (used only when threshold given)

    Returns:
        float (Mode 1) or int 0/1 (Mode 2)
    """
    if isinstance(geom1, str):
        geom1 = parse_geometry(geom1)
    if isinstance(geom2, str):
        geom2 = parse_geometry(geom2)

    dist = geom1.distance(geom2)

    if threshold is None:
        return round(dist, 6)

    relation = relation.strip().lower()
    if relation == "within":
        return int(dist <= threshold)
    elif relation == "beyond":
        return int(dist > threshold)
    else:
        raise ValueError(f"Unknown relation: {relation!r}. Use 'within' or 'beyond'.")


def parse_threshold(question: str) -> float:
    """
    Extract a numeric distance threshold from the question text.

    Handles patterns like:
      "within 5 km"  → 5.0
      "within 2.5"   → 2.5
      "more than 10" → 10.0
    """
    match = re.search(
        r'(?:within|more than|less than|beyond|greater than|at most|at least)\s+([\d.]+)',
        question, re.IGNORECASE
    )
    if match:
        return float(match.group(1))
    # Fallback: any standalone number preceded by a distance context
    match = re.search(r'([\d.]+)\s*(?:km|m|meters?|units?)', question, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def distance_tool_hint(
    geom1: Union[str, BaseGeometry],
    geom2: Union[str, BaseGeometry],
    threshold: float = None,
    relation: str = "within",
) -> str:
    """
    Return a human-readable hint string for LLM prompt injection.

    Example (Mode 1):
        "[Distance Tool] distance(geom1, geom2) = 3.141593"
    Example (Mode 2):
        "[Distance Tool] distance(geom1, geom2) = 3.14, threshold=5.0 (within) → True"
    """
    if isinstance(geom1, str):
        geom1 = parse_geometry(geom1)
    if isinstance(geom2, str):
        geom2 = parse_geometry(geom2)

    dist = geom1.distance(geom2)

    if threshold is None:
        return f"[Distance Tool] distance(geom1, geom2) = {dist:.6f}"

    result = distance_tool(geom1, geom2, threshold, relation)
    label = "True" if result == 1 else "False"
    return (
        f"[Distance Tool] distance(geom1, geom2) = {dist:.6f}, "
        f"threshold={threshold} ({relation}) → {label}"
    )
