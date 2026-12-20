"""
Bearing (direction angle) tool.

Computes the compass bearing from point A to point B.
Bearing is measured clockwise from north (0°) to 360°.

  North = 0° / 360°
  East  = 90°
  South = 180°
  West  = 270°

Cardinal/intercardinal classification:
  N:  [337.5, 360) ∪ [0, 22.5)
  NE: [22.5,  67.5)
  E:  [67.5, 112.5)
  SE: [112.5, 157.5)
  S:  [157.5, 202.5)
  SW: [202.5, 247.5)
  W:  [247.5, 292.5)
  NW: [292.5, 337.5)
"""

import math
import re
from typing import Tuple, Union

Coord = Tuple[float, float]   # (x, y) = (longitude, latitude)


def _parse_point(s) -> Coord:
    """Parse '(x, y)' or '[x, y]' or (x, y) tuple into (float, float)."""
    if isinstance(s, (list, tuple)) and len(s) == 2:
        return (float(s[0]), float(s[1]))
    nums = re.findall(r'[-\d.]+', str(s))
    if len(nums) < 2:
        raise ValueError(f"Cannot parse point from: {s!r}")
    return (float(nums[0]), float(nums[1]))


def bearing(point_a: Union[str, Coord], point_b: Union[str, Coord]) -> float:
    """
    Compute compass bearing (degrees) from point_a to point_b.

    Uses planar geometry (not spherical), suitable for STARK's
    coordinate-based tasks where points are in a local 2D space.

    Args:
        point_a: origin point
        point_b: target point

    Returns:
        Bearing in degrees [0, 360)
    """
    a = _parse_point(point_a)
    b = _parse_point(point_b)

    dx = b[0] - a[0]   # east component
    dy = b[1] - a[1]   # north component

    # atan2 gives angle from east axis; convert to bearing from north
    angle_rad = math.atan2(dx, dy)
    bearing_deg = math.degrees(angle_rad) % 360
    return round(bearing_deg, 4)


def bearing_to_cardinal(bearing_deg: float) -> str:
    """Convert numeric bearing to 8-point compass direction string."""
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((bearing_deg + 22.5) / 45) % 8
    return directions[idx]


def bearing_tool(
    point_a: Union[str, Coord],
    point_b: Union[str, Coord],
    expected_direction: str = None,
) -> Union[float, int]:
    """
    Bearing tool with two modes:

    Mode 1 (expected_direction=None):
        Returns the numeric bearing (float) from A to B.

    Mode 2 (expected_direction given):
        Returns 1 if the computed direction matches expected_direction, else 0.
        Accepts cardinal names: N, NE, E, SE, S, SW, W, NW
        or numeric range string like "90" (±22.5° tolerance).

    Args:
        point_a:            origin point
        point_b:            target point
        expected_direction: optional cardinal direction or None

    Returns:
        float (Mode 1) or int 0/1 (Mode 2)
    """
    deg = bearing(point_a, point_b)

    if expected_direction is None:
        return deg

    expected = expected_direction.strip().upper()
    computed_cardinal = bearing_to_cardinal(deg)

    return int(computed_cardinal == expected)


def bearing_tool_hint(
    point_a: Union[str, Coord],
    point_b: Union[str, Coord],
    expected_direction: str = None,
) -> str:
    """
    Return a human-readable hint string for LLM prompt injection.

    Example (Mode 1):
        "[Bearing Tool] bearing(A→B) = 45.0° (NE)"
    Example (Mode 2):
        "[Bearing Tool] bearing(A→B) = 45.0° (NE), expected=NE → True"
    """
    deg = bearing(point_a, point_b)
    cardinal = bearing_to_cardinal(deg)

    if expected_direction is None:
        return f"[Bearing Tool] bearing(A→B) = {deg}° ({cardinal})"

    match = int(cardinal == expected_direction.strip().upper())
    label = "True" if match else "False"
    return (
        f"[Bearing Tool] bearing(A→B) = {deg}° ({cardinal}), "
        f"expected={expected_direction.strip().upper()} → {label}"
    )
