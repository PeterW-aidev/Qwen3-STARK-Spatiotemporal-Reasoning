"""
Temporal relationship tool based on Allen Interval Algebra (1983).

Allen's 13 base relations between interval A = [a_s, a_e] and B = [b_s, b_e]:

  precedes        a_e < b_s
  meets           a_e == b_s
  overlaps_with   a_s < b_s < a_e < b_e
  finished_by     a_s < b_s and a_e == b_e
  contains        a_s < b_s and a_e > b_e
  starts          a_s == b_s and a_e < b_e
  is_equal_to     a_s == b_s and a_e == b_e
  started_by      a_s == b_s and a_e > b_e
  during          a_s > b_s and a_e < b_e
  finishes        a_s > b_s and a_e == b_e
  overlapped_by   b_s < a_s < b_e < a_e
  met_by          b_e == a_s
  preceded_by     b_e < a_s

Plus composite/alias relations commonly used in STARK:
  before          alias for precedes
  after           alias for preceded_by
  overlaps        alias for overlaps_with
  during_or_equal during OR is_equal_to
"""

from typing import Tuple

Interval = Tuple[float, float]   # (start, end)


def _parse_interval(s) -> Interval:
    """Parse '[a, b]' or (a, b) or [a, b] into (float, float)."""
    if isinstance(s, (list, tuple)) and len(s) == 2:
        return (float(s[0]), float(s[1]))
    import re
    nums = re.findall(r'[-\d.]+', str(s))
    if len(nums) < 2:
        raise ValueError(f"Cannot parse interval from: {s!r}")
    return (float(nums[0]), float(nums[1]))


# ---------------------------------------------------------------------------
# Base Allen predicates
# ---------------------------------------------------------------------------

def _precedes(a: Interval, b: Interval) -> bool:
    return a[1] < b[0]

def _meets(a: Interval, b: Interval) -> bool:
    return a[1] == b[0]

def _overlaps_with(a: Interval, b: Interval) -> bool:
    return a[0] < b[0] < a[1] < b[1]

def _finished_by(a: Interval, b: Interval) -> bool:
    return a[0] < b[0] and a[1] == b[1]

def _contains(a: Interval, b: Interval) -> bool:
    return a[0] < b[0] and a[1] > b[1]

def _starts(a: Interval, b: Interval) -> bool:
    return a[0] == b[0] and a[1] < b[1]

def _is_equal_to(a: Interval, b: Interval) -> bool:
    return a[0] == b[0] and a[1] == b[1]

def _started_by(a: Interval, b: Interval) -> bool:
    return a[0] == b[0] and a[1] > b[1]

def _during(a: Interval, b: Interval) -> bool:
    return a[0] > b[0] and a[1] < b[1]

def _finishes(a: Interval, b: Interval) -> bool:
    return a[0] > b[0] and a[1] == b[1]

def _overlapped_by(a: Interval, b: Interval) -> bool:
    return b[0] < a[0] < b[1] < a[1]

def _met_by(a: Interval, b: Interval) -> bool:
    return b[1] == a[0]

def _preceded_by(a: Interval, b: Interval) -> bool:
    return b[1] < a[0]


ALLEN_PREDICATES = {
    # Base 13
    "precedes":        _precedes,
    "meets":           _meets,
    "overlaps_with":   _overlaps_with,
    "finished_by":     _finished_by,
    "contains":        _contains,
    "starts":          _starts,
    "is_equal_to":     _is_equal_to,
    "started_by":      _started_by,
    "during":          _during,
    "finishes":        _finishes,
    "overlapped_by":   _overlapped_by,
    "met_by":          _met_by,
    "preceded_by":     _preceded_by,
    # Aliases
    "before":          _precedes,
    "after":           _preceded_by,
    "overlaps":        _overlaps_with,
    "equal":           _is_equal_to,
    "during_or_equal": lambda a, b: _during(a, b) or _is_equal_to(a, b),
}


def temporal_tool(
    interval_a,
    interval_b,
    relationship: str,
) -> int:
    """
    Compute Allen temporal relationship between two intervals.

    Args:
        interval_a, interval_b: parseable interval (string, list, or tuple)
        relationship: Allen relation name (see ALLEN_PREDICATES keys)

    Returns:
        1 if relationship holds, 0 otherwise
    """
    relationship = relationship.strip().lower()
    if relationship not in ALLEN_PREDICATES:
        raise ValueError(
            f"Unknown temporal relationship: {relationship!r}. "
            f"Valid: {sorted(ALLEN_PREDICATES)}"
        )
    a = _parse_interval(interval_a)
    b = _parse_interval(interval_b)
    return int(ALLEN_PREDICATES[relationship](a, b))


def temporal_tool_hint(interval_a, interval_b, relationship: str) -> str:
    """
    Return a human-readable hint string for LLM prompt injection.

    Example:
        "[Temporal Tool] overlaps_with([0,5], [3,8]) = True"
    """
    a = _parse_interval(interval_a)
    b = _parse_interval(interval_b)
    result = temporal_tool(a, b, relationship)
    label = "True" if result == 1 else "False"
    return f"[Temporal Tool] {relationship}({list(a)}, {list(b)}) = {label}"
