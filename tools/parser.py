"""
STARK question parser.

Extracts structured information from raw STARK question text:
  - geometry objects (Point / LineString / Polygon)
  - time intervals ([start, end])
  - relationship keywords
  - task type
"""

import re
from typing import List, Optional, Tuple, Dict, Any

Interval = Tuple[float, float]


# ---------------------------------------------------------------------------
# Geometry extraction
# ---------------------------------------------------------------------------

# Matches coordinate lists like [(0,1),(2,3)] or [(0.1, -2.3), (1, 4)]
_COORD_LIST_RE = re.compile(
    r'\[(?:\s*\(?\s*[-\d.]+\s*,\s*[-\d.]+\s*\)?\s*,?\s*)+\]'
)

# Matches single point "(x, y)" not inside a list
_SINGLE_POINT_RE = re.compile(r'\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)')


def extract_geometries(question: str) -> List[str]:
    """
    Extract geometry strings from the question.

    Returns a list of raw geometry strings in order of appearance.
    Each string can be passed directly to spatial_tool.parse_geometry().
    """
    geoms = _COORD_LIST_RE.findall(question)
    if not geoms:
        # Fallback: try single point pairs
        points = _SINGLE_POINT_RE.findall(question)
        geoms = [f"({x}, {y})" for x, y in points]
    return geoms


# ---------------------------------------------------------------------------
# Interval extraction
# ---------------------------------------------------------------------------

# Bracket-only interval: [start, end] — used for routing detection
# (avoids false-matching coordinate pairs like (0, 1) in spatial questions)
_INTERVAL_RE = re.compile(r'\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]')

# Broader interval: matches [start, end] OR (start, end)
# STARK pure temporal tasks use "(x, y)" parenthesis notation
_INTERVAL_BROAD_RE = re.compile(r'[\[\(]\s*([-\d.]+)\s*,\s*([-\d.]+)\s*[\]\)]')


def extract_intervals(question: str) -> List[Interval]:
    """
    Extract all time intervals from the question.

    Tries bracket format [start, end] first; if none found, tries the
    parenthesis format (start, end) used by pure Allen algebra tasks.

    Returns a list of (float, float) tuples.
    """
    matches = _INTERVAL_RE.findall(question)
    if not matches:
        # Parenthesis format: "(3.9951, 11.6673)" used in pure temporal tasks
        matches = _INTERVAL_BROAD_RE.findall(question)
    return [(float(a), float(b)) for a, b in matches]


# ---------------------------------------------------------------------------
# Relationship keyword extraction
# ---------------------------------------------------------------------------

SPATIAL_RELATIONS = [
    "contains", "within", "intersects", "overlaps", "crosses",
    "touches", "disjoint", "equals", "covers", "covered_by",
]

TEMPORAL_RELATIONS = [
    "precedes", "meets", "overlaps_with", "overlaps", "finished_by",
    "contains", "starts", "is_equal_to", "started_by", "during",
    "finishes", "overlapped_by", "met_by", "preceded_by",
    "before", "after", "equal",
]

BEARING_KEYWORDS = ["bearing", "direction", "north", "south", "east", "west",
                    "northeast", "northwest", "southeast", "southwest"]

DISTANCE_KEYWORDS = ["within", "distance", "range", "km", "meters", "radius",
                     "how far", "how close", "proximity"]


def extract_relationship(question: str) -> Optional[str]:
    """
    Extract the primary spatial or temporal relationship keyword from the question.

    Returns the first matched relationship string, or None.
    """
    q_lower = question.lower()
    for rel in SPATIAL_RELATIONS + TEMPORAL_RELATIONS:
        if re.search(r'\b' + re.escape(rel.replace("_", r"[\s_]")) + r'\b', q_lower):
            return rel
    return None


# ---------------------------------------------------------------------------
# Task type detection
# ---------------------------------------------------------------------------

# Allen temporal relation names used as standalone dataset directories
# (e.g. STARK_10k/during/, STARK_10k/finishes/, etc.)
_ALLEN_DS_NAMES = frozenset({
    "during", "finishes", "finished_by", "contains", "precedes",
    "meets", "starts", "is_equal_to", "is_met_by", "is_overlapped_by",
    "is_preceded_by", "is_started_by", "overlaps_with",
})

# Complex multi-step tasks that superficially contain spatial/temporal keywords
# but require full chain-of-thought reasoning — no single tool can solve them.
# Route to "none" so the LLM handles the full reasoning chain.
_COMPLEX_DS_NAMES = frozenset({
    "loc_event_spatio", "loc_event_temp",
    "track_event_spatio_online", "track_event_temp_online",
    "spatiotemporal_forecast", "spatiotemporal_impute",
    "temporal_impute", "spatial_impute",
    "route_planning", "subroute_duration",
    "travel_questions", "landmark_questions",
    "intent_pred", "poi_pred",
    "loc_region", "track_region_online",
    "track_range_online", "loc_range_bearing",
    "track_range_bearing_online",
})


def detect_task_type(question: str, dataset_name: str = "") -> str:
    """
    Detect the tool type needed for this question.

    Priority order:
      1. Dataset name hints (fastest, most reliable)
      2. Question text pattern matching

    Returns one of:
      "spatial"          → use shapely only
      "temporal"         → use Allen only
      "spatiotemporal"   → use both shapely + Allen
      "bearing"          → use bearing tool
      "distance"         → use distance tool
      "none"             → no tool needed
    """
    q_lower = question.lower()
    ds_lower = dataset_name.lower()

    # --- Layer 1: dataset name rules ---
    if ds_lower:
        # Complex multi-step tasks — route to none regardless of text content
        if ds_lower in _COMPLEX_DS_NAMES:
            return "none"
        # Compound spatiotemporal tasks (e.g. contains-during) require
        # trajectory segment analysis to compute the event interval before
        # applying Allen algebra. This is beyond simple tool dispatch, so
        # route to "none" and let the LLM handle the full reasoning chain.
        if re.search(r'(point|linestring|polygon).+-.+', ds_lower):
            return "none"
        if any(k in ds_lower for k in ["point", "linestring", "polygon"]):
            return "spatial"
        if "track_bearing" in ds_lower:
            return "bearing"
        if "loc_range" in ds_lower:
            return "distance"
        # Pure Allen interval algebra tasks (e.g. dataset_name == "during")
        if ds_lower in _ALLEN_DS_NAMES:
            return "temporal"

    # --- Layer 2: question text patterns ---
    # Guard: complex multi-step prompts should not be routed to a single tool.
    # These typically start with task context paragraphs before the question.
    has_complex_prompt = bool(re.search(
        r'given information|given a trajectory|given the following|'
        r'forecast|impute|predict.*route|find.*route|plan.*route|'
        r'landmark|point of interest|what is the next|what will happen',
        q_lower
    ))
    if has_complex_prompt:
        return "none"

    has_geometry = bool(re.search(r'\blinestring\b|\bpolygon\b|\bpoint\b', q_lower))
    # _INTERVAL_RE is bracket-only — no false matches on spatial (x,y) coords
    has_interval = bool(_INTERVAL_RE.search(question))
    has_bearing  = any(kw in q_lower for kw in BEARING_KEYWORDS)
    has_distance = any(kw in q_lower for kw in DISTANCE_KEYWORDS)
    has_coord    = bool(_COORD_LIST_RE.search(question) or _SINGLE_POINT_RE.search(question))
    # Allen algebra questions use "(x, y)" notation + temporal keywords
    has_temporal_text = bool(re.search(
        r'temporal relationship|time interval|interval algebra|'
        r'\b(precedes|preceded.by|meets|met.by|overlaps.with|overlapped.by|'
        r'started.by|during|finishes|finished.by|is.equal.to)\b',
        q_lower
    ))
    # Temporal interval: paren-format "(x, y)" only counts when temporal text present
    has_temporal_interval = has_temporal_text and bool(_INTERVAL_BROAD_RE.search(question))

    if has_bearing:
        return "bearing"
    if has_distance and has_coord and not has_interval:
        return "distance"
    if has_temporal_interval:
        return "temporal"
    if has_geometry and has_interval:
        return "none"   # compound task — skip tool, let LLM reason
    if has_geometry or has_coord:
        return "spatial"
    if has_interval:
        return "temporal"

    return "none"


# ---------------------------------------------------------------------------
# Full parse result
# ---------------------------------------------------------------------------

def parse_question(question: str, dataset_name: str = "") -> Dict[str, Any]:
    """
    Parse a STARK question into structured components.

    Returns a dict with keys:
      task_type   : str
      geometries  : List[str]
      intervals   : List[Interval]
      relationship: Optional[str]
      raw         : str  (original question)
    """
    return {
        "task_type":    detect_task_type(question, dataset_name),
        "geometries":   extract_geometries(question),
        "intervals":    extract_intervals(question),
        "relationship": extract_relationship(question),
        "raw":          question,
    }
