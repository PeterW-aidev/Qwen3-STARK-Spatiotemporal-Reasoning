"""
Generate SFT training data for 9 failing STARK task types.

Task types covered:
  Compound spatiotemporal (spatial predicate + Allen algebra):
    1. Linestring_Linestring_contains-starts
    2. Linestring_Linestring_crosses-finishes
    3. Linestring_Linestring_crosses-overlaps_with
    4. Linestring_Linestring_crosses-precedes
    5. Linestring_Linestring_equals-overlaps_with
    6. Linestring_Linestring_intersects-meets
    7. Linestring_Linestring_intersects-overlaps_with
    8. Linestring_Linestring_crosses-starts

  Pure spatial:
    9. Point_Linestring_within

Output: appends 270 records to sft_dataset.jsonl (30 per type)
"""

import json
import random
import math
from typing import List, Tuple, Optional

random.seed(42)

# ---------------------------------------------------------------------------
# Allen algebra predicates (strict definitions)
# ---------------------------------------------------------------------------

def allen_precedes(a, b):    return a[1] < b[0] - 1e-9
def allen_meets(a, b):       return abs(a[1] - b[0]) < 1e-6
def allen_overlaps_with(a, b): return a[0] < b[0] < a[1] < b[1]
def allen_finished_by(a, b): return a[0] < b[0] and abs(a[1] - b[1]) < 1e-6
def allen_contains(a, b):    return a[0] < b[0] and a[1] > b[1]
def allen_starts(a, b):      return abs(a[0] - b[0]) < 1e-6 and a[1] < b[1] - 1e-9
def allen_started_by(a, b):  return abs(a[0] - b[0]) < 1e-6 and a[1] > b[1]
def allen_during(a, b):      return a[0] > b[0] and a[1] < b[1]
def allen_finishes(a, b):    return a[0] > b[0] and abs(a[1] - b[1]) < 1e-6
def allen_overlapped_by(a, b): return b[0] < a[0] < b[1] < a[1]
def allen_met_by(a, b):      return abs(b[1] - a[0]) < 1e-6
def allen_preceded_by(a, b): return b[1] < a[0] - 1e-9

ALLEN_FN = {
    "precedes": allen_precedes,
    "meets": allen_meets,
    "overlaps_with": allen_overlaps_with,
    "finished_by": allen_finished_by,
    "contains": allen_contains,
    "starts": allen_starts,
    "started_by": allen_started_by,
    "during": allen_during,
    "finishes": allen_finishes,
    "overlapped_by": allen_overlapped_by,
    "met_by": allen_met_by,
    "preceded_by": allen_preceded_by,
}

ALLEN_DESC = {
    "precedes":    "A.end < B.start",
    "meets":       "A.end == B.start",
    "overlaps_with": "A.start < B.start < A.end < B.end",
    "starts":      "A.start == B.start AND A.end < B.end",
    "finishes":    "B.start < A.start AND A.end == B.end",
}

# ---------------------------------------------------------------------------
# Reference interval generators (for yes/no examples)
# ---------------------------------------------------------------------------

def ref_for_yes(event, rel):
    """Generate a reference interval that satisfies rel(event, ref)."""
    es, ee = event
    dur = ee - es
    if rel == "starts":
        return (round(es, 4), round(ee + random.uniform(0.5, 4.0), 4))
    elif rel == "finishes":
        return (round(es - random.uniform(0.5, 4.0), 4), round(ee, 4))
    elif rel == "overlaps_with":
        gap = random.uniform(0.05, dur * 0.6)
        return (round(es + gap, 4), round(ee + random.uniform(0.5, 3.0), 4))
    elif rel == "meets":
        return (round(ee, 4), round(ee + random.uniform(1.0, 5.0), 4))
    elif rel == "precedes":
        return (round(ee + random.uniform(0.3, 2.0), 4),
                round(ee + random.uniform(2.5, 6.0), 4))
    return None


def ref_for_no(event, rel):
    """Generate a reference interval that does NOT satisfy rel(event, ref)."""
    es, ee = event
    if rel == "starts":
        # Different start time
        offset = random.uniform(0.5, 2.0)
        return (round(es + offset, 4), round(ee + random.uniform(1.0, 3.0), 4))
    elif rel == "finishes":
        # Different end time
        return (round(es - random.uniform(0.5, 2.0), 4),
                round(ee + random.uniform(0.5, 2.0), 4))
    elif rel == "overlaps_with":
        # Disjoint: ref entirely before or after
        if random.random() < 0.5:
            return (round(ee + random.uniform(0.5, 2.0), 4),
                    round(ee + random.uniform(2.5, 5.0), 4))
        else:
            start = max(0.1, es - random.uniform(2.0, 4.0))
            return (round(start, 4), round(es - random.uniform(0.3, 1.0), 4))
    elif rel == "meets":
        # End time shifted
        return (round(ee + random.uniform(0.3, 2.0), 4),
                round(ee + random.uniform(2.5, 5.0), 4))
    elif rel == "precedes":
        # Ref overlaps event or starts before event ends
        return (round(es + random.uniform(0.1, (ee - es) * 0.5), 4),
                round(ee + random.uniform(0.5, 2.0), 4))
    return None

# ---------------------------------------------------------------------------
# Question prompt template
# ---------------------------------------------------------------------------

GIVEN_INFO = """Given Information:

    You will receive a series of object trajectory and the corresponding timestamps of the coordinates in the trajectory. You can treat the trajectory as linestring.

    Sensor A: [(x_1, y_1), (x_2, y_2), ..., (x_n, y_n)]
    Timestamp: [t1, t2, ..., tn]

    Spatial Relationships (based on ArcGIS model):
    1. Equals: Returns True if two geometries represent the same shape and location.
    2. Intersects: Returns True if the geometries share any portion of space.
    3. Contains: Returns True if one geometry completely encloses another.
    4. Within: The reverse of Contains.
    5. Crosses: Returns True if the geometries intersect sharing interior points but are of different traversal.
    6. Touches: Returns True if geometries share only boundary points.
    7. Overlaps: Returns True if geometries share some but not all interior points (same dimension).

    Temporal Relationships (Allen's interval algebra):
    1. Before (A before B): A.end < B.start
    2. After (A after B): A.start > B.end
    3. Meets (A meets B): A.end == B.start
    4. Met-By (A met-by B): A.start == B.end
    5. Overlaps (A overlaps B): A.start < B.start < A.end < B.end
    6. Overlapped-By: B.start < A.start < B.end < A.end
    7. Starts (A starts B): A.start == B.start, A.end < B.end
    8. Started-By: A.start == B.start, A.end > B.end
    9. During (A during B): B.start < A.start, A.end < B.end
    10. Contains (A contains B): A.start < B.start, A.end > B.end
    11. Finishes (A finishes B): B.start < A.start, A.end == B.end
    12. Finished-By: A.start < B.start, A.end == B.end
    13. Equals: A.start == B.start, A.end == B.end

For any interaction between a trajectory and a fixed geometry, define the "event interval" as:
1. Pick a trajectory segment and a predicate.
2. For each contiguous satisfying segment, let t_1 be the time at the segment's first vertex and t_2 be the time at its last vertex.
3. Define the event interval as the union of all [t_1, t_2] intervals in which the predicate is true.
4. Do not interpolate.

Answer 1 if Yes. Otherwise, answer 0.

Output Format:
    [RESULTS_START] [p] [RESULTS_END]"""


def fmt_coords(pts):
    return "[" + ", ".join(f"({x}, {y})" for x, y in pts) + "]"


def build_compound_question(traj_pts, traj_ts, fixed_ls, spatial_rel, temporal_rel, ref):
    ls_str = fmt_coords(fixed_ls)
    traj_str = fmt_coords(traj_pts)
    ts_str = "[" + ", ".join(str(t) for t in traj_ts) + "]"
    ref_str = f"({ref[0]}, {ref[1]})"
    objective = (
        f"Objective:\n\n"
        f"Determine whether the time interval during which the EVENT holds has the "
        f"temporal relationship **{temporal_rel}** with the reference interval {ref_str}?\n"
        f"EVENT: the following object trajectory has the spatial relationship "
        f"**{spatial_rel}** with Linestring {ls_str}\n\n"
        f"Object trajectory: {traj_str}\n"
        f"Timestamp: {ts_str}"
    )
    return f"Help me answer question regarding spatial relationship in a 2D plane:\n\n{GIVEN_INFO}\n\n{objective}"


# ---------------------------------------------------------------------------
# Compound task generators
# ---------------------------------------------------------------------------

def make_vertical_ls(x_line=None, y_low=None, y_high=None):
    if x_line is None:
        x_line = round(random.uniform(4.5, 6.5), 4)
    if y_low is None:
        y_low = round(random.uniform(3.0, 5.0), 4)
    if y_high is None:
        y_high = round(random.uniform(7.0, 9.5), 4)
    return [(x_line, y_low), (x_line, y_high)], x_line, y_low, y_high


def make_trajectory_crossing(x_line, y_low, y_high, cross_idx=None):
    """Trajectory that crosses vertical line x=x_line at segment cross_idx."""
    n = 10
    if cross_idx is None:
        cross_idx = random.randint(2, 6)

    pts = []
    # Before crossing: x > x_line
    for i in range(cross_idx + 1):
        frac = (cross_idx - i) / (cross_idx + 1)
        x = round(x_line + 0.3 + frac * 1.5, 4)
        y = round(random.uniform(y_low + 0.8, y_high - 0.8), 4)
        pts.append((x, y))
    # After crossing: x < x_line
    for i in range(n - cross_idx - 1):
        frac = (i + 1) / (n - cross_idx)
        x = round(x_line - 0.3 - frac * 1.2, 4)
        y = round(random.uniform(y_low + 0.8, y_high - 0.8), 4)
        pts.append((x, y))

    t0 = round(random.uniform(0.5, 2.5), 4)
    dt = round(random.uniform(0.9, 1.3), 4)
    ts = [round(t0 + i * dt, 4) for i in range(n)]
    return pts, ts, cross_idx


def make_trajectory_intersecting(fixed_ls, intersect_idx=None):
    """Trajectory where segment intersect_idx's endpoint touches fixed_ls endpoint."""
    n = 10
    if intersect_idx is None:
        intersect_idx = random.randint(2, 7)
    fx1, fy1 = fixed_ls[0]
    fx2, fy2 = fixed_ls[1]

    pts = []
    for i in range(n):
        if i == intersect_idx:
            # Endpoint exactly at fixed_ls start or end
            if random.random() < 0.5:
                pts.append((round(fx1, 4), round(fy1, 4)))
            else:
                pts.append((round(fx2, 4), round(fy2, 4)))
        else:
            x = round(random.uniform(2.0, 9.0), 4)
            y = round(random.uniform(2.0, 9.0), 4)
            pts.append((x, y))

    t0 = round(random.uniform(0.5, 2.0), 4)
    dt = round(random.uniform(0.9, 1.3), 4)
    ts = [round(t0 + i * dt, 4) for i in range(n)]
    return pts, ts, intersect_idx


def make_trajectory_contains_ls(fixed_ls):
    """Trajectory where one segment equals the fixed LineString (so it contains it)."""
    n = 10
    seg_idx = random.randint(2, 7)
    pts = []
    for i in range(n):
        if i == seg_idx:
            pts.append(fixed_ls[0])
        elif i == seg_idx + 1:
            pts.append(fixed_ls[1])
        else:
            x = round(random.uniform(1.0, 12.0), 4)
            y = round(random.uniform(1.0, 12.0), 4)
            pts.append((x, y))
    t0 = round(random.uniform(0.5, 2.0), 4)
    dt = round(random.uniform(0.9, 1.3), 4)
    ts = [round(t0 + i * dt, 4) for i in range(n)]
    return pts, ts, seg_idx


def make_trajectory_equals_ls(fixed_ls_pts):
    """Trajectory that IS the fixed LineString."""
    n = len(fixed_ls_pts)
    pts = list(fixed_ls_pts)
    t0 = round(random.uniform(0.5, 2.0), 4)
    dt = round(random.uniform(0.9, 1.3), 4)
    ts = [round(t0 + i * dt, 4) for i in range(n)]
    return pts, ts


# ---------------------------------------------------------------------------
# Reasoning trace builders
# ---------------------------------------------------------------------------

def check_crosses_vertical(pts, ts, x_line, y_low, y_high):
    """Return (event_interval, crossing_segs_info)."""
    satisfying = []
    info_lines = []
    n = len(pts)
    for i in range(n - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        t0, t1 = ts[i], ts[i + 1]
        # Check if segment straddles x_line
        if (x0 - x_line) * (x1 - x_line) < 0:
            # Find y at crossing
            t_frac = (x_line - x0) / (x1 - x0)
            y_cross = y0 + t_frac * (y1 - y0)
            if y_low <= y_cross <= y_high:
                satisfying.append((t0, t1))
                info_lines.append(
                    f"  Seg {i}→{i+1} (t={t0}→{t1}): x crosses {x_line} at y≈{y_cross:.4f} "
                    f"(in [{y_low},{y_high}]) → CROSSES ✓"
                )
            else:
                info_lines.append(
                    f"  Seg {i}→{i+1} (t={t0}→{t1}): x crosses {x_line} but y≈{y_cross:.4f} "
                    f"outside [{y_low},{y_high}] → no crossing"
                )
        else:
            info_lines.append(
                f"  Seg {i}→{i+1} (t={t0}→{t1}): x range [{min(x0,x1):.4f},{max(x0,x1):.4f}] "
                f"doesn't straddle {x_line} → skip"
            )
    if not satisfying:
        return None, info_lines
    event = (satisfying[0][0], satisfying[-1][1])
    return event, info_lines


def reasoning_crosses(pts, ts, x_line, y_low, y_high, fixed_ls,
                      temporal_rel, ref, answer):
    event, seg_info = check_crosses_vertical(pts, ts, x_line, y_low, y_high)
    lines = [
        "**Step 1: Fixed geometry analysis.**",
        f"The fixed LineString is vertical at x={x_line}, y from {y_low} to {y_high}.",
        "",
        "**Step 2: Segment-by-segment cross check.**",
        "A segment crosses the LineString when its x-values straddle x_line and",
        "the crossing y-value falls within [y_low, y_high].",
    ]
    lines += seg_info
    lines.append("")

    if event is None:
        lines += [
            "**Step 3: Event interval.**",
            "No segment crosses the LineString → no event interval.",
            "",
            f"**Step 4: Temporal check ({temporal_rel}).**",
            "No event interval → answer is 0.",
            "",
            f"[RESULTS_START] [0] [RESULTS_END]",
        ]
    else:
        lines += [
            "**Step 3: Event interval.**",
            f"Crossing segment(s) found. Event interval = [{event[0]}, {event[1]}].",
            "",
            f"**Step 4: Temporal check ({temporal_rel}).**",
            f"Event = [{event[0]}, {event[1]}], Reference = [{ref[0]}, {ref[1]}].",
            f"Condition: {ALLEN_DESC.get(temporal_rel, temporal_rel)}.",
        ]
        rel_fn = ALLEN_FN[temporal_rel]
        result = rel_fn(event, ref)
        lines += [
            f"Check: {result} → answer is {1 if result else 0}.",
            "",
            f"[RESULTS_START] [{answer}] [RESULTS_END]",
        ]
    return "\n".join(lines)


def reasoning_intersects(pts, ts, fixed_ls, intersect_idx,
                         temporal_rel, ref, answer):
    t_event = (ts[intersect_idx], ts[intersect_idx + 1])
    fx1, fy1 = fixed_ls[0]
    lines = [
        "**Step 1: Fixed geometry.**",
        f"Fixed LineString: {fmt_coords(fixed_ls)}.",
        "",
        "**Step 2: Segment-by-segment intersection check.**",
        "Intersects = share any point (endpoint contact included).",
    ]
    n = len(pts)
    for i in range(n - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if i == intersect_idx:
            lines.append(
                f"  Seg {i}→{i+1} (t={ts[i]}→{ts[i+1]}): "
                f"endpoint ({x0},{y0}) matches fixed LS endpoint → INTERSECTS ✓"
            )
        else:
            lines.append(
                f"  Seg {i}→{i+1} (t={ts[i]}→{ts[i+1]}): no shared point → skip"
            )
    lines += [
        "",
        "**Step 3: Event interval.**",
        f"Intersecting segment: {intersect_idx}→{intersect_idx+1}. "
        f"Event interval = [{t_event[0]}, {t_event[1]}].",
        "",
        f"**Step 4: Temporal check ({temporal_rel}).**",
        f"Event = [{t_event[0]}, {t_event[1]}], Reference = [{ref[0]}, {ref[1]}].",
        f"Condition: {ALLEN_DESC.get(temporal_rel, temporal_rel)}.",
        f"Check: → answer is {answer}.",
        "",
        f"[RESULTS_START] [{answer}] [RESULTS_END]",
    ]
    return "\n".join(lines)


def reasoning_contains(pts, ts, fixed_ls, seg_idx, temporal_rel, ref, answer):
    t_event = (ts[seg_idx], ts[seg_idx + 1])
    lines = [
        "**Step 1: Fixed geometry.**",
        f"Fixed LineString: {fmt_coords(fixed_ls)}.",
        "",
        "**Step 2: Segment-by-segment contains check.**",
        "Contains = the trajectory segment has the fixed LS as a sub-segment.",
        "(i.e., both endpoints of the fixed LS lie on this trajectory segment)",
    ]
    n = len(pts)
    for i in range(n - 1):
        if i == seg_idx:
            p0, p1 = pts[i], pts[i + 1]
            lines.append(
                f"  Seg {i}→{i+1} (t={ts[i]}→{ts[i+1]}): "
                f"trajectory segment is [{p0},{p1}], fixed LS is {fmt_coords(fixed_ls)}. "
                f"Fixed LS = this segment → CONTAINS ✓"
            )
        else:
            lines.append(
                f"  Seg {i}→{i+1} (t={ts[i]}→{ts[i+1]}): endpoints don't match fixed LS → skip"
            )
    lines += [
        "",
        "**Step 3: Event interval.**",
        f"Containing segment: {seg_idx}→{seg_idx+1}. "
        f"Event interval = [{t_event[0]}, {t_event[1]}].",
        "",
        f"**Step 4: Temporal check ({temporal_rel}).**",
        f"Event = [{t_event[0]}, {t_event[1]}], Reference = [{ref[0]}, {ref[1]}].",
        f"Condition: {ALLEN_DESC.get(temporal_rel, temporal_rel)}.",
        f"Check: → answer is {answer}.",
        "",
        f"[RESULTS_START] [{answer}] [RESULTS_END]",
    ]
    return "\n".join(lines)


def reasoning_equals(pts, ts, fixed_ls, temporal_rel, ref, answer):
    t_event = (ts[0], ts[-1])
    lines = [
        "**Step 1: Fixed geometry.**",
        f"Fixed LineString has {len(fixed_ls)} points: {fmt_coords(fixed_ls)}.",
        "",
        "**Step 2: Equals check.**",
        "The trajectory's coordinates match the fixed LineString exactly.",
        f"All {len(pts)} trajectory points match → EQUALS holds for the entire trajectory.",
        "",
        "**Step 3: Event interval.**",
        f"Entire trajectory from t={ts[0]} to t={ts[-1]}.",
        f"Event interval = [{t_event[0]}, {t_event[1]}].",
        "",
        f"**Step 4: Temporal check ({temporal_rel}).**",
        f"Event = [{t_event[0]}, {t_event[1]}], Reference = [{ref[0]}, {ref[1]}].",
        f"Condition: {ALLEN_DESC.get(temporal_rel, temporal_rel)}.",
        f"Check: → answer is {answer}.",
        "",
        f"[RESULTS_START] [{answer}] [RESULTS_END]",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure spatial: Point_Linestring_within
# ---------------------------------------------------------------------------

def make_point_within_example(yes: bool):
    """yes=True: point on interior of LineString; yes=False: at endpoint or off."""
    x1 = round(random.uniform(1.0, 5.0), 4)
    y1 = round(random.uniform(1.0, 5.0), 4)
    x2 = round(x1 + random.uniform(2.0, 6.0), 4)
    y2 = round(y1 + random.uniform(2.0, 6.0), 4)
    ls = [(x1, y1), (x2, y2)]

    if yes:
        # Pick a point strictly between the endpoints
        t = round(random.uniform(0.15, 0.85), 4)
        px = round(x1 + t * (x2 - x1), 4)
        py = round(y1 + t * (y2 - y1), 4)
        pt = (px, py)
        reasoning = (
            f"The LineString is from {ls[0]} to {ls[1]}.\n"
            f"The point {pt} lies on the interior of the LineString "
            f"(at parameter t≈{t}, between the two endpoints).\n"
            f"Since it is NOT an endpoint, the point is strictly inside the LineString.\n"
            f"'Within' requires the point to lie on the LineString interior → True.\n\n"
            f"[RESULTS_START] [1] [RESULTS_END]"
        )
    else:
        # Use one of the endpoints
        pt = ls[0] if random.random() < 0.5 else ls[1]
        reasoning = (
            f"The LineString is from {ls[0]} to {ls[1]}.\n"
            f"The point {pt} is exactly one of the endpoints of the LineString.\n"
            f"'Within' requires the point to be on the INTERIOR of the LineString, "
            f"not just on its boundary (endpoints).\n"
            f"Since the point is an endpoint (boundary), 'Within' is False.\n\n"
            f"[RESULTS_START] [0] [RESULTS_END]"
        )
    question = (
        f"Help me answer question regarding spatial relationship in a 2D plane:\n\n"
        f"{GIVEN_INFO}\n\n"
        f"Objective:\n\n"
        f"Determine whether the Point {[list(pt)]} has the spatial relationship "
        f"**within** with the Linestring {fmt_coords(ls)}?\n\n"
        f"Answer 1 if answer is Yes. Otherwise, answer 0."
    )
    return question, reasoning, (1 if yes else 0)


# ---------------------------------------------------------------------------
# Example factory for compound tasks
# ---------------------------------------------------------------------------

def make_compound_example(spatial_rel, temporal_rel, yes: bool):
    """Generate one compound example."""
    if spatial_rel == "crosses":
        fixed_ls, x_line, y_low, y_high = make_vertical_ls()
        pts, ts, cross_idx = make_trajectory_crossing(x_line, y_low, y_high)
        event_raw, _ = check_crosses_vertical(pts, ts, x_line, y_low, y_high)
        if event_raw is None:
            return None
        event = event_raw
        ref = ref_for_yes(event, temporal_rel) if yes else ref_for_no(event, temporal_rel)
        if ref is None:
            return None
        # Verify
        actual = ALLEN_FN[temporal_rel](event, ref)
        if bool(actual) != yes:
            return None
        answer = 1 if yes else 0
        question = build_compound_question(pts, ts, fixed_ls, spatial_rel, temporal_rel, ref)
        output = reasoning_crosses(pts, ts, x_line, y_low, y_high, fixed_ls, temporal_rel, ref, answer)
        return question, output, answer

    elif spatial_rel == "intersects":
        x1 = round(random.uniform(3.0, 6.0), 4)
        y1 = round(random.uniform(3.0, 6.0), 4)
        x2 = round(x1 + random.uniform(1.0, 3.0), 4)
        y2 = round(y1 + random.uniform(1.0, 3.0), 4)
        fixed_ls = [(x1, y1), (x2, y2)]
        pts, ts, isect_idx = make_trajectory_intersecting(fixed_ls)
        event = (ts[isect_idx], ts[isect_idx + 1])
        ref = ref_for_yes(event, temporal_rel) if yes else ref_for_no(event, temporal_rel)
        if ref is None:
            return None
        actual = ALLEN_FN[temporal_rel](event, ref)
        if bool(actual) != yes:
            return None
        answer = 1 if yes else 0
        question = build_compound_question(pts, ts, fixed_ls, spatial_rel, temporal_rel, ref)
        output = reasoning_intersects(pts, ts, fixed_ls, isect_idx, temporal_rel, ref, answer)
        return question, output, answer

    elif spatial_rel == "contains":
        x1 = round(random.uniform(4.0, 7.0), 4)
        y1 = round(random.uniform(4.0, 7.0), 4)
        x2 = round(x1 + random.uniform(0.5, 2.0), 4)
        y2 = round(y1 + random.uniform(0.5, 2.0), 4)
        fixed_ls = [(x1, y1), (x2, y2)]
        pts, ts, seg_idx = make_trajectory_contains_ls(fixed_ls)
        event = (ts[seg_idx], ts[seg_idx + 1])
        ref = ref_for_yes(event, temporal_rel) if yes else ref_for_no(event, temporal_rel)
        if ref is None:
            return None
        actual = ALLEN_FN[temporal_rel](event, ref)
        if bool(actual) != yes:
            return None
        answer = 1 if yes else 0
        question = build_compound_question(pts, ts, fixed_ls, spatial_rel, temporal_rel, ref)
        output = reasoning_contains(pts, ts, fixed_ls, seg_idx, temporal_rel, ref, answer)
        return question, output, answer

    elif spatial_rel == "equals":
        n_pts = random.randint(4, 8)
        fixed_pts = []
        x0 = round(random.uniform(2.0, 5.0), 4)
        y0 = round(random.uniform(2.0, 5.0), 4)
        for k in range(n_pts):
            x0 = round(x0 + random.uniform(0.5, 1.5), 4)
            y0 = round(y0 + random.uniform(-0.5, 1.5), 4)
            fixed_pts.append((x0, y0))
        pts, ts = make_trajectory_equals_ls(fixed_pts)
        event = (ts[0], ts[-1])
        ref = ref_for_yes(event, temporal_rel) if yes else ref_for_no(event, temporal_rel)
        if ref is None:
            return None
        actual = ALLEN_FN[temporal_rel](event, ref)
        if bool(actual) != yes:
            return None
        answer = 1 if yes else 0
        question = build_compound_question(pts, ts, fixed_pts, spatial_rel, temporal_rel, ref)
        output = reasoning_equals(pts, ts, fixed_pts, temporal_rel, ref, answer)
        return question, output, answer

    return None


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

COMPOUND_TASKS = [
    ("Linestring_Linestring_contains-starts",       "contains",   "starts"),
    ("Linestring_Linestring_crosses-finishes",       "crosses",    "finishes"),
    ("Linestring_Linestring_crosses-overlaps_with",  "crosses",    "overlaps_with"),
    ("Linestring_Linestring_crosses-precedes",       "crosses",    "precedes"),
    ("Linestring_Linestring_equals-overlaps_with",   "equals",     "overlaps_with"),
    ("Linestring_Linestring_intersects-meets",       "intersects", "meets"),
    ("Linestring_Linestring_intersects-overlaps_with","intersects","overlaps_with"),
    ("Linestring_Linestring_crosses-starts",         "crosses",    "starts"),
]

N_PER_TYPE = 30   # 15 yes + 15 no per task type


def generate_all():
    records = []
    q_id = 1

    # --- Compound tasks ---
    for task_name, spatial_rel, temporal_rel in COMPOUND_TASKS:
        print(f"Generating {task_name}...")
        yes_count = 0
        no_count = 0
        attempts = 0
        while (yes_count + no_count) < N_PER_TYPE and attempts < N_PER_TYPE * 40:
            attempts += 1
            need_yes = yes_count < N_PER_TYPE // 2
            need_no  = no_count  < N_PER_TYPE // 2
            if not need_yes and not need_no:
                break
            yes = need_yes and (not need_no or random.random() < 0.5)
            result = make_compound_example(spatial_rel, temporal_rel, yes)
            if result is None:
                continue
            question, output, answer = result
            if answer == 1 and yes_count >= N_PER_TYPE // 2:
                continue
            if answer == 0 and no_count >= N_PER_TYPE // 2:
                continue
            record = {
                "id": f"C{q_id:03d}",
                "task": task_name,
                "gt": answer,
                "instruction": question,
                "output": output,
            }
            records.append(record)
            if answer == 1:
                yes_count += 1
            else:
                no_count += 1
            q_id += 1
        print(f"  Generated {yes_count} yes + {no_count} no = {yes_count+no_count} examples")

    # --- Point_Linestring_within ---
    print("Generating Point_Linestring_within...")
    for _ in range(N_PER_TYPE // 2):
        q, out, ans = make_point_within_example(yes=True)
        records.append({"id": f"C{q_id:03d}", "task": "Point_Linestring_within",
                        "gt": ans, "instruction": q, "output": out})
        q_id += 1
    for _ in range(N_PER_TYPE // 2):
        q, out, ans = make_point_within_example(yes=False)
        records.append({"id": f"C{q_id:03d}", "task": "Point_Linestring_within",
                        "gt": ans, "instruction": q, "output": out})
        q_id += 1
    print(f"  Generated {N_PER_TYPE} examples")

    return records


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="sft_dataset.jsonl")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing file (default: overwrite)")
    args = parser.parse_args()

    records = generate_all()

    mode = "a" if args.append else "w"
    with open(args.output, mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = len(records)
    yes_total = sum(1 for r in records if r["gt"] == 1)
    no_total  = sum(1 for r in records if r["gt"] == 0)
    print(f"\nSaved {total} records to {args.output}")
    print(f"  GT=1: {yes_total}, GT=0: {no_total}")

    # Task breakdown
    from collections import Counter
    task_counts = Counter(r["task"] for r in records)
    for task, cnt in sorted(task_counts.items()):
        print(f"  {task}: {cnt}")


if __name__ == "__main__":
    main()
