"""
SFT Data Generation with Gemini API
====================================
Sends 30 Linestring_Linestring_contains-overlaps_with questions to Gemini,
collects step-by-step reasoning chains, validates GT, and saves the final
SFT dataset in JSONL format (input/output pairs for Qwen3-8B fine-tuning).

Usage:
    pip install google-generativeai
    Set GEMINI_API_KEY in your environment, then run:
    python generate_sft_with_gemini.py

Output:
    sft_dataset.jsonl  — final SFT training data (30 records)
    sft_validation.txt — GT validation report
"""

import json
import os
import time
import argparse
import re

# ─────────────────────────────────────────────────────────────
# 1.  Trajectory definitions (T1 – T10)
# ─────────────────────────────────────────────────────────────
TRAJECTORIES = {
    "T1": {
        "coords": [
            (0.5123, 0.8234), (1.2456, 1.9871), (2.1234, 3.0123), (3.2345, 3.9876),
            (4.1234, 4.7654), (5.0987, 5.3210), (5.9876, 5.6543), (6.7654, 5.7891),
            (7.4321, 5.6789), (8.0123, 5.3456)
        ],
        "timestamps": [0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9],
    },
    "T2": {
        "coords": [
            (2.3451, 7.8901), (2.8765, 6.9012), (3.5432, 6.1234), (4.3210, 5.4567),
            (5.1098, 4.9012), (5.8765, 4.5432), (6.5432, 4.3210), (7.1098, 4.2345),
            (7.5678, 4.2901), (7.9012, 4.4567)
        ],
        "timestamps": [0.0, 1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 8.4, 9.6, 10.8],
    },
    "T3": {
        "coords": [
            (5.0123, 5.0234), (5.3456, 4.2345), (5.6789, 3.5678), (6.0123, 2.9012),
            (6.3456, 2.3456), (6.6789, 1.8901), (7.0123, 1.5456), (7.3456, 1.3012),
            (7.6789, 1.1678), (8.0123, 1.1234)
        ],
        "timestamps": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
    },
    "T4": {
        "coords": [
            (1.1234, 1.1234), (2.2345, 2.3456), (3.3456, 3.4567), (4.4567, 4.2345),
            (5.5678, 4.8901), (6.4321, 5.3456), (7.2109, 5.6789), (7.8765, 5.8901),
            (8.4321, 5.9012), (8.9876, 5.8234)
        ],
        "timestamps": [0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5],
    },
    "T5": {
        "coords": [
            (3.4567, 8.9012), (3.8901, 8.1234), (4.3234, 7.3456), (4.7568, 6.6789),
            (5.1901, 6.1234), (5.6234, 5.6789), (6.0568, 5.3456), (6.4901, 5.1234),
            (6.9234, 5.0123), (7.3568, 5.0234)
        ],
        "timestamps": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    },
    "T6": {
        "coords": [
            (9.0987, 1.2345), (8.4321, 2.1234), (7.7654, 3.0123), (7.0987, 3.8901),
            (6.4321, 4.6789), (5.7654, 5.3456), (5.0987, 5.9012), (4.4321, 6.3456),
            (3.7654, 6.6789), (3.0987, 6.8901)
        ],
        "timestamps": [0.0, 1.3, 2.6, 3.9, 5.2, 6.5, 7.8, 9.1, 10.4, 11.7],
    },
    "T7": {
        "coords": [
            (0.1234, 5.0987), (1.0123, 5.3456), (2.0234, 5.5678), (3.0345, 5.6789),
            (4.0456, 5.7012), (5.0567, 5.6789), (6.0678, 5.5678), (7.0789, 5.3456),
            (8.0890, 5.0234), (9.0901, 4.6012)
        ],
        "timestamps": [0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9],
    },
    "T8": {
        "coords": [
            (4.5678, 9.8765), (5.1234, 9.1234), (5.6789, 8.3456), (6.2345, 7.5678),
            (6.7901, 6.7901), (7.3456, 6.0123), (7.9012, 5.3456), (8.4568, 4.7890),
            (9.0123, 4.3456), (9.5679, 4.0123)
        ],
        "timestamps": [0.0, 1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 8.4, 9.6, 10.8],
    },
    "T9": {
        "coords": [
            (2.1234, 3.4567), (3.2345, 4.3456), (4.1234, 5.1345), (5.0123, 5.7890),
            (5.8901, 6.3234), (6.6789, 6.7456), (7.3567, 7.0345), (7.9234, 7.1901),
            (8.3901, 7.2234), (8.7567, 7.1234)
        ],
        "timestamps": [0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5],
    },
    "T10": {
        "coords": [
            (6.7890, 2.3456), (7.1234, 3.2345), (7.4567, 4.1234), (7.7901, 4.9012),
            (8.1234, 5.5678), (8.4568, 6.1234), (8.7901, 6.5678), (9.1235, 6.9012),
            (9.4568, 7.1234), (9.7902, 7.2345)
        ],
        "timestamps": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    },
}

# ─────────────────────────────────────────────────────────────
# 2.  Question metadata (traj, segment indices, ref interval, GT)
# ─────────────────────────────────────────────────────────────
QUESTIONS_META = [
    # (traj_key, seg_i, seg_j, ref_start, ref_end, gt)
    ("T1",  1, 2, 0.5,  1.8,  1),   # Q01
    ("T1",  4, 5, 6.0,  9.0,  0),   # Q02
    ("T1",  7, 8, 5.0,  8.5,  1),   # Q03
    ("T2",  0, 1, 0.8,  5.0,  1),   # Q04
    ("T2",  5, 6, 0.5,  5.5,  0),   # Q05
    ("T2",  3, 4, 2.0,  6.5,  1),   # Q06
    ("T3",  2, 3, 3.0,  8.0,  1),   # Q07
    ("T3",  6, 7, 0.5,  6.0,  0),   # Q08
    ("T3",  0, 1, 0.5,  3.0,  1),   # Q09
    ("T4",  1, 2, 2.0,  8.0,  1),   # Q10
    ("T4",  7, 8, 0.0,  9.5,  0),   # Q11
    ("T4",  4, 5, 5.0,  7.0,  1),   # Q12
    ("T5",  3, 4, 1.5,  3.5,  1),   # Q13
    ("T5",  0, 1, 2.0,  7.0,  0),   # Q14
    ("T5",  6, 7, 5.5,  9.0,  1),   # Q15
    ("T6",  2, 3, 3.0,  9.0,  1),   # Q16
    ("T6",  5, 6, 0.0,  5.0,  0),   # Q17
    ("T6",  8, 9, 8.0, 12.0,  1),   # Q18
    ("T7",  4, 5, 0.0,  4.8,  1),   # Q19
    ("T7",  7, 8, 3.0,  7.0,  0),   # Q20
    ("T7",  1, 2, 0.5,  5.0,  1),   # Q21
    ("T8",  1, 2, 1.8,  7.0,  1),   # Q22
    ("T8",  6, 7, 0.0,  6.5,  0),   # Q23
    ("T8",  4, 5, 3.0,  5.5,  1),   # Q24
    ("T9",  0, 1, 1.0,  8.0,  1),   # Q25
    ("T9",  5, 6, 0.0,  7.0,  0),   # Q26
    ("T9",  3, 4, 5.0, 12.0,  1),   # Q27
    ("T10", 2, 3, 0.5,  2.5,  1),   # Q28
    ("T10", 8, 9, 0.0,  6.5,  0),   # Q29
    ("T10", 5, 6, 4.0,  7.0,  1),   # Q30
]

# ─────────────────────────────────────────────────────────────
# 3.  STARK system prompt (exact format from benchmark)
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful AI assistant. No coding or tools are allowed when you help users.

Help me answer question regarding spatial relationship in a 2D plane:

Given Information:
    Point: A geometric object with no length or area. Only exists at a single location.
    LineString: A geometric object with length but no area. Consists of connected line segments defined by an ordered set of Points.
    Polygon: A geometric object with both length and area.

    ArcGIS spatial relationships:
    Equals: Geometries must be identical (same type, same coordinates in same order).
    Intersects: Geometries must share at least one point in common.
    Contains: Geometry A contains geometry B if all of B's points are within A, and at least one of B's points is in A's interior (not just boundary).
    Within: Geometry A is within geometry B if all of A's points are within B, and at least one of A's points is in B's interior (not just boundary).
    Crosses: Geometry A crosses geometry B if they share some, but not all, interior points, and the dimension of the shared space is less than the max dimension of either geometry.
    Touches: Geometry A touches geometry B if they share at least one point, and their interiors do not intersect.
    Overlaps: Geometry A overlaps geometry B if they share some but not all points, they have the same dimension, and the shared points form a geometry of the same dimension.

    Allen temporal relationships:
    Before: Interval A ends before interval B starts. (A.end < B.start)
    After: Interval A starts after interval B ends. (A.start > B.end)
    Meets: Interval A ends exactly when interval B starts. (A.end == B.start)
    Met-By: Interval A starts exactly when interval B ends. (A.start == B.end)
    Overlaps: Interval A starts before interval B, and they share some time. (A.start < B.start < A.end < B.end)
    Overlapped-By: Interval B starts before interval A, and they share some time. (B.start < A.start < B.end < A.end)
    Starts: Interval A starts at the same time as interval B but ends before. (A.start == B.start, A.end < B.end)
    Started-By: Interval B starts at the same time as interval A but ends before. (A.start == B.start, B.end < A.end)
    During: Interval A is completely within interval B. (B.start < A.start, A.end < B.end)
    Contains: Interval A completely contains interval B. (A.start < B.start, B.end < A.end)
    Finishes: Interval A ends at the same time as interval B but starts after. (B.start < A.start, A.end == B.end)
    Finished-By: Interval B ends at the same time as interval A but starts after. (A.start < B.start, A.end == B.end)
    Equals: Intervals A and B start and end at exactly the same time. (A.start == B.start, A.end == B.end)

Objective:
Determine whether the time interval during which the EVENT holds has the temporal relationship **overlaps_with** with the reference interval (X, Y)?
EVENT: the following object trajectory has the spatial relationship **contains** with Linestring [P1, P2]

Event interval definition:
Step 1: Read the object trajectory coordinates and corresponding timestamps.
Step 2: Identify the segment of the trajectory that matches the given LineString [P1, P2].
Step 3: The event interval is [timestamp of P1, timestamp of P2] in the object trajectory.
Step 4: Determine if max(event_start, ref_start) < min(event_end, ref_end). If YES → 1. If NO → 0.

overlaps_with means: the intervals share any time in common (i.e., they are not disjoint).
overlaps_with(A, B) = True iff max(A.start, B.start) < min(A.end, B.end)

Answer 1 if answer is Yes. Otherwise, answer 0.
Output Format: [RESULTS_START] [p] [RESULTS_END]"""


def build_question(q_id, traj_key, i, j, ref_start, ref_end):
    """Build the full STARK-format question string for one sample."""
    traj = TRAJECTORIES[traj_key]
    coords = traj["coords"]
    ts = traj["timestamps"]

    p1 = coords[i]
    p2 = coords[j]
    coords_str = "[" + ", ".join(f"({x}, {y})" for x, y in coords) + "]"
    ts_str = "[" + ", ".join(str(t) for t in ts) + "]"

    question = (
        f"Determine whether the time interval during which the EVENT holds has the "
        f"temporal relationship **overlaps_with** with the reference interval ({ref_start:.4f}, {ref_end:.4f})?\n"
        f"EVENT: the following object trajectory has the spatial relationship **contains** "
        f"with Linestring [{p1}, {p2}]\n\n"
        f"Object trajectory: {coords_str}\n"
        f"Timestamp: {ts_str}"
    )
    return question


def build_gemini_prompt(question_text, gt):
    """Wrap the question in a prompt asking Gemini to generate a reasoning chain."""
    return f"""Below is a spatiotemporal reasoning question and its verified correct answer.
Please provide a detailed, step-by-step reasoning chain that leads to this answer.
Think carefully about each step. Your response must end with: [RESULTS_START] [{gt}] [RESULTS_END]

---

{SYSTEM_PROMPT}

{question_text}

---

The correct answer is: {gt}

Please reason step by step, showing:
1. Which segment of the trajectory matches the given LineString (identify the two coordinate points).
2. The timestamps of those two points → this is the event interval [event_start, event_end].
3. Compare with the reference interval: compute max(event_start, ref_start) and min(event_end, ref_end).
4. If max(...) < min(...), the intervals overlap → answer is 1. Otherwise → answer is 0.
5. Write your final answer as: [RESULTS_START] [{gt}] [RESULTS_END]
"""


def verify_gt(event_start, event_end, ref_start, ref_end, expected_gt):
    """Recompute GT analytically and assert it matches expected."""
    overlap = max(event_start, ref_start) < min(event_end, ref_end)
    computed = 1 if overlap else 0
    assert computed == expected_gt, (
        f"GT mismatch: computed={computed}, expected={expected_gt}, "
        f"event=[{event_start},{event_end}] ref=[{ref_start},{ref_end}]"
    )
    return computed


def extract_answer_from_response(response_text):
    """Extract the integer answer from [RESULTS_START] [X] [RESULTS_END]."""
    m = re.search(r'\[RESULTS_START\]\s*\[(\d+)\]\s*\[RESULTS_END\]', response_text)
    if m:
        return int(m.group(1))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", default=None, help="Optional override; prefer GEMINI_API_KEY")
    parser.add_argument("--model", default="gemini-2.0-flash", help="Gemini model name")
    parser.add_argument("--output", default="sft_dataset.jsonl", help="Output JSONL file")
    parser.add_argument("--dry_run", action="store_true", help="Print prompts without calling API")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between API calls")
    args = parser.parse_args()

    if not args.dry_run:
        import google.generativeai as genai
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            parser.error("Set GEMINI_API_KEY before running API generation.")
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(args.model)

    records = []
    validation_lines = ["=== Ground Truth Validation ===\n"]

    for q_idx, (traj_key, i, j, ref_start, ref_end, gt) in enumerate(QUESTIONS_META, 1):
        traj = TRAJECTORIES[traj_key]
        event_start = traj["timestamps"][i]
        event_end   = traj["timestamps"][j]

        # Verify GT analytically
        computed_gt = verify_gt(event_start, event_end, ref_start, ref_end, gt)
        val_line = (
            f"Q{q_idx:02d} [{traj_key} seg{i}-{j}]: "
            f"event=[{event_start},{event_end}] ref=[{ref_start},{ref_end}] "
            f"-> GT={computed_gt} OK"
        )
        print(val_line)
        validation_lines.append(val_line)

        # Build the STARK-format question
        question_text = build_question(q_idx, traj_key, i, j, ref_start, ref_end)
        gemini_prompt = build_gemini_prompt(question_text, gt)

        if args.dry_run:
            print(f"\n{'='*60}")
            print(f"Q{q_idx:02d} PROMPT:")
            print(gemini_prompt[:500] + "...\n")
            reasoning_chain = f"[DRY RUN] Step-by-step reasoning for Q{q_idx:02d}"
        else:
            print(f"  Calling Gemini for Q{q_idx:02d}...")
            response = model.generate_content(gemini_prompt)
            reasoning_chain = response.text

            # Validate Gemini's answer
            gemini_answer = extract_answer_from_response(reasoning_chain)
            if gemini_answer is None:
                print(f"  WARNING Q{q_idx:02d}: Could not extract answer from response")
            elif gemini_answer != gt:
                print(f"  WARNING Q{q_idx:02d}: Gemini answered {gemini_answer}, expected {gt}")
            else:
                print(f"  Q{q_idx:02d}: Gemini answer matches GT ({gt}) ✓")

            time.sleep(args.delay)

        # Assemble SFT record
        # Format: {"instruction": system+question, "output": reasoning_chain}
        record = {
            "id": f"Q{q_idx:02d}",
            "task": "Linestring_Linestring_contains-overlaps_with",
            "trajectory": traj_key,
            "segment": [i, j],
            "event_interval": [event_start, event_end],
            "reference_interval": [ref_start, ref_end],
            "gt": gt,
            "instruction": SYSTEM_PROMPT + "\n\n" + question_text,
            "output": reasoning_chain,
        }
        records.append(record)

    # Save JSONL
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(records)} records to {args.output}")

    # Save validation report
    with open("sft_validation.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(validation_lines))
    print("Saved validation report to sft_validation.txt")

    # Summary
    gt_1 = sum(1 for r in records if r["gt"] == 1)
    gt_0 = sum(1 for r in records if r["gt"] == 0)
    print(f"\nDataset summary: {len(records)} total, GT=1: {gt_1}, GT=0: {gt_0}")


if __name__ == "__main__":
    main()
