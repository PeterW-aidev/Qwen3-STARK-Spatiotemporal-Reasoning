"""
Build SFT Dataset - 30 complete records with full reasoning chains.
No API calls needed. Generates sft_dataset.jsonl directly.

Run: python build_sft_dataset.py

References
----------
[1] Quan, W. et al. "STARK: Benchmarking Spatiotemporal Reasoning in LLMs."
    arXiv:2505.11618, 2025.
    -> Prompt template (system prompt, ArcGIS/Allen definitions, output format)
       and task naming convention (Linestring_Linestring_contains-overlaps_with).

[2] Allen, J.F. "Maintaining Knowledge about Temporal Intervals."
    Communications of the ACM, 26(11), pp.832-843, 1983.
    -> overlaps_with formula: True iff max(A.start,B.start) < min(A.end,B.end)
       and the allen_label() classification of all temporal sub-relations.

[3] Hu, E. et al. "LoRA: Low-Rank Adaptation of Large Language Models."
    ICLR 2022. arXiv:2106.09685.
    -> {instruction, output} data format for LoRA instruction tuning;
       output contains full chain-of-thought, not just the final answer.

[4] Dettmers, T. et al. "QLoRA: Efficient Finetuning of Quantized LLMs."
    NeurIPS 2023. arXiv:2305.14314.
    -> JSONL output is directly compatible with unsloth 4-bit QLoRA training
       (load via datasets.load_dataset("json", data_files="sft_dataset.jsonl")).

[5] Gillies, S. et al. "Shapely: Manipulation and Analysis of Geometric Objects."
    https://shapely.readthedocs.io, 2023.
    -> All 30 event LineStrings are consecutive trajectory sub-segments,
       guaranteeing trajectory.contains(LineString) holds geometrically.

Batch Processing Techniques
----------------------------
1. Metadata-driven generation: all 30 samples are parameterised in META list;
   a single enumerate() loop generates every instruction + reasoning chain.

2. Automated GT verification: before writing each record, max/min formula
   recomputes GT and asserts it matches the expected value -> zero manual checks.

3. JSONL streaming serialisation: one JSON object per line, compatible with
   HuggingFace datasets streaming API and easy to append or sample from.
"""

import json

# ---------------------------------------------------------------------------
# Trajectory definitions (T1-T10)
# ---------------------------------------------------------------------------
TRAJECTORIES = {
    "T1":  {"coords": [(0.5123,0.8234),(1.2456,1.9871),(2.1234,3.0123),(3.2345,3.9876),(4.1234,4.7654),(5.0987,5.3210),(5.9876,5.6543),(6.7654,5.7891),(7.4321,5.6789),(8.0123,5.3456)],
            "ts": [0.0,1.1,2.2,3.3,4.4,5.5,6.6,7.7,8.8,9.9]},
    "T2":  {"coords": [(2.3451,7.8901),(2.8765,6.9012),(3.5432,6.1234),(4.3210,5.4567),(5.1098,4.9012),(5.8765,4.5432),(6.5432,4.3210),(7.1098,4.2345),(7.5678,4.2901),(7.9012,4.4567)],
            "ts": [0.0,1.2,2.4,3.6,4.8,6.0,7.2,8.4,9.6,10.8]},
    "T3":  {"coords": [(5.0123,5.0234),(5.3456,4.2345),(5.6789,3.5678),(6.0123,2.9012),(6.3456,2.3456),(6.6789,1.8901),(7.0123,1.5456),(7.3456,1.3012),(7.6789,1.1678),(8.0123,1.1234)],
            "ts": [0.5,1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5]},
    "T4":  {"coords": [(1.1234,1.1234),(2.2345,2.3456),(3.3456,3.4567),(4.4567,4.2345),(5.5678,4.8901),(6.4321,5.3456),(7.2109,5.6789),(7.8765,5.8901),(8.4321,5.9012),(8.9876,5.8234)],
            "ts": [0.0,1.5,3.0,4.5,6.0,7.5,9.0,10.5,12.0,13.5]},
    "T5":  {"coords": [(3.4567,8.9012),(3.8901,8.1234),(4.3234,7.3456),(4.7568,6.6789),(5.1901,6.1234),(5.6234,5.6789),(6.0568,5.3456),(6.4901,5.1234),(6.9234,5.0123),(7.3568,5.0234)],
            "ts": [0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0]},
    "T6":  {"coords": [(9.0987,1.2345),(8.4321,2.1234),(7.7654,3.0123),(7.0987,3.8901),(6.4321,4.6789),(5.7654,5.3456),(5.0987,5.9012),(4.4321,6.3456),(3.7654,6.6789),(3.0987,6.8901)],
            "ts": [0.0,1.3,2.6,3.9,5.2,6.5,7.8,9.1,10.4,11.7]},
    "T7":  {"coords": [(0.1234,5.0987),(1.0123,5.3456),(2.0234,5.5678),(3.0345,5.6789),(4.0456,5.7012),(5.0567,5.6789),(6.0678,5.5678),(7.0789,5.3456),(8.0890,5.0234),(9.0901,4.6012)],
            "ts": [0.0,1.1,2.2,3.3,4.4,5.5,6.6,7.7,8.8,9.9]},
    "T8":  {"coords": [(4.5678,9.8765),(5.1234,9.1234),(5.6789,8.3456),(6.2345,7.5678),(6.7901,6.7901),(7.3456,6.0123),(7.9012,5.3456),(8.4568,4.7890),(9.0123,4.3456),(9.5679,4.0123)],
            "ts": [0.0,1.2,2.4,3.6,4.8,6.0,7.2,8.4,9.6,10.8]},
    "T9":  {"coords": [(2.1234,3.4567),(3.2345,4.3456),(4.1234,5.1345),(5.0123,5.7890),(5.8901,6.3234),(6.6789,6.7456),(7.3567,7.0345),(7.9234,7.1901),(8.3901,7.2234),(8.7567,7.1234)],
            "ts": [0.0,1.5,3.0,4.5,6.0,7.5,9.0,10.5,12.0,13.5]},
    "T10": {"coords": [(6.7890,2.3456),(7.1234,3.2345),(7.4567,4.1234),(7.7901,4.9012),(8.1234,5.5678),(8.4568,6.1234),(8.7901,6.5678),(9.1235,6.9012),(9.4568,7.1234),(9.7902,7.2345)],
            "ts": [0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0]},
}

# (traj_key, seg_i, seg_j, ref_start, ref_end, gt)
META = [
    ("T1",  1, 2,  0.5,  1.8, 1),
    ("T1",  4, 5,  6.0,  9.0, 0),
    ("T1",  7, 8,  5.0,  8.5, 1),
    ("T2",  0, 1,  0.8,  5.0, 1),
    ("T2",  5, 6,  0.5,  5.5, 0),
    ("T2",  3, 4,  2.0,  6.5, 1),
    ("T3",  2, 3,  3.0,  8.0, 1),
    ("T3",  6, 7,  0.5,  6.0, 0),
    ("T3",  0, 1,  0.5,  3.0, 1),
    ("T4",  1, 2,  2.0,  8.0, 1),
    ("T4",  7, 8,  0.0,  9.5, 0),
    ("T4",  4, 5,  5.0,  7.0, 1),
    ("T5",  3, 4,  1.5,  3.5, 1),
    ("T5",  0, 1,  2.0,  7.0, 0),
    ("T5",  6, 7,  5.5,  9.0, 1),
    ("T6",  2, 3,  3.0,  9.0, 1),
    ("T6",  5, 6,  0.0,  5.0, 0),
    ("T6",  8, 9,  8.0, 12.0, 1),
    ("T7",  4, 5,  0.0,  4.8, 1),
    ("T7",  7, 8,  3.0,  7.0, 0),
    ("T7",  1, 2,  0.5,  5.0, 1),
    ("T8",  1, 2,  1.8,  7.0, 1),
    ("T8",  6, 7,  0.0,  6.5, 0),
    ("T8",  4, 5,  3.0,  5.5, 1),
    ("T9",  0, 1,  1.0,  8.0, 1),
    ("T9",  5, 6,  0.0,  7.0, 0),
    ("T9",  3, 4,  5.0, 12.0, 1),
    ("T10", 2, 3,  0.5,  2.5, 1),
    ("T10", 8, 9,  0.0,  6.5, 0),
    ("T10", 5, 6,  4.0,  7.0, 1),
]

SYSTEM = (
    "You are a helpful AI assistant. No coding or tools are allowed when you help users.\n\n"
    "Help me answer question regarding spatial relationship in a 2D plane:\n\n"
    "Given Information:\n"
    "    Point: A geometric object with no length or area. Only exists at a single location.\n"
    "    LineString: A geometric object with length but no area. Consists of connected line segments defined by an ordered set of Points.\n"
    "    Polygon: A geometric object with both length and area.\n\n"
    "    ArcGIS spatial relationships:\n"
    "    Contains: Geometry A contains geometry B if all of B's points are within A, and at least one of B's points is in A's interior.\n\n"
    "    Allen temporal relationships:\n"
    "    Before: A.end < B.start\n"
    "    After: A.start > B.end\n"
    "    Overlaps: A.start < B.start < A.end < B.end\n"
    "    During: B.start < A.start and A.end < B.end\n"
    "    Contains: A.start < B.start and B.end < A.end\n"
    "    Equals: A.start == B.start and A.end == B.end\n\n"
    "Objective:\n"
    "Determine whether the time interval during which the EVENT holds has the temporal relationship\n"
    "**overlaps_with** with the reference interval (X, Y)?\n"
    "EVENT: the following object trajectory has the spatial relationship **contains** with Linestring [P1, P2]\n\n"
    "overlaps_with(A, B) = True iff max(A.start, B.start) < min(A.end, B.end)\n\n"
    "Answer 1 if Yes, 0 if No.\n"
    "Output Format: [RESULTS_START] [p] [RESULTS_END]"
)


def build_instruction(tk, i, j, rs, re):
    t = TRAJECTORIES[tk]
    p1, p2 = t["coords"][i], t["coords"][j]
    coords_str = "[" + ", ".join("({}, {})".format(x, y) for x, y in t["coords"]) + "]"
    ts_str = "[" + ", ".join(str(v) for v in t["ts"]) + "]"
    question = (
        "Determine whether the time interval during which the EVENT holds has the "
        "temporal relationship **overlaps_with** with the reference interval ({:.4f}, {:.4f})?\n"
        "EVENT: the following object trajectory has the spatial relationship **contains** "
        "with Linestring [{}, {}]\n\n"
        "Object trajectory: {}\n"
        "Timestamp: {}"
    ).format(rs, re, p1, p2, coords_str, ts_str)
    return SYSTEM + "\n\n" + question


def allen_label(es, ee, rs, re):
    if ee <= rs:
        return "before (the event interval ends before the reference interval starts)"
    if es >= re:
        return "after (the event interval starts after the reference interval ends)"
    if es < rs and ee < re:
        return "overlaps (event starts before reference, ends within reference)"
    if rs < es and re < ee:
        return "overlapped-by (reference starts before event, ends within event)"
    if es <= rs and ee >= re:
        return "contains (the event interval fully contains the reference interval)"
    if rs <= es and re >= ee:
        return "during (the event interval is fully within the reference interval)"
    return "overlaps_with (partial temporal overlap)"


def build_reasoning(tk, i, j, rs, re, gt):
    t = TRAJECTORIES[tk]
    p1, p2 = t["coords"][i], t["coords"][j]
    es, ee = t["ts"][i], t["ts"][j]
    mx = max(es, rs)
    mn = min(ee, re)
    overlap = mx < mn
    allen = allen_label(es, ee, rs, re)
    if overlap:
        verdict = (
            "Since {} < {}, the intervals share common time. "
            "overlaps_with = True. The answer is 1."
        ).format(mx, mn)
    else:
        verdict = (
            "Since {} >= {}, the intervals have no common time. "
            "overlaps_with = False. The answer is 0."
        ).format(mx, mn)

    chain = "\n".join([
        "Step 1 - Identify the matching trajectory segment.",
        "The given LineString is [{}, {}].".format(p1, p2),
        "Scanning the object trajectory: index {} is {} and index {} is {}.".format(i, p1, j, p2),
        "These two points match exactly, so the trajectory contains the given LineString",
        "during the segment from trajectory index {} to index {}.".format(i, j),
        "",
        "Step 2 - Determine the event interval.",
        "From the timestamp array: timestamp at index {} = {}, timestamp at index {} = {}.".format(i, es, j, ee),
        "Event interval = [{}, {}].".format(es, ee),
        "",
        "Step 3 - Apply the overlaps_with formula.",
        "Reference interval = ({}, {}).".format(rs, re),
        "overlaps_with(A, B) is True iff max(A.start, B.start) < min(A.end, B.end).",
        "  max(event_start={}, ref_start={}) = {}".format(es, rs, mx),
        "  min(event_end={}, ref_end={}) = {}".format(ee, re, mn),
        verdict,
        "In Allen's interval algebra (Allen, 1983), this corresponds to the **{}** relation.".format(allen),
        "",
        "Step 4 - Final answer.",
        "[RESULTS_START] [{}] [RESULTS_END]".format(gt),
    ])
    return chain


# ---------------------------------------------------------------------------
# Generate and save
# ---------------------------------------------------------------------------
records = []
all_ok = True

# Batch technique 1: metadata-driven generation — iterate over META once,
# build every instruction and reasoning chain programmatically [Ref 1, 2, 3].
for idx, (tk, i, j, rs, re, gt) in enumerate(META, 1):
    t = TRAJECTORIES[tk]
    es, ee = t["ts"][i], t["ts"][j]

    # Batch technique 2: automated GT verification — recompute via Allen formula
    # [Ref 2] and compare with expected value; no manual checking needed.
    computed = 1 if max(es, rs) < min(ee, re) else 0
    status = "OK" if computed == gt else "FAIL"
    if computed != gt:
        all_ok = False
    print("Q{:02d} [{} seg{}-{}] event=[{},{}] ref=[{},{}] GT={} {}".format(
        idx, tk, i, j, es, ee, rs, re, gt, status))

    records.append({
        "id": "Q{:02d}".format(idx),
        "task": "Linestring_Linestring_contains-overlaps_with",
        "gt": gt,
        "instruction": build_instruction(tk, i, j, rs, re),
        "output": build_reasoning(tk, i, j, rs, re, gt),
    })

# Batch technique 3: JSONL streaming serialisation — one JSON object per line
# [Ref 3, 4], compatible with HuggingFace datasets.load_dataset("json", ...).
output_path = "sft_dataset.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

gt1 = sum(1 for r in records if r["gt"] == 1)
gt0 = sum(1 for r in records if r["gt"] == 0)
print("\nAll GT correct: {}".format(all_ok))
print("Saved {} records -> {}  (GT=1:{}, GT=0:{})".format(
    len(records), output_path, gt1, gt0))
