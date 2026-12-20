"""
STARK LangGraph Tool-Augmented Agent.

Graph structure:
    question
        ↓
    [router_node]   ← Layer 1: rule-based (parser.py)
                     Layer 2: Qwen3 LLM fallback if rule returns "none"
        ↓ (conditional edges by task_type)
    [tool_node]     ← runs appropriate tool(s), builds hint string
        ↓
    [llm_node]      ← injects hint into prompt, calls Qwen3-8B
        ↓
    [reflect_node]  ← checks if LLM answer conflicts with tool result
        ↓ conflict detected (max 1 retry)
        └→ back to [llm_node] with targeted correction prompt
        ↓ no conflict or max retries
    [parser_node]   ← extracts [RESULTS_START][X][RESULTS_END]
        ↓
    END             → final_answer: 0 or 1

Usage (with real model):
    from langgraph_agent import build_graph
    app = build_graph(model, tokenizer)
    result = app.invoke({"question": "...", "dataset_name": "..."})
    print(result["final_answer"])

Usage (mock / CPU testing):
    app = build_graph(model=None, tokenizer=None)
    result = app.invoke({"question": "...", "dataset_name": "..."})
"""

import re
from typing import Optional, TypedDict, Any

from langgraph.graph import StateGraph, END

from tools.parser import parse_question, detect_task_type
from tools.spatial_tool import spatial_tool_hint
from tools.temporal_tool import temporal_tool_hint
from tools.bearing_tool import bearing_tool_hint, bearing
from tools.distance_tool import distance_tool_hint, parse_threshold


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

MAX_REFLECT_ITER = 2  # max retry rounds (format fix + conflict correction)

class STARKState(TypedDict):
    question:     str
    dataset_name: str
    task_type:    str           # set by router
    tool_hint:    str           # set by tool node
    llm_output:   str           # set by llm node
    final_answer: int           # set by parser node
    iteration:    int           # reflection round counter (0 = first pass)
    conflict:     bool          # True if tool result conflicts with LLM answer


# ---------------------------------------------------------------------------
# Helper: extract final answer from LLM output
# ---------------------------------------------------------------------------

def _extract_answer(text: str) -> int:
    match = re.search(
        r'\[RESULTS_START\]\s*\[(\d+\.?\d*)\]\s*\[RESULTS_END\]', text
    )
    if match:
        val = float(match.group(1))
        return 1 if val >= 0.5 else 0
    # Fallback: look for isolated 0 or 1
    match = re.search(r'\b([01])\b', text)
    if match:
        return int(match.group(1))
    return 0


# ---------------------------------------------------------------------------
# Node 1: router
# Two-layer routing:
#   Layer 1 — rule-based (parser.detect_task_type)
#   Layer 2 — Qwen3 LLM fallback when rules return "none"
# ---------------------------------------------------------------------------

VALID_TOOL_TYPES = {"spatial", "temporal", "spatiotemporal",
                    "bearing", "distance", "none"}

_ROUTER_SYSTEM = (
    "You are a routing assistant for a spatial-temporal reasoning system. "
    "Given a question, determine which tool type is needed. "
    "Reply with EXACTLY ONE word from this list: "
    "spatial, temporal, spatiotemporal, bearing, distance, none. "
    "Do not explain."
)


def _llm_route(question: str, model, tokenizer) -> str:
    """Call Qwen3 to determine tool type. Returns validated tool type string."""
    if model is None or tokenizer is None:
        return "none"

    prompt = (
        "<|im_start|>system\n" + _ROUTER_SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\n" + question + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with __import__("torch").no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=10,
            temperature=0.1,
            do_sample=False,
        )
    generated = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip().lower().split()[0] if output_ids.shape[1] > inputs["input_ids"].shape[1] else "none"

    return generated if generated in VALID_TOOL_TYPES else "none"


def router_node(state: STARKState, model=None, tokenizer=None):
    """
    Determine task_type for this question.
    Layer 1: rule-based. Layer 2: LLM fallback.
    """
    task_type = detect_task_type(state["question"], state.get("dataset_name", ""))

    if task_type == "none":
        # Layer 2: ask Qwen3
        task_type = _llm_route(state["question"], model, tokenizer)

    return {"task_type": task_type}


# ---------------------------------------------------------------------------
# Node 2: tool node — dispatch to correct tool(s)
# ---------------------------------------------------------------------------

def tool_node(state: STARKState):
    """Run appropriate tool(s) and build hint string."""
    parsed = parse_question(state["question"], state.get("dataset_name", ""))
    task_type = state["task_type"]
    geoms = parsed["geometries"]
    intervals = parsed["intervals"]
    rel = parsed["relationship"] or ""
    hints = []

    try:
        if task_type == "spatial" and len(geoms) >= 2 and rel:
            hints.append(spatial_tool_hint(geoms[0], geoms[1], rel))

        elif task_type == "temporal" and len(intervals) >= 2 and rel:
            hints.append(temporal_tool_hint(intervals[0], intervals[1], rel))

        elif task_type == "spatiotemporal":
            if len(geoms) >= 2 and rel:
                # Try spatial predicate; ignore Allen-only relations
                spatial_rels = {
                    "contains", "within", "intersects", "overlaps",
                    "crosses", "touches", "disjoint", "equals",
                }
                temporal_rels = {
                    "precedes", "meets", "overlaps_with", "finished_by",
                    "starts", "is_equal_to", "started_by", "during",
                    "finishes", "overlapped_by", "met_by", "preceded_by",
                    "before", "after",
                }
                if rel in spatial_rels:
                    hints.append(spatial_tool_hint(geoms[0], geoms[1], rel))
                if rel in temporal_rels and len(intervals) >= 2:
                    hints.append(temporal_tool_hint(intervals[0], intervals[1], rel))
                if not hints and len(geoms) >= 2:
                    # compute both and let LLM decide
                    try:
                        hints.append(spatial_tool_hint(geoms[0], geoms[1], "intersects"))
                    except Exception:
                        pass
                    if len(intervals) >= 2:
                        hints.append(temporal_tool_hint(intervals[0], intervals[1], "overlaps_with"))

        elif task_type == "bearing" and len(geoms) >= 2:
            hints.append(bearing_tool_hint(geoms[0], geoms[1]))

        elif task_type == "distance" and len(geoms) >= 2:
            threshold = parse_threshold(state["question"])
            hints.append(distance_tool_hint(geoms[0], geoms[1], threshold))

    except Exception as e:
        hints.append(f"[Tool Error] {e}")

    tool_hint = "\n".join(hints) if hints else "[No tool result]"
    return {"tool_hint": tool_hint}


# ---------------------------------------------------------------------------
# Node 3: LLM node — inject hint and call Qwen3
# ---------------------------------------------------------------------------

_LLM_SYSTEM = (
    "You are a helpful AI assistant for spatial-temporal reasoning. "
    "No coding is allowed. Use the provided tool results as hints to reason about the answer. "
    "First explain your reasoning step by step, then end your response with exactly: "
    "[RESULTS_START] [0] [RESULTS_END] or [RESULTS_START] [1] [RESULTS_END]."
)


def llm_node(state: STARKState, model=None, tokenizer=None):
    """Inject tool hint into prompt and call Qwen3-8B.
    On reflection pass (iteration > 0), explicitly flag the conflict."""
    hint = state.get("tool_hint", "")
    question = state["question"]
    iteration = state.get("iteration", 0)

    has_hint = hint and hint != "[No tool result]"

    if iteration == 0:
        # First pass: standard hint injection
        augmented_prompt = (
            f"{hint}\n\n"
            f"Based on the tool results above, answer the following question:\n"
            f"{question}"
        ) if has_hint else question
    else:
        prev_output = state.get("llm_output", "")
        format_ok = bool(re.search(r'\[RESULTS_START\].*?\[RESULTS_END\]', prev_output, re.DOTALL))

        if not format_ok:
            # Format failure: remind the model of the required output format
            augmented_prompt = (
                f"{hint + chr(10) + chr(10) if has_hint else ''}"
                f"Your previous response did not contain the required answer format.\n"
                f"You MUST end your response with exactly one of:\n"
                f"  [RESULTS_START] [0] [RESULTS_END]\n"
                f"  [RESULTS_START] [1] [RESULTS_END]\n\n"
                f"{question}"
            )
        else:
            # Conflict: tool result disagrees with LLM answer
            prev_answer = _extract_answer(prev_output)
            augmented_prompt = (
                f"{hint}\n\n"
                f"Note: The tool result above is a precise mathematical computation "
                f"and should be treated as ground truth.\n"
                f"Your previous answer was [{prev_answer}], which does not match the tool result. "
                f"Re-examine the tool result carefully and correct your answer.\n\n"
                f"{question}"
            )

    # Mock mode (no GPU): return placeholder
    if model is None or tokenizer is None:
        mock_output = (
            f"[Mock LLM iter={iteration}] Tool hint: {hint}\n"
            f"Question: {question}\n"
            f"[RESULTS_START] [0] [RESULTS_END]"
        )
        return {"llm_output": mock_output, "iteration": iteration + 1}

    prompt = (
        "<|im_start|>system\n" + _LLM_SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\n" + augmented_prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with __import__("torch").no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
        )
    llm_output = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return {"llm_output": llm_output, "iteration": iteration + 1}


# ---------------------------------------------------------------------------
# Node 4: output parser node
# ---------------------------------------------------------------------------

def output_parser_node(state: STARKState):
    """Extract final 0/1 answer from LLM output."""
    answer = _extract_answer(state.get("llm_output", ""))
    return {"final_answer": answer}


# ---------------------------------------------------------------------------
# Node 4.5: reflect node — check tool result vs LLM answer
# ---------------------------------------------------------------------------

def reflect_node(state: STARKState):
    """
    Compare tool result (True/False) with LLM's extracted answer (0/1).
    Sets conflict=True if they disagree, triggering a second LLM pass.
    Passes through immediately when:
      - no tool was used (task_type == "none")
      - tool result is ambiguous (bearing/distance without → True/False)
      - already at max iterations
    """
    task_type = state.get("task_type", "none")
    tool_hint = state.get("tool_hint", "")
    llm_output = state.get("llm_output", "")
    iteration = state.get("iteration", 0)

    # No tool used, or tool produced no useful boolean → no conflict check
    if task_type == "none" or not tool_hint or tool_hint == "[No tool result]":
        return {"conflict": False}

    if iteration >= MAX_REFLECT_ITER:
        return {"conflict": False}

    # Check 1: output format — must contain [RESULTS_START]...[RESULTS_END]
    format_ok = bool(re.search(r'\[RESULTS_START\].*?\[RESULTS_END\]', llm_output, re.DOTALL))
    if not format_ok:
        return {"conflict": True}

    if "[Tool Error]" in tool_hint:
        return {"conflict": False}

    # Check 2: tool result vs LLM answer
    tool_true  = bool(re.search(r'[=→]\s*True\b',  tool_hint, re.IGNORECASE))
    tool_false = bool(re.search(r'[=→]\s*False\b', tool_hint, re.IGNORECASE))

    if not (tool_true or tool_false):
        return {"conflict": False}

    tool_answer = 1 if tool_true else 0
    llm_answer  = _extract_answer(llm_output)

    return {"conflict": llm_answer != tool_answer}


def after_reflect(state: STARKState) -> str:
    """Route to retry (back to llm) or forward to output_parser."""
    return "retry" if state.get("conflict", False) else "parse"


# ---------------------------------------------------------------------------
# Routing function for conditional edges
# ---------------------------------------------------------------------------

def route_by_task_type(state: STARKState) -> str:
    task = state.get("task_type", "none")
    if task in {"spatial", "temporal", "spatiotemporal", "bearing", "distance"}:
        return "tool"
    return "llm"    # "none" → skip tool, go directly to LLM


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(model=None, tokenizer=None):
    """
    Build and compile the STARK LangGraph agent.

    Args:
        model:     Qwen3-8B model (or None for CPU/mock testing)
        tokenizer: corresponding tokenizer (or None for mock testing)

    Returns:
        compiled LangGraph app
    """
    import functools

    # Bind model/tokenizer into nodes that need them
    _router  = functools.partial(router_node,  model=model, tokenizer=tokenizer)
    _llm     = functools.partial(llm_node,     model=model, tokenizer=tokenizer)

    graph = StateGraph(STARKState)

    graph.add_node("router",        _router)
    graph.add_node("tool",          tool_node)
    graph.add_node("llm",           _llm)
    graph.add_node("reflect",       reflect_node)
    graph.add_node("output_parser", output_parser_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_by_task_type,
        {"tool": "tool", "llm": "llm"},
    )

    graph.add_edge("tool",   "llm")
    graph.add_edge("llm",    "reflect")
    graph.add_conditional_edges(
        "reflect",
        after_reflect,
        {"retry": "llm", "parse": "output_parser"},
    )
    graph.add_edge("output_parser", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Quick smoke test (CPU / mock mode)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_graph(model=None, tokenizer=None)

    _base = {"iteration": 0, "conflict": False, "tool_hint": "", "llm_output": "", "final_answer": 0}
    tests = [
        {**_base, "question": (
            "Does the Linestring [(0,0),(1,1),(2,0)] contain "
            "the Linestring [(0.5,0.2),(1.5,0.2)]?"
        ), "dataset_name": "Linestring_Linestring_contains"},
        {**_base, "question": "Does interval [0, 5] overlap with interval [3, 8]?",
         "dataset_name": "temporal_overlap"},
        {**_base, "question": "What is the bearing from (0,0) to (1,1)?",
         "dataset_name": "track_bearing"},
        {**_base, "question": "Is point (0,0) within 5 units of point (3,4)?",
         "dataset_name": "loc_range"},
        {**_base, "question": "What route should I take from A to B?",
         "dataset_name": "route_planning"},
    ]

    for t in tests:
        result = app.invoke(t)
        print(f"\nQ: {t['question'][:60]}...")
        print(f"  task_type   : {result['task_type']}")
        print(f"  tool_hint   : {result['tool_hint']}")
        print(f"  final_answer: {result['final_answer']}")
