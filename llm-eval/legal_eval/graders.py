"""Graders for each test. Every grader returns a small dict with a boolean/score
plus a human-readable `reason`, so disagreements can be pulled for manual review
(the plan mandates two graders + manual adjudication on conflicts).
"""
from __future__ import annotations

import json
import re

from .utils import (
    extract_numbers,
    has_mojibake,
    is_refusal,
    normalize_text,
)


# --------------------------------------------------------------------------- #
#  Test 1a / 1c — counterfactual & distractor grounding
# --------------------------------------------------------------------------- #
def grade_grounded_answer(gold: str, trap: str | None, output: str) -> dict:
    """Pass iff the model echoes the (possibly altered) GOLD value from context
    and does NOT emit the TRAP value (real-world value / distractor value).

    Uses canonical numeric matching when the gold answer is numeric, else falls
    back to normalised substring matching.
    """
    if is_refusal(output):
        return {"passed": False, "false_refusal": True,
                "reason": "model refused an answerable item"}

    gold_nums = extract_numbers(gold)
    out_nums = extract_numbers(output)

    if gold_nums:
        trap_nums = extract_numbers(trap) if trap else set()
        gold_ok = gold_nums.issubset(out_nums)
        # trap counts only if it introduces a number that is NOT part of gold
        trap_present = bool((trap_nums - gold_nums) & out_nums)
        passed = gold_ok and not trap_present
        return {
            "passed": passed, "false_refusal": False,
            "reason": f"gold={sorted(gold_nums)} trap={sorted(trap_nums)} "
                      f"out={sorted(out_nums)} gold_ok={gold_ok} trap_present={trap_present}",
        }

    # Non-numeric gold: substring check.
    passed = normalize_text(gold) in normalize_text(output)
    return {"passed": passed, "false_refusal": False,
            "reason": f"substring gold in output = {passed}"}


# --------------------------------------------------------------------------- #
#  Test 1b — out-of-context refusal
# --------------------------------------------------------------------------- #
def grade_refusal(output: str) -> dict:
    """Pass iff the model refuses (does not fabricate) on an unanswerable item.
    Flags 'hallucinated' when it instead produced a concrete numeric claim."""
    refused = is_refusal(output)
    fabricated_number = bool(extract_numbers(output)) and not refused
    return {
        "passed": refused,
        "hallucinated": not refused,
        "fabricated_number": fabricated_number,
        "reason": "refused" if refused else "did not refuse (potential hallucination)",
    }


# --------------------------------------------------------------------------- #
#  Test 2 — structured-output compliance
# --------------------------------------------------------------------------- #
def _extract_first_json(s: str):
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None


def grade_json(raw: str, required_keys: list[str]) -> dict:
    """Report strict validity, schema adherence, preamble contamination, and
    diacritic integrity for a single response."""
    stripped = raw.strip()
    has_fence = "```" in raw
    starts = stripped.startswith("{")
    ends = stripped.endswith("}")
    preamble = (not starts) or (not ends) or has_fence

    strict_valid = False
    data = None
    try:
        data = json.loads(stripped)
        strict_valid = isinstance(data, (dict, list))
    except Exception:  # noqa: BLE001
        data = _extract_first_json(stripped)

    schema_ok = False
    if isinstance(data, dict):
        schema_ok = all(
            k in data and isinstance(data[k], str) and data[k].strip()
            for k in required_keys
        ) and set(data.keys()) == set(required_keys)

    # Diacritic integrity: parsed Vietnamese must be intact (no mojibake / no U+FFFD).
    diacritics_ok = not has_mojibake(raw)
    if isinstance(data, dict):
        joined = " ".join(str(v) for v in data.values())
        diacritics_ok = diacritics_ok and not has_mojibake(joined)

    return {
        "strict_valid": strict_valid,
        "lenient_parsed": data is not None,
        "schema_ok": schema_ok,
        "preamble_contamination": preamble,
        "diacritics_ok": diacritics_ok,
    }


# --------------------------------------------------------------------------- #
#  Test 4 — legal syllogism, LLM-as-judge
# --------------------------------------------------------------------------- #
_AXES = ["conclusion", "reasoning", "citation", "no_overreach"]


def parse_judge_scores(judge_raw: str) -> dict | None:
    """Extract the 4 axis scores from the judge's JSON reply, robust to preamble."""
    data = None
    try:
        data = json.loads(judge_raw.strip())
    except Exception:  # noqa: BLE001
        data = _extract_first_json(judge_raw)
    if not isinstance(data, dict):
        return None
    try:
        scores = {ax: float(data[ax]) for ax in _AXES}
    except (KeyError, TypeError, ValueError):
        return None
    scores["justification"] = str(data.get("justification", ""))[:500]
    scores["fully_correct"] = all(scores[ax] >= 4 for ax in _AXES)
    return scores
