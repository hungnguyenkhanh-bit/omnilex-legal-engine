"""Part 7 — aggregate per-test result files into a weighted scorecard, apply
hard gates, and rank (model x precision) runs.

Reads results/<model_slug>/*.json produced by the runners.
"""
from __future__ import annotations

import glob
import json
import os


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _lower_is_better(value, target):
    """1.0 when value <= target, decaying toward 0 as it worsens."""
    if value is None or target in (None, 0):
        return None
    return _clamp01(target / value) if value > 0 else 1.0


def _higher_is_better(value, target):
    if value is None or not target:
        return None
    return _clamp01(value / target)


def score_model(cfg: dict, model_slug: str) -> dict:
    base = os.path.join(cfg["run"]["results_dir"], model_slug)
    t = cfg["targets"]

    t1 = _load(os.path.join(base, "test1_grounding.json"))
    t2 = _load(os.path.join(base, "test2_json.json"))
    t3 = _load(os.path.join(base, "test3_latency.json"))
    t4 = _load(os.path.join(base, "test4_syllogism.json"))
    p1 = _load(os.path.join(base, "part1_tokenizer.json"))
    p6 = _load(os.path.join(base, "part6_rag_stress.json"))

    sub: dict[str, float | None] = {}

    # --- Accurate ---
    if t1 or p6:
        parts = []
        if t1:
            m = t1["metrics"]
            parts.append(_higher_is_better(m["grounded_accuracy"], t["grounded_accuracy"]))
            parts.append(_lower_is_better(max(m["hallucination_rate"], 1e-6), t["hallucination_rate"]))
            parts.append(_higher_is_better(m["refusal_recall"], t["refusal_recall"]))
        if p6:
            parts.append(p6["metrics"]["mean_needle_recall"])
        parts = [p for p in parts if p is not None]
        sub["accurate"] = sum(parts) / len(parts) if parts else None

    # --- Reasoning ---
    if t4:
        m = t4["metrics"]
        sub["reasoning"] = _higher_is_better(m["fully_correct_rate"], t["syllogism_full_correct"])

    # --- Fast & Available ---
    if t3:
        m = t3["metrics"]
        parts = [
            _lower_is_better(m["ttft_p95_ms_at_max_conc"], t["ttft_p95_ms"]),
            _higher_is_better(m["per_user_tok_s_at_1"], t["per_user_tok_s"]),
            _clamp01(m["degradation_factor"] / 0.5),
        ]
        parts = [p for p in parts if p is not None]
        sub["fast_available"] = sum(parts) / len(parts) if parts else None

    # --- Ease-of-use (native / free-generation discipline) ---
    if t2:
        f = t2["metrics"]["free_generation"]
        parts = [
            _higher_is_better(f["json_validity_rate"], t["json_validity"]),
            f["schema_adherence_rate"],
            1.0 - f["preamble_contamination_rate"],
        ]
        sub["ease_of_use"] = sum(parts) / len(parts)

    # --- Efficiency (tokenizer) ---
    if p1:
        sub["efficiency"] = _lower_is_better(
            p1["metrics"]["fertility_tokens_per_word"], t["tokenizer_fertility"])

    # --- weighted composite over AVAILABLE criteria ---
    w = cfg["weights"]
    num = den = 0.0
    for crit, val in sub.items():
        if val is not None:
            num += w[crit] * val
            den += w[crit]
    composite = round(num / den, 4) if den else None

    # --- hard gates ---
    hg = cfg["hard_gates"]
    gate_failures = []
    if t1 and t1["metrics"]["hallucination_rate"] > hg["max_hallucination_rate"]:
        gate_failures.append(
            f"hallucination_rate {t1['metrics']['hallucination_rate']} > {hg['max_hallucination_rate']}")
    if t3 and t3["metrics"]["error_rate_at_max_conc"] > hg["max_error_rate_at_50"]:
        gate_failures.append(
            f"error_rate@max {t3['metrics']['error_rate_at_max_conc']} > {hg['max_error_rate_at_50']}")

    return {
        "model": model_slug,
        "subscores": {k: (round(v, 4) if v is not None else None) for k, v in sub.items()},
        "composite": composite,
        "gate_failures": gate_failures,
        "eliminated": bool(gate_failures),
    }


def build_scorecard(cfg: dict) -> list[dict]:
    root = cfg["run"]["results_dir"]
    slugs = sorted(
        os.path.basename(os.path.dirname(p))
        for p in glob.glob(os.path.join(root, "*", "*.json"))
    )
    slugs = sorted(set(slugs))
    cards = [score_model(cfg, s) for s in slugs]
    # rank: non-eliminated by composite desc, eliminated last
    cards.sort(key=lambda c: (c["eliminated"], -(c["composite"] or -1)))
    return cards


def print_scorecard(cards: list[dict]) -> None:
    crits = ["accurate", "reasoning", "fast_available", "ease_of_use", "efficiency"]
    hdr = f"{'MODEL':<34}{'COMP':>7}  " + "".join(f"{c[:8]:>9}" for c in crits) + "  GATE"
    print("\n" + hdr)
    print("-" * len(hdr))
    for c in cards:
        row = f"{c['model'][:33]:<34}"
        row += f"{(c['composite'] if c['composite'] is not None else 0):>7.3f}  "
        for cr in crits:
            v = c["subscores"].get(cr)
            row += f"{('—' if v is None else f'{v:.2f}'):>9}"
        row += "  " + ("❌ " + "; ".join(c["gate_failures"]) if c["eliminated"] else "✅")
        print(row)
    print()
