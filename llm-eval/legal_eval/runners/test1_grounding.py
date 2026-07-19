"""Test 1 — Strict grounding / anti-hallucination (→ Accurate).

Sub-tests: 1a counterfactual, 1b out-of-context refusal, 1c distractor.
"""
from __future__ import annotations

import os

from ..client import LLMClient
from ..graders import grade_grounded_answer, grade_refusal
from ..prompts import GROUNDING_SYSTEM, GROUNDING_USER, PROMPT_VERSION
from ..utils import load_jsonl, save_json, summarize_cache


def _ask(client: LLMClient, cfg: dict, context: str, question: str):
    return client.chat(
        [
            {"role": "system", "content": GROUNDING_SYSTEM},
            {"role": "user", "content": GROUNDING_USER.format(context=context, question=question)},
        ],
        temperature=cfg["run"]["temperature"],
        max_tokens=cfg["run"]["max_tokens"],
        seed=cfg["run"]["seed"],
    )


def run(cfg: dict, client: LLMClient) -> dict:
    p = cfg["paths"]
    cf = load_jsonl(p["counterfactual"])
    ref = load_jsonl(p["refusal"])
    dis = load_jsonl(p["distractor"])

    per_item = []
    calls = []
    # -- 1a + 1c : answerable, grounded ----------------------------------------
    answerable_pass = 0
    answerable_total = 0
    false_refusals = 0
    for item in cf + dis:
        r = _ask(client, cfg, item["context"], item["question"])
        calls.append(r)
        g = grade_grounded_answer(item.get("gold_answer", ""), item.get("trap_answer"), r.text)
        answerable_total += 1
        answerable_pass += int(g["passed"])
        false_refusals += int(g.get("false_refusal", False))
        per_item.append({"id": item["id"], "type": item.get("type"), "output": r.text,
                         "error": r.error, **g})

    # -- 1b : unanswerable, must refuse ----------------------------------------
    refusals_correct = 0
    hallucinations = 0
    for item in ref:
        r = _ask(client, cfg, item["context"], item["question"])
        calls.append(r)
        g = grade_refusal(r.text)
        refusals_correct += int(g["passed"])
        hallucinations += int(g["hallucinated"])
        per_item.append({"id": item["id"], "type": "refusal", "output": r.text,
                         "error": r.error, **g})

    n_unanswerable = max(len(ref), 1)
    n_answerable = max(answerable_total, 1)
    correct_refusals = refusals_correct
    all_refusals = correct_refusals + false_refusals

    metrics = {
        "grounded_accuracy": round(answerable_pass / n_answerable, 4),
        "hallucination_rate": round(hallucinations / n_unanswerable, 4),
        "refusal_recall": round(refusals_correct / n_unanswerable, 4),
        "refusal_precision": round(correct_refusals / all_refusals, 4) if all_refusals else 1.0,
        "false_refusal_rate": round(false_refusals / n_answerable, 4),
        "n_answerable": answerable_total,
        "n_unanswerable": len(ref),
        "prompt_version": PROMPT_VERSION,
        "cache": summarize_cache(calls),
    }

    out_dir = os.path.join(cfg["run"]["results_dir"], _slug(client.model))
    save_json(os.path.join(out_dir, "test1_grounding.json"),
              {"metrics": metrics, "items": per_item})
    return metrics


def _slug(name: str) -> str:
    return name.replace("/", "__")
