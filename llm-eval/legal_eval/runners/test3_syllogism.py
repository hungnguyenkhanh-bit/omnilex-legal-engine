"""Test 3 — Legal syllogism / multi-hop reasoning (→ Reasoning).

Candidate answers; a LARGE judge model scores 4 axes (1-5) as strict JSON.
"""
from __future__ import annotations

import os

from ..client import LLMClient
from ..graders import parse_judge_scores
from ..prompts import (
    JUDGE_SYSTEM,
    JUDGE_USER,
    PROMPT_VERSION,
    SYLLOGISM_SYSTEM,
    SYLLOGISM_USER,
)
from ..utils import load_jsonl, mean, save_json, summarize_cache

_AXES = ["conclusion", "reasoning", "citation", "no_overreach"]


def run(cfg: dict, client: LLMClient, judge: LLMClient) -> dict:
    items = load_jsonl(cfg["paths"]["syllogism"])
    per_item, scored = [], []
    candidate_calls, judge_calls = [], []

    for item in items:
        ans = client.chat(
            [
                {"role": "system", "content": SYLLOGISM_SYSTEM},
                {"role": "user", "content": SYLLOGISM_USER.format(
                    context=item["context"], question=item["question"])},
            ],
            temperature=cfg["run"]["temperature"],
            max_tokens=cfg["run"]["max_tokens"],
            seed=cfg["run"]["seed"],
        )
        candidate_calls.append(ans)
        judge_reply = judge.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": JUDGE_USER.format(
                    context=item["context"],
                    question=item["question"],
                    gold_conclusion=item.get("gold_conclusion", ""),
                    gold_reasoning=item.get("gold_reasoning", ""),
                    gold_citations=", ".join(item.get("gold_citations", [])),
                    answer=ans.text,
                )},
            ],
            temperature=0.0,
            max_tokens=400,
            # Grading is short-form JSON scoring, not deep reasoning — disable
            # "thinking" so a fixed max_tokens budget isn't silently consumed
            # by invisible reasoning tokens (Gemini-family judges; harmless
            # pass-through for providers that don't recognize the field).
            extra_body={"reasoning_effort": "none"},
        )
        judge_calls.append(judge_reply)
        scores = parse_judge_scores(judge_reply.text)
        rec = {"id": item["id"], "answer": ans.text, "answer_error": ans.error,
               "judge_raw": judge_reply.text, "judge_error": judge_reply.error,
               "scores": scores}
        per_item.append(rec)
        if scores:
            scored.append(scores)

    n = max(len(scored), 1)
    fabricated = sum(1 for s in scored if s["citation"] <= 1)
    metrics = {
        "n_scored": len(scored),
        "n_total": len(items),
        **{f"mean_{ax}": round(mean(s[ax] for s in scored), 3) for ax in _AXES},
        "fully_correct_rate": round(sum(s["fully_correct"] for s in scored) / n, 4),
        "fabricated_citation_rate": round(fabricated / n, 4),
        "prompt_version": PROMPT_VERSION,
        "cache_candidate": summarize_cache(candidate_calls),
        "cache_judge": summarize_cache(judge_calls),
    }
    out_dir = os.path.join(cfg["run"]["results_dir"], client.model.replace("/", "__"))
    save_json(os.path.join(out_dir, "test3_syllogism.json"),
              {"metrics": metrics, "items": per_item})
    return metrics
