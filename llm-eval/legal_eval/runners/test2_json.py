"""Test 2 — Structured-output compliance (→ Ease-of-use).

Runs TWO modes on the same requests:
  A) free    : model asked for JSON, no decode constraints (native discipline)
  B) guided  : vLLM guided_json enforces the schema (production setup)
"""
from __future__ import annotations

import os

from ..client import LLMClient
from ..graders import grade_json
from ..prompts import JSON_SYSTEM, JSON_USER, PROMPT_VERSION
from ..utils import load_jsonl, save_json, summarize_cache


def _run_mode(cfg, client, requests, required_keys, schema, guided: bool):
    per_item, agg = [], {"strict_valid": 0, "schema_ok": 0,
                         "preamble_contamination": 0, "diacritics_ok": 0}
    calls = []
    for item in requests:
        r = client.chat(
            [
                {"role": "system", "content": JSON_SYSTEM},
                {"role": "user", "content": JSON_USER.format(
                    context=item["context"], question=item["question"])},
            ],
            temperature=cfg["run"]["temperature"],
            max_tokens=cfg["run"]["max_tokens"],
            seed=cfg["run"]["seed"],
            guided_json=schema if guided else None,
        )
        calls.append(r)
        g = grade_json(r.text, required_keys)
        for k in agg:
            agg[k] += int(g[k])
        per_item.append({"id": item["id"], "output": r.text, "error": r.error, **g})

    n = max(len(requests), 1)
    return {
        "json_validity_rate": round(agg["strict_valid"] / n, 4),
        "schema_adherence_rate": round(agg["schema_ok"] / n, 4),
        "preamble_contamination_rate": round(agg["preamble_contamination"] / n, 4),
        "diacritic_integrity_rate": round(agg["diacritics_ok"] / n, 4),
        "n": len(requests),
        "cache": summarize_cache(calls),
    }, per_item


def run(cfg: dict, client: LLMClient) -> dict:
    requests = load_jsonl(cfg["paths"]["json_requests"])
    schema = cfg["json_schema"]
    required = schema.get("required") or list(schema.get("properties", {}).keys())

    free_m, free_items = _run_mode(cfg, client, requests, required, schema, guided=False)
    guided_m, guided_items = _run_mode(cfg, client, requests, required, schema, guided=True)

    metrics = {"free_generation": free_m, "guided_decoding": guided_m,
               "prompt_version": PROMPT_VERSION}
    out_dir = os.path.join(cfg["run"]["results_dir"], client.model.replace("/", "__"))
    save_json(os.path.join(out_dir, "test2_json.json"),
              {"metrics": metrics, "free_items": free_items, "guided_items": guided_items})
    return metrics
