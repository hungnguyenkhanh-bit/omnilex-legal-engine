#!/usr/bin/env python3
"""CLI orchestrator for the sub-4B Vietnamese-legal LLM evaluation.

Examples
--------
    python run.py test1  --config config/config.yaml
    python run.py test2  --config config/config.yaml
    python run.py test3  --config config/config.yaml
    python run.py rag    --config config/config.yaml
    python run.py tokenizer --hf Qwen/Qwen2.5-3B-Instruct
    python run.py all    --config config/config.yaml     # quality tests + rag
    python run.py score  --config config/config.yaml     # aggregate scorecard
"""
from __future__ import annotations

import argparse
import json
import sys

from legal_eval.aggregate import build_scorecard, print_scorecard
from legal_eval.client import LLMClient
from legal_eval.runners import (
    part1_tokenizer,
    part5_rag_stress,
    test1_grounding,
    test2_json,
    test3_syllogism,
)
from legal_eval.utils import load_config


def _candidate(cfg, engine: str = "http", local_model: str | None = None,
                local_dtype: str = "bf16", trust_remote_code: bool = False):
    c = cfg["candidate"]
    if engine == "local":
        from legal_eval.local_client import LocalHFClient

        return LocalHFClient(local_model or c["model"], dtype=local_dtype,
                              trust_remote_code=trust_remote_code)
    return LLMClient(c["base_url"], c["model"], c.get("api_key", "EMPTY"), c["timeout_s"])


def _judge(cfg) -> LLMClient:
    j = cfg["judge"]
    return LLMClient(j["base_url"], j["model"], j.get("api_key", "EMPTY"), j["timeout_s"])


def _show(name, metrics):
    print(f"\n=== {name} ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Sub-4B VN-legal LLM eval harness")
    ap.add_argument("command", choices=[
        "test1", "test2", "test3", "rag", "tokenizer", "all", "score"])
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--hf", help="HF model id for `tokenizer` command")
    ap.add_argument("--engine", choices=["http", "local"], default="http",
                     help="'local' loads cfg.candidate.model in-process via transformers "
                          "(no vLLM/WSL needed) instead of hitting candidate.base_url. "
                          "No guided-JSON/provider-cache support in local mode — see "
                          "legal_eval/local_client.py.")
    ap.add_argument("--local-model", help="HF model id for --engine local (overrides candidate.model)")
    ap.add_argument("--local-dtype", choices=["bf16", "fp16", "fp32", "int4"], default="bf16")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cmd = args.command

    if cmd == "tokenizer":
        hf = args.hf or cfg["candidate"]["model"]
        _show("Part 1 tokenizer", part1_tokenizer.run(cfg, hf))
        return

    if cmd == "score":
        cards = build_scorecard(cfg)
        print_scorecard(cards)
        print(json.dumps(cards, ensure_ascii=False, indent=2))
        return

    cand = _candidate(cfg, args.engine, args.local_model, args.local_dtype, args.trust_remote_code)

    if cmd in ("test1", "all"):
        _show("Test 1 grounding", test1_grounding.run(cfg, cand))
    if cmd in ("test2", "all"):
        _show("Test 2 JSON", test2_json.run(cfg, cand))
    if cmd in ("test3", "all"):
        if not cfg["judge"].get("api_key"):
            print("WARNING: judge.api_key empty — set JUDGE_API_KEY. Skipping Test 3.",
                  file=sys.stderr)
        else:
            _show("Test 3 syllogism", test3_syllogism.run(cfg, cand, _judge(cfg)))
    if cmd in ("rag", "all"):
        _show("Part 5 RAG stress", part5_rag_stress.run(cfg, cand))


if __name__ == "__main__":
    main()
