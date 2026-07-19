"""Part 5 — RAG-specific stress tests.

5a  Long-context recall (needle-in-a-haystack) across depth x length.
5c  Noisy-retrieval robustness (1 relevant chunk + k-1 distractor chunks).

A legal RAG lives or dies on these; many "32K" small models collapse past 8-16K.
"""
from __future__ import annotations

import os
import random

from ..client import LLMClient
from ..graders import grade_grounded_answer
from ..prompts import GROUNDING_SYSTEM, GROUNDING_USER
from ..utils import load_jsonl, save_json, summarize_cache


def _filler_words(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        text = "Văn bản pháp luật mẫu dùng để kiểm thử ngữ cảnh dài. " * 50
    return text.split()


# Vietnamese BPE fertility is ~1.2 tokens/word (measured on the Qwen2.5
# tokenizer via `part1_tokenizer` against this repo's own VN legal corpus —
# see README/EVALUATION_PLAN.md Part 1), not the ~0.75 tokens/word an
# English-centric heuristic would assume. Sizing off 0.75 here silently
# inflates every target by ~1.6x for Vietnamese filler text.
_VN_TOKENS_PER_WORD = 1.2


def _haystack(filler: list[str], needle: str, target_tokens: int, depth: float) -> str:
    n_words = max(int(target_tokens / _VN_TOKENS_PER_WORD), 50)
    body = (filler * (n_words // max(len(filler), 1) + 1))[:n_words]
    pos = int(len(body) * depth)
    return " ".join(body[:pos]) + "\n\n" + needle + "\n\n" + " ".join(body[pos:])


def _ask(client, cfg, context, question):
    return client.chat(
        [{"role": "system", "content": GROUNDING_SYSTEM},
         {"role": "user", "content": GROUNDING_USER.format(context=context, question=question)}],
        temperature=cfg["run"]["temperature"], max_tokens=cfg["run"]["max_tokens"],
        seed=cfg["run"]["seed"])


def run(cfg: dict, client: LLMClient) -> dict:
    needles = load_jsonl(cfg["paths"]["needles"])
    filler = _filler_words(cfg["paths"]["filler"])
    rng = random.Random(cfg["run"]["seed"])
    rs = cfg["rag_stress"]

    # ---- 5a needle recall heatmap ----
    # NB: for a fixed (length, depth), the haystack prefix before the needle is
    # identical across all needles (deterministic filler) — iterating needles
    # innermost keeps that shared prefix temporally adjacent, which is exactly
    # what DashScope/OpenAI implicit prefix caching needs to hit.
    heatmap, items_5a, calls_5a = {}, [], []
    for length in rs["context_lengths"]:
        heatmap[length] = {}
        for depth in rs["needle_depths"]:
            correct = 0
            for nd in needles:
                ctx = _haystack(filler, nd["fact"], length, depth)
                r = _ask(client, cfg, ctx, nd["question"])
                calls_5a.append(r)
                g = grade_grounded_answer(nd["gold_answer"], None, r.text)
                correct += int(g["passed"])
                items_5a.append({"needle": nd["id"], "length": length, "depth": depth,
                                 "passed": g["passed"], "output": r.text})
            heatmap[length][depth] = round(correct / max(len(needles), 1), 3)

    # ---- 5c noisy retrieval ----
    # No shared prefix here by design (chunks are shuffled per item to mimic a
    # real, imperfect retriever) — caching offers little for this sub-test.
    noisy_acc, items_5c, calls_5c = {}, [], []
    chunk_size = 60
    for k in rs["noisy_k"]:
        correct = 0
        for nd in needles:
            chunks = [nd["fact"]]
            for _ in range(k - 1):
                start = rng.randint(0, max(len(filler) - chunk_size, 0))
                chunks.append(" ".join(filler[start:start + chunk_size]))
            rng.shuffle(chunks)
            ctx = "\n\n---\n\n".join(chunks)
            r = _ask(client, cfg, ctx, nd["question"])
            calls_5c.append(r)
            g = grade_grounded_answer(nd["gold_answer"], None, r.text)
            correct += int(g["passed"])
            items_5c.append({"needle": nd["id"], "k": k, "passed": g["passed"], "output": r.text})
        noisy_acc[k] = round(correct / max(len(needles), 1), 3)

    all_recall = [v for d in heatmap.values() for v in d.values()]
    metrics = {
        "needle_recall_heatmap": heatmap,
        "mean_needle_recall": round(sum(all_recall) / max(len(all_recall), 1), 3),
        "recall_at_max_length": round(
            sum(heatmap[max(heatmap)].values()) / max(len(rs["needle_depths"]), 1), 3),
        "noisy_accuracy_by_k": noisy_acc,
        "n_needles": len(needles),
        "cache_needle_recall": summarize_cache(calls_5a),
        "cache_noisy_retrieval": summarize_cache(calls_5c),
    }
    out_dir = os.path.join(cfg["run"]["results_dir"], client.model.replace("/", "__"))
    save_json(os.path.join(out_dir, "part5_rag_stress.json"),
              {"metrics": metrics, "items_5a": items_5a, "items_5c": items_5c})
    return metrics
