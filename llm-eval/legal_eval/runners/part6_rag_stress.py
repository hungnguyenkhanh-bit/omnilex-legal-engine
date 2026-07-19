"""Part 6 — RAG-specific stress tests.

6a  Long-context recall (needle-in-a-haystack) across depth x length.
6c  Noisy-retrieval robustness (1 relevant chunk + k-1 distractor chunks).

A legal RAG lives or dies on these; many "32K" small models collapse past 8-16K.
"""
from __future__ import annotations

import os
import random

from ..client import LLMClient
from ..graders import grade_grounded_answer
from ..prompts import GROUNDING_SYSTEM, GROUNDING_USER
from ..utils import load_jsonl, save_json


def _filler_words(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        text = "Văn bản pháp luật mẫu dùng để kiểm thử ngữ cảnh dài. " * 50
    return text.split()


def _haystack(filler: list[str], needle: str, target_tokens: int, depth: float) -> str:
    n_words = max(int(target_tokens / 0.75), 50)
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

    # ---- 6a needle recall heatmap ----
    heatmap, items_6a = {}, []
    for length in rs["context_lengths"]:
        heatmap[length] = {}
        for depth in rs["needle_depths"]:
            correct = 0
            for nd in needles:
                ctx = _haystack(filler, nd["fact"], length, depth)
                r = _ask(client, cfg, ctx, nd["question"])
                g = grade_grounded_answer(nd["gold_answer"], None, r.text)
                correct += int(g["passed"])
                items_6a.append({"needle": nd["id"], "length": length, "depth": depth,
                                 "passed": g["passed"], "output": r.text})
            heatmap[length][depth] = round(correct / max(len(needles), 1), 3)

    # ---- 6c noisy retrieval ----
    noisy_acc, items_6c = {}, []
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
            g = grade_grounded_answer(nd["gold_answer"], None, r.text)
            correct += int(g["passed"])
            items_6c.append({"needle": nd["id"], "k": k, "passed": g["passed"], "output": r.text})
        noisy_acc[k] = round(correct / max(len(needles), 1), 3)

    all_recall = [v for d in heatmap.values() for v in d.values()]
    metrics = {
        "needle_recall_heatmap": heatmap,
        "mean_needle_recall": round(sum(all_recall) / max(len(all_recall), 1), 3),
        "recall_at_max_length": round(
            sum(heatmap[max(heatmap)].values()) / max(len(rs["needle_depths"]), 1), 3),
        "noisy_accuracy_by_k": noisy_acc,
        "n_needles": len(needles),
    }
    out_dir = os.path.join(cfg["run"]["results_dir"], client.model.replace("/", "__"))
    save_json(os.path.join(out_dir, "part6_rag_stress.json"),
              {"metrics": metrics, "items_6a": items_6a, "items_6c": items_6c})
    return metrics
