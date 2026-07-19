"""Test 3 — Latency & throughput under load (→ Fast & Available).

Concurrency sweep with a ~4K-token prompt. Measures TTFT, ITL, per-user tok/s,
system throughput, degradation factor, and error rate. Requires a live endpoint.

NOTE: this is largely a SERVING-STACK result — keep vLLM version + GPU constant.
"""
from __future__ import annotations

import asyncio
import os

from ..client import stream_once
from ..utils import mean, percentile, save_json


def _build_long_prompt(filler_path: str, target_tokens: int) -> str:
    """Approximate a target token count (~0.75 tokens/word heuristic) from filler."""
    with open(filler_path, "r", encoding="utf-8") as f:
        base = f.read().strip()
    if not base:
        base = "Đây là văn bản pháp luật mẫu dùng để kiểm thử tải hệ thống. " * 20
    target_words = int(target_tokens / 0.75)
    words: list[str] = []
    src = base.split()
    while len(words) < target_words:
        words.extend(src)
    return " ".join(words[:target_words])


async def _run_level(cfg, filler_prompt, concurrency: int, n: int):
    cand = cfg["candidate"]
    headers = {"Authorization": f"Bearer {cand.get('api_key', 'EMPTY') or 'EMPTY'}",
               "Content-Type": "application/json"}
    messages = [
        {"role": "system", "content": "Bạn là trợ lý pháp lý. Trả lời ngắn gọn dựa trên ngữ cảnh."},
        {"role": "user", "content": filler_prompt +
         "\n\nCÂU HỎI: Tóm tắt nội dung chính của văn bản trên trong 3 câu."},
    ]
    sem = asyncio.Semaphore(concurrency)

    async def one():
        async with sem:
            return await stream_once(
                cand["base_url"], cand["model"], headers, messages,
                max_tokens=cfg["load_test"]["max_tokens"],
                temperature=0.0, timeout=cand["timeout_s"])

    import time
    t0 = time.perf_counter()
    results = await asyncio.gather(*[one() for _ in range(n)])
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    errors = len(results) - len(ok)
    ttfts_ms = [r.ttft_s * 1000 for r in ok]
    itl_means = [mean(r.itl_ms) for r in ok if r.itl_ms]
    per_user_tps = [(r.completion_tokens / r.total_s) for r in ok if r.total_s > 0]
    total_tokens = sum(r.completion_tokens for r in ok)

    return {
        "concurrency": concurrency,
        "n_requests": n,
        "error_rate": round(errors / max(n, 1), 4),
        "ttft_ms_p50": round(percentile(ttfts_ms, 50), 1),
        "ttft_ms_p95": round(percentile(ttfts_ms, 95), 1),
        "ttft_ms_p99": round(percentile(ttfts_ms, 99), 1),
        "itl_ms_mean": round(mean(itl_means), 2),
        "per_user_tok_s_p50": round(percentile(per_user_tps, 50), 2),
        "system_throughput_tok_s": round(total_tokens / wall, 1) if wall else 0.0,
    }


def run(cfg: dict, model_label: str) -> dict:
    lt = cfg["load_test"]
    filler_prompt = _build_long_prompt(cfg["paths"]["filler"], lt["prompt_tokens_target"])

    async def _all():
        # warmup (discarded)
        await _run_level(cfg, filler_prompt, concurrency=2,
                         n=cfg["load_test"]["warmup_requests"])
        levels = []
        for c in lt["concurrency_levels"]:
            levels.append(await _run_level(cfg, filler_prompt, c, lt["requests_per_level"]))
        return levels

    levels = asyncio.run(_all())
    by_c = {lv["concurrency"]: lv for lv in levels}
    base_tps = by_c.get(1, levels[0])["per_user_tok_s_p50"] or 1.0
    max_c = max(by_c)
    degradation = round((by_c[max_c]["per_user_tok_s_p50"] or 0) / base_tps, 3)

    metrics = {
        "levels": levels,
        "ttft_p95_ms_at_max_conc": by_c[max_c]["ttft_ms_p95"],
        "per_user_tok_s_at_1": by_c.get(1, levels[0])["per_user_tok_s_p50"],
        "degradation_factor": degradation,
        "error_rate_at_max_conc": by_c[max_c]["error_rate"],
        "max_concurrency": max_c,
    }
    out_dir = os.path.join(cfg["run"]["results_dir"], model_label.replace("/", "__"))
    save_json(os.path.join(out_dir, "test3_latency.json"), {"metrics": metrics})
    return metrics
