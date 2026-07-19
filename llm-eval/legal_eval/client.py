"""OpenAI-compatible LLM client (works with vLLM, TGI, SGLang, or any hosted
OpenAI-compatible endpoint).

- `LLMClient.chat`  : synchronous, used by all quality tests.
- `stream_once`     : async streaming variant that measures TTFT (time-to-first-token)
                      and ITL (inter-token latency) precisely; not currently used by any
                      runner (the concurrency/latency test that needed it was removed —
                      see EVALUATION_PLAN.md's Part 0 scope note), kept for a future
                      real-served-endpoint load test if one is reintroduced.

Prompt caching (cost/perf): DashScope applies implicit prefix caching
automatically to Qwen models — there is no request flag to turn on, and it
cannot be disabled. It matches the longest common prefix of the `messages`
array against recent requests (min. ~1024 tokens to be cache-eligible) and
discounts/speeds up the matched portion. OpenAI's API reports the same
`usage.prompt_tokens_details.cached_tokens` field for its own caching. The
harness's job is therefore just to (a) keep prompts structured so the large,
repeated content (system prompt, shared context/filler) comes BEFORE the
small per-item tail (question), which `prompts.py` already does, and (b)
read `cached_tokens` back out so cache hit-rate is a measured metric instead
of an assumption — see `ChatResult.cached_tokens` / `StreamStats.cached_tokens`
below, and `legal_eval.utils.summarize_cache`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 180):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.headers = {
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
            "Content-Type": "application/json",
        }

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = None,
        guided_json: dict | None = None,
        response_format: dict | None = None,
        extra_body: dict | None = None,
    ) -> ChatResult:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = response_format
        # vLLM extension: guided_json enforces a JSON schema at decode time (Test 2 Mode B).
        if guided_json is not None:
            payload["guided_json"] = guided_json
        # Generic pass-through for provider-specific fields, e.g. Gemini's
        # `reasoning_effort` (OpenAI-standard name, mapped to thinking_level/
        # thinking_budget by Google's compat layer) — a fixed max_tokens
        # budget can otherwise be entirely consumed by invisible "thinking"
        # tokens, leaving zero for the actual answer.
        if extra_body:
            payload.update(extra_body)

        t0 = time.perf_counter()
        data = None
        err: Exception | None = None
        # Retry rate limits (429) and transient server errors (5xx) with
        # backoff — hit in practice grading Test 3 against Gemini's free
        # tier: 6 back-to-back judge calls exceeded its RPM cap mid-run and
        # silently dropped 5/6 scores until this was added. Respects
        # Retry-After when the provider sends one; exponential backoff otherwise.
        for attempt in range(5):
            try:
                with httpx.Client(timeout=self.timeout) as c:
                    r = c.post(f"{self.base_url}/chat/completions", json=payload, headers=self.headers)
                    if r.status_code == 429 or r.status_code >= 500:
                        retry_after = r.headers.get("retry-after")
                        wait = float(retry_after) if retry_after else min(2 ** attempt, 30)
                        if attempt < 4:
                            time.sleep(wait)
                            continue
                    r.raise_for_status()
                    data = r.json()
                    err = None
                    break
            except Exception as e:  # noqa: BLE001 - surface any transport/HTTP error to the runner
                err = e
                if attempt < 4:
                    time.sleep(min(2 ** attempt, 30))
        if data is None:
            return ChatResult(text="", latency_s=time.perf_counter() - t0, error=repr(err))

        dt = time.perf_counter() - t0
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        usage = data.get("usage") or {}
        # OpenAI + DashScope both surface cache hits at this path when the
        # provider supports prompt/context caching; absent otherwise (e.g. vLLM).
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return ChatResult(
            text=text,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            cached_tokens=cached or 0,
            latency_s=dt,
        )


@dataclass
class StreamStats:
    ttft_s: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    total_s: float = 0.0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    ok: bool = False
    error: str | None = None


async def stream_once(
    base_url: str,
    model: str,
    headers: dict,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout: float = 180,
) -> StreamStats:
    """One streaming request; captures TTFT and per-token inter-token latencies."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    t0 = time.perf_counter()
    ttft: float | None = None
    last = t0
    itl: list[float] = []
    ntok = 0
    usage_tokens: int | None = None
    prompt_tokens = 0
    cached_tokens = 0
    try:
        async with httpx.AsyncClient(timeout=timeout) as c:
            async with c.stream("POST", url, json=payload, headers=headers) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    obj = json.loads(chunk)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content")
                        if delta:
                            now = time.perf_counter()
                            if ttft is None:
                                ttft = now - t0
                            else:
                                itl.append((now - last) * 1000.0)
                            last = now
                            ntok += 1
                    if obj.get("usage"):
                        usage_tokens = obj["usage"].get("completion_tokens")
                        prompt_tokens = obj["usage"].get("prompt_tokens", 0)
                        cached_tokens = (obj["usage"].get("prompt_tokens_details") or {}).get(
                            "cached_tokens", 0) or 0
    except Exception as e:  # noqa: BLE001
        return StreamStats(total_s=time.perf_counter() - t0, ok=False, error=repr(e))

    return StreamStats(
        ttft_s=ttft,
        itl_ms=itl,
        total_s=time.perf_counter() - t0,
        completion_tokens=usage_tokens if usage_tokens else ntok,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        ok=ttft is not None,
    )
