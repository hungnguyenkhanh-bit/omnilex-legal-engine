"""OpenAI-compatible LLM client (works with vLLM, TGI, SGLang, or any hosted
OpenAI-compatible endpoint).

- `LLMClient.chat`  : synchronous, used by all quality tests.
- `stream_once`     : async streaming, used by the Test 3 load harness to measure
                      TTFT (time-to-first-token) and ITL (inter-token latency) precisely.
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

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout) as c:
                r = c.post(f"{self.base_url}/chat/completions", json=payload, headers=self.headers)
                r.raise_for_status()
                data = r.json()
        except Exception as e:  # noqa: BLE001 - surface any transport/HTTP error to the runner
            return ChatResult(text="", latency_s=time.perf_counter() - t0, error=repr(e))

        dt = time.perf_counter() - t0
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        usage = data.get("usage") or {}
        return ChatResult(
            text=text,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_s=dt,
        )


@dataclass
class StreamStats:
    ttft_s: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    total_s: float = 0.0
    completion_tokens: int = 0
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
    except Exception as e:  # noqa: BLE001
        return StreamStats(total_s=time.perf_counter() - t0, ok=False, error=repr(e))

    return StreamStats(
        ttft_s=ttft,
        itl_ms=itl,
        total_s=time.perf_counter() - t0,
        completion_tokens=usage_tokens if usage_tokens else ntok,
        ok=ttft is not None,
    )
