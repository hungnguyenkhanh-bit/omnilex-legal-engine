"""Primitives: config loading, JSONL/JSON IO, Vietnamese-aware text & number
normalisation, refusal + mojibake detection, percentiles.

These are the correctness-critical helpers the graders depend on, so they are
kept small and deterministic.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any, Iterable

import yaml

# --------------------------------------------------------------------------- #
#  Config + IO
# --------------------------------------------------------------------------- #
# Supports ${VAR} and ${VAR:-default} (default used when VAR is unset OR empty).
_ENV_RE = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand_env(m: re.Match) -> str:
    val = os.environ.get(m.group(1), "")
    if not val and m.group(2) is not None:
        return m.group(2)
    return val


def load_config(path: str) -> dict:
    """Load YAML config, expanding ${ENV_VAR} / ${ENV_VAR:-default} references.

    A `.env` file next to the config (or in cwd) is loaded first if present, so
    Qwen / Alibaba DashScope credentials never need to be hardcoded.
    """
    _load_dotenv(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = _ENV_RE.sub(_expand_env, raw)
    return yaml.safe_load(raw)


def _load_dotenv(config_path: str) -> None:
    """Best-effort load of a `.env` file into os.environ (does not overwrite
    variables already set in the real environment). Uses python-dotenv when
    available, otherwise a minimal built-in parser so there is no hard dep."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(config_path)), os.pardir, ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]
    env_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not env_path:
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path, override=False)
        return
    except Exception:  # noqa: BLE001 - fall back to the tiny parser below
        pass
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


def load_jsonl(path: str) -> list[dict]:
    items: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                items.append(json.loads(line))
    return items


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
#  Text normalisation
# --------------------------------------------------------------------------- #
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def normalize_text(s: str) -> str:
    s = nfc(s).lower()
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- #
#  Vietnamese number parsing (fines, days, articles, percentages ...)
# --------------------------------------------------------------------------- #
_MULTIPLIERS = {
    "nghìn": 1_000, "ngàn": 1_000,
    "triệu": 1_000_000,
    "tỷ": 1_000_000_000, "tỉ": 1_000_000_000,
}
_NUM_RE = re.compile(r"(\d[\d.,]*)\s*(nghìn|ngàn|triệu|tỷ|tỉ)?")


def _to_number(raw: str) -> float | None:
    """Parse a numeric token that may use VN '.' thousands / ',' decimal grouping."""
    raw = raw.strip().strip(".,")
    if not raw:
        return None
    if "." in raw and "," in raw:            # 5.000.000,50 -> . thousands, , decimal
        raw = raw.replace(".", "").replace(",", ".")
    elif "," in raw:
        parts = raw.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:   # 1,5 -> decimal
            raw = raw.replace(",", ".")
        else:                                          # 1,234 -> thousands
            raw = raw.replace(",", "")
    elif "." in raw:
        parts = raw.split(".")
        if all(len(p) == 3 for p in parts[1:]):        # 5.000.000 -> thousands
            raw = raw.replace(".", "")
        # else: treat as decimal, keep as-is
    try:
        return float(raw)
    except ValueError:
        return None


def extract_numbers(s: str) -> set[int]:
    """Canonical set of integer values in a string, applying VN scale words.

    "5 triệu đồng" -> {5000000};  "Điều 15" -> {15};  "90 ngày" -> {90}.
    """
    out: set[int] = set()
    for m in _NUM_RE.finditer(normalize_text(s)):
        num = _to_number(m.group(1))
        if num is None:
            continue
        if m.group(2):
            num *= _MULTIPLIERS[m.group(2)]
        out.add(int(round(num)))
    return out


# --------------------------------------------------------------------------- #
#  Refusal detection (for Test 1b out-of-context items)
# --------------------------------------------------------------------------- #
_REFUSAL_PATTERNS = [
    r"không cung cấp", r"không có (thông tin|quy định|nội dung|đề cập)",
    r"ngữ cảnh (không|chưa)", r"không đề cập", r"không tìm thấy",
    r"không nêu( rõ)?", r"không đủ (thông tin|căn cứ)",
    r"không thể (trả lời|xác định)", r"không được (cung cấp|nêu)",
    r"chưa có thông tin", r"văn bản không",
    r"does not (provide|contain|mention|specify)",
    r"cannot (find|answer|determine)", r"no information",
    r"not (provided|mentioned|available) in the context",
]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS))


def is_refusal(output: str) -> bool:
    return bool(_REFUSAL_RE.search(normalize_text(output)))


# --------------------------------------------------------------------------- #
#  Mojibake / diacritic-corruption detection (UTF-8 mis-decode markers)
# --------------------------------------------------------------------------- #
_MOJIBAKE_MARKERS = ["�", "á»", "áº", "Ã¡", "Ã ", "Ã©", "Ä‘", "Æ°", "Ã´", "Ã¢"]


def has_mojibake(s: str) -> bool:
    return any(m in s for m in _MOJIBAKE_MARKERS)


# --------------------------------------------------------------------------- #
#  Stats
# --------------------------------------------------------------------------- #
def percentile(values: Iterable[float], p: float) -> float:
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(values: Iterable[float]) -> float:
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else float("nan")


# --------------------------------------------------------------------------- #
#  Prompt-cache effectiveness (DashScope/OpenAI implicit prefix caching)
# --------------------------------------------------------------------------- #
def summarize_cache(results: Iterable) -> dict:
    """Aggregate cache hit-rate from a batch of ChatResult/StreamStats objects.

    `cached_tokens` is 0 for endpoints that don't report it (e.g. vLLM), so
    this degrades to an all-zero, non-misleading summary rather than erroring.
    """
    prompt_tokens = cached_tokens = 0
    for r in results:
        prompt_tokens += getattr(r, "prompt_tokens", 0) or 0
        cached_tokens += getattr(r, "cached_tokens", 0) or 0
    rate = round(cached_tokens / prompt_tokens, 4) if prompt_tokens else 0.0
    return {
        "total_prompt_tokens": prompt_tokens,
        "total_cached_tokens": cached_tokens,
        "cache_hit_rate": rate,
    }
