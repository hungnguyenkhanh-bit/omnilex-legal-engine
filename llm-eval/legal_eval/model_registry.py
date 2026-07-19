"""Registry of open-weight, Vietnamese-capable candidate models for the local
HF-`transformers` survey (as opposed to the served-endpoint harness in
`client.py`/`run.py`, which talks to a vLLM/DashScope OpenAI-compatible URL).

Two tiers, matching EVALUATION_PLAN.md's format axes:
  - "sub4b"  : <4B params. Surveyed at FP32 (native), and BF16/FP16.
  - "large4bit" : 8B-32B params. Surveyed ONLY at 4-bit (never fits the sub-4B
    cap otherwise; loaded via a prequantized repo, a GGUF build, or on-the-fly
    bitsandbytes NF4).

Import-time cost is zero: this module defines metadata only. `torch` /
`transformers` are imported lazily inside `load_model`, so listing the
registry (`list_models`, the `--list` CLI) never touches a GPU/CPU or
downloads anything. Use `loaded_model(...)` to load-use-free one model at a
time when actually running a sweep across many candidates.
"""
from __future__ import annotations

import gc
import os
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str                        # short id: results dir slug / CLI arg
    hf_id: str                      # HF hub repo id for tokenizer + FP32/BF16/FP16
    params_b: float                 # advertised (effective, for MatFormer-style) param count
    tier: str                       # "sub4b" | "large4bit"
    vn_note: str                    # why it's relevant for Vietnamese / caveats
    native_dtype: str = "bf16"      # dtype the checkpoint ships as
    trust_remote_code: bool = False
    gated: bool = False             # requires HF license acceptance + HF_TOKEN
    int4_repo: str | None = None    # prequantized AWQ/GPTQ/bnb repo, if one exists
    gguf_repo: str | None = None    # prequantized GGUF repo, if one exists
    gguf_file: str | None = None    # specific .gguf filename within gguf_repo


# --------------------------------------------------------------------------- #
#  Tier 1 — sub-4B survey set
# --------------------------------------------------------------------------- #
SUB_4B_MODELS: list[ModelSpec] = [
    # --- user-provided ---
    ModelSpec(
        "qwen3-4b-vn-legal", "luanngo/Qwen3-4B-VietNamese-Legal-Chat", 4.0, "sub4b",
        "Community Qwen3 fine-tune specifically on Vietnamese legal QA/chat data.",
    ),
    ModelSpec(
        "llama32-3b-instruct", "meta-llama/Llama-3.2-3B-Instruct", 3.2, "sub4b",
        "Meta multilingual instruct; VN not a headline language but broad pretrain coverage.",
        gated=True,
    ),
    ModelSpec(
        # NB: user wrote "gemma-4-E2B" — verified real (Gemma 4, released after the
        # Gemma 3n generation). "E2B" = 2B *effective* params via PLE offload; raw
        # on-disk params are larger.
        "gemma4-e2b-it", "google/gemma-4-E2B-it", 2.0, "sub4b",
        "Gemma 4 E2B-IT; effective ~2B params (MatFormer/PLE offload), 140+ languages.",
        gated=True,
    ),
    ModelSpec(
        "gemma4-e4b-it", "google/gemma-4-E4B-it", 4.0, "sub4b",
        "Gemma 4 E4B-IT; effective ~4B params, boundary case vs the 3B pack.",
        gated=True,
        gguf_repo="google/gemma-4-E4B-it-qat-q4_0-gguf", gguf_file="gemma-4-E4B-it-Q4_0.gguf",
    ),
    ModelSpec(
        "phogpt-4b-chat", "vinai/PhoGPT-4B-Chat", 3.7, "sub4b",
        "VinAI's Vietnamese-native GPT (102B VN-token pretrain), instruction-tuned.",
        trust_remote_code=True,
    ),

    # --- additions (10) ---
    ModelSpec(
        "qwen25-3b-instruct", "Qwen/Qwen2.5-3B-Instruct", 3.1, "sub4b",
        "Harness's default served candidate; documented VN coverage (29+ languages).",
    ),
    ModelSpec(
        "qwen25-1p5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct", 1.5, "sub4b",
        "Smallest Qwen2.5 instruct tier; efficiency/latency floor for the sweep.",
    ),
    ModelSpec(
        "vinallama-2p7b-chat", "vilm/vinallama-2.7b-chat", 2.7, "sub4b",
        "VinaLLaMA — pretrained from scratch on Vietnamese corpora, chat-tuned; "
        "reportedly beats PhoGPT-7B5-Instruct at 60% of the inference cost.",
        native_dtype="fp16",
    ),
    ModelSpec(
        "gemsura-2b", "ura-hcmut/GemSUra-2B", 2.0, "sub4b",
        "HCMUT/Stanford NLP's Vietnamese-adapted Gemma (NAACL 2024).",
    ),
    ModelSpec(
        "gemma2-2b-it", "google/gemma-2-2b-it", 2.6, "sub4b",
        "Gemma 2 2B instruct; solid multilingual baseline, cheap on CPU/edge.",
        gated=True,
    ),
    ModelSpec(
        "phi35-mini-instruct", "microsoft/Phi-3.5-mini-instruct", 3.8, "sub4b",
        "128-language claim incl. Vietnamese; strong reasoning-per-parameter baseline.",
    ),
    ModelSpec(
        "seallm-v3-1p5b-chat", "SeaLLMs/SeaLLMs-v3-1.5B-Chat", 1.5, "sub4b",
        "DAMO Academy's SEA-language family; Vietnamese is a first-class target.",
    ),
    ModelSpec(
        "sailor-1p8b-chat", "sail/Sailor-1.8B-Chat", 1.8, "sub4b",
        "Sea AI Lab / SUTD; continually pretrained from Qwen1.5 on SEA languages incl. VN.",
    ),
    ModelSpec(
        "sailor-4b-chat", "sail/Sailor-4B-Chat", 4.0, "sub4b",
        "Sailor's largest sub-4B tier; boundary case, worth benchmarking against the 3B pack.",
    ),
    ModelSpec(
        "phogpt-4b-base", "vinai/PhoGPT-4B", 3.7, "sub4b",
        "Base (non-chat) PhoGPT; isolates the instruction-tuning delta vs. -Chat.",
        trust_remote_code=True,
    ),
]

# --------------------------------------------------------------------------- #
#  Tier 2 — 8B-32B, surveyed ONLY at 4-bit
# --------------------------------------------------------------------------- #
LARGE_4BIT_MODELS: list[ModelSpec] = [
    # SEA-LION v4 (user-provided) — the collection's actual 4-bit-relevant members.
    ModelSpec(
        "sea-lion-v4-qwen-32b-4bit", "aisingapore/Qwen-SEA-LION-v4-32B-IT", 32.0, "large4bit",
        "AI Singapore SEA-LION v4 on a Qwen3-32B base; VN is an explicit target language.",
        int4_repo="aisingapore/Qwen-SEA-LION-v4-32B-IT-4BIT",
    ),
    ModelSpec(
        "sea-lion-v4-apertus-8b", "aisingapore/Apertus-SEA-LION-v4-8B-IT", 8.0, "large4bit",
        "SEA-LION v4 text-only 8B IT; loaded via on-the-fly bitsandbytes NF4 (no prequant repo).",
    ),
    ModelSpec(
        "sea-lion-v4-gemma-27b", "aisingapore/Gemma-SEA-LION-v4-27B-IT", 27.0, "large4bit",
        "SEA-LION v4 on a Gemma base; NVFP4-quantized build available for GPUs that support it.",
        gated=True,
    ),
    # Official Qwen AWQ int4 builds (fairness note: same recipe as the sub-4B Qwen rows).
    ModelSpec(
        "qwen25-14b-instruct-awq", "Qwen/Qwen2.5-14B-Instruct-AWQ", 14.0, "large4bit",
        "Official Qwen AWQ 4-bit build.",
        int4_repo="Qwen/Qwen2.5-14B-Instruct-AWQ",
    ),
    ModelSpec(
        "qwen25-32b-instruct-awq", "Qwen/Qwen2.5-32B-Instruct-AWQ", 32.0, "large4bit",
        "Upper bound of a typical size cap; official 4-bit AWQ.",
        int4_repo="Qwen/Qwen2.5-32B-Instruct-AWQ",
    ),
    # Vietnamese-native larger models, quantized on the fly (no official prequant repo).
    ModelSpec(
        "vistral-7b-chat", "Viet-Mistral/Vistral-7B-Chat", 7.0, "large4bit",
        "Mistral continually pretrained + SFT on Vietnamese (extended VN tokenizer).",
    ),
    ModelSpec(
        "vinallama-7b-chat", "vilm/vinallama-7b-chat", 7.0, "large4bit",
        "VinaLLaMA's larger tier.",
    ),
    ModelSpec(
        "sailor-14b-chat", "sail/Sailor-14B-Chat", 14.0, "large4bit",
        "Sailor's largest tier (base: Qwen1.5-14B), continually pretrained on SEA "
        "languages incl. Vietnamese; rounds out the Sailor family alongside the "
        "sub-4B sailor-1p8b-chat/sailor-4b-chat rows.",
        gguf_repo="sail/Sailor-14B-Chat-gguf", gguf_file="ggml-model-Q4_K_M.gguf",
    ),
]

ALL_MODELS: list[ModelSpec] = SUB_4B_MODELS + LARGE_4BIT_MODELS
_BY_KEY = {m.key: m for m in ALL_MODELS}


def get_spec(key: str) -> ModelSpec:
    try:
        return _BY_KEY[key]
    except KeyError as e:
        raise KeyError(f"Unknown model key {key!r}. Known: {sorted(_BY_KEY)}") from e


def list_models(tier: str | None = None) -> list[ModelSpec]:
    return [m for m in ALL_MODELS if tier is None or m.tier == tier]


# --------------------------------------------------------------------------- #
#  VRAM fit check — this deployment target is a single RTX 3060, 12GB.
#  Rough go/no-go estimate only: weights + a fixed slice for CUDA context,
#  activations, and a modest KV cache. `device_map="auto"` will silently
#  CPU-offload the overflow instead of erroring, so "too big" here means
#  "will offload and be slow", not "will crash".
# --------------------------------------------------------------------------- #
GPU_VRAM_GB = 12.0  # RTX 3060

_BYTES_PER_PARAM = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "int4": 0.65,   # bitsandbytes NF4 / GGUF Q4_K_M-ish, incl. packing overhead
}
_FIXED_OVERHEAD_GB = 1.5


def estimate_vram_gb(params_b: float, precision: str) -> float:
    return round(params_b * _BYTES_PER_PARAM[precision] + _FIXED_OVERHEAD_GB, 1)


def fits_budget(params_b: float, precision: str, budget_gb: float = GPU_VRAM_GB) -> bool:
    return estimate_vram_gb(params_b, precision) <= budget_gb


def fit_report(spec: ModelSpec, budget_gb: float = GPU_VRAM_GB) -> str:
    """Precisions actually relevant to this spec's tier, each annotated fit/too-big."""
    precisions = ("fp32", "bf16") if spec.tier == "sub4b" else ("int4",)
    parts = []
    for p in precisions:
        est = estimate_vram_gb(spec.params_b, p)
        parts.append(f"{p}={est}GB({'fits' if est <= budget_gb else 'TOO BIG'})")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
#  Efficient, lazy loading — nothing above this line touches torch/transformers.
# --------------------------------------------------------------------------- #
_DTYPE_ATTR = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def load_model(key: str, precision: str | None = None, device_map: str = "auto"):
    """Load exactly one model by registry key. Imports torch/transformers here
    (not at module level) so importing/listing the registry never allocates.

    precision: "fp32" | "bf16" | "fp16" | "int4"
      - defaults to the spec's native_dtype
      - "int4" prefers a prequantized `int4_repo`, then a `gguf_repo`/`gguf_file`,
        and falls back to on-the-fly bitsandbytes NF4 on the base `hf_id`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = get_spec(key)
    precision = precision or spec.native_dtype
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    common = {"trust_remote_code": spec.trust_remote_code, "token": token}

    if precision == "int4" and spec.int4_repo:
        tok = AutoTokenizer.from_pretrained(spec.int4_repo, **common)
        model = AutoModelForCausalLM.from_pretrained(
            spec.int4_repo, device_map=device_map, low_cpu_mem_usage=True, **common,
        )
    elif precision == "int4" and spec.gguf_repo:
        tok = AutoTokenizer.from_pretrained(spec.gguf_repo, gguf_file=spec.gguf_file, **common)
        model = AutoModelForCausalLM.from_pretrained(
            spec.gguf_repo, gguf_file=spec.gguf_file, device_map=device_map, **common,
        )
    elif precision == "int4":
        from transformers import BitsAndBytesConfig

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained(spec.hf_id, **common)
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, quantization_config=quant_cfg, device_map=device_map,
            low_cpu_mem_usage=True, **common,
        )
    else:
        tok = AutoTokenizer.from_pretrained(spec.hf_id, **common)
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=getattr(torch, _DTYPE_ATTR[precision]),
            device_map=device_map, low_cpu_mem_usage=True, **common,
        )

    model.eval()
    return tok, model


@contextmanager
def loaded_model(key: str, precision: str | None = None, device_map: str = "auto"):
    """Load, yield, then free — so a sweep across the whole registry never
    holds more than one model's weights in memory at a time."""
    import torch

    tok, model = load_model(key, precision=precision, device_map=device_map)
    try:
        yield tok, model
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="List (never loads) the Vietnamese-capable model registry")
    ap.add_argument("--tier", choices=["sub4b", "large4bit"], default=None)
    ap.add_argument("--vram-gb", type=float, default=GPU_VRAM_GB,
                     help=f"GPU VRAM budget to fit-check against (default: {GPU_VRAM_GB}, RTX 3060)")
    args = ap.parse_args()

    for spec in list_models(args.tier):
        flags = []
        if spec.gated:
            flags.append("gated")
        if spec.trust_remote_code:
            flags.append("trust_remote_code")
        if spec.int4_repo or spec.gguf_repo:
            flags.append("has-prequant")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(
            f"{spec.key:28s} {spec.hf_id:45s} {spec.params_b:>5.1f}B  {spec.tier:10s} "
            f"{fit_report(spec, args.vram_gb)}{flag_str}"
        )
