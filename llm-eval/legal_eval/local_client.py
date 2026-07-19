"""In-process candidate client backed by local `transformers` inference.

Alternative to `LLMClient` (which requires a live OpenAI-compatible endpoint,
e.g. vLLM — Linux/WSL-only). Useful for a Windows dev box with a GPU but no
vLLM: loads a HF causal-LM once and serves the same `.chat(...) -> ChatResult`
shape the runners already expect, so `run.py --engine local` can drop it in
for the candidate with zero changes to test1/test2/test3/rag.

Trade-offs vs. a real served endpoint (documented, not hidden):
  - No continuous batching / paged attention -> requests run sequentially.
    Not representative of Test 3's concurrency sweep (that command still
    requires a real HTTP(S) endpoint; `--engine local` does not support it).
  - No `guided_json` grammar-constrained decoding (that's a vLLM extension).
    Test 2's guided-decoding mode is skipped/reported as unavailable.
  - No provider-side prompt caching, so `cached_tokens` is always 0 here.
    KV-cache reuse across calls within one process would need custom paged
    caching outside `transformers.generate`; out of scope for this shim.

Natively-multimodal checkpoints (e.g. Qwen3.5, whose config declares
`architectures: ["Qwen3_5ForConditionalGeneration"]` even for pure-text use —
Qwen3.5 has no separate text-only release, unlike Qwen3-VL vs. plain Qwen3)
need `AutoProcessor` + `AutoModelForImageTextToText` instead of a plain
tokenizer + `AutoModelForCausalLM`, and a different `apply_chat_template`
call shape (`tokenize=True, return_dict=True` in one step, no image content
items — text-only chat still works, just routed through the processor).
Detected automatically from `config.architectures`; requires transformers
new enough for the model's architecture (Qwen3.5 needs >=5.2 — see README).
"""
from __future__ import annotations

import time

from .client import ChatResult


class LocalHFClient:
    def __init__(self, hf_model_id: str, dtype: str = "bf16", device_map: str = "auto",
                 trust_remote_code: bool = False):
        import torch
        from transformers import AutoConfig

        self.model = hf_model_id
        io_kwargs = {"trust_remote_code": trust_remote_code}

        cfg = AutoConfig.from_pretrained(hf_model_id, **io_kwargs)
        archs = getattr(cfg, "architectures", None) or []
        self._multimodal = any(
            "ConditionalGeneration" in a or a.endswith("VL") for a in archs
        )

        if self._multimodal:
            from transformers import AutoProcessor

            self.tok = AutoProcessor.from_pretrained(hf_model_id, **io_kwargs)
        else:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(hf_model_id, **io_kwargs)

        # SDPA (PyTorch's fused scaled-dot-product-attention) instead of the
        # "eager" default: eager materialises a full [heads, seq, seq]
        # attention matrix per layer, which OOMs on long RAG-stress contexts
        # (measured: an 8K-token haystack OOM'd a 3B bf16 model on a 12GB GPU
        # under eager, succeeded under sdpa). Not a substitute for vLLM's
        # paged attention/continuous batching, but needed for this shim to
        # handle Part 6's context lengths at all.
        model_kwargs = dict(io_kwargs, attn_implementation="sdpa")

        if self._multimodal:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        else:
            from transformers import AutoModelForCausalLM

            model_cls = AutoModelForCausalLM

        if dtype == "int4":
            from transformers import BitsAndBytesConfig

            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.lm = model_cls.from_pretrained(
                hf_model_id, quantization_config=quant_cfg, device_map=device_map,
                low_cpu_mem_usage=True, **model_kwargs,
            )
        else:
            dtype_attr = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[dtype]
            self.lm = model_cls.from_pretrained(
                hf_model_id, torch_dtype=getattr(torch, dtype_attr), device_map=device_map,
                **model_kwargs,
            )
        self.lm.eval()
        self._torch = torch

    @property
    def _pad_token_id(self):
        tok = self.tok.tokenizer if self._multimodal else self.tok
        return tok.pad_token_id or tok.eos_token_id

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
        if guided_json is not None:
            # Grammar-constrained decoding is a vLLM extension; don't silently
            # fall back to free generation and let it masquerade as "guided".
            return ChatResult(text="", error="guided_json unsupported by LocalHFClient "
                               "(needs vLLM's guided-decoding backend)")

        torch = self._torch
        if seed is not None:
            torch.manual_seed(seed)

        if self._multimodal:
            # The processor's template expects content as a list of
            # {"type": ..., ...} items (so it can find "image"/"video"
            # entries) — every prompt in this harness uses a plain string,
            # so wrap it. One call then does templating + tokenization +
            # tensorization; no image/video items here, so this is pure text.
            mm_messages = [
                {**m, "content": [{"type": "text", "text": m["content"]}]}
                if isinstance(m["content"], str) else m
                for m in messages
            ]
            inputs = self.tok.apply_chat_template(
                mm_messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", enable_thinking=False,
            ).to(self.lm.device)
        else:
            # enable_thinking=False: Qwen-family "thinking" models otherwise
            # spend the whole max_tokens budget on an invisible reasoning
            # trace and never emit the answer — measured on Qwen3.5-4B: the
            # model correctly worked out the right number in its thinking
            # trace, then got cut off mid-sentence before writing it down.
            # Templates that don't define this variable ignore it (no-op).
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self.tok(prompt, return_tensors="pt").to(self.lm.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = self.lm.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    pad_token_id=self._pad_token_id,
                )
        except Exception as e:  # noqa: BLE001 - surface OOM/etc. like LLMClient does for HTTP errors
            return ChatResult(text="", prompt_tokens=prompt_tokens,
                               latency_s=time.perf_counter() - t0, error=repr(e))
        dt = time.perf_counter() - t0

        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        text = self.tok.batch_decode(gen_ids.unsqueeze(0), skip_special_tokens=True)[0]
        return ChatResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(gen_ids.shape[0]),
            cached_tokens=0,  # no provider-side cache in this local shim (see module docstring)
            latency_s=dt,
        )
