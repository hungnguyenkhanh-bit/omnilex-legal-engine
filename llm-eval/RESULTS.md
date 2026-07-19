# Evaluation Results — Sub-4B VN-Legal LLM Comparison

**Run date:** 2026-07-19
**Harness:** this repo (`run.py` / `legal_eval/`), `--engine local` (in-process `transformers`
on a single RTX 3060 12GB — no vLLM available on this box). Judge = Gemini
(`gemini-2.5-flash`, then `gemini-3.1-flash-lite` after the former's free-tier
daily quota was exhausted mid-run — see Caveats).

## Winner: Qwen3.5-4B (with an asterisk on eligibility)

**Perfect score across every test** — 1.00 on Accurate, Reasoning, Ease-of-use,
and Efficiency, composite 1.000, no gate failures. But its checkpoint's total
on-disk size corresponds to ~4.66B params (it bundles a vision tower even for
this text-only use — see below), which is arguably over the plan's `< 4B`
cap depending on how "parameter count" is interpreted for a natively
multimodal model whose language backbone alone is ~4B.

**If you need an unambiguous, no-asterisk eligible pick: Qwen2.5-3B-Instruct**
(0.997 composite, 3.09B params, cleanly under the cap, no gate failures).

## Scorecard (all 8 candidates run)

| Model | Params | Composite | Accurate | Reasoning | Ease-of-use | Efficiency | Gate |
|---|---|---|---|---|---|---|---|
| **Qwen3.5-4B** | ~4.66B total (text backbone ~4B) ⚠️ | **1.000** | 1.00 | 1.00 | 1.00 | 1.00 | ✅ |
| **Qwen2.5-3B-Instruct** | 3.09B ✅ | 0.997 | 1.00 | 1.00 | 0.97 | 1.00 | ✅ |
| Qwen3-4B-Instruct-2507 | ~4.02B ⚠️ | 0.981 | 0.96 | 1.00 | 1.00 | 1.00 | ✅ |
| Qwen3-1.7B | 1.7B ✅ | 0.944 | 0.88 | 1.00 | 1.00 | 1.00 | ✅ |
| Qwen3.5-2B | ~2.6B total ✅ | 0.940 | 0.88 | 1.00 | 0.97 | 1.00 | ✅ |
| Phi-4-mini-instruct | 3.8B ✅ | 0.770 | 0.67 | 1.00 | 0.33 | 1.00 | ❌ eliminated |
| Sailor2-1B-Chat | 1B ✅ | 0.450 | 0.41 | 0.48 | 0.00 | 1.00 | ❌ eliminated |
| Qwen3-Reranker-4B | 4B (wrong task) | 0.350 | 0.50 | 0.00 | 0.00 | 1.00 | ✅ passes gate, but useless |

Composite weights: Accurate 45%, Reasoning 30%, Ease-of-use 12.5%, Efficiency 12.5%
(Fast & Available dropped — see `EVALUATION_PLAN.md` Part 0).

## What changed since the first 4-model comparison

Three real, verified engineering problems were found and fixed while adding
these candidates — not just more data, but methodology corrections that
overturned some of the earlier results:

1. **Upgraded `transformers` 4.55.0 → 5.2.0** in this shared conda env (also
   used by unrelated projects) to unlock Qwen3.5's architecture
   (`qwen3_5`/`Qwen3_5ForConditionalGeneration`, needs >=5.2). Verified
   `sentence-transformers` (the one declared dependent, which pins
   `transformers<5.0.0`) still works end-to-end with a real encode call
   before proceeding, and re-verified every previously-tested model still
   loads and generates correctly post-upgrade.
2. **Qwen3.5 is natively multimodal** — its checkpoints are saved as
   `Qwen3_5ForConditionalGeneration` even with no separate text-only release,
   so `local_client.py` needed a second code path: `AutoProcessor` +
   `AutoModelForImageTextToText` instead of `AutoTokenizer` +
   `AutoModelForCausalLM`, detected automatically from `config.architectures`.
3. **Thinking-mode budget exhaustion — the big one.** Qwen3.5-4B's *first*
   run scored **0.0 grounded accuracy** with every answerable item marked as
   a hallucinated refusal. The raw output showed why: the model was
   correctly reasoning through the answer in a `"Thinking Process:"` trace,
   got cut off mid-sentence at `max_tokens=512` one word before writing the
   correct number, and my refusal-detector regex false-matched on the model
   *quoting its own system-prompt instructions* inside that truncated trace
   (the literal phrase `"Ngữ cảnh không cung cấp thông tin này"` appears
   there as quoted text, not as an actual refusal). Fixed by passing
   `enable_thinking=False` to `apply_chat_template` (a standard Qwen
   mechanism). Re-running Qwen3.5-4B with the fix took it from **0.0 → 1.000
   composite** — the single largest swing in this whole comparison. Also
   re-ran Qwen3-1.7B (0.944 vs. its original 0.722 accuracy) for the same
   reason; Qwen3.5-2B's numbers were unchanged before/after (that checkpoint
   wasn't hitting the budget wall), confirming its original run was valid.

## New candidates, one at a time

### Qwen3.5-4B — see above (winner by score, eligibility asterisk)

### Qwen3-1.7B — strong, genuinely eligible (1.7B)
Grounded accuracy 0.94 (1 hallucination), perfect JSON (free-gen), syllogism
fully-correct 0.83, perfect RAG recall at full 8K context (no OOM — smaller
model). Best "clean win" among the models sized well under 4B.

### Qwen3.5-2B — near-Qwen3.5-4B quality at half the footprint
Same profile as Qwen3-1.7B almost exactly (0.94 accuracy, 0.83 syllogism,
perfect RAG). Checkpoint total size is ~2.6B-equivalent (with vision tower);
best tokenizer fertility measured across every model tested (1.12 tok/word).

### Qwen3-Reranker-4B — run per your explicit request, confirms the mismatch
Collapses to outputting the literal fixed phrase `"Ngữ cảnh không cung cấp
thông tin này."` for **every single item**, answerable or not — 0.0 grounded
accuracy, 100% false-refusal rate on Test 1, 0.0 JSON validity, 0.0 syllogism
fully-correct with 100% fabricated citations, 0.0 RAG recall. Passes the
hallucination hard-gate only because "always refuse" produces zero fabricated
numbers — a reminder that the hard gate alone doesn't catch every failure
mode; a model that's simply *useless* can still pass it. This is exactly what
its training (yes/no relevance judgment, not generation) predicts.

### Qwen3.5-4B-Base — not run (no chat template)
Confirmed via a real `apply_chat_template()` call: `ValueError: Cannot use
apply_chat_template because this processor does not have a chat template.`
This is a genuine base (pretrain-only) checkpoint with no instruction-tuning
and no chat interface — not usable with this harness's single-shot chat
design, and not a bug to work around.

## Requested models that could not be run at all, and why

| Model | Blocker |
|---|---|
| `Qwen3-4B-FP8` | Hard hardware floor: `ValueError: FP8 quantized models is only supported on GPUs with compute capability >= 8.9 (e.g 4090/H100), actual = 8.6` (this RTX 3060 is Ampere, compute 8.6). No software workaround exists. |
| `uingei/Qwen3.5-4B-oQ4e`, `RoelV/Qwen3.5-4B-oQ8-fp16` | Custom "affine" quantization format (MLX/torchao-style, `bits`/`group_size`/`mode` config) — not bitsandbytes NF4, which is the only quant backend wired into `local_client.py`. Loading these would need a different quantization backend, not evaluated for this pass given time constraints. |

## Caveats — read before citing these numbers as final

- **Seed-scale data.** 18 grounding + 10 refusal items, 12 JSON items, 6
  syllogism items, 6 needles — the plan's target is 50–60 per test. A single
  item swings a mean by ~11-17%.
- **RAG-stress context length is not uniform across models.** Qwen2.5-3B,
  Sailor2-1B, and the whole Qwen3/Qwen3.5 family ran at the intended 8K
  tokens. Phi-4-mini and Qwen3-4B-Instruct-2507 **OOM'd at 8K** (larger
  `hidden_size`) and were retried at 4K — their RAG numbers are not directly
  comparable to the 8K group.
- **Two different judges were used** across this run set:
  `gemini-2.5-flash` (Qwen2.5-3B, Sailor2-1B, Phi-4-mini, and the first
  attempt at each new model) hit a confirmed **20-requests/day free-tier
  quota**; `gemini-3.1-flash-lite` picked up the rest. Both clearly outrank
  every candidate here, but a strict apples-to-apples Test 3 comparison
  should treat this as a source of noise.
- **Qwen3.5-4B's checkpoint bundles an unused vision tower** (~617-723
  weight tensors include `model.visual.*`), inflating its on-disk/loaded
  parameter count above what the "4B" name implies for the text backbone
  alone (`text_config.hidden_size` is 2560, comparable to the other ~4B
  candidates). Whether that disqualifies it under a strict `< 4B` param cap
  is exactly the ambiguity `EVALUATION_PLAN.md` Part 0 already flagged and
  told you to confirm with organizers.
- **Test 2's guided-decoding mode is N/A for every model here** (0.00 across
  the board) — `--engine local` has no vLLM `guided_json` backend; this is an
  expected, explicit "unsupported" result, not a real 0%.
- **`transformers` is now pinned to 5.2.0 in this shared environment**
  (up from 4.55.0), needed for Qwen3.5. Verified compatible with
  `sentence-transformers` and every other model tested here, but this is a
  real, persistent change to a shared, multi-project Python environment.

## What a competition-grade run still needs

1. Resolve the Qwen3.5-4B eligibility question with organizers (parameter
   count of the full checkpoint vs. just the active text backbone) before
   treating it as a valid entrant.
2. Expand every dataset to the plan's target counts, built from real VN
   legal text (`counterfactual` 50, `refusal` 50, `distractor` 50,
   `syllogism` 60, `json` 200, `needles` 20+).
3. Run the full RAG-stress sweep (8K/16K/32K × 5 depths) via a real vLLM
   server so results are length-comparable across all candidates, including
   re-running Phi-4-mini and Qwen3-4B-Instruct-2507 at the intended 8K.
4. Pick one judge and one quota tier for the whole comparison.
5. If the quantized Qwen3.5-4B community builds matter, wire up their actual
   quantization backend (not bitsandbytes) in `local_client.py`.
