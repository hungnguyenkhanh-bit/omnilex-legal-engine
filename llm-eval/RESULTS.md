# Evaluation Results — Sub-4B VN-Legal LLM Comparison

**Run date:** 2026-07-19
**Harness:** this repo (`run.py` / `legal_eval/`), `--engine local` (in-process `transformers`
on a single RTX 3060 12GB — no vLLM available on this box), judge = Gemini
(`gemini-2.5-flash`, then `gemini-3.1-flash-lite` after the former's free-tier
daily quota was exhausted mid-run — see Caveats).

## Winner: Qwen2.5-3B-Instruct

Highest composite score, no hard-gate failures, and the only candidate that is
unambiguously eligible under the plan's `< 4B` parameter cap (3.09B). It also
posted a perfect Test 1 (grounding/hallucination) score and a strong Reasoning
score, at the smallest footprint of the two viable candidates.

## Scorecard

| Model | Params | Composite | Accurate | Reasoning | Ease-of-use | Efficiency | Gate |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B-Instruct** | 3.09B ✅ | **0.997** | 1.00 | 1.00 | 0.97 | 1.00 | ✅ pass |
| Qwen3-4B-Instruct-2507 | ~4.02B ⚠️ | 0.981 | 0.96 | 1.00 | 1.00 | 1.00 | ✅ pass* |
| Phi-4-mini-instruct | 3.8B ✅ | 0.770 | 0.67 | 1.00 | 0.33 | 1.00 | ❌ eliminated |
| Sailor2-1B-Chat | 1B ✅ | 0.450 | 0.41 | 0.48 | 0.00 | 1.00 | ❌ eliminated |

\* *Passes the harness's hard gates (hallucination, min context) but fails the
plan's `< 4B` eligibility gate on measured parameter count — see below.*

Composite weights (Fast & Available dropped — see `EVALUATION_PLAN.md` Part 0):
Accurate 45%, Reasoning 30%, Ease-of-use 12.5%, Efficiency 12.5%.

## Per-model detail

### Qwen2.5-3B-Instruct — winner
| Metric | Value |
|---|---|
| Tokenizer fertility | 1.19 tok/word (target ≤2.0) |
| Grounded accuracy / hallucination rate | 1.00 / 0.00 |
| Refusal recall / precision | 1.00 / 1.00 |
| JSON validity / schema adherence (free-gen) | 1.00 / 0.92 |
| Syllogism fully-correct rate | 0.83 (fabricated citations: 0%) |
| Needle recall (8K context, depth 0.0/1.0) | 1.00 / 1.00 |
| Noisy retrieval (k=3) | 1.00 |

Clean sweep. The one blemish is a single JSON item where `loi_khuyen` (advice)
was left as an empty string — structurally valid JSON, but fails the "non-empty
value" schema check.

### Qwen3-4B-Instruct-2507 — strong, but not eligible as configured
Substituted for the plan's nominal "Qwen3-4B / Qwen3.5-4B" entry: Qwen3.5-4B's
architecture (`qwen3_5`) isn't supported by the installed `transformers`
(same class of issue hit with SEA-LION's Apertus base — see below).

| Metric | Value |
|---|---|
| Measured params | **4.023B** (safetensors index: 8,045,591,552 bytes / 2 bytes-per-bf16-param) |
| Grounded accuracy / hallucination rate | 1.00 / 0.00 |
| Syllogism fully-correct rate | **1.00** (best of all 4), fabricated citations: 0% |
| JSON validity / schema adherence (free-gen) | 1.00 / 1.00 (best of all 4) |
| Needle recall (4K context — see Caveats) | 0.83 |

Best raw quality of the four, but **measures over the plan's strict `< 4B`
cap** — informative as a ceiling reference, not a legal candidate for a
parameter-count-capped competition slot.

### Phi-4-mini-instruct — eliminated
| Metric | Value |
|---|---|
| Grounded accuracy / hallucination rate | 0.89 / **0.40** (hard-gate breach, cap 0.10) |
| Refusal recall | 0.60 — fabricates on 4 of 10 unanswerable items |
| JSON validity (free-gen) | **0.00** — always wraps output in ` ```json ` fences (schema content itself is fine: schema-adherence 1.00) |
| Syllogism fully-correct rate | 0.83 — reasoning quality is competitive |
| Needle recall (4K context — see Caveats) | 0.92 |

Genuinely strong reasoner and long-context recall, let down by the exact thing
Test 1 is designed to catch: it answers instead of refusing on unanswerable
questions, well past the safety threshold for a legal-RAG use case.

### Sailor2-1B-Chat — eliminated
| Metric | Value |
|---|---|
| Tokenizer fertility | 1.19 (same Qwen2-family tokenizer, tied for best) |
| Hallucination rate | **1.00** — never refuses; fabricates every unanswerable item |
| JSON validity (free-gen) | 0.00 |
| Syllogism fully-correct rate | 0.33, fabricated citations 33% |
| Needle recall (8K, depth 0.0) | 0.17 — severe recency bias (perfect at depth 1.0, poor everywhere else) |

Confirms the plan's own prediction ("may be too weak on Test 3"): efficient
tokenizer, unusable reliability for a legal-grounding task at 1B scale.

## Caveats — read before citing these numbers as final

- **Seed-scale data.** 18 grounding + 10 refusal items, 12 JSON items, 6
  syllogism items, 6 needles — the plan's target is 50–60 per test. Small
  samples exaggerate differences; a 1/6 miss swings a mean score by ~17%.
- **RAG-stress context length is not uniform across models.** Qwen2.5-3B ran
  at the intended 8K tokens. Phi-4-mini and Qwen3-4B **OOM'd at 8K** (larger
  `hidden_size` than Qwen2.5-3B; verified via direct diagnostic — not a code
  bug) and were retried at 4K instead of recording a false 0.0. Their RAG
  numbers are **not directly comparable** to Qwen2.5-3B's or to each other's
  original spec. Sailor2-1B ran at 8K successfully (smallest model).
- **Two different judges were used.** `gemini-2.5-flash` graded Qwen2.5-3B,
  Sailor2-1B, and Phi-4-mini's Test 3; its free tier hit a **20-requests/day**
  quota partway through (confirmed via the live 429 response body), so
  Qwen3-4B was graded by `gemini-3.1-flash-lite` instead. Both clearly
  outrank every candidate here, but they are not the same judge — a strict
  apples-to-apples reading of Test 3 across all four models should treat this
  as a source of noise, not just parameter variation.
- **Reduced RAG depth/length sweep throughout.** 2 of 5 depths, 1 of 3 lengths,
  everywhere — a full sweep needs batched/paged-attention serving (vLLM), not
  sequential single-request `transformers.generate()`.
- **`Qwen-SEA-LION-v4-4B` was not run at all.** No text-only 4B checkpoint
  exists in that family (only a VL/vision-language 4B variant), and its
  architecture (`qwen3_vl`) isn't supported by the installed `transformers`
  anyway.
- **Test 2's guided-decoding mode is N/A for every model here** (0.00 across
  the board) — `--engine local` has no vLLM `guided_json` backend; this is an
  expected, explicit "unsupported" result, not a real 0%.
- **Test 3 (concurrency/latency, "Fast & Available") does not exist in this
  harness anymore** — dropped as a serving-stack property, not a model one;
  see `EVALUATION_PLAN.md`'s Part 0 scope note.

## What a competition-grade run still needs

1. Expand every dataset to the plan's target counts, built from real VN legal
   text (`counterfactual` 50, `refusal` 50, `distractor` 50, `syllogism` 60,
   `json` 200, `needles` 20+).
2. Run the full RAG-stress sweep (8K/16K/32K × 5 depths) via a real vLLM
   server so results are length-comparable across all candidates.
3. Pick one judge and one quota tier for the whole comparison (a paid Gemini
   tier, or a fixed DashScope judge once that account's billing is sorted).
4. Re-run Qwen3-4B-Instruct-2507's RAG-stress at the intended 8K once served
   via vLLM, to get a like-for-like comparison against Qwen2.5-3B.
