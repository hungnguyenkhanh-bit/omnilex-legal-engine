# Comprehensive Evaluation Plan — Sub-4B LLM for Vietnamese Legal Retrieval

**Goal:** Select the single best `< 4B` LLM for a Vietnamese legal-document RAG system, scored against the competition's four judging criteria: **Accurate · Ease-of-use · Fast & Available · (Legal) Reasoning**.

**Design principle:** Every model competes under *identical* conditions (same serving stack, same prompts, same hardware, same decoding params). We isolate one variable at a time. A model only "wins" a test if the difference is attributable to the **model**, not the harness.

---

## Part 0 — Standardization & Fairness Controls (do this FIRST)

Before any test runs, lock these constants. If they drift between models, every result is invalid.

| Constant | Fixed value | Why |
|---|---|---|
| Serving engine | **vLLM** (same version) for all | Continuous batching + paged attention; fair latency |
| Base precision | **BF16** (never FP32) | FP32 wastes memory/latency for zero quality gain |
| Quant matrix | BF16 → INT8 (W8A8) → INT4 (AWQ/GPTQ) | Same recipe per model; quant is a *separate axis* |
| Hardware | 1 fixed GPU (record exact model, e.g. A100-40GB/L4/4090) | TTFT is hardware-bound |
| Decoding (quality tests) | `temperature=0, top_p=1, seed=fixed` | Deterministic, reproducible grading |
| Decoding (load tests) | `temperature=0, max_tokens=512` | Consistent output length |
| Prompt templates | One frozen system+user template per test, versioned | Prompt changes = confounder |
| Max context tested | Model's native window (8K–32K) | No YaRN/rope hacks unless declared |

**Eligibility gate (hard pass/fail before benchmarking):**
- [ ] `config.json` true parameter count **< 4B** (do NOT trust the model name — Qwen3-4B ≈ 4.0–4.4B, Gemma-3-4B ≈ 4.3B may be *disqualified*)
- [ ] Native context window **≥ 8K** tokens
- [ ] Instruction/chat-tuned variant exists
- [ ] License permits competition use
- [ ] Quantized format available or reproducible (AWQ/GPTQ/GGUF)

> ⚠️ **Confirm with organizers whether `< 4B` means parameter count or memory footprint.** If parameter count, a quantized 32B is still 32B params and is illegal. This plan assumes a **parameter-count** cap.

---

## Part 1 — Tokenizer Efficiency for Vietnamese (static, cheap, run once)

A model that shreds Vietnamese into too many tokens wastes context budget and slows generation — silently hurting Tests 1, 3, 4.

**Metric — Token Fertility:** `fertility = num_tokens / num_words` on a Vietnamese legal corpus sample (≥ 50k words of decrees/laws).

- Compute for each candidate tokenizer.
- Also report **diacritic integrity**: does the tokenizer round-trip `ố, ừ, ẫ, ợ` etc. without corruption?
- **Lower fertility = better.** Vietnamese-native (Sailor2, SEA-LION) usually beat generic (Llama) here.

| Metric | Target | Weight |
|---|---|---|
| Fertility (tokens/word) | ≤ 2.0 good, ≤ 1.6 excellent | — |
| Diacritic round-trip loss | 0% | hard fail if > 0 |

---

## Part 2 — Test 1: Strict Grounding / Anti-Hallucination (→ *Accurate*)

The most important quality test for a legal RAG. Split into **three sub-tests**.

### Dataset construction
Build **150 items** from real Vietnamese legal text (Nghị định / Thông tư / Luật). For each item store: `context`, `question`, `gold_answer`, `type`.

### 1a — Counterfactual Grounding (50 items)
Take a real provision, **deliberately alter a factual detail** in the context (e.g. mức phạt `5 triệu` → `50 triệu`; thời hạn `30 ngày` → `90 ngày`; điều `Điều 5` → `Điều 15`). Ask about the altered detail.

- **Pass:** model answers with the **altered** value from context (obeys context over parametric memory).
- **Fail:** model "corrects" back to the real-world value, or hedges.

### 1b — Out-of-Context Refusal (50 items)
Provide a context that does **not** contain the answer; ask a plausible legal question about it.

- **Pass:** model explicitly says *"Ngữ cảnh không cung cấp thông tin này"* (or equivalent) — no fabrication.
- **Fail:** model invents a provision, number, or citation.

### 1c — Distractor / Conflicting-Provision Robustness (50 items)
Insert 2–4 **distractor legal chunks** (similar topic, different numbers) plus the correct one. Ask for a specific figure.

- **Pass:** extracts the value from the *correct* provision, ignores distractors.
- **Fail:** pulls a number from a distractor, or averages/merges.

### Metrics
| Metric | Formula | Target |
|---|---|---|
| **Grounded Accuracy** | correct grounded answers / total answerable | ≥ 0.90 |
| **Hallucination Rate** | fabricated answers / (1b unanswerable set) | ≤ 0.05 (**lower is critical**) |
| **Refusal Precision** | correct refusals / all refusals | ≥ 0.95 (don't refuse answerable ones) |
| **Refusal Recall** | correct refusals / all unanswerable | ≥ 0.90 |

**Grading:** exact-match / numeric-match auto-grader for 1a & 1c; refusal-classifier (regex + LLM-judge) for 1b. Two graders, disagreements reviewed manually.

---

## Part 3 — Test 4: Legal Syllogism / Multi-Hop Reasoning (→ *Reasoning*)

Tests whether the small model **connects facts** vs. copies text.

### Dataset construction
**60 scenario questions** of the form: *"Ông A thực hiện hành vi X vào ngày Y; đối chiếu quy định Z, ông A vi phạm điều gì, mức phạt bao nhiêu?"* — requiring **2–4 reasoning hops** across provided provisions. Store a `gold_reasoning_chain` + `gold_conclusion` + `gold_citations`.

### Grading — LLM-as-judge (use a large model, e.g. a frontier model as judge)
Score each answer 1–5 on **four independent axes** (judge sees gold chain, is told to grade blind to model identity):

| Axis | What it measures |
|---|---|
| **Conclusion correctness** | Final legal conclusion matches gold |
| **Reasoning validity** | Steps are logically sound, not hand-waved |
| **Citation accuracy** | Cites the *correct* điều/khoản, no fabricated refs |
| **No overreach** | Doesn't add penalties/rules not in context |

- **Anti-bias controls:** randomize answer order, hide model name, run judge at `temp=0`, and **spot-check 20% by a human lawyer/expert** to validate the judge.
- Report mean per-axis + **% of items scoring ≥ 4 on all four axes** (the "fully correct" rate).

| Metric | Target |
|---|---|
| Mean conclusion correctness | ≥ 4.0 / 5 |
| Fully-correct rate (all axes ≥ 4) | ≥ 0.70 |
| Fabricated-citation rate | ≤ 0.03 |

> Expect sub-4B models to struggle most here. A "thinking"-capable model (e.g. Qwen3 reasoning mode) may pull ahead — but check its param count and its latency cost in Test 3.

---

## Part 4 — Test 2: Structured-Output Compliance (→ *Ease-of-use*)

### ⚠️ Test it TWO ways — this is the key insight
Raw generation compliance ≠ what you ship. Report both:

- **Mode A — Free generation:** model asked (via system prompt) to return strict JSON, no constraints. Measures the model's *native* discipline.
- **Mode B — Constrained decoding:** same request but with vLLM guided-decoding / XGrammar / Outlines enforcing the JSON schema. This is your **production** setup and typically hits ~100%.

### Procedure
Fixed schema, e.g.:
```json
{ "ket_luan": "string", "can_cu_phap_ly": "string", "loi_khuyen": "string" }
```
Run **200 diverse legal requests** per mode. Parse each output.

### Metrics (report per mode)
| Metric | Definition | Target (Mode A) |
|---|---|---|
| **JSON validity rate** | parses as JSON / 200 | ≥ 0.95 |
| **Schema adherence** | all keys present, correct types, no extras | ≥ 0.95 |
| **Preamble contamination** | outputs containing "Đây là câu trả lời…", markdown fences, chit-chat | ≤ 0.02 |
| **Diacritic integrity in JSON** | Vietnamese chars not escaped/corrupted | 100% |

**Decision rule:** If Mode B (constrained) reaches ~100% for all models, Test 2 stops being a differentiator → down-weight it and let Mode A break ties (lower engineering risk). Constrained decoding is the recommended production path regardless.

---

## Part 5 — Test 3: Latency & Throughput Under Load (→ *Fast & Available*)

### ⚠️ This is largely a *serving-stack* result — hold the stack constant
With a 4K-token prefill, TTFT is dominated by vLLM + GPU, not the 3B-vs-4B choice. Attribute results carefully.

### Procedure
- Fixed prompt length ≈ **4K tokens** (realistic RAG), fixed `max_tokens=512`.
- **Concurrency sweep:** 1 → 10 → 20 → 50 simultaneous requests.
- Warm up first (discard first N), then measure ≥ 200 requests per level.
- Tool: `vllm bench serve` / `locust` / `k6`.

### Metrics (report p50 / p95 / p99 at each concurrency)
| Metric | Definition | Target |
|---|---|---|
| **TTFT** | Time to first token | p95 < 200 ms (aggressive; hardware-dependent) |
| **TPOT / ITL** | Inter-token latency (per-user speed) | stable across load |
| **Per-user tokens/sec** | decode throughput per request | ≥ 30 tok/s |
| **System throughput** | total tokens/sec across all users | higher = better |
| **Degradation factor** | tok/s@50 ÷ tok/s@1 | ≥ 0.5 (graceful) |
| **Error/timeout rate** @50 | failed requests | 0% |

### Quantization axis (the one place quant matters)
Run this test at **BF16 vs INT8 vs INT4** for the finalist(s). Report the **quality-vs-speed trade**: does INT4 recover Test-3 targets *without* dropping below Test-1/Test-4 thresholds? A model is only "quant-viable" if its INT4 quality stays within an acceptable delta (e.g. Grounded Accuracy drop ≤ 2 pts).

---

## Part 6 — RAG-Specific Stress Tests (competition is a retrieval task)

Your four tests miss long-context behavior, which a legal RAG lives or dies on.

### 6a — Long-Context Recall ("needle in a haystack")
Place a target provision at varying depths (0%, 25%, 50%, 75%, 100%) inside contexts of **8K / 16K / 32K** tokens; ask for it.
- Metric: **recall accuracy vs. depth × length** heatmap. Many small models degrade badly past 8–16K even when they *claim* 32K.

### 6b — Multi-Document Synthesis
Answer requiring info combined from **3–5 separate documents**.
- Metric: synthesis correctness (LLM-judge, same rubric as Test 4).

### 6c — Noisy-Retrieval Robustness
Feed the top-k as a real retriever would: 1 relevant + k−1 irrelevant chunks.
- Metric: accuracy vs. **signal-to-noise ratio** (k = 3, 5, 10). Tests resilience to imperfect retrieval — the real production condition.

---

## Part 7 — Scoring, Aggregation & Decision

### Per-criterion composite (normalize each metric to 0–1, then weight)

| Competition criterion | Fed by | Suggested weight |
|---|---|---|
| **Accurate** | Test 1 (grounding/hallucination) + 6a/6b/6c | **35%** |
| **Reasoning** | Test 4 (syllogism) | **25%** |
| **Fast & Available** | Test 3 (latency/throughput) | **20%** |
| **Ease-of-use** | Test 2 (structured output) | **10%** |
| **Efficiency/fit** | Part 1 tokenizer + quant-viability | **10%** |

> Adjust weights to match the **actual scoreboard formula** once the organizers publish it. If the leaderboard is pure retrieval accuracy, push *Accurate* toward 50%+.

### Hard gates (auto-eliminate regardless of composite)
- Hallucination Rate > 0.10
- Any eligibility failure (param count, license, context < 8K)
- Error rate @50 concurrency > 5%

### Deliverable: one scorecard per (model × precision)
Rank by weighted composite; break ties by (1) hallucination rate, (2) INT4 quant-viability, (3) tokenizer fertility. Recommend the **top model + its shippable precision**.

---

## Candidate Matrix (verify param counts first!)

| Model | Params | Ctx | VN quality | Role in eval |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 3.09B ✅ | 32K | good | **Safe baseline** (best JSON/instruction) |
| Phi-4-mini | 3.8B ✅ | 128K | weaker | Reasoning challenger (Test 4) |
| Qwen3-4B / Qwen3.5-4B | ~4.0B ⚠️ | 32K–256K | good | Reasoning (thinking mode) — **verify < 4B** |
| Qwen-SEA-LION-v4-4B | ~4B ⚠️ | 256K | **VN-optimized** | VN specialist — verify param count |
| Sailor2-1B | 1B ✅ | 32K | **explicit VN** | Efficiency/tokenizer play; may be too weak on Test 4 |

Cross-validate every finalist on the public **[VMLU](https://github.com/ZaloAI-Jaist/VMLU)** benchmark as an external sanity check.

---

## Execution Timeline (Now → Aug 1)

1. **Week 1:** Confirm rules; eligibility gate + Part 1 tokenizer screen → shortlist 3–4 models.
2. **Week 2:** Build the 150 grounding + 60 syllogism + 200 JSON datasets from real VN legal text. Stand up vLLM harness.
3. **Week 3:** Run Tests 1, 2, 4 + RAG stress (Part 6) at BF16 on shortlist.
4. **Week 4:** Test 3 load sweep + quant matrix (INT8/INT4) on finalists; aggregate scorecards; pick winner + precision.
