# Sub-4B VN-Legal LLM Evaluation Harness

Runnable implementation of `EVALUATION_PLAN.md`. Benchmarks a `< 4B` model for a
Vietnamese legal-RAG competition across five tests and produces a weighted scorecard.

## What it measures

| Command | Test | Criterion |
|---|---|---|
| `test1` | Grounding: counterfactual + refusal + distractor | **Accurate** |
| `test2` | JSON compliance (free vs guided decoding) | **Ease-of-use** |
| `test3` | Legal syllogism (LLM-as-judge) | **Reasoning** |
| `rag`   | Needle-in-haystack + noisy retrieval | **Accurate (long-ctx)** |
| `tokenizer` | Vietnamese token fertility + diacritics | **Efficiency** |
| `score` | Aggregate → weighted scorecard + hard gates | **Decision** |

Latency/throughput under concurrent load (the plan's original Test 3, "Fast &
Available") was dropped — it's a serving-stack result, not a model-quality one,
and needs a real multi-tenant server (vLLM) to mean anything; that's out of
scope here. `weights.fast_available` was removed from `config.yaml` and its
0.20 redistributed across the remaining four criteria, not left dangling.

## Setup

```bash
cd legal-llm-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # add `transformers` for the tokenizer test
```

Serve the candidate with an OpenAI-compatible endpoint (recommended: vLLM):

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --dtype bfloat16
```

Copy `.env.example` → `.env` and fill in your candidate credentials
(`QWEN_*`, local vLLM or Alibaba Cloud DashScope) and a judge (Test 3 — must
never be the same model as the candidate). Default judge is Gemini via its
OpenAI-compatible endpoint (`gemini-2.5-flash`, cheap flash tier) — set
`GEMINI_API_KEY`; see `.env.example` for the DashScope/Qwen alternative.
`config/config.yaml` reads these via `${VAR:-default}`.

> **Gemini free-tier quota:** `gemini-2.5-flash`'s free tier is capped at
> **20 requests/day** (confirmed via a live 429: `quotaId
> GenerateRequestsPerDayPerProjectPerModel-FreeTier`, `quotaValue: 20`) — one
> `test3` run against 6 syllogism items plus a couple of retries is enough to
> exhaust it for the day. `client.py`'s `chat()` retries 429/5xx with backoff,
> but that only helps with short RPM bursts, not a daily cap. If you hit it:
> switch `JUDGE_MODEL` to `gemini-3.1-flash-lite` (a different model, separate
> quota) or wait for the daily reset (Pacific time). At the plan's full scale
> (60 syllogism items × several candidate models) you'll need a paid tier.

## Run

```bash
python run.py test1                       # grounding
python run.py test2                       # JSON compliance
python run.py test3                       # reasoning (needs JUDGE_API_KEY)
python run.py rag                         # long-context / noisy retrieval
python run.py tokenizer --hf Qwen/Qwen2.5-3B-Instruct
python run.py all                         # everything except tokenizer
python run.py score                       # scorecard across all models in results/
```

Per-model raw outputs land in `results/<model_slug>/*.json`; `score` reads them.

### No vLLM available? `--engine local`

vLLM is Linux/WSL-only. On a Windows box with a CUDA GPU and no vLLM, run the
candidate in-process via `transformers` instead — no server, no Docker/WSL:

```bash
pip install bitsandbytes                  # only needed for --local-dtype int4
python run.py test1 --engine local --local-model Qwen/Qwen2.5-3B-Instruct
python run.py test2 --engine local --local-model Qwen/Qwen2.5-3B-Instruct
python run.py rag   --engine local --local-model aisingapore/Apertus-SEA-LION-v4-8B-IT --local-dtype int4 --trust-remote-code
```

Trade-offs vs. a real served endpoint (see `legal_eval/local_client.py`):
sequential requests only (no continuous batching), no `guided_json`
(vLLM-only, so Test 2's guided mode reports an explicit error per item rather
than silently passing), and no provider-side prompt cache (`cached_tokens`
reads 0). `--local-dtype int4` uses on-the-fly bitsandbytes NF4 — this is how
to evaluate the `large4bit` tier from `model_registry.py` (7B-32B models)
within a sub-4B-class VRAM budget without a prequantized repo. Very new model
architectures may need a newer `transformers` than you have installed (e.g.
`apertus` needs a release this repo's pinned Torch/CUDA combo didn't have) —
pick a mainline architecture (Qwen/Llama/Mistral-family) if so. Long contexts
(Part 5 RAG stress) can OOM on the default "eager" attention on a memory-tight
GPU — `local_client.py` requests `attn_implementation="sdpa"` for this reason.

## Evaluating multiple models

Point `candidate` at each served model in turn (keep **every other constant fixed** —
same vLLM version, GPU, prompts). Run `all` for each, then `score` once to rank them.
The scorecard normalises each metric against `config.yaml → targets`, weights by
`weights`, and auto-eliminates any model breaching `hard_gates`.

## Extending to full scale (from seed → competition-grade)

The `data/` seed sets are small, runnable examples. Before trusting results, expand to
the plan's target counts (built from **real** VN legal text):
`counterfactual` 50 · `refusal` 50 · `distractor` 50 · `syllogism` 60 · `json` 200 · `needles` 20+.
Keep the JSONL schemas identical. Two graders + manual review on disagreements
(the auto-grader flags `reason` for every item).

## Prompt caching (cost/perf)

DashScope (and OpenAI, and Gemini) apply **implicit prefix caching** to eligible
models automatically — there's no request flag to enable it and no way to turn
it off. It matches the longest common prefix across recent requests' `messages`
array (≈1024-token minimum to be cache-eligible) and discounts/speeds up the
matched prefix. The harness leans on this for free by construction and now
**measures** it instead of assuming it:

- Every `ChatResult` carries `cached_tokens` (parsed from
  `usage.prompt_tokens_details.cached_tokens`), and every runner reports a `cache`
  block (`total_prompt_tokens`, `total_cached_tokens`, `cache_hit_rate`) in its
  output JSON — see `legal_eval/utils.py::summarize_cache`.
- Prompts already put the large, static content (system prompt, then `NGỮ CẢNH:`
  context) **before** the small variable tail (the question) — see `prompts.py` —
  which is what a prefix cache needs to match.
- Test 1/2/3's per-item contexts (~100-400 chars) sit well under the ~1024-token
  cache threshold, so expect `cache_hit_rate ≈ 0` there — that's inherent to those
  items being short single provisions, not a misconfiguration.
- Part 5 (`rag`) is where caching actually engages: needle items are looped
  innermost per `(length, depth)`, so the identical haystack prefix before the
  needle stays temporally adjacent across the 6 needles at that depth — a natural
  cache hit pattern. 5c (noisy retrieval) shuffles chunks per item by design
  (mimics a real imperfect retriever), so it won't cache — that's intentional.
- If you serve the candidate on local vLLM or `--engine local` instead of a
  caching-aware hosted API, `cached_tokens` will simply read 0 (neither surfaces
  a provider-side cache through this field) — the harness still runs correctly,
  it just can't report a cache hit-rate through this mechanism.
- Gemini-family judges default to "thinking" mode, which can silently consume
  an entire `max_tokens` budget on invisible reasoning tokens before ever
  emitting the visible answer. Test 3's judge call passes
  `extra_body={"reasoning_effort": "none"}` (generic pass-through on
  `LLMClient.chat`) to disable it — grading is short-form JSON scoring, not a
  task that needs deep reasoning, and this avoids the failure mode of getting
  an empty completion back at a fixed token budget.

## Fairness notes baked in

- BF16 baseline (never FP32); quantization is a separate axis to sweep if you
  compare precisions.
- Prompts are frozen constants (`legal_eval/prompts.py`, `PROMPT_VERSION`).
- Test 2 reports **free** and **guided** decoding — guided (vLLM `guided_json`) is the
  production path and usually ~100%, so free-generation breaks ties.
