# Sub-4B VN-Legal LLM Evaluation Harness

Runnable implementation of `EVALUATION_PLAN.md`. Benchmarks a `< 4B` model for a
Vietnamese legal-RAG competition across six tests and produces a weighted scorecard.

## What it measures

| Command | Test | Criterion |
|---|---|---|
| `test1` | Grounding: counterfactual + refusal + distractor | **Accurate** |
| `test2` | JSON compliance (free vs guided decoding) | **Ease-of-use** |
| `test3` | Latency/throughput load sweep (1→50 conc.) | **Fast & Available** |
| `test4` | Legal syllogism (LLM-as-judge) | **Reasoning** |
| `rag`   | Needle-in-haystack + noisy retrieval | **Accurate (long-ctx)** |
| `tokenizer` | Vietnamese token fertility + diacritics | **Efficiency** |
| `score` | Aggregate → weighted scorecard + hard gates | **Decision** |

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

Copy `.env.example` → `.env` and fill in your Alibaba Cloud DashScope API key
(`QWEN_API_KEY`). Candidate and judge (Test 4) both default to Qwen via
DashScope — judge uses `qwen-plus` (cost-optimized, never the same model as
the candidate). `config/config.yaml` reads these via `${VAR:-default}`.

## Run

```bash
python run.py test1                       # grounding
python run.py test2                       # JSON compliance
python run.py test4                       # reasoning (needs JUDGE_API_KEY)
python run.py rag                         # long-context / noisy retrieval
python run.py test3                       # load test (needs live endpoint)
python run.py tokenizer --hf Qwen/Qwen2.5-3B-Instruct
python run.py all                         # everything except tokenizer
python run.py score                       # scorecard across all models in results/
```

Per-model raw outputs land in `results/<model_slug>/*.json`; `score` reads them.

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

## Fairness notes baked in

- BF16 baseline (never FP32); quantization is a separate axis you sweep in Test 3.
- Prompts are frozen constants (`legal_eval/prompts.py`, `PROMPT_VERSION`).
- Test 2 reports **free** and **guided** decoding — guided (vLLM `guided_json`) is the
  production path and usually ~100%, so free-generation breaks ties.
- Test 3 numbers are a *serving-stack* result — hold vLLM + GPU constant.
