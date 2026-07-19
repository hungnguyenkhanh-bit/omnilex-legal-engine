"""Part 1 — Tokenizer efficiency for Vietnamese (static, no endpoint needed).

Metrics: token fertility (tokens/word) on a legal corpus, and diacritic
round-trip integrity. Requires `transformers`.
"""
from __future__ import annotations

import os

from ..utils import nfc, save_json

_DIACRITIC_PROBE = (
    "Điều 15 Nghị định 100/2019/NĐ-CP quy định mức phạt từ 6.000.000 đồng đến "
    "8.000.000 đồng đối với hành vi vi phạm về nồng độ cồn của người điều khiển phương tiện."
)


def run(cfg: dict, hf_model_id: str) -> dict:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # noqa: BLE001
        raise SystemExit("Install transformers to run the tokenizer test: pip install transformers") from e

    tok = AutoTokenizer.from_pretrained(hf_model_id)
    with open(cfg["paths"]["corpus"], "r", encoding="utf-8") as f:
        corpus = f.read()

    words = corpus.split()
    n_words = max(len(words), 1)
    n_tokens = len(tok.encode(corpus, add_special_tokens=False))
    fertility = n_tokens / n_words

    # diacritic round-trip
    ids = tok.encode(_DIACRITIC_PROBE, add_special_tokens=False)
    decoded = tok.decode(ids)
    roundtrip_ok = nfc(decoded).strip() == nfc(_DIACRITIC_PROBE).strip()

    metrics = {
        "hf_model_id": hf_model_id,
        "corpus_words": n_words,
        "corpus_tokens": n_tokens,
        "fertility_tokens_per_word": round(fertility, 4),
        "diacritic_roundtrip_ok": roundtrip_ok,
    }
    out_dir = os.path.join(cfg["run"]["results_dir"], hf_model_id.replace("/", "__"))
    save_json(os.path.join(out_dir, "part1_tokenizer.json"), {"metrics": metrics})
    return metrics
