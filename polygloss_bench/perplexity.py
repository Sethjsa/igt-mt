"""
polygloss_bench/perplexity.py — Per-language source-text perplexity on the dev set.

Scores the raw transcription (no prompt, no gloss context) and reports two
language-level metrics averaged over all dev sentences:

  ppl  : exp(mean NLL per token)  — standard language model perplexity per token
  bpc  : total bits / total NFC characters  (= sum_nll × log₂e / n_chars)

Output: results/bench/<model_short>/ppl_scores.json
        Keys are glottocodes; each entry also carries iso3 and lang_name.

Usage:
  python polygloss_bench/perplexity.py --model Qwen/Qwen2.5-7B-Instruct
  python polygloss_bench/perplexity.py --model Qwen/Qwen2.5-7B-Instruct \\
                                        --adapter runs/Qwen2.5-7B-Instruct_igt/final
  python polygloss_bench/perplexity.py --model Qwen/Qwen2.5-7B-Instruct --sample 200
"""

import argparse
import json
import math
import os
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

print(f"gpu name: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")

# Model cache: set HF_HOME in your environment (default ~/.cache/huggingface).
print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR    = Path(__file__).resolve().parent / "data"
RESULTS_DIR = REPO_ROOT / "results" / "bench"

LOG2E       = math.log2(math.e)
MAX_SEQ_LEN = 1024

_SPLIT_PATHS = {
    "dev":  DATA_DIR / "dev.jsonl",
    "test": DATA_DIR / "test.jsonl",
}


def parse_args():
    p = argparse.ArgumentParser(description="Per-language perplexity on dev/test transcriptions")
    p.add_argument("--model",        required=True, help="HuggingFace model ID or local path")
    p.add_argument("--adapter",      default=None,  help="LoRA adapter directory")
    p.add_argument("--split",        default="dev", choices=["dev", "test"],
                   help="Dataset split to score (default: dev)")
    p.add_argument("--output_dir",   default=str(RESULTS_DIR))
    p.add_argument("--max-per-lang", type=int, default=100, dest="max_per_lang",
                   help="Max utterances to score per language (default: 100; "
                        "languages with fewer records use all available)")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute even if results/bench/<model>/ppl_scores.json "
                        "exists. Needed after any change to the scoring path — "
                        "e.g. the BOS fix, which invalidates every gemma-4 file.")
    return p.parse_args()


def load_model_and_tokenizer(model_path: str, adapter_path: str | None, load_in_4bit: bool):
    from transformers import BitsAndBytesConfig
    bnb = None
    if load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16 if not load_in_4bit else None,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def _utterance_nll(text: str, model, tokenizer, device) -> tuple[float, int, int] | None:
    """Return (sum_nll_nats, n_tokens, n_nfc_chars), or None if sequence too long."""
    ids = tokenizer.encode(text, add_special_tokens=True)
    # Some checkpoints declare a BOS token but ship a tokenizer config that does
    # not prepend it even under add_special_tokens=True (all three gemma-4
    # releases do this). Gemma is trained with <bos> always present, and scoring
    # without it inflates perplexity by 3-5 orders of magnitude — English went
    # from 15 to 103,674 on gemma-4-E2B-it. Qwen has no BOS at all (bos_token_id
    # is None) and Llama/EuroLLM already add theirs, so this is a no-op there.
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None and (not ids or ids[0] != bos):
        ids = [bos] + ids
    n = len(ids)
    n_chars = len(unicodedata.normalize("NFC", text))
    if n < 2:
        return (0.0, 0, n_chars)
    if n > MAX_SEQ_LEN:
        return None
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_tensor).logits[0]
    nll_per_token = F.cross_entropy(
        logits[:-1], input_tensor[0, 1:], reduction="none"
    ).cpu().tolist()
    return (sum(nll_per_token), len(nll_per_token), n_chars)


def compute_ppl_scores(records: list[dict], model, tokenizer,
                       iso3_to_gc: dict[str, str] | None = None) -> dict:
    """Return per-language ppl/bpc dict keyed by canonical glottocode."""
    device = next(model.parameters()).device

    acc: dict[str, dict] = defaultdict(lambda: {
        "sum_nll": 0.0, "n_tokens": 0, "n_chars": 0,
        "n": 0, "n_skipped": 0, "iso3": "", "lang_name": "",
    })

    total = len(records)
    n_skipped = 0

    for idx, rec in enumerate(records):
        text = rec.get("transcription", "")
        iso3 = rec.get("iso3", "")
        # The record's own glottocode wins. iso3_to_gc is only a fallback for
        # records that carry no glottocode: several ISO 639-3 codes are shared by
        # more than one glottocode in meta.json (ain, bxr, dar, grc, krl, pes,
        # roh, tci), so preferring the ISO lookup silently merged each of those
        # pairs into one language — dropping 8 languages and contaminating the
        # 8 survivors' BPC with a second language's text.
        gc   = rec.get("glottocode") or (iso3_to_gc or {}).get(iso3) or iso3 or "unk"

        result = _utterance_nll(text, model, tokenizer, device)
        if result is None:
            n_skipped += 1
            acc[gc]["n_skipped"] += 1
        else:
            sum_nll, n_tok, n_chr = result
            d = acc[gc]
            d["sum_nll"]  += sum_nll
            d["n_tokens"] += n_tok
            d["n_chars"]  += n_chr
            d["n"]        += 1
            d["iso3"]      = rec.get("iso3", gc)
            d["lang_name"] = rec.get("lang_name", gc)

        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"  [{idx+1}/{total}]  skipped={n_skipped}", end="\r")
    print()

    if n_skipped:
        print(f"  Warning: {n_skipped} utterances skipped (>{MAX_SEQ_LEN} tokens)")

    scores = {}
    for gc, d in sorted(acc.items()):
        nt, nc = d["n_tokens"], d["n_chars"]
        scores[gc] = {
            "ppl":       round(math.exp(d["sum_nll"] / nt), 4) if nt else None,
            "bpc":       round((d["sum_nll"] * LOG2E) / nc, 6) if nc else None,
            "iso3":      d["iso3"],
            "lang_name": d["lang_name"],
            "n":         d["n"],
            "n_skipped": d["n_skipped"],
        }
    return scores


def _cap_per_lang(records: list[dict], max_per_lang: int) -> list[dict]:
    """Keep at most max_per_lang records per language (glottocode), preserving order."""
    counts: dict[str, int] = defaultdict(int)
    out = []
    for r in records:
        gc = r.get("glottocode") or r.get("iso3", "unk")
        if counts[gc] < max_per_lang:
            out.append(r)
            counts[gc] += 1
    return out


def main():
    args = parse_args()
    data_path = _SPLIT_PATHS[args.split]

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print(f"[ppl] Loading {data_path} …")
    with open(data_path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]

    # Build glottocode set and iso3→glottocode map from meta.json (keyed by glottocode).
    meta_path = DATA_DIR / "meta.json"
    known_gcs: set[str] = set()
    iso3_to_gc: dict[str, str] = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        for gc_key, info in meta["per_lang"].items():
            known_gcs.add(gc_key)
            iso3 = info.get("iso3")
            if iso3:
                iso3_to_gc[iso3] = gc_key
        n_before = len(records)
        records = [r for r in records if r.get("glottocode") in known_gcs]
        print(f"[ppl] Filtered to meta.json languages: {n_before:,} → {len(records):,} records")

    n_langs = len({r.get("glottocode", "unk") for r in records})
    print(f"[ppl] {len(records):,} records across {n_langs} languages")

    records = _cap_per_lang(records, args.max_per_lang)
    print(f"[ppl] {len(records):,} records after capping at {args.max_per_lang}/language")

    model_short = Path(args.model).name
    if args.adapter:
        model_short = Path(args.adapter).name

    out_dir  = Path(args.output_dir) / model_short
    out_file = out_dir / "ppl_scores.json"
    if out_file.exists() and not args.overwrite:
        print(f"[ppl] {out_file} exists — pass --overwrite to recompute. Nothing to do.")
        return

    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, args.load_in_4bit)

    print(f"[ppl] Computing for {model_short} ({args.split}) …")
    scores = compute_ppl_scores(records, model, tokenizer, iso3_to_gc=iso3_to_gc)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Record which split produced these numbers: the filename does not encode it,
    # so a dev run and a test run overwrite each other silently.
    payload = {"_meta": {"split": args.split, "max_per_lang": args.max_per_lang,
                         "model": args.model, "n_languages": len(scores)},
               **scores}
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[ppl] {len(scores)} languages ({args.split}) → {out_file}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
