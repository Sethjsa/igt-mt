"""
polygloss_bench/generate.py — vLLM batch inference for MT and IGT benchmarks.

Usage:
  python polygloss_bench/generate.py --model Qwen/Qwen2.5-7B-Instruct --task mt
  python polygloss_bench/generate.py --model Qwen/Qwen2.5-7B-Instruct --task igt --num_fewshot 3
  python polygloss_bench/generate.py --model Qwen/Qwen2.5-7B-Instruct --task igt_interleaved
  python polygloss_bench/generate.py --model Qwen/Qwen2.5-7B-Instruct --task mt --max_examples 100
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

print(f"gpu name: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")

# Model cache: set HF_HOME in your environment (default ~/.cache/huggingface).
print(f"HF_HOME: {os.environ.get('HF_HOME', '<default>')}")

_token_path = Path(__file__).resolve().parent.parent / "token"
if _token_path.exists():
    os.environ["HF_TOKEN"] = _token_path.read_text().strip()
    print(f"[generate] HF token loaded from {_token_path}")


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.data import (
    load_local_data, prepare_mt_data, prepare_igt_data,
    prepare_igt_interleaved_data, prepare_mt_fr_data, make_model_short,
)
from polygloss_bench.prompts import build_chat_inputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vLLM generation for PolyGloss benchmark")
    p.add_argument("--model", required=True,
                   help="HuggingFace model ID or local path")

    # Task / condition — exactly one required
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", choices=["mt", "mt-fr", "igt", "igt_interleaved"],
                      help="Legacy task type")
    mode.add_argument("--condition", choices=["b1", "b2", "g1", "g1l", "g1g", "g2", "s1", "s2"],
                      help="Evaluation condition (b1/b2 baseline; g1/g2 gold; g1l lex-only gloss; g1g gram-only gloss; s1/s2 self-gen)")

    p.add_argument("--self_predictions", default=None, metavar="PATH",
                   help="Path to cond_b1.jsonl (for s1) or cond_b2.jsonl (for s2)")
    p.add_argument("--num_fewshot",         type=int, default=None,
                   help="Same-language few-shot examples per prompt "
                        "(default: 10 for --condition, 5 for --task)")
    p.add_argument("--max_examples",        type=int, default=None,
                   help="Subsample this many records (deterministic)")
    p.add_argument("--output_dir",          default="results/bench")
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--max_new_tokens",      type=int, default=None,
                   help="Defaults: 768 for gloss-output conditions/tasks, 512 for MT")
    p.add_argument("--temperature",         type=float, default=0.0,
                   help="Sampling temperature (default 0.0 = greedy)")
    p.add_argument("--seed",                type=int, default=42)
    # Prompt language-label formatting (--task mode only)
    p.add_argument("--include-country", action="store_true",
                   help="Append country name(s) to the language label, e.g. 'Japhug [China]'")
    p.add_argument("--altname-source",
                   choices=["none", "glottolog", "multitree", "all"],
                   default="none",
                   help="Include alternative name in label, e.g. 'Japhug (also known as Chabao)'. "
                        "Default: none. Requires lang_meta.json (run prepare_data.py "
                        "--rebuild-lang-cache first).")
    p.add_argument("--no_thinking", action="store_true",
                   help="Disable thinking mode (auto-enabled for Qwen3/QwQ models)")
    p.add_argument("--thinking", action="store_true",
                   help="Enable thinking mode; appends -R to output path, sets max tokens to 2560")
    p.add_argument("--adapter", default=None,
                   help="Path to a LoRA adapter directory to merge into --model before inference. "
                        "The merged model is written to a temp directory and passed to vLLM.")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing output file instead of skipping.")
    return p.parse_args()


_THINKING_MODEL_PATTERNS = ["Qwen3", "QwQ"]


def is_thinking_model(model_id: str) -> bool:
    return any(p in model_id for p in _THINKING_MODEL_PATTERNS)


def merge_adapter(base_model_id: str, adapter_path: str) -> str:
    """Merge a LoRA adapter into the base model, save to a temp dir, return the path."""
    import tempfile
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"[generate] Merging adapter {adapter_path} into {base_model_id} …")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16, device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    tmp = tempfile.mkdtemp(prefix="unlearn_merged_")
    merged.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    print(f"[generate] Merged model saved to {tmp}")
    return tmp


def build_llm(args):
    from vllm import LLM
    model_path = getattr(args, "_resolved_model_path", args.model)
    return LLM(
        model=model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=args.tensor_parallel_size,
    )


def build_sampling_params(args):
    from vllm import SamplingParams
    from polygloss_bench.conditions import COND_GLOSS_OUTPUT
    max_tokens = args.max_new_tokens
    if max_tokens is None:
        if getattr(args, "thinking", False):
            max_tokens = 2560
        elif args.condition:
            max_tokens = 768 if args.condition in COND_GLOSS_OUTPUT else 512
        else:
            max_tokens = 768 if args.task in ("igt", "igt_interleaved") else 512

    if args.temperature == 0.0:
        return SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=args.seed)
    return SamplingParams(
        temperature=args.temperature,
        top_p=0.9,
        max_tokens=max_tokens,
        seed=args.seed,
    )


def main():
    args = parse_args()

    # Set num_fewshot default based on mode
    if args.num_fewshot is None:
        args.num_fewshot = 10 if args.condition else 5

    # Resolve output path early so we can skip before doing any heavy work
    if args.adapter:
        model_short = Path(args.adapter).name
    else:
        model_short = make_model_short(args.model)
    if args.thinking:
        model_short = model_short + "-R"
    stem = f"cond_{args.condition}" if args.condition else args.task
    out_path = Path(args.output_dir) / model_short / f"{stem}.jsonl"
    print(f"[generate] Output path: {out_path}")

    if out_path.exists() and not args.overwrite:
        print(f"[generate] Output already exists, skipping generation.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Merge LoRA adapter into base model if --adapter is specified
    _tmp_dir = None
    if args.adapter:
        _tmp_dir = merge_adapter(args.model, args.adapter)
        args._resolved_model_path = _tmp_dir
    else:
        args._resolved_model_path = args.model

    # Load pre-built local data (run prepare_data.py first if missing)
    raw_test, raw_dev = load_local_data()

    # -------------------------------------------------------------------------
    # Condition path (--condition b1/b2/g1/g2/s1/s2)
    # -------------------------------------------------------------------------
    if args.condition:
        from polygloss_bench.conditions import (
            prepare_condition, build_chat_inputs_for_condition,
            load_self_predictions, COND_SELF_EXTRACT,
        )

        # Load self-predictions for S conditions
        b_preds = None
        if args.condition in ("s1", "s2"):
            if not args.self_predictions:
                raise ValueError(
                    f"--condition {args.condition} requires --self_predictions "
                    f"(path to cond_b{'1' if args.condition == 's1' else '2'}.jsonl)"
                )
            b_preds = load_self_predictions(
                Path(args.self_predictions),
                COND_SELF_EXTRACT[args.condition],
            )

        records = prepare_condition(args.condition, raw_test, b_preds)

        if args.max_examples and len(records) > args.max_examples:
            rng = random.Random(args.seed)
            records = rng.sample(records, args.max_examples)
            print(f"[generate] Subsampled to {len(records)} records.")

        print(f"[generate] Building prompts for {len(records)} condition-{args.condition} records …")
        chat_inputs = build_chat_inputs_for_condition(
            args.condition, records, raw_dev,
            num_fewshot=args.num_fewshot, seed=args.seed,
        )

    # -------------------------------------------------------------------------
    # Legacy task path (--task mt/igt/…)
    # -------------------------------------------------------------------------
    else:
        fmt_kwargs = dict(
            include_country=args.include_country,
            altname_source=args.altname_source,
        )
        if args.task == "mt":
            records     = prepare_mt_data(raw_test, **fmt_kwargs)
            dev_records = prepare_mt_data(raw_dev,  **fmt_kwargs)
        elif args.task == "mt-fr":
            records     = prepare_mt_fr_data(raw_test, **fmt_kwargs)
            dev_records = prepare_mt_fr_data(raw_dev,  **fmt_kwargs)
        elif args.task == "igt_interleaved":
            records     = prepare_igt_interleaved_data(raw_test, **fmt_kwargs)
            dev_records = prepare_igt_interleaved_data(raw_dev,  **fmt_kwargs)
        else:
            records     = prepare_igt_data(raw_test, **fmt_kwargs)
            dev_records = prepare_igt_data(raw_dev,  **fmt_kwargs)

        from collections import defaultdict as _dd
        dev_by_lang: dict[str, list[dict]] = _dd(list)
        for r in dev_records:
            dev_by_lang[r["lang"]].append(r)
        n_langs_with_dev = sum(1 for v in dev_by_lang.values() if v)
        print(f"[generate] Dev pool: {len(dev_records):,} records across "
              f"{n_langs_with_dev} languages")

        if args.max_examples and len(records) > args.max_examples:
            rng = random.Random(args.seed)
            records = rng.sample(records, args.max_examples)
            print(f"[generate] Subsampled test to {len(records)} records.")

        print(f"[generate] Building prompts for {len(records)} records …")
        chat_inputs = build_chat_inputs(
            records, args.task, args.num_fewshot,
            dev_by_lang=dict(dev_by_lang), seed=args.seed,
        )
        print(chat_inputs[0:5])

    # Load model
    print(f"[generate] Loading model {args.model} "
          f"(tensor_parallel_size={args.tensor_parallel_size}) …")
    llm = build_llm(args)
    sampling_params = build_sampling_params(args)

    disable_thinking = (args.no_thinking or is_thinking_model(args.model)) and not args.thinking
    chat_template_kwargs = {"enable_thinking": False} if disable_thinking else {}
    if disable_thinking:
        print(f"[generate] Thinking mode disabled for {args.model}")

    print(f"[generate] Generating {len(chat_inputs)} outputs …")
    outputs = llm.chat(chat_inputs, sampling_params=sampling_params,
                       chat_template_kwargs=chat_template_kwargs)

    # Write predictions
    with open(out_path, "w", encoding="utf-8") as f:
        for record, output in zip(records, outputs):
            prediction = output.outputs[0].text
            row = {**record, "prediction": prediction,
                   "model": args.model, "num_fewshot": args.num_fewshot}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[generate] Saved {len(records)} predictions → {out_path}")

    # Clean up vLLM
    import gc
    import torch
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Clean up temp merged model dir
    if _tmp_dir:
        import shutil
        shutil.rmtree(_tmp_dir, ignore_errors=True)
        print(f"[generate] Removed temp merged model dir {_tmp_dir}")


if __name__ == "__main__":
    main()
