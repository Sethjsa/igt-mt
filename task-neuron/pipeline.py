"""
task-neuron/pipeline.py — Top-level CLI for the neuron identification/ablation pipeline.

Usage:
  python task-neuron/pipeline.py startup              # verify model architectures
  python task-neuron/pipeline.py split                # compute seen/unseen split
  python task-neuron/pipeline.py record               # Stage 1: record activations
  python task-neuron/pipeline.py record --smoke 5     # smoke-test on 5 examples
  python task-neuron/pipeline.py select               # Stage 2: select neuron sets
  python task-neuron/pipeline.py overlap              # Stage 3: IoU + language-agnosticism
  python task-neuron/pipeline.py generate             # Stage 4: ablation generation
  python task-neuron/pipeline.py score                # score predictions

Recommended clean contrastive run (with Eng + Seg controls):
  python task-neuron/pipeline.py record   --model Qwen3-8B --selection contrastive_eng --token_region target --flash_attn
  python task-neuron/pipeline.py select   --model Qwen3-8B --selection contrastive_eng --token_region target --k 0.01
  python task-neuron/pipeline.py overlap  --model Qwen3-8B --selection contrastive_eng --token_region target --k 0.01
  python task-neuron/pipeline.py generate --model Qwen3-8B --selection contrastive_eng --token_region target --k 0.01 --flash_attn --batch_size 32 --max_eval_per_lang 100
  python task-neuron/pipeline.py score    --model Qwen3-8B --selection contrastive_eng --token_region target --k 0.01
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import default_config as cfg, Config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task-neuron identification and ablation pipeline")
    p.add_argument("stage", choices=["startup", "split", "record", "select", "overlap",
                                     "generate", "score"])
    p.add_argument("--overwrite",     action="store_true")
    p.add_argument("--device",        default="cuda")
    p.add_argument("--model",         default=None, help="Restrict to one model short_name")
    p.add_argument("--token_region",  default=None, choices=["source", "target", "all"])
    p.add_argument("--k",             type=float, default=None)
    p.add_argument("--k_sweep",       default=None,
                   help="Comma-separated k values for single-load multi-k generate (e.g. 0.01,0.02,0.05)")
    p.add_argument("--smoke",         type=int,   default=None,
                   help="Smoke-test: limit record stage to N examples")
    p.add_argument("--skip_positive_control", action="store_true",
                   help="Skip the positive-control gate in generate (use with caution)")
    p.add_argument("--skip_set_difference", action="store_true",
                   help="Omit ablate-mt-only and ablate-igt-only conditions (faster runs)")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Max records per model.generate call in Stage 4 (overrides config.gen_batch_size)")
    p.add_argument("--max_prompt_tokens", type=int, default=None,
                   help="Token-budget cap per generate batch (default: 24576; prevents OOM on long prompts)")
    p.add_argument("--max_eval_per_lang", type=int, default=None,
                   help="Cap evaluation records per language (overrides config.max_eval_per_lang)")
    p.add_argument("--flash_attn", action="store_true",
                   help="Load models with attn_implementation=sdpa (PyTorch fused attention)")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the model before generation")
    p.add_argument("--max_new_tokens", type=int, default=None,
                   help="Override max_new_tokens for all tasks (default: 96 MT/Eng, 112 IGT/Seg)")
    p.add_argument("--freq_matched_random", action="store_true",
                   help="Also run firing-rate-matched random control (ablate-random-freq) in contrastive_eng")
    p.add_argument("--random_seed", type=int, default=None,
                   help="Single seed for the ablate-random control only (leaves few-shot sampling untouched).")
    p.add_argument("--random_seeds", default=None,
                   help="Comma-separated random ablation seeds for contrastive_eng (default: 42,43,44)")
    p.add_argument("--selection", default=None,
                   choices=["tan", "contrastive", "both", "lape", "contrastive_eng"],
                   help="Neuron selection algorithm")
    p.add_argument("--min_task_rate", type=float, default=None,
                   help="Min firing rate gate for contrastive_eng selection (default: 0.05)")
    p.add_argument("--tasks", default=None,
                   help="Comma-separated tasks for record/generate (e.g. b2,b1,seg,eng)")
    return p.parse_args()


def apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    if args.token_region:
        cfg.token_region = args.token_region
    if args.k is not None:
        cfg.k = args.k
    if args.model:
        cfg.models = [s for s in cfg.models if s.short_name == args.model]
        if not cfg.models:
            sys.exit(f"No model with short_name={args.model!r}")
    if args.batch_size is not None:
        cfg.gen_batch_size = args.batch_size
    if args.max_prompt_tokens is not None:
        cfg.max_prompt_tokens = args.max_prompt_tokens
    if args.max_eval_per_lang is not None:
        cfg.max_eval_per_lang = args.max_eval_per_lang
    if args.flash_attn:
        cfg.use_flash_attention = True
    if args.compile:
        cfg.use_compile = True
    if args.max_new_tokens is not None:
        cfg.max_new_tokens_mt  = args.max_new_tokens
        cfg.max_new_tokens_igt = args.max_new_tokens
        cfg.max_new_tokens_seg = args.max_new_tokens
        cfg.max_new_tokens_eng = args.max_new_tokens
    if args.freq_matched_random:
        cfg.include_freq_random = True
    if args.selection is not None:
        cfg.selection = args.selection
    if args.min_task_rate is not None:
        cfg.min_task_rate = args.min_task_rate
    if args.random_seed is not None:
        cfg.random_seed = args.random_seed
        cfg.random_seeds = (args.random_seed,)
    if args.random_seeds is not None:
        seeds = tuple(int(s.strip()) for s in args.random_seeds.split(",") if s.strip())
        if seeds:
            cfg.random_seeds = seeds
            cfg.random_seed = seeds[0]


def maybe_populate_lang_lists(cfg: Config) -> None:
    if cfg.seen_languages and cfg.unseen_languages:
        return
    cache_path = cfg.split_cache_path()
    if cache_path.exists():
        import json
        data = json.loads(cache_path.read_text())
        if cfg.seen_languages is None:
            cfg.seen_languages = data["seen"]
        if cfg.unseen_languages is None:
            cfg.unseen_languages = data["unseen"]
        print(f"[pipeline] Loaded lang split from {cache_path}")


def main() -> None:
    args = parse_args()
    apply_overrides(cfg, args)
    tasks_override = tuple(t.strip() for t in args.tasks.split(",") if t.strip()) if args.tasks else None

    if args.stage == "startup":
        from startup import run_startup
        run_startup(cfg, device=args.device)

    elif args.stage == "split":
        from split import run_split
        seen, unseen = run_split(cfg, overwrite=args.overwrite)
        print("\n[pipeline] Copy these into config.py if you want to hard-code the split:")
        print(f"  seen_languages   = {seen!r}")
        print(f"  unseen_languages = {unseen!r}")

    elif args.stage == "record":
        maybe_populate_lang_lists(cfg)
        from record import run_record
        run_record(cfg, device=args.device, smoke_test_n=args.smoke,
                   overwrite=args.overwrite, tasks=tasks_override)

    elif args.stage == "select":
        from select_neurons import run_select
        run_select(cfg, overwrite=args.overwrite)

    elif args.stage == "overlap":
        from overlap import run_overlap
        run_overlap(cfg, overwrite=args.overwrite)

    elif args.stage == "generate":
        maybe_populate_lang_lists(cfg)
        from generate import run_generate
        k_values = (
            [float(x.strip()) for x in args.k_sweep.replace(" ", ",").split(",") if x.strip()]
            if args.k_sweep else None
        )
        run_generate(
            cfg,
            device=args.device,
            skip_positive_control=args.skip_positive_control,
            skip_set_difference=args.skip_set_difference,
            overwrite=args.overwrite,
            tasks=tasks_override,
            k_values=k_values,
        )

    elif args.stage == "score":
        from score import run_score
        run_score(cfg)


if __name__ == "__main__":
    main()
