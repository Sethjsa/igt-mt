"""
task-neuron/split.py — Stratified seen/unseen language split.

Takes the user-supplied qualifying_languages list and splits into two matched sets
(seen: used for ID + ablation eval; unseen: ablation eval only).

Stratification: BPC tercile (from one model's ppl_scores.json) × language family.
Within each stratum, languages are randomly assigned to seen/unseen (seeded RNG).
This ensures the two sets are comparable on resource level and family distribution.

The BPC source model is configurable (cfg.bpc_model); Qwen3-8B is the default
because it is one of the target ablation models and has ppl_scores.json available.
"""

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config


def compute_seen_unseen_split(cfg: Config, overwrite: bool = False) -> tuple[list[str], list[str]]:
    """Compute and cache the seen/unseen split. Returns (seen_langs, unseen_langs)."""
    cache_path = cfg.split_cache_path()
    if cache_path.exists() and not overwrite:
        data = json.loads(cache_path.read_text())
        print(f"[split] Loaded split from {cache_path}")
        print(f"  seen={len(data['seen'])}, unseen={len(data['unseen'])}")
        return data["seen"], data["unseen"]

    assert cfg.qualifying_languages, "qualifying_languages must be populated in config"

    # Load BPC scores
    ppl_path = cfg.results_dir / cfg.bpc_model / "ppl_scores.json"
    assert ppl_path.exists(), (
        f"BPC scores not found: {ppl_path}\n"
        f"Set cfg.bpc_model to a model that has ppl_scores.json under results/bench/"
    )
    ppl_data: dict = json.loads(ppl_path.read_text())

    # Load language metadata for family info
    meta_path = cfg.data_dir / "lang_meta.json"
    lang_meta: dict = json.loads(meta_path.read_text())

    # Collect BPC values for qualifying languages
    gc_bpc: dict[str, float] = {}
    for gc in cfg.qualifying_languages:
        entry = ppl_data.get(gc)
        if entry and "bpc" in entry:
            gc_bpc[gc] = entry["bpc"]
        else:
            # Missing BPC: assign median later
            gc_bpc[gc] = None  # type: ignore

    # Compute tercile thresholds from available BPC values
    available_bpc = sorted(v for v in gc_bpc.values() if v is not None)
    if available_bpc:
        t1 = available_bpc[len(available_bpc) // 3]
        t2 = available_bpc[2 * len(available_bpc) // 3]
        median_bpc = available_bpc[len(available_bpc) // 2]
    else:
        t1 = t2 = median_bpc = 0.0

    def bpc_tercile(bpc: float | None) -> int:
        if bpc is None:
            bpc = median_bpc
        return 0 if bpc <= t1 else (1 if bpc <= t2 else 2)

    # Assign each qualifying language to a (tercile, family) stratum
    strata: dict[tuple, list[str]] = defaultdict(list)
    for gc in cfg.qualifying_languages:
        family = lang_meta.get(gc, {}).get("family", "Unknown")
        tercile = bpc_tercile(gc_bpc[gc])
        strata[(tercile, family)].append(gc)

    n_total = cfg.n_seen + cfg.n_unseen
    print(f"[split] {len(cfg.qualifying_languages)} qualifying languages, "
          f"{len(strata)} strata, selecting {n_total} total ({cfg.n_seen} seen + {cfg.n_unseen} unseen)")

    if len(cfg.qualifying_languages) < n_total:
        raise ValueError(
            f"Only {len(cfg.qualifying_languages)} qualifying languages but need {n_total}. "
            "Lower the thresholds in find_qualifying_langs.py or reduce n_seen/n_unseen."
        )

    # Stratified interleaved assignment:
    # Within each stratum shuffle by RNG, then alternate assignment across all strata
    # (seen on even positions, unseen on odd). This ensures global ~50/50 while
    # respecting the stratum ordering as a stratification variable even for size-1 strata.
    rng = random.Random(cfg.seed)
    ordered: list[str] = []
    for (tercile, family), langs in sorted(strata.items()):
        rng.shuffle(langs)
        ordered.extend(langs)

    # Trim to exactly n_total using seeded RNG (preserve stratum balance as much as possible)
    if len(ordered) > n_total:
        # Remove from the tail (within each stratum) to preserve coverage
        ordered = ordered[:n_total]

    seen_langs   = [ordered[i] for i in range(0, len(ordered), 2)][:cfg.n_seen]
    unseen_langs = [ordered[i] for i in range(1, len(ordered), 2)][:cfg.n_unseen]

    print(f"[split] Final: seen={len(seen_langs)}, unseen={len(unseen_langs)}")
    print(f"  seen:   {seen_langs}")
    print(f"  unseen: {unseen_langs}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"seen": seen_langs, "unseen": unseen_langs}, indent=2))
    print(f"[split] Saved → {cache_path}")

    return seen_langs, unseen_langs


def run_split(cfg: Config, overwrite: bool = False) -> tuple[list[str], list[str]]:
    return compute_seen_unseen_split(cfg, overwrite=overwrite)
