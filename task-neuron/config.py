"""
task-neuron/config.py — Central configuration for the neuron identification/ablation pipeline.

Populate qualifying_languages with the glottocodes you want to use.
Leave seen_languages / unseen_languages as None to have split.py compute them,
or hard-code the lists here after running split.py once.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelSpec:
    hf_id: str          # HuggingFace model ID or local path
    short_name: str     # used in output filenames
    dtype: str = "bfloat16"


@dataclass
class Config:
    # -----------------------------------------------------------------------
    # Models
    # -----------------------------------------------------------------------
    models: list[ModelSpec] = field(default_factory=lambda: [
        ModelSpec("Qwen/Qwen3-8B",                   "Qwen3-8B"),
        ModelSpec("Qwen/Qwen3.5-9B",                   "Qwen3.5-9B"),
        ModelSpec("meta-llama/Llama-3.1-8B-Instruct",  "Llama-3.1-8B"),
        ModelSpec("utter-project/EuroLLM-9B-Instruct", "EuroLLM-9B"),
        ModelSpec("Unbabel/Tower-Plus-9B", "TowerPlus-9B"),
        ModelSpec("Unbabel/TowerInstruct-7B-v0.2", "Tower-7B"),
        # gemma-4 verified compatible with hooks.py as-is: AutoModelForCausalLM
        # returns Gemma4ForConditionalGeneration, get_layers() reaches the 42
        # decoder layers via model.model.language_model.layers, and every layer
        # has a dense mlp.gate_proj (Gemma4TextMLP, intermediate_size 10240).
        # short_name must match MODELS_RQ3 in polygloss_bench/new_analysis/config.py.
        ModelSpec("google/gemma-4-E4B-it", "Gemma4-E4B"),
        ModelSpec("google/gemma-3-4b-it", "Gemma3-4B"),
        ModelSpec("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B")
    #         "Unbabel/Tower-Plus-9B      TowerPlus-9B    1"
    # "Unbabel/TowerInstruct-7B-v0.2    Tower-7B    1"
    # "google/gemma-3-4b-it     Gemma3-4B    1"
    # "mistralai/Mistral-7B-Instruct-v0.3  Mistral-7B  1"
    ])

    # -----------------------------------------------------------------------
    # Language lists (glottocodes)
    # qualifying_languages: supplied by user (≥50 test examples + above-floor baselines)
    # seen / unseen: computed by split.py if None, or hard-coded after first run
    # -----------------------------------------------------------------------
    qualifying_languages: list[str] = field(default_factory=list)
    seen_languages: list[str] | None = None
    unseen_languages: list[str] | None = None

    # -----------------------------------------------------------------------
    # Item ranges (1-indexed, inclusive)
    # -----------------------------------------------------------------------
    id_item_start: int = 1    # first item for activation recording (seen set only)
    id_item_end: int = 25     # last item for activation recording
    eval_item_start: int = 26  # first item for ablation evaluation (both sets)

    # -----------------------------------------------------------------------
    # Neuron selection
    # k=0.5: neurons covering 50% of cumulative activation mass per layer.
    # Tan et al. use k=0.95 for a sparse-training objective; for knockout the
    # sets need to be small enough to be distinctive — 0.5 is a better default.
    # -----------------------------------------------------------------------
    k: float = 0.1

    # token_region: which tokens of the query example activate neurons.
    # "source" = final user message tokens (clean task contrast, headline result).
    # "target" = gold completion tokens (contaminated by output format/register).
    # "all"    = both.
    token_region: str = "source"

    # selection: neuron selection algorithm.
    # "tan"             = cumulative activation mass (Tan et al. 2024) — default, 7 conditions.
    # "contrastive"     = contrastive criterion only (Wang et al. 2022 / Rimsky et al. 2024 style);
    #                     9 conditions, output goes to a separate _contrastive directory.
    # "both"            = Tan conditions first, then contrastive appended; 9 conditions, same
    #                     output directory as "tan" (contrastive is a superset of tan).
    # "lape"            = LAPE entropy-based selection (Tang et al. 2024).
    # "contrastive_eng" = Eng-subtracted contrastive top-k selection (p_task - p_eng)
    #                     across {MT, IGT, IGT-lex, IGT-gram, Seg} + Eng control (p_eng - p_seg)
    #                     + layer-matched random control. Exact equal neuron budgets across
    #                     tasks and models.
    selection: str = "tan"

    # Minimum firing rate on the target task for contrastive_eng selection
    # (prevents selecting near-dead neurons with small noise differences).
    min_task_rate: float = 0.05

    num_fewshot: int = 10
    seed: int = 42

    # Seed(s) for the ablate-random control ONLY. Kept separate from `seed`
    # because `seed` also drives few-shot demonstration sampling: changing it to
    # get a different random neuron draw would silently change the prompts too,
    # so the new random condition would no longer be comparable to the `none`
    # baseline it is tested against. Vary these instead to obtain independent draws.
    # Each value writes its own condition: `ablate-random` for 42 and
    # `ablate-random-s<N>` otherwise, so multiple seeds coexist in one run dir.
    random_seed: int = 42
    random_seeds: tuple[int, ...] = (42, 43, 44)

    # -----------------------------------------------------------------------
    # LAPE selection (Tang et al. 2024, arXiv 2402.16438)
    # gate_pct: activity gate — keep neuron only if max(p_MT, p_IGT) exceeds
    #   this percentile of all neurons' max activation counts (paper §3, default 95).
    # When selection="lape", k is a global fraction of ALL neurons (not per-layer
    #   mass fraction). Sweep: k ∈ {0.01, 0.02, 0.05}; 0.01 ≈ LAPE default.
    # -----------------------------------------------------------------------
    gate_pct: int = 95

    # -----------------------------------------------------------------------
    # Seen/unseen stratified split
    # -----------------------------------------------------------------------
    bpc_model: str = "Qwen3-8B"   # which model's ppl_scores.json to use for BPC terciles
    n_seen: int = 25
    n_unseen: int = 25

    # -----------------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------------
    gen_batch_size: int = 4               # max records per model.generate call in Stage 4
    max_prompt_tokens: int = 24576        # dynamic token-budget cap per batch (prevents 48GB OOM on long prompts)
    max_eval_per_lang: int | None = None  # cap eval records per language (None = all)
    use_flash_attention: bool = False     # use sdpa (PyTorch fused attention) if True
    use_compile: bool = False             # torch.compile the model before generation
    max_new_tokens_mt: int = 96           # MT generation cap (p99 gold ≈ 28 tok, max ≈ 78 tok)
    max_new_tokens_igt: int = 112         # IGT generation cap (p99 gold ≈ 40 tok, max ≈ 85 tok)
    max_new_tokens_seg: int = 112         # Segmentation generation cap (p99 gold ≈ 35 tok)
    max_new_tokens_eng: int = 96          # English control generation cap
    include_freq_random: bool = False     # also run firing-rate-matched random control (ablate-random-freq)

    # -----------------------------------------------------------------------
    # Paths (resolved relative to repo root at runtime)
    # -----------------------------------------------------------------------
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "polygloss_bench" / "data"

    @property
    def results_dir(self) -> Path:
        return self.repo_root / "results" / "bench"

    @property
    def output_dir(self) -> Path:
        return self.repo_root / "task-neuron" / "outputs"

    @property
    def cache_dir(self) -> Path:
        return self.repo_root / "task-neuron" / "cache"

    def k_str(self) -> str:
        """Format k for cache/output filenames without collisions (e.g. 0.005 → 0p005, 0.10 → 0p10)."""
        if abs(self.k - round(self.k, 2)) < 1e-9:
            return f"{self.k:.2f}".replace(".", "p")
        return f"{self.k:g}".replace(".", "p")

    def activation_cache_path(self, model_short: str, task: str) -> Path:
        return self.cache_dir / f"a_t_{model_short}_{task}_{self.token_region}.pt"

    def neuron_cache_path(self, model_short: str, task: str) -> Path:
        ks = self.k_str()
        if self.selection == "lape":
            prefix = "neurons_lape"
        elif self.selection == "contrastive_eng":
            prefix = "neurons_ceng"
        else:
            prefix = "neurons"
        return self.cache_dir / f"{prefix}_{model_short}_{task}_k{ks}_{self.token_region}.json"

    def split_cache_path(self) -> Path:
        return self.cache_dir / f"split_{self.bpc_model}.json"

    def run_output_dir(self, model_short: str) -> Path:
        """Output directory unique to (model, k, token_region[, selection])."""
        ks = self.k_str()
        if self.selection == "lape":
            suffix = "_lape"
        elif self.selection == "contrastive":
            suffix = "_contrastive"
        elif self.selection == "contrastive_eng":
            suffix = "_contrastive_eng"
        else:
            suffix = ""
        return self.output_dir / f"{model_short}_k{ks}_{self.token_region}{suffix}"

    def contrastive_cache_path(self, model_short: str, variant: str) -> Path:
        """Cache path for a contrastive neuron set. variant ∈ {'mt-pref', 'igt-pref'}."""
        ks = self.k_str()
        return self.cache_dir / f"neurons_{model_short}_contrastive_{variant}_k{ks}_{self.token_region}.json"


# ---------------------------------------------------------------------------
# Default singleton used by pipeline.py; stages import this.
# qualifying_languages is loaded from cache/qualifying_langs.json at startup
# if the field is left empty here (run find_qualifying_langs.py first).
# ---------------------------------------------------------------------------

def _load_qualifying_langs(repo_root: Path) -> list[str]:
    cache = repo_root / "task-neuron" / "cache" / "qualifying_langs.json"
    if cache.exists():
        import json
        data = json.loads(cache.read_text())
        return data.get("glottocodes", [])
    return []


_repo_root = Path(__file__).resolve().parent.parent
default_config = Config(
    qualifying_languages=_load_qualifying_langs(_repo_root),
)
