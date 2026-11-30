# On the Dissociation of Formal and Functional Linguistic Competence in Multilingual Language Processing

Code, data and results to reproduce the paper's three lines of evidence on how
**interlinear glossed text (IGT) prediction** (formal competence / language
analysis) relates to **machine translation into English (MT)** (functional
competence / language use), across **20 LLMs** and **394 languages** from
PolyGloss.

| | Question | Section | Script |
|---|---|---|---|
| RQ1 | Do MT and IGT ability co-vary beyond exposure, scale, typology and morphology? | §3.1 | `polygloss_bench/new_analysis/rq1.py` |
| RQ2 | Can each task use the other's gold / self-generated outputs? | §3.2, App. C | `polygloss_bench/new_analysis/rq2.py`, `rq2_appendix.py` |
| RQ3 | Do task-specific neurons overlap, and is cross-task ablation damage asymmetric? | §3.3, App. D–E | `task-neuron/` + `polygloss_bench/new_analysis/rq3.py` |

---

## Quick start: reproduce all tables and figures (CPU, minutes)

All analyses run from the committed score files; no GPU or model download needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e glossing            # local copy of the `glossing` package (see note below)

bash run_analysis.sh               # → polygloss_bench/analysis/new/{rq1,rq2,rq3,rebuttal}/
```

Reference copies of every output are committed under `polygloss_bench/analysis/new/`,
so you can diff a fresh run against them.

### Where each paper result comes from

All paths are relative to `polygloss_bench/analysis/new/`.

| Paper | Output |
|---|---|
| Table 1 (sequential OLS) | `rq1/table1_seq_ols.tex`, `rq1/e1_seq_ols.json` |
| §3.1 mixed-effects β, R² | `rq1/table2_mixed.txt`, `rq1/e2_mixed.json` |
| Fig. 2 (residual correlation) | `rq1/fig1*_residual_correlation*.pdf`, `rq1/e3_residual_corr.json` |
| Fig. 3 (gold/self by quartile) | `rq2/fig2_conditions_by_quartile*.pdf`, `rq2/e4_conditions.json` |
| Fig. 4 (ablated gloss content) | `rq2/fig4*_gloss_content*.pdf`, `rq2/e6_gloss_content.json` |
| Fig. 5 (Stem / Gram F1) | `rq2/fig5*_stem_gram*.pdf`, `rq2/e4b_stem_gram.json` |
| Fig. 8, 9 (self-penalty, gold benefit) | `rq2/fig3b_penalty_by_quartile_absolute.pdf`, `rq2/fig3bi_gold_benefit_by_quartile_absolute.pdf` |
| Fig. 10 (conditions vs. scale) | `rq2/fig9_conditions_by_scale.pdf` |
| Fig. 11 (MPW vs. MER) | `rq2/fig7_mpw_vs_mer.pdf` |
| Fig. 6 (pooled neuron IoU) | `rq3/fig5c_global_overlap_k0.25_target.pdf` |
| Fig. 7, 15 (cross-task damage, unseen / seen) | `rq3/fig6b_headline_k0.25_target_{unseen,seen}.pdf` |
| Fig. 12 (k sweep) | `rq3/figA4*_k_saturation*.pdf` |
| Fig. 13 (layer-wise IoU grid) | `rq3/figA3_layer_iou_grid_target.pdf` |
| Fig. 14 (damage vs. k, seen/unseen) | `rq3/figA2_direction_zoom.pdf` |
| Fig. 16 (own vs. cross damage) | `rq3/fig6e*_damage_summary*_k0.25_target_*.pdf` |
| Tables 4, 5 (Wilcoxon tests) | `rq3/table_e7.tex`, `rq3/table_e8.tex`, `rq3/table_headline.tex`, `rq3/rq3_results.json` |
| App. Table 2 (394 languages) | `language_table.tex` |
| App. Table 3 (RQ3 seen/unseen languages) | `rq3/rq3_language_table.tex` |
| App. B prompt templates | `appendix_prompts.tex` |
| Robustness: COMET, no-Qwen subsets | `rebuttal/` |

Every script also writes a plain-text `*_summary.txt` with all test statistics.

---

## Repository layout

```
polygloss_bench/            Benchmark: data prep, prompting, generation, scoring
  prepare_data.py           PolyGloss → filtered test/dev splits (data/)
  data.py, lang_cache.py    Loading + Glottolog language metadata
  prompts.py, conditions.py Prompt templates and the 8 experimental conditions
  generate.py               vLLM generation for one (model, condition)
  evaluate.py, metrics.py   ChrF++ (MT); MER / Stem F1 / Gram F1 (IGT)
  perplexity.py             Bits-per-character of source text (exposure proxy)
  make_mpw.py               Morphemes per word from gold segmentations
  distances.py              Lang2Vec typological distance to English (DistaLs)
  comet_score.py            COMET-22 robustness check
  cond_analysis.py          Builds analysis/dataframe.parquet (+ analyze.py: model metadata)
  new_analysis/             Final RQ1–RQ3 analyses; config.py controls model sets,
                            k, statistics and figure style
  data/                     test.jsonl (84,105 ex.), dev.jsonl (few-shot pool),
                            meta.json, lang_meta.json, l2v_distances.json, mpw.json
  analysis/                 dataframe + reference outputs (new/)
task-neuron/                RQ3: task-specific neuron identification and ablation
  pipeline.py               split → record → select → overlap → generate → score
  config.py                 Model specs, data sizes, seeds
  cache/                    Seen/unseen split, qualifying languages, neuron sets
  outputs/<model>_k<k>_<region>/
                            overlap_*.json, scores/ablation_per_lang.csv, …
results/bench/<model>/      RQ1/RQ2 per-model results (20 models)
  cond_<c>_scores.json      per-language scores for condition c
  ppl_scores.json           per-language BPC
  cond_<c>_comet_scores.json
glossing/                   IGT utilities + metrics (local copy of `glossing`)
datasets/                   glottocode→ISO table, language-family fallbacks
run_*.sh                    SLURM submission scripts (see below)
scripts/env.sh              Environment activation sourced by every SLURM job
scripts/pack_raw_outputs.sh Bundle raw generations for archival
```

### Experimental conditions

| ID | Task | Input | Paper name |
|---|---|---|---|
| `b1` | IGT | source | src → IGT (baseline) |
| `b2` | MT | source | src → MT (baseline) |
| `g2` | IGT | source + gold translation | src + MT_gold → IGT |
| `g1` | MT | source + gold gloss | src + IGT_gold → MT |
| `s2` | IGT | source + model's own `b2` translation | src + MT_self → IGT |
| `s1` | MT | source + model's own `b1` gloss | src + IGT_self → MT |
| `g1l` | MT | source + gold gloss, grammatical morphemes → `[UNK]` | Ablate-Gram (lexical only) |
| `g1g` | MT | source + gold gloss, lexical stems → `[UNK]` | Ablate-Lex (grammatical only) |

All conditions use 10 in-language few-shot examples from `dev.jsonl`, greedy
decoding, thinking disabled, and XML-tag answer extraction (`<gloss>`, `<translation>`).

### Models

RQ1/RQ2 (20): Qwen3 {0.6B, 1.7B, 4B, 8B, 14B, 32B}; Qwen3.5 {0.8B, 2B, 4B, 9B, 27B};
Llama {3.2-1B, 3.2-3B, 3.1-8B}-Instruct; EuroLLM {1.7B, 9B, 22B-2512}-Instruct;
Gemma-4 {E2B, E4B, 12B}-it.
RQ3 (5): Qwen3-8B, Qwen3.5-9B, Llama-3.1-8B-Instruct, EuroLLM-9B-Instruct, Gemma-4-E4B-it.

---

## Full pipeline (GPU, SLURM)

The submission scripts target a SLURM cluster with a `gpu` partition; adjust the
`#SBATCH` lines for your cluster. Submit everything **from the repository root**.
Each job sources `scripts/env.sh`, which activates `.venv/` (override with
`IGT_MT_VENV`) and reads a HuggingFace token from `./token` for gated models.
Set `HF_HOME` to choose the model cache.

**1. Data** (already done; outputs committed)

```bash
python polygloss_bench/prepare_data.py     # lecslab/polygloss-corpus → data/{test,dev,meta}
python polygloss_bench/make_mpw.py          # → data/mpw.json
python polygloss_bench/distances.py         # → data/l2v_distances.json  (pip install distals)
```

`data/lang_meta.json` caches language names/families resolved from Glottolog v5.3;
rebuilding it (`prepare_data.py --rebuild-lang-cache`) needs
[glottolog](https://github.com/glottolog/glottolog) and
[glottolog-cldf](https://github.com/glottolog/glottolog-cldf) cloned into the repo root.

**2. RQ1/RQ2 generation and scoring** → `results/bench/<model>/`

```bash
bash run_conditions_all.sh                  # b1 b2 g1 g1l g1g g2 (each job scores its output)
bash run_conditions_all.sh --include_s      # s1 s2, once b1/b2 exist
bash run_ppl_scores_all.sh                  # ppl_scores.json (BPC)
bash run_igt_rescore_slurm.sh               # optional: re-score IGT conditions
bash run_comet_slurm.sh                     # optional: COMET check (requirements-extra.txt)
```

Single job, e.g.:
`python polygloss_bench/generate.py --model Qwen/Qwen3-8B --condition b1 --temperature 0.0 --num_fewshot 10`

**3. RQ3 neuron identification and ablation** → `task-neuron/outputs/`

```bash
bash task-neuron/run_neuron_ablation.sh --dry_run    # 5 models × 8 k × {source,target}
bash task-neuron/run_neuron_ablation.sh
```

The seen/unseen language split (`task-neuron/cache/split_Qwen3-8B.json`) and the
qualifying-language list (`task-neuron/find_qualifying_langs.py`) are fixed and
committed, so every model is ablated on the same languages.

**4. Analysis**: `bash run_analysis.sh`.

---

## Raw outputs

Raw generations are too large for git and are git-ignored:

| Files | Size | Needed for |
|---|---|---|
| `results/bench/*/cond_*.jsonl` | ≈ 8 GB | re-scoring RQ1/RQ2; `s1`/`s2` prompts |
| `results/bench/*/cond_*_comet_raw.jsonl` | ≈ 60 MB | per-segment COMET |
| `task-neuron/outputs/*/*.jsonl` | ≈ 3.5 GB | re-scoring RQ3 ablations |
| `task-neuron/cache/*.pt` | ≈ 50 MB | re-selecting neurons at a new k without re-recording |

They are hosted at the HuggingFace dataset
[`sethjsa/artefact0`](https://huggingface.co/datasets/sethjsa/artefact0), at the
same paths, and restored with:

```bash
bash scripts/fetch_raw_outputs.sh            # everything, or: bench | ablation | activations
```

None of them is needed for `run_analysis.sh`. (`scripts/upload_raw_outputs.py`
is the inverse; `scripts/pack_raw_outputs.sh` makes tarballs for e.g. Zenodo.)

## Notes

- **`glossing`.** `glossing/` is a copy of the `glossing` package (v1.0.9) with a
  single fix in `eval.py`: the zero-division guard for Stem F1 now checks the stem
  counter, not the gram counter. This only changes results for a language whose
  gold glosses contain no stems. The one such language, Cupeño (`cupe1243`), is
  excluded from every analysis (`new_analysis/config.py: EXCLUDE_LANGS`), which
  leaves the paper's 394 of 395 languages.
- **Typology imputation.** Five languages have no ISO 639-3 code and so no Lang2Vec
  vector. They get the family-median distance plus an indicator column
  (`config.IMPUTE_L2V`).
- **Environments.** `requirements.txt` is the exact environment used for generation,
  perplexity, ablation and analysis (Python 3.12, vLLM 0.23, transformers 5.11).
  COMET ran in a separate environment (`requirements-extra.txt`).
