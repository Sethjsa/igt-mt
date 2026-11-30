---
pretty_name: IGT–MT formal/functional competence — raw outputs
tags:
  - interlinear-glossed-text
  - machine-translation
  - multilingual
  - interpretability
---

# Raw outputs: On the Dissociation of Formal and Functional Linguistic Competence in Multilingual Language Processing

Raw model generations and activation statistics behind the paper. The code,
filtered evaluation data and all per-language score files live in the companion
code repository. This dataset holds only the large, git-ignored files, stored at
the same paths they occupy in that repository.

| Path | Contents |
|---|---|
| `results/bench/<model>/cond_<c>.jsonl` | Generations of 20 LLMs on PolyGloss (394 languages) for the 8 conditions: `b1`/`b2` baselines (IGT / MT), `g1`/`g2` gold cross-task input, `s1`/`s2` self-generated cross-task input, `g1l`/`g1g` lexical-only / grammatical-only gold glosses |
| `results/bench/<model>/cond_<c>_comet_raw.jsonl` | Per-segment COMET scores (robustness check) |
| `task-neuron/outputs/<model>_k<k>_<region>/ablation_*.jsonl` | RQ3 generations under neuron ablation (5 models; k ∈ {0.05 … 0.95}; source/target token regions; seen/unseen languages) |
| `task-neuron/cache/a_t_<model>_<b1\|b2>_<region>.pt` | Per-neuron activation frequencies used for task-specific neuron selection |

Restore into a clone of the code repository:

```bash
bash scripts/fetch_raw_outputs.sh            # or: bench | ablation | activations
```

Each generation record carries the source example (glottocode, language, family,
transcription, gold glosses and translation), the model id, the condition, the
raw `prediction`, and `num_fewshot`. Source data: PolyGloss (`lecslab/polygloss-corpus`).
