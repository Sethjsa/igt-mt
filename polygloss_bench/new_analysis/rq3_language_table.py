"""
polygloss_bench/new_analysis/rq3_language_table.py — reference table of the
seen/unseen language split used throughout RQ3 (task-neuron ablation).

The split is computed once (task-neuron/split.py, stratified by BPC tercile +
family, seeded RNG) against a single reference model (config.bpc_model, default
Qwen3-8B) and then reused for every RQ3 model — it is NOT model-specific, so
there is exactly one split to report, not one per model.

Source:
  task-neuron/cache/split_<bpc_model>.json   — {"seen": [glottocode...],
                                                 "unseen": [glottocode...]}
  polygloss_bench/data/test.jsonl            — glottocode -> name/iso3/family
                                                (same lookup as language_table.py)

Outputs:
  polygloss_bench/analysis/new/rq3/rq3_language_table.csv
  polygloss_bench/analysis/new/rq3/rq3_language_table.tex   (booktabs)

Usage:
  python polygloss_bench/new_analysis/rq3_language_table.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import FAMILY_OVERRIDES
from polygloss_bench.new_analysis.language_table import (
    NAME_OVERRIDES, _collect_from_test_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "polygloss_bench" / "data"
OUT_DIR = REPO_ROOT / "polygloss_bench" / "analysis" / "new" / "rq3"

BPC_MODEL = "Qwen3-8B"
SPLIT_PATH = REPO_ROOT / "task-neuron" / "cache" / f"split_{BPC_MODEL}.json"


def build_table() -> pd.DataFrame:
    split = json.loads(SPLIT_PATH.read_text())
    langs = _collect_from_test_jsonl()

    rows = []
    for set_label, gcs in [("Seen", split["seen"]), ("Unseen", split["unseen"])]:
        for gc in gcs:
            info = langs.get(gc)
            if info is None:
                raise RuntimeError(f"rq3_language_table: {gc!r} ({set_label}) not in "
                                   f"{DATA_DIR / 'test.jsonl'} — split/test-data mismatch")
            iso = info["iso639_3"]
            if iso == gc:
                iso = None
            rows.append({
                "set": set_label,
                "glottocode": gc,
                "iso639_3": iso or None,
                "language": NAME_OVERRIDES.get(gc, info["language"]),
                "family": FAMILY_OVERRIDES.get(gc, info["family"]) or None,
            })
    df = pd.DataFrame(rows).sort_values(["set", "language"]).reset_index(drop=True)

    n_seen, n_unseen = (df["set"] == "Seen").sum(), (df["set"] == "Unseen").sum()
    print(f"[rq3_language_table] {len(df)} languages "
          f"({n_seen} seen, {n_unseen} unseen), split={SPLIT_PATH.name}")
    return df


def to_latex(df: pd.DataFrame) -> str:
    """Two side-by-side columns (Seen | Unseen), each Language (Glottocode,
    Family) — matches how the split is actually used (a binary partition),
    rather than a single long table with a repeated Set column."""
    seen = df[df["set"] == "Seen"].reset_index(drop=True)
    unseen = df[df["set"] == "Unseen"].reset_index(drop=True)
    n = max(len(seen), len(unseen))

    def _cell(row) -> str:
        if row is None:
            return "& &"
        fam = row.family or "—"
        return f"{row.language} & {row.glottocode} & {fam}"

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lll|lll}",
        r"\toprule",
        r"\multicolumn{3}{c|}{Seen} & \multicolumn{3}{c}{Unseen} \\",
        r"Language & Glottocode & Family & Language & Glottocode & Family \\",
        r"\midrule",
    ]
    for i in range(n):
        left = seen.iloc[i] if i < len(seen) else None
        right = unseen.iloc[i] if i < len(unseen) else None
        lines.append(f"{_cell(left)} & {_cell(right)} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{The {len(seen)} seen and {len(unseen)} unseen languages used in RQ3 "
        r"(stratified by BPC tercile and family against " + BPC_MODEL.replace("_", r"\_") +
        r", task-neuron/split.py). Seen languages are used for both neuron identification "
        r"and ablation evaluation; unseen languages are ablation-evaluation only.}",
        r"\label{tab:rq3-langs}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_table()
    df.to_csv(OUT_DIR / "rq3_language_table.csv", index=False)
    print(f"[rq3_language_table] → {OUT_DIR / 'rq3_language_table.csv'}")
    (OUT_DIR / "rq3_language_table.tex").write_text(to_latex(df))
    print(f"[rq3_language_table] → {OUT_DIR / 'rq3_language_table.tex'}")


if __name__ == "__main__":
    main()
