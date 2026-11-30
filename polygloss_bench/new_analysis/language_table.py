"""
polygloss_bench/new_analysis/language_table.py — reference table of the 394
languages in the final dataset (cupe1243 excluded — its gold glosses are all
uppercase grammatical labels, which triggered the stem-F1 guard bug fixed in
glossing/src/glossing/eval.py).

Columns: glottocode, ISO 639-3, language name, family, source corpus (the
majority `source` field among that language's test examples — the dataset
each test example was drawn from, e.g. wav2gloss/imtvault/odin/sigmorphon_st),
number of test examples, MPW (morphemes per word).

Speaker counts are NOT included — Glottolog (the only language-metadata
source in this repo, see glottolog-cldf/cldf/languages.csv) does not track
population; that is Ethnologue data, which isn't available here.

Sources (both keyed by glottocode, cross-checked consistent):
  polygloss_bench/data/test.jsonl  — per-example records; grouped here for
                                      the language name, ISO 639-3, family,
                                      and test-example count.
  polygloss_bench/data/mpw.json    — morphemes-per-word stat.

Outputs:
  polygloss_bench/analysis/new/language_table.csv
  polygloss_bench/analysis/new/language_table.tex   (longtable, booktabs)

Usage:
  python polygloss_bench/new_analysis/language_table.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import FAMILY_OVERRIDES

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "polygloss_bench" / "data"
OUT_DIR = REPO_ROOT / "polygloss_bench" / "analysis" / "new"

EXCLUDE = cfg.EXCLUDE_LANGS

# Absent from lang_meta.json, same root cause as the FAMILY_OVERRIDES cases
# in common.py — the dataset-prep fallback used the bare glottocode as the
# name too. Language names aren't consumed anywhere in the analysis (only
# this table), so the override lives here rather than in common.py.
NAME_OVERRIDES = {
    "nort2795": "Zimbabwean Ndebele",
    "kajt1238": "Kajtal",
}


def _collect_from_test_jsonl() -> dict[str, dict]:
    """One row per glottocode: name/iso3/family (first occurrence — constant
    per language in this file), n_test (record count), and a per-source-corpus
    tally used to pick the majority source below."""
    langs: dict[str, dict] = {}
    with open(DATA_DIR / "test.jsonl") as f:
        for line in f:
            r = json.loads(line)
            gc = r["glottocode"]
            if gc not in langs:
                langs[gc] = {"language": r.get("lang_name", ""),
                            "iso639_3": r.get("iso3", ""),
                            "family": r.get("family", ""),
                            "n_test": 0,
                            "sources": {}}
            langs[gc]["n_test"] += 1
            src = r.get("source") or "—"
            langs[gc]["sources"][src] = langs[gc]["sources"].get(src, 0) + 1
    return langs


def _majority_source(sources: dict[str, int]) -> str:
    """Most frequent `source` corpus for this language's test examples."""
    return max(sources.items(), key=lambda kv: kv[1])[0] if sources else "—"


def build_table() -> pd.DataFrame:
    langs = _collect_from_test_jsonl()
    mpw = json.loads((DATA_DIR / "mpw.json").read_text())

    rows = []
    for gc, info in langs.items():
        if gc in EXCLUDE:
            continue
        # 5 languages have no ISO 639-3 code (East Mansi, Surgut Khanty, and
        # three pidgins — see config.py's l2v imputation note); the data
        # pipeline fills the field with the glottocode itself as a fallback
        # rather than leaving it empty, so that fallback needs undoing here.
        iso = info["iso639_3"]
        if iso == gc:
            iso = None
        rows.append({
            "glottocode": gc,
            "iso639_3": iso or None,
            "language": NAME_OVERRIDES.get(gc, info["language"]),
            "family": FAMILY_OVERRIDES.get(gc, info["family"]) or None,
            "source_corpus": _majority_source(info["sources"]).capitalize(),
            "n_test": info["n_test"],
            "mpw": mpw.get(gc, {}).get("mpw"),
        })
    df = pd.DataFrame(rows).sort_values("language").reset_index(drop=True)

    missing_iso = df["iso639_3"].isna().sum()
    print(f"[language_table] {len(df)} languages "
          f"({missing_iso} without an ISO 639-3 code)")
    return df


def to_latex_longtable(df: pd.DataFrame) -> str:
    header = (r"Glottocode & ISO 639-3 & Language & Family & Source Corpus & "
              r"$n_{\text{test}}$ & MPW \\")
    lines = [
        r"\onecolumn",
        r"\tiny",
        r"\begin{longtable}{lllllrr}",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\endfoot",
    ]
    for row in df.itertuples(index=False):
        iso = row.iso639_3 or "—"
        fam = row.family or "—"
        src = row.source_corpus or "—"
        mpw_s = f"{row.mpw:.2f}" if pd.notna(row.mpw) else "—"
        lines.append(f"{row.glottocode} & {iso} & {row.language} & {fam} & {src} & "
                     f"{row.n_test} & {mpw_s} \\\\")
    # Bottom rule, caption, and label go after the last data row rather than
    # in \endfoot, so they appear once at the very end of the table instead
    # of on every page break.
    lines += [
        r"\bottomrule",
        r"\caption{The 394 languages in the final evaluation set.}",
        r"\label{tab:langs-all}",
        r"\end{longtable}",
    ]
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_table()
    df.to_csv(OUT_DIR / "language_table.csv", index=False)
    print(f"[language_table] → {OUT_DIR / 'language_table.csv'}")
    (OUT_DIR / "language_table.tex").write_text(to_latex_longtable(df))
    print(f"[language_table] → {OUT_DIR / 'language_table.tex'}")


if __name__ == "__main__":
    main()
