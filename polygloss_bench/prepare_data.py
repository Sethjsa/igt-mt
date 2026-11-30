"""
polygloss_bench/prepare_data.py — Offline data preparation.

Downloads lecslab/polygloss-corpus, applies all filters, splits into
test (≤2000/lang) and dev, and writes local JSONL files used by generate.py.

Run once before benchmarking:
  python polygloss_bench/prepare_data.py

To also (re)build the Glottolog language metadata cache:
  python polygloss_bench/prepare_data.py --rebuild-lang-cache

Outputs:
  polygloss_bench/data/test.jsonl    — evaluation set
  polygloss_bench/data/dev.jsonl     — few-shot pool
  polygloss_bench/data/meta.json     — summary stats
  polygloss_bench/data/lang_meta.json — language name/country/altname cache
                                        (only written with --rebuild-lang-cache)
"""

import argparse
import json
import os
import re
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


# Glottocodes that should be folded into another glottocode before processing.
# Records with a key glottocode are re-labelled as the value glottocode so they
# are grouped and resolved together.
_GLOTTOCODE_REMAP: dict[str, str] = {
    "sing1262": "sing1272",   # unresolved Singlish variant → Singlish
    # "east2879": "",
    "japh1234": "jiar1240",
    "mala1544": "korl1238",
    "nica1251": "nica1252",
    # "pidg1251"
    "sanz1248": "kajt1238",
    "sout2808": "nort2795",
    # "surg1248": 
}



REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from polygloss_bench.data import (
    _clean, _resolve_lang, _resolve_family, EN_GLOTTOCODE,
    MAX_TEST_PER_LANG, MIN_TOTAL_EXAMPLES, MIN_DEV_PER_LANG,
)
from polygloss_bench.lang_cache import GLOTTOLOG_DIR
from glossing.igt import IGT, gloss_string_to_word_glosses

# Records whose combined text fields exceed this approximate token count are dropped.
# Approximation: chars / 4. Keeps full prompts (5-shot + query) well within 4096 tokens.
MAX_INPUT_TOKENS = 1000
_MAX_INPUT_CHARS = MAX_INPUT_TOKENS * 4

DATA_DIR   = Path(__file__).resolve().parent / "data"
TEST_PATH  = DATA_DIR / "test.jsonl"
DEV_PATH   = DATA_DIR / "dev.jsonl"
META_PATH  = DATA_DIR / "meta.json"
POOL_PATH  = DATA_DIR / "unlearn_pool.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare PolyGloss benchmark data (run once before generate.py)"
    )
    p.add_argument(
        "--rebuild-lang-cache",
        action="store_true",
        help=(
            "Resolve language names, countries, and alternative names from "
            "the local glottolog/ repo (via pyglottolog) for every language "
            "in the corpus, and save to polygloss_bench/data/lang_meta.json. "
            "Existing glottolog_web entries are overwritten with local data; "
            "already-resolved glottolog_local entries are kept."
        ),
    )

    # Quality filters (all default to True — pass --no-* to disable)
    p.add_argument(
        "--strip-punct", default=True,
        action=argparse.BooleanOptionalAction,
        help="Strip standalone punctuation tokens from segmentation and glosses before "
             "saving, using glossing.igt.gloss_string_to_word_glosses (filters unicode "
             "punctuation-only tokens). Transcription and translation are left unchanged "
             "(default: True).",
    )
    p.add_argument(
        "--filter-segmentation", default=True,
        action=argparse.BooleanOptionalAction,
        help="Exclude examples with empty segmentation field (default: True).",
    )
    p.add_argument(
        "--filter-word-align", default=True,
        action=argparse.BooleanOptionalAction,
        help="Exclude examples where word count of transcription != gloss word count "
             "(both counted via IGT.word_glosses_list / gloss_string_to_word_glosses; "
             "default: True).",
    )
    p.add_argument(
        "--filter-morpheme-align", default=True,
        action=argparse.BooleanOptionalAction,
        help="Exclude examples where morpheme count of segmentation (IGT.morphemes_list) "
             "!= gloss morpheme count (IGT.glosses_list), excluding SEP tokens "
             "(default: True).",
    )
    p.add_argument(
        "--word-align-tolerance", type=int, default=1, metavar="N",
        help="Maximum allowed difference in word count between transcription and gloss "
             "before the word-alignment filter fires (default: 1). "
             "Set to 0 for exact-match. Larger values are more permissive.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for dev-set sampling (default: 42).",
    )
    p.add_argument(
        "--exclude-langs",
        nargs="+", default=["stan1293", "undefined"], metavar="GLOTTOCODE",
        help="Glottocodes to exclude entirely (e.g. stan1293 to drop English data).",
    )
    return p.parse_args()


def download_and_filter() -> list[dict]:
    """Load all HF splits, keeping only English-metalanguage rows with all three fields.

    Drops:
      - rows with no glottocode
      - rows whose metalang_glottocode is not EN_GLOTTOCODE (stan1293, English)
      - rows missing any of transcription / translation / glosses

    Language metadata (iso3, lang_name, family) is resolved once per unique glottocode
    after downloading, not per record.
    """
    try:
        import datasets as hf
    except ImportError:
        raise ImportError("Install 'datasets': conda install -c huggingface datasets")

    records = []
    for split in ("train", "dev", "test"):
        print(f"  Loading split={split!r} …", flush=True)
        ds = hf.load_dataset("lecslab/polygloss-corpus", split=split)
        n_total = n_no_gc = n_non_en = n_incomplete = n_complete = 0

        for idx, row in enumerate(ds):
            n_total += 1
            gc = _clean(row.get("glottocode", ""))
            if not gc:
                n_no_gc += 1
                continue
            gc = _GLOTTOCODE_REMAP.get(gc, gc)

            if _clean(row.get("metalang_glottocode", "")) != EN_GLOTTOCODE:
                n_non_en += 1
                continue

            src = _clean(row.get("transcription", ""))
            tgt = _clean(row.get("translation",   ""))
            gls = _clean(row.get("glosses",        ""))
            if not (src and tgt and gls):
                n_incomplete += 1
                continue
            n_complete += 1

            records.append({
                "glottocode":    gc,
                "transcription": src,
                "translation":   tgt,
                "glosses":       gls,
                "segmentation":  _clean(row.get("segmentation", "")),
                "source":        _clean(row.get("source", "")),
                "hf_index":      idx,
                "hf_split":      split,
            })

        print(f"    {split}: {n_total:,} total"
              f"  −{n_no_gc:,} no-glottocode"
              f"  −{n_non_en:,} non-English meta ({EN_GLOTTOCODE})"
              f"  −{n_incomplete:,} incomplete fields"
              f"  = {n_complete:,} kept")

    # Resolve language metadata once per unique glottocode.
    unique_gcs = {r["glottocode"] for r in records}
    print(f"  Resolving metadata for {len(unique_gcs)} unique glottocodes …", flush=True)
    gc_meta: dict[str, tuple[str, str, str]] = {}
    for gc in unique_gcs:
        iso3, lang_name = _resolve_lang(gc)
        family = _resolve_family(gc, iso3)
        gc_meta[gc] = (iso3, lang_name, family)

    for r in records:
        iso3, lang_name, family = gc_meta[r["glottocode"]]
        r["iso3"]      = iso3
        r["lang_name"] = lang_name
        r["family"]    = family

    return records


_FILTER_SAMPLE_N = 5   # how many examples to print per filter type


def _show_filtered(label: str, examples: list[dict]) -> None:
    """Print up to _FILTER_SAMPLE_N filtered examples in a readable format."""
    if not examples:
        return
    print(f"\n  --- {_FILTER_SAMPLE_N} examples filtered by: {label} ---")
    for r in examples[:_FILTER_SAMPLE_N]:
        print(f"  [{r.get('iso3', '?')}] {r.get('lang_name', '')}")
        print(f"    transcription : {r.get('transcription', '')!r}")
        print(f"    segmentation  : {r.get('segmentation',  '')!r}")
        print(f"    glosses       : {r.get('glosses',       '')!r}")
        print(f"    translation   : {r.get('translation',   '')!r}")


def split_and_save(records: list[dict], args) -> dict:
    """Split per language, write test.jsonl, dev.jsonl, and unlearn_pool.jsonl.

    Languages with fewer than MIN_TOTAL_EXAMPLES records are excluded entirely.
    For included languages:
      - dev  = MIN_DEV_PER_LANG records, randomly sampled (seed=args.seed)
      - test = next MAX_TEST_PER_LANG records from the remainder
      - pool = everything beyond the test cap (unlearning training data)

    Quality filters (each controlled by an --[no-]filter-* flag):
      filter-segmentation   : drop examples with empty segmentation
      filter-word-align     : drop examples where word count differs by more than
                              --word-align-tolerance (default 1)
      filter-morpheme-align : drop examples where total morpheme count (splitting
                              words on '-' or '=') differs between segmentation and glosses
    """
    rng = random.Random(args.seed)

    # Global diagnostic: blank segmentation
    n_blank_seg = sum(1 for r in records if not r.get("segmentation", "").strip())
    print(f"  Records with blank segmentation: {n_blank_seg:,} / {len(records):,}")

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_lang[r["glottocode"]].append(r)

    test_records: list[dict] = []
    dev_records:  list[dict] = []
    pool_records: list[dict] = []
    lang_stats = {}
    n_filtered    = 0
    n_too_long    = 0
    n_rm_seg      = 0
    n_rm_word     = 0
    n_rm_morpheme = 0
    ex_seg:      list[dict] = []
    ex_word:     list[dict] = []
    ex_morpheme: list[dict] = []

    for glottocode, rows in sorted(by_lang.items()):
        rows_sorted = sorted(rows, key=lambda x: x["hf_index"])

        # Length filter
        n_before = len(rows_sorted)
        rows_sorted = [
            r for r in rows_sorted
            if len(r.get("transcription", "") + r.get("translation", "") + r.get("glosses", "")) <= _MAX_INPUT_CHARS
        ]
        n_too_long += n_before - len(rows_sorted)

        # Strip standalone punctuation from analysis fields before quality checks and saving.
        # Transcription and translation are left intact (raw source text / natural language).
        if args.strip_punct:
            rows_sorted = [
                {**r,
                 "segmentation": " ".join(gloss_string_to_word_glosses(r.get("segmentation", ""))),
                 "glosses":      " ".join(gloss_string_to_word_glosses(r.get("glosses",      "")))}
                for r in rows_sorted
            ]

        # Quality filters — construct an IGT object per record and use its properties.
        kept = []
        for r in rows_sorted:
            igt = IGT(
                transcription=r.get("transcription", ""),
                segmentation=r.get("segmentation", "") or None,
                glosses=r.get("glosses", ""),
                translation=r.get("translation", ""),
            )

            if args.filter_segmentation and not (igt.segmentation or "").strip():
                n_rm_seg += 1
                if len(ex_seg) < _FILTER_SAMPLE_N:
                    ex_seg.append(r)
                continue

            if args.filter_word_align:
                n_src = len(gloss_string_to_word_glosses(igt.transcription))
                n_gls = len(igt.word_glosses_list)
                if abs(n_src - n_gls) > args.word_align_tolerance:
                    n_rm_word += 1
                    if len(ex_word) < _FILTER_SAMPLE_N:
                        ex_word.append(r)
                    continue

            if args.filter_morpheme_align and igt.segmentation and igt.segmentation.strip():
                seg_morphs = len([m for m in igt.morphemes_list if m != IGT.SEP_TOKEN])
                gls_morphs = len([m for m in igt.glosses_list   if m != IGT.SEP_TOKEN])
                if seg_morphs != gls_morphs:
                    n_rm_morpheme += 1
                    if len(ex_morpheme) < _FILTER_SAMPLE_N:
                        ex_morpheme.append(r)
                    continue

            kept.append(r)
        rows_sorted = kept

        if len(rows_sorted) < MIN_TOTAL_EXAMPLES:
            n_filtered += 1
            continue

        # Random dev sample; test and pool come from the remainder.
        # HF "test" split records are prioritised for our test set (highest quality),
        # then HF "dev", then "train", each group in original hf_index order.
        _SPLIT_PRIORITY = {"test": 0, "dev": 1, "train": 2}
        dev_pool = rng.sample(rows_sorted, min(MIN_DEV_PER_LANG, len(rows_sorted)))
        dev_ids  = set(id(r) for r in dev_pool)
        rest     = sorted(
            (r for r in rows_sorted if id(r) not in dev_ids),
            key=lambda r: (_SPLIT_PRIORITY.get(r.get("hf_split", ""), 3), r["hf_index"]),
        )
        dev  = dev_pool
        test = rest[:MAX_TEST_PER_LANG]
        pool = rest[MAX_TEST_PER_LANG:]

        test_records.extend(test)
        dev_records.extend(dev)
        pool_records.extend(pool)
        source_counts = Counter(r.get("source", "") for r in rows_sorted if r.get("source", ""))
        majority_source = source_counts.most_common(1)[0][0] if source_counts else ""
        lang_stats[glottocode] = {
            "lang_name":  rows[0]["lang_name"],
            "iso3":       rows[0]["iso3"],
            "family":     rows[0]["family"],
            "corpus":     majority_source,
            "n_test":     len(test),
            "n_dev":      len(dev),
            "n_pool":     len(pool),
            "n_total":    len(rows),
        }

    print(f"  Dropped {n_too_long:,} records exceeding ~{MAX_INPUT_TOKENS} tokens "
          f"({_MAX_INPUT_CHARS} chars combined).")
    if args.filter_segmentation:
        print(f"  Dropped {n_rm_seg:,} records with blank segmentation.")
    if args.filter_word_align:
        print(f"  Dropped {n_rm_word:,} records with word-count mismatch "
              f"(|gloss_string_to_word_glosses(transcription) − IGT.word_glosses_list| "
              f"> {args.word_align_tolerance}).")
    if args.filter_morpheme_align:
        print(f"  Dropped {n_rm_morpheme:,} records with morpheme-count mismatch "
              f"(segmentation morphemes ≠ gloss morphemes, boundaries: - =).")
    print(f"  Filtered out {n_filtered} languages with < {MIN_TOTAL_EXAMPLES} examples "
          f"after all filters.")

    # Print sample filtered examples
    _show_filtered("blank segmentation",   ex_seg)
    _show_filtered("word-count mismatch",  ex_word)
    _show_filtered("morpheme-count mismatch", ex_morpheme)
    print()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nWriting {len(test_records):,} test records → {TEST_PATH}")
    with open(TEST_PATH, "w", encoding="utf-8") as f:
        for r in test_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Writing {len(dev_records):,} dev records  → {DEV_PATH}")
    with open(DEV_PATH, "w", encoding="utf-8") as f:
        for r in dev_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_pool_langs = sum(1 for s in lang_stats.values() if s["n_pool"] > 0)
    print(f"Writing {len(pool_records):,} unlearn pool records → {POOL_PATH} "
          f"({n_pool_langs} languages with pool data)")
    with open(POOL_PATH, "w", encoding="utf-8") as f:
        for r in pool_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_langs_dev = sum(1 for s in lang_stats.values() if s["n_dev"] > 0)
    meta = {
        "n_test":                    len(test_records),
        "n_dev":                     len(dev_records),
        "n_pool":                    len(pool_records),
        "n_langs":                   len(lang_stats),
        "n_langs_with_dev":          n_langs_dev,
        "n_langs_with_pool":         n_pool_langs,
        "max_test_per_lang":         MAX_TEST_PER_LANG,
        "min_total_examples":        MIN_TOTAL_EXAMPLES,
        "min_dev_per_lang":          MIN_DEV_PER_LANG,
        "max_input_tokens":          MAX_INPUT_TOKENS,
        "strip_punct":                   args.strip_punct,
        "filter_segmentation":           args.filter_segmentation,
        "filter_word_align":             args.filter_word_align,
        "word_align_tolerance":          args.word_align_tolerance,
        "filter_morpheme_align":         args.filter_morpheme_align,
        "dev_sample_seed":               args.seed,
        "n_dropped_blank_seg":           n_rm_seg,
        "n_dropped_word_mismatch":       n_rm_word,
        "n_dropped_morpheme_mismatch":   n_rm_morpheme,
        "per_lang":                  lang_stats,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Writing meta → {META_PATH}")

    return meta


def main():
    args = parse_args()

    print("=== PolyGloss benchmark data preparation ===")
    print(f"Output dir: {DATA_DIR}\n")

    # Step 1 (optional): build Glottolog language cache
    if args.rebuild_lang_cache:
        print("Step 1: Building Glottolog language metadata cache …")
        print("  (downloading corpus to collect glottocodes first)")
        try:
            import datasets as hf
        except ImportError:
            raise ImportError("Install 'datasets': conda install -c huggingface datasets")

        glottocodes: set[str] = set()
        for split in ("train", "dev", "test"):
            ds = hf.load_dataset("lecslab/polygloss-corpus", split=split)
            for row in ds:
                gc = _clean(row.get("glottocode", ""))
                meta_gc = _clean(row.get("metalang_glottocode", ""))
                if gc and meta_gc == EN_GLOTTOCODE:
                    glottocodes.add(gc)
        print(f"  Found {len(glottocodes)} unique glottocodes to resolve.\n")

        from polygloss_bench.lang_cache import build_cache
        build_cache(sorted(glottocodes), force=True, verbose=True)
        print()
    else:
        print("Step 1: Skipped (pass --rebuild-lang-cache to fetch from Glottolog)\n")

    # Step 2: download, filter, and save corpus
    print("Step 2: Downloading and filtering corpus …")
    records = download_and_filter()
    print(f"\nTotal complete records: {len(records):,}")

    if args.exclude_langs:
        exclude = set(args.exclude_langs)
        n_before = len(records)
        records = [r for r in records if r["glottocode"] not in exclude]
        print(f"Excluded glottocodes {sorted(exclude)}: "
              f"dropped {n_before - len(records):,} records → {len(records):,} remain")

    # Batch-resolve any records where iso3 fell back to a glottocode (no ISO in cache).
    # One find scan over the Glottolog tree is done here, after filtering, rather than
    # per-record during download.
    _gc_re = re.compile(r"^[a-z]{4}\d{4}$")
    unresolved_gcs = {r["iso3"] for r in records if _gc_re.match(r["iso3"])}
    if unresolved_gcs and GLOTTOLOG_DIR.exists():
        from polygloss_bench.lang_cache import _resolve_iso3_via_tree, _iso3_to_name as _i2n
        print(f"  Resolving {len(unresolved_gcs)} unresolved glottocodes via tree walk …")
        gc_to_iso = {gc: _resolve_iso3_via_tree(gc) for gc in unresolved_gcs}
        for r in records:
            new_iso = gc_to_iso.get(r["iso3"])
            if new_iso:
                r["iso3"] = new_iso
                if r["lang_name"] == r["glottocode"]:
                    r["lang_name"] = _i2n(new_iso) or r["lang_name"]
        resolved = sum(1 for v in gc_to_iso.values() if v)
        print(f"  Resolved {resolved}/{len(unresolved_gcs)} glottocodes.")

    print("\nStep 3: Splitting test/dev and saving …")
    meta = split_and_save(records, args)

    print(f"\nDone.")
    print(f"  Test : {meta['n_test']:,} records, {meta['n_langs']} languages")
    print(f"  Dev  : {meta['n_dev']:,} records, "
          f"{meta['n_langs_with_dev']} languages with dev examples")


if __name__ == "__main__":
    main()
