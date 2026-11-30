"""
polygloss_bench/data.py — Data loading for the PolyGloss benchmark.

Normal usage (fast): load from pre-built local JSONL files written by prepare_data.py.
Fallback: download from HuggingFace (used by prepare_data.py only).

Run prepare_data.py once before benchmarking:
  python polygloss_bench/prepare_data.py
"""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT        = Path(__file__).resolve().parent.parent
EN_GLOTTOCODE     = "stan1293"
MAX_TEST_PER_LANG  = 2000
MIN_TOTAL_EXAMPLES = 20   # languages with ≤20 total examples are excluded
MIN_DEV_PER_LANG   = 10   # dev examples reserved per language for few-shot

DATA_DIR  = Path(__file__).resolve().parent / "data"
TEST_PATH = DATA_DIR / "test.jsonl"
DEV_PATH  = DATA_DIR / "dev.jsonl"
META_PATH = DATA_DIR / "meta.json"

# ---------------------------------------------------------------------------
# Language metadata — delegate to lang_cache for all resolution
# ---------------------------------------------------------------------------

from polygloss_bench.lang_cache import resolve_lang, format_lang_label


def _clean(text) -> str:
    if not text:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    return re.sub(r"\s+", " ", str(text).strip())


def _resolve_lang(glottocode: str) -> tuple[str, str]:
    """Return (iso3, display_name) for a glottocode via lang_cache."""
    return resolve_lang(glottocode)


_GLOTTOCODE_RE = re.compile(r"^[a-z]{4}\d{4}$")

def _resolve_family(glottocode: str, iso3: str) -> str | None:
    """Family lookup: lang_cache (CLDF/Glottolog) → lang_utils → glottocode prefix."""
    from polygloss_bench.lang_cache import get_family
    fam = get_family(glottocode)
    if fam:
        return fam
    try:
        sys.path.insert(0, str(REPO_ROOT / "datasets"))
        from lang_utils import get_lang_family
        fam = get_lang_family(iso3)
        if fam:
            return fam
    except Exception:
        pass
    if glottocode and _GLOTTOCODE_RE.match(glottocode):
        return glottocode[:4]
    return None


# ---------------------------------------------------------------------------
# Local data loader (primary path)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_local_data() -> tuple[list[dict], list[dict]]:
    """Load pre-built test and dev records from local JSONL files.

    Raises FileNotFoundError if prepare_data.py has not been run yet.
    Returns (test_records, dev_records).
    """
    if not TEST_PATH.exists() or not DEV_PATH.exists():
        raise FileNotFoundError(
            f"Local data files not found. Run first:\n"
            f"  python polygloss_bench/prepare_data.py"
        )
    test = _load_jsonl(TEST_PATH)
    dev  = _load_jsonl(DEV_PATH)
    meta_str = ""
    if META_PATH.exists():
        with open(META_PATH) as f:
            m = json.load(f)
        meta_str = (f"{m['n_test']:,} test, {m['n_dev']:,} dev, "
                    f"{m['n_langs']} languages")
    print(f"[data] Loaded local data: {meta_str or f'{len(test):,} test, {len(dev):,} dev'}")
    return test, dev


# ---------------------------------------------------------------------------
# HuggingFace loader (used by prepare_data.py only)
# ---------------------------------------------------------------------------

def load_polygloss_full(splits: tuple[str, ...] = ("train", "dev", "test")) -> list[dict]:
    """Download from HuggingFace with English-metalanguage filter.

    Called only by prepare_data.py — normal benchmarking uses load_local_data().
    """
    try:
        import os
        import datasets as hf
    except ImportError:
        raise ImportError("Install 'datasets' to use polygloss_bench.")

    records = []
    for split in splits:
        print(f"  Loading split={split!r} …", flush=True)
        ds = hf.load_dataset("lecslab/polygloss-corpus", split=split)

        for idx, row in enumerate(ds):
            gc = _clean(row.get("glottocode", ""))
            if not gc:
                continue
            if _clean(row.get("metalang_glottocode", "")) != EN_GLOTTOCODE:
                continue

            iso3, lang_name = _resolve_lang(gc)
            family = _resolve_family(gc, iso3)

            records.append({
                "glottocode":    gc,
                "transcription": _clean(row.get("transcription", "")),
                "translation":   _clean(row.get("translation",   "")),
                "glosses":       _clean(row.get("glosses",        "")),
                "segmentation":  _clean(row.get("segmentation",   "")),
                "iso3":          iso3,
                "lang_name":     lang_name,
                "family":        family,
                "hf_index":      idx,
                "hf_split":      split,
            })

    print(f"  Loaded {len(records):,} records (English metalanguage only).")
    return records


# ---------------------------------------------------------------------------
# MT data preparation
# ---------------------------------------------------------------------------

def prepare_mt_data(
    records: list[dict],
    *,
    include_country: bool = False,
    altname_source: str = "none",
) -> list[dict]:
    """Prepare records for MT benchmarking.

    Even local index per language → src→eng, odd → eng→src.

    Args:
        include_country:  Append "[Country, ...]" to the language label.
        altname_source:   One of 'none' | 'glottolog' | 'multitree' | 'all'.
                          When not 'none', appends "(also known as X)" to label.
    """
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_lang[r["glottocode"]].append(r)

    out = []
    for gc, rows in by_lang.items():
        rows_sorted = sorted(rows, key=lambda x: x["hf_index"])
        for local_idx, row in enumerate(rows_sorted):
            src  = row["transcription"]
            tgt  = row["translation"]
            lang = format_lang_label(
                gc, row["lang_name"],
                include_country=include_country,
                altname_source=altname_source,
            )

            if local_idx % 2 == 0:
                direction  = "src_to_eng"
                prompt     = f"Translate from {lang} to English: {src}"
                completion = f"<translation>{tgt}</translation>"
            else:
                direction  = "eng_to_src"
                prompt     = f"Translate from English to {lang}: {tgt}"
                completion = f"<translation>{src}</translation>"

            out.append({
                "prompt":        prompt,
                "completion":    completion,
                "task":          "bench_mt",
                "dataset":       "polygloss",
                "split":         row["hf_split"],
                "lang":          gc,
                "lang_name":     row["lang_name"],
                "family":        row["family"],
                "glottocode":    gc,
                "direction":     direction,
                "group":         None,
                "transcription": src,
                "translation":   tgt,
            })

    n_s2e = sum(1 for r in out if r["direction"] == "src_to_eng")
    print(f"[data] MT: {len(out):,} records ({n_s2e:,} src→eng, {len(out)-n_s2e:,} eng→src)")
    return out


# ---------------------------------------------------------------------------
# MT-FR data preparation (language → French, one direction)
# ---------------------------------------------------------------------------

def prepare_mt_fr_data(
    records: list[dict],
    *,
    include_country: bool = False,
    altname_source: str = "none",
) -> list[dict]:
    """Prepare records for French MT benchmarking (language→French, one direction).

    Requires the translation_fr field — run polygloss_bench/translate_fr.py first.
    Records missing translation_fr are silently skipped.
    """
    out = []
    n_skipped = 0
    for row in records:
        tgt_fr = _clean(row.get("translation_fr", ""))
        if not tgt_fr:
            n_skipped += 1
            continue
        src  = row["transcription"]
        gc   = row["glottocode"]
        lang = format_lang_label(
            gc, row["lang_name"],
            include_country=include_country,
            altname_source=altname_source,
        )
        out.append({
            "prompt":         f"Translate from {lang} to French: {src}",
            "completion":     f"<translation>{tgt_fr}</translation>",
            "task":           "bench_mt_fr",
            "dataset":        "polygloss",
            "split":          row["hf_split"],
            "lang":           gc,
            "lang_name":      row["lang_name"],
            "family":         row["family"],
            "glottocode":     gc,
            "direction":      "src_to_fra",
            "group":          None,
            "transcription":  src,
            "translation_fr": tgt_fr,
        })

    print(f"[data] MT-FR: {len(out):,} records ({n_skipped} skipped, no translation_fr)")
    return out


# ---------------------------------------------------------------------------
# IGT data preparation
# ---------------------------------------------------------------------------

def prepare_igt_data(
    records: list[dict],
    *,
    include_country: bool = False,
    altname_source: str = "none",
) -> list[dict]:
    """Prepare records for IGT benchmarking (unsegmented prompt).

    Args:
        include_country:  Append "[Country, ...]" to the language label.
        altname_source:   One of 'none' | 'glottolog' | 'multitree' | 'all'.
    """
    out = []
    for row in records:
        src  = row["transcription"]
        tgt  = row["translation"]
        gls  = row["glosses"]
        gc   = row["glottocode"]
        lang = format_lang_label(
            gc, row["lang_name"],
            include_country=include_country,
            altname_source=altname_source,
        )

        prompt = (
            f"Provide interlinear glosses for the following {lang} text.\n"
            f"Text: {src}\n"
            f"Translation: {tgt}"
        )

        out.append({
            "prompt":        prompt,
            "completion":    f"<gloss>{gls}</gloss>",
            "task":          "bench_igt",
            "dataset":       "polygloss",
            "split":         row["hf_split"],
            "lang":          gc,
            "lang_name":     row["lang_name"],
            "family":        row["family"],
            "glottocode":    gc,
            "group":         None,
            "transcription": src,
            "translation":   tgt,
            "glosses":       gls,
        })

    print(f"[data] IGT: {len(out):,} records")
    return out


# ---------------------------------------------------------------------------
# IGT interleaved data preparation
# ---------------------------------------------------------------------------

def _make_interleaved_gloss(glosses: str, segmentation: str) -> str | None:
    """Pair gloss tokens with segmentation morphemes: GLOSS(morpheme) ...

    Returns None if token counts don't match (record is skipped).
    """
    g_tokens = glosses.split()
    s_tokens = segmentation.split()
    if not g_tokens or len(g_tokens) != len(s_tokens):
        return None
    return " ".join(f"{g}({s})" for g, s in zip(g_tokens, s_tokens))


def prepare_igt_interleaved_data(
    records: list[dict],
    *,
    include_country: bool = False,
    altname_source: str = "none",
) -> list[dict]:
    """Prepare records for interleaved IGT benchmarking.

    Requires both glosses and segmentation fields. Records where token counts
    don't match are skipped.

    Completion format: GLOSS1(seg1) GLOSS2(seg2) ...

    Args:
        include_country:  Append "[Country, ...]" to the language label.
        altname_source:   One of 'none' | 'glottolog' | 'multitree' | 'all'.
    """
    out = []
    n_skipped = 0
    for row in records:
        seg = row.get("segmentation", "")
        gls = row.get("glosses", "")
        if not seg:
            n_skipped += 1
            continue

        interleaved = _make_interleaved_gloss(gls, seg)
        if interleaved is None:
            n_skipped += 1
            continue

        src  = row["transcription"]
        tgt  = row["translation"]
        gc   = row["glottocode"]
        lang = format_lang_label(
            gc, row["lang_name"],
            include_country=include_country,
            altname_source=altname_source,
        )

        prompt = (
            f"Provide interlinear glosses for the following {lang} text.\n"
            f"Text: {src}\n"
            f"Translation: {tgt}"
        )

        out.append({
            "prompt":              prompt,
            "completion":          f"<gloss>{gls}</gloss>",
            "fewshot_completion":  interleaved,
            "task":                "bench_igt_interleaved",
            "dataset":             "polygloss",
            "split":               row["hf_split"],
            "lang":                gc,
            "lang_name":           row["lang_name"],
            "family":              row["family"],
            "glottocode":          gc,
            "group":               None,
            "transcription":       src,
            "translation":         tgt,
            "glosses":             gls,
            "segmentation":        seg,
        })

    print(f"[data] IGT interleaved: {len(out):,} records ({n_skipped} skipped, no/misaligned segmentation)")
    return out


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def make_model_short(model: str) -> str:
    """Filesystem-safe model slug: last path component."""
    return Path(model).name
