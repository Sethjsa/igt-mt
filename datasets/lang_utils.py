"""
Language code mappings across datasets.
Source: lang_data.jsonl

Dataset-specific key formats:
  - Polygloss:  glottocode (e.g. "stan1295")
  - BouQuet:    iso639_3 + "-" + iso15924  (e.g. "deu-Latn")
                NOTE: some entries have iso_15924=null in source — flagged below
  - MultiBlimp: iso639_3 (e.g. "deu")
  - LingOly:    iso639_3 (e.g. "deu") — uses macrolanguage codes in some cases
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Language:
    name: str
    iso639_3: str
    glottocode: str
    iso15924: Optional[str]      # script code; None if not in source data
    group: str                   # A, B, or C
    family: Optional[str] = None # language family for seen/related/unseen analysis

    @property
    def bouquet_key(self) -> Optional[str]:
        """iso639_3_iso15924, e.g. 'deu_Latn'. None if script unknown."""
        if self.iso15924:
            return f"{self.iso639_3}_{self.iso15924}"
        return None

    @property
    def polygloss_key(self) -> str:
        return self.glottocode

    @property
    def multiblimp_key(self) -> str:
        return self.iso639_3

    @property
    def lingoly_key(self) -> str:
        return self.iso639_3


# ---------------------------------------------------------------------------
# LANGUAGE TABLE — derived from lang_data.jsonl
# Code aliases (uzb/uzn, lav/lvs, als/sqi) use the MultiBlimp/LingOly code
# as canonical; aliases handled separately below.
# ---------------------------------------------------------------------------

LANGUAGES = [
    # --- GROUP A (15): train + test (seen). ---
    # Higher-resource (10):
    Language("German",           "deu", "stan1295", "Latn", "A", "Indo-European"),
    Language("Finnish",          "fin", "finn1318", "Latn", "A", "Uralic"),
    Language("Polish",           "pol", "poli1260", "Latn", "A", "Indo-European"),
    Language("Turkish",          "tur", "nucl1301", "Latn", "A", "Turkic"),
    Language("Bulgarian",        "bul", "bulg1262", "Cyrl", "A", "Indo-European"),
    Language("Estonian",         "est", "esto1258", "Latn", "A", "Uralic"),
    Language("Welsh",            "cym", "wels1247", "Latn", "A", "Indo-European"),
    Language("Romanian",         "ron", "roma1327", "Latn", "A", "Indo-European"),
    Language("Russian",          "rus", "russ1263", "Cyrl", "A", "Indo-European"),
    Language("Hungarian",        "hun", "hung1274", "Latn", "A", "Uralic"),
    # Low-resource (5):
    Language("Swahili",          "swa", "swah1253", "Latn", "A", "Niger-Congo"),
    Language("Hausa",            "hau", "haus1257", "Latn", "A", "Afro-Asiatic"),
    Language("Amharic",          "amh", "amha1245", "Ethi", "A", "Afro-Asiatic"),
    Language("Indonesian",       "ind", "indo1316", "Latn", "A", "Austronesian"),
    Language("Tamil",            "tam", "tami1289", "Taml", "A", "Dravidian"),

    # --- GROUP B (15): train only. ---
    # Higher-resource (10):
    Language("Czech",            "ces", "czec1258", "Latn", "B", "Indo-European"),
    Language("Hebrew",           "heb", "hebr1245", "Hebr", "B", "Afro-Asiatic"),
    Language("Modern Greek",     "ell", "mode1248", "Grek", "B", "Indo-European"),
    Language("Portuguese",       "por", "port1283", "Latn", "B", "Indo-European"),
    Language("Northern Sami",    "sme", "nort2671",  "Latn",  "B", "Uralic"),
    Language("Uzbek",            "uzb", "uzbe1247", "Latn", "B", "Turkic"),  # MT data under uzn
    Language("Latvian",          "lav", "latv1249", "Latn", "B", "Indo-European"),  # MT data under lvs
    Language("Northern Kurdish", "kmr", "nort2641",  "Latn",  "B", "Indo-European"),
    Language("Icelandic",        "isl", "icel1247", "Latn", "B", "Indo-European"),
    Language("Standard Arabic",  "arb", "stan1318", "Arab", "B", "Afro-Asiatic"),
    # Low-resource (5):
    Language("Georgian",         "kat", "nucl1302", "Geor", "B", "Kartvelian"),
    Language("Kinyarwanda",      "kin", "kiny1244", "Latn", "B", "Niger-Congo"),
    Language("Halh Mongolian",   "khk", "halh1238", "Cyrl", "B", "Mongolic"),
    Language("Burmese",          "mya", "nucl1310", "Mymr", "B", "Sino-Tibetan"),
    Language("Zulu",             "zul", "zulu1248", "Latn", "B", "Niger-Congo"),

    # --- GROUP C (8): test only — DO appear in LingOly (year-split) ---
    Language("Spanish",          "spa", "stan1288", "Latn", "C", "Indo-European"),
    Language("French",           "fra", "stan1290", "Latn", "C", "Indo-European"),
    Language("Italian",          "ita", "ital1282", "Latn", "C", "Indo-European"),
    Language("Dutch",            "nld", "dutc1256", "Latn", "C", "Indo-European"),
    Language("Swedish",          "swe", "swed1254", "Latn", "C", "Indo-European"),
    Language("Lithuanian",       "lit", "lith1251", "Latn", "C", "Indo-European"),
    Language("Albanian",         "als", "tosk1239", "Latn", "C", "Indo-European"),  # MultiBlimp uses sqi
    Language("Faroese",          "fao", "faro1244", "Latn", "C", "Indo-European"),  # also in Linguini
]

# ISO 639-3 codes for all 30 training languages (Groups A + B).
TRAIN_ISO: frozenset[str] = frozenset(
    l.iso639_3 for l in LANGUAGES if l.group in ("A", "B")
)


# ---------------------------------------------------------------------------
# BROADER LANGUAGE LOOKUP — for datasets beyond the 27-language core set
# iso639_3 -> (name, family)
# ---------------------------------------------------------------------------

EXTRA_LANG_INFO: dict[str, tuple[str, str]] = {
    # SIGMORPH 2022 Part 1
    "ara": ("Arabic", "Afro-Asiatic"),
    "asm": ("Assamese", "Indo-European"),
    "bra": ("Braj", "Indo-European"),
    "ckt": ("Chukchi", "Chukotko-Kamchatkan"),
    "ang": ("Old English", "Indo-European"),
    "evn": ("Evenki", "Tungusic"),
    "kat": ("Georgian", "Kartvelian"),
    "nds": ("Low German", "Indo-European"),
    "gml": ("Middle Low German", "Indo-European"),
    "goh": ("Old High German", "Indo-European"),
    "got": ("Gothic", "Indo-European"),
    "guj": ("Gujarati", "Indo-European"),
    "hsi": ("Kholosi", "Indo-European"),
    "itl": ("Itelmen", "Chukotko-Kamchatkan"),
    "ket": ("Ket", "Yeneisian"),
    "kor": ("Korean", "Koreanic"),
    "krl": ("Karelian", "Uralic"),
    "lud": ("Ludian", "Uralic"),
    "mag": ("Magahi", "Indo-European"),
    "khk": ("Khalkha Mongolian", "Mongolic"),
    "non": ("Old Norse", "Indo-European"),
    "poma": ("Pomak", "Indo-European"),
    "slk": ("Slovak", "Indo-European"),
    "hsb": ("Upper Sorbian", "Indo-European"),
    "vep": ("Veps", "Uralic"),
    "sjo": ("Xibe", "Tungusic"),
    "hye": ("Armenian", "Indo-European"),
    "kaz": ("Kazakh", "Turkic"),
    "slp": ("Lamahalot", "Austronesian"),
    # MGSM
    "zho": ("Chinese", "Sino-Tibetan"),
    "jpn": ("Japanese", "Japonic"),
    "tha": ("Thai", "Kra-Dai"),
    "swa": ("Swahili", "Niger-Congo"),
    "ben": ("Bengali", "Indo-European"),
    "tel": ("Telugu", "Dravidian"),
    "fra": ("French", "Indo-European"),
    "deu": ("German", "Indo-European"),
    "spa": ("Spanish", "Indo-European"),
    "rus": ("Russian", "Indo-European"),
    # Common extras
    "cmn": ("Mandarin Chinese", "Sino-Tibetan"),
    "vie": ("Vietnamese", "Austroasiatic"),
    "msa": ("Malay", "Austronesian"),
    "hin": ("Hindi", "Indo-European"),
    "urd": ("Urdu", "Indo-European"),
    "fas": ("Persian", "Indo-European"),
    "yor": ("Yoruba", "Niger-Congo"),
    "cat": ("Catalan", "Indo-European"),
    # arb = Standard Arabic (ISO 639-3 for MSA); alias for ara macrolanguage
    "ara": ("Arabic", "Afro-Asiatic"),
}


def get_lang_name(iso639_3: str) -> Optional[str]:
    """Return a human-readable language name for any iso639-3 code."""
    lang = _by_iso.get(iso639_3)
    if lang:
        return lang.name
    info = EXTRA_LANG_INFO.get(iso639_3)
    return info[0] if info else iso639_3  # fall back to the code itself


def get_lang_family(iso639_3: str) -> Optional[str]:
    """Return the language family for any iso639-3 code."""
    lang = _by_iso.get(iso639_3)
    if lang:
        return lang.family
    info = EXTRA_LANG_INFO.get(iso639_3)
    return info[1] if info else None


# ---------------------------------------------------------------------------
# ALIASES — where different datasets use different codes for the same language
# ---------------------------------------------------------------------------

# key = canonical iso639_3 used in LANGUAGES above
# each value dict maps dataset name → code used in that dataset
DATASET_CODE_ALIASES: dict[str, dict[str, str]] = {
    "uzb": {
        "bouquet":    "uzn",          # Northern Uzbek in BouQuet/FLORES+
        "polygloss":  "nort2690",     # Northern Uzbek glottocode in polygloss
    },
    "lav": {
        "bouquet":    "lvs",          # Standard Latvian in BouQuet/FLORES+
        "polygloss":  "stan1325",     # Standard Latvian glottocode
    },
    "als": {
        "multiblimp": "sqi",          # Albanian macrolanguage code in MultiBlimp
        "lingoly":    "sqi",          # same in LingOly
    },
    "arb": {
        "bouquet":    "arb",          # Standard Arabic (no BouQuet entry; kept as-is)
        "polygloss":  "stan1318",     # Standard Arabic glottocode in Polygloss
    },
    "swa": {
        "polygloss":  "swah1253",
    },
    "khk": {
        "polygloss":  "halh1238",
    },
    "mya": {
        "polygloss":  "nucl1310",
    },
}


# ---------------------------------------------------------------------------
# LOOKUP HELPERS
# ---------------------------------------------------------------------------

# Build indices
_by_iso     = {l.iso639_3:   l for l in LANGUAGES}
_by_glotto  = {l.glottocode: l for l in LANGUAGES}
_by_name    = {l.name.lower(): l for l in LANGUAGES}


def from_glottocode(glottocode: str) -> Optional[Language]:
    return _by_glotto.get(glottocode)

def from_iso639_3(iso: str) -> Optional[Language]:
    return _by_iso.get(iso)

def from_name(name: str) -> Optional[Language]:
    return _by_name.get(name.lower())


def get_dataset_key(iso639_3: str, dataset: str) -> Optional[str]:
    """
    Return the correct code for a given language and dataset,
    resolving aliases where needed.

    dataset: one of "bouquet", "multiblimp", "lingoly", "polygloss"
    """
    lang = _by_iso.get(iso639_3)
    if lang is None:
        return None

    aliases = DATASET_CODE_ALIASES.get(iso639_3, {})

    if dataset == "bouquet":
        # Use alias iso if present, then combine with script
        iso = aliases.get("bouquet", iso639_3)
        script = lang.iso15924
        if script:
            return f"{iso}_{script}"
        # Fallback: return iso only and warn
        print(f"Warning: no script code for {lang.name} ({iso639_3}), BouQuet key may be incomplete")
        return iso

    elif dataset == "polygloss":
        return aliases.get("polygloss", lang.glottocode)

    elif dataset == "multiblimp":
        return aliases.get("multiblimp", iso639_3)

    elif dataset == "lingoly":
        return aliases.get("lingoly", iso639_3)

    else:
        raise ValueError(f"Unknown dataset: {dataset!r}. "
                         f"Choose from: bouquet, polygloss, multiblimp, lingoly")


def get_all_keys(iso639_3: str) -> dict[str, Optional[str]]:
    """Return all dataset keys for a language at once."""
    return {ds: get_dataset_key(iso639_3, ds)
            for ds in ("bouquet", "polygloss", "multiblimp", "lingoly")}


def get_group(group: str) -> list[Language]:
    """Return all languages in a given group ('A', 'B', or 'C').
    Group D is managed externally in polygloss_conditions.py."""
    return [l for l in LANGUAGES if l.group == group.upper()]


# ---------------------------------------------------------------------------
# QUICK SANITY CHECK
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== All keys by group ===\n")
    for grp in ("A", "B", "C"):
        print(f"-- Group {grp} --")
        for lang in get_group(grp):
            keys = get_all_keys(lang.iso639_3)
            print(f"  {lang.name:<20} "
                  f"bouquet={keys['bouquet']:<12} "
                  f"polygloss={keys['polygloss']:<12} "
                  f"multiblimp={keys['multiblimp']:<6} "
                  f"lingoly={keys['lingoly']}")
        print()

    print("=== Lookup examples ===")
    print(from_glottocode("finn1318"))
    print(from_iso639_3("uzb"))
    print(get_dataset_key("uzb", "bouquet"))   # → uzn_Latn
    print(get_dataset_key("als", "multiblimp")) # → sqi
    print(get_dataset_key("lav", "polygloss")) # → stan1325