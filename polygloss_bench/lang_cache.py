"""
polygloss_bench/lang_cache.py — Language metadata cache for the PolyGloss benchmark.

Resolves glottocode → {iso3, name, type, family, countries, country_codes, alt_names}
by reading the local Glottolog tree (fast, only the needed INI files).
Falls back to glottolog.org for the handful of glottocodes not present locally.

Cache file: polygloss_bench/data/lang_meta.json
Rebuild:    python polygloss_bench/prepare_data.py --rebuild-lang-cache
"""

import csv
import json
import math
from pathlib import Path

REPO_ROOT           = Path(__file__).resolve().parent.parent
GC2ISO_PATH         = REPO_ROOT / "datasets" / "glottocode2iso.csv"
GLOTTOLOG_DIR       = REPO_ROOT / "glottolog"
CLDF_DIR            = REPO_ROOT / "glottolog-cldf"
CLDF_LANGUAGES_PATH = CLDF_DIR / "cldf" / "languages.csv"
DATA_DIR            = Path(__file__).resolve().parent / "data"
CACHE_PATH          = DATA_DIR / "lang_meta.json"


# ---------------------------------------------------------------------------
# Offline ISO fallback (glottocode2iso.csv)
# ---------------------------------------------------------------------------

_GC2ISO: dict[str, str] | None = None


def _get_gc2iso() -> dict[str, str]:
    global _GC2ISO
    if _GC2ISO is None:
        _GC2ISO = {}
        if GC2ISO_PATH.exists():
            with open(GC2ISO_PATH, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    gc  = row.get("glottocode", "").strip()
                    iso = row.get("isocode", "").strip()
                    if gc and iso:
                        _GC2ISO[gc] = iso
    return _GC2ISO


def _iso3_to_name(iso3: str) -> str | None:
    """Look up display name via langcodes; None if unrecognised."""
    try:
        import langcodes
        name = langcodes.Language.get(iso3).display_name()
        if name and "Unknown" not in name:
            return name
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Web fallback — for glottocodes missing from the local tree
# ---------------------------------------------------------------------------

def _fetch_glottolog_web(gc: str) -> dict | None:
    """Fetch name/iso/family for a glottocode from glottolog.org (last resort)."""
    try:
        import re
        import urllib.request
        url = f"https://glottolog.org/resource/languoid/id/{gc}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None

    # Name: first <h3> or <title> before " - Glottolog"
    name = None
    m = re.search(r"<h3[^>]*>\s*([^<]+?)\s*</h3>", html)
    if m:
        name = m.group(1).strip()
    if not name:
        m = re.search(r"<title>\s*([^<]+?)\s*(?:-\s*Glottolog)?\s*</title>", html)
        if m:
            name = m.group(1).strip()

    # ISO code: appears as e.g. "ISO 639-3: abc"
    iso = None
    m = re.search(r"ISO 639-3[:\s]+([a-z]{3})", html)
    if m:
        iso = m.group(1)

    # Family: linked from the classification breadcrumb
    family = None
    m = re.search(r'classification.*?<a [^>]+>([^<]+)</a>', html, re.DOTALL)
    if m:
        family = m.group(1).strip()

    if not name:
        return None

    return {"name": name, "iso": iso, "family": family}


# ---------------------------------------------------------------------------
# CLDF index — primary source for ISO codes and family names
# ---------------------------------------------------------------------------

_CLDF_INDEX: dict[str, dict] | None = None


def _load_cldf_index() -> dict[str, dict]:
    """Load glottolog-cldf/cldf/languages.csv into a dict keyed by Glottocode.
    Result is cached in memory."""
    global _CLDF_INDEX
    if _CLDF_INDEX is not None:
        return _CLDF_INDEX
    _CLDF_INDEX = {}
    if not CLDF_LANGUAGES_PATH.exists():
        return _CLDF_INDEX
    with open(CLDF_LANGUAGES_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gc = row.get("Glottocode", "").strip()
            if gc:
                _CLDF_INDEX[gc] = row
    return _CLDF_INDEX


def _cldf_resolve(gc: str) -> dict | None:
    """Resolve a glottocode from the CLDF index.

    Returns a partial cache-entry dict (without alt_names) or None if not found.

    Family resolution:
      - Family_ID present  → look up that row's Name (top-level genetic unit)
      - Level == Family    → languoid IS the family; use its own name
      - Is_Isolate == true → language isolate; treat its own name as family
      - otherwise          → None

    ISO resolution: Closest_ISO369P3code already handles dialect → ancestor
    inheritance, so we prefer it over ISO639P3code.
    """
    cldf = _load_cldf_index()
    row = cldf.get(gc)
    if not row:
        return None

    iso3       = (row.get("Closest_ISO369P3code") or row.get("ISO639P3code") or "").strip() or None
    name       = row.get("Name", "").strip() or None
    level      = row.get("Level", "").strip().title() or None
    countries  = [c.strip() for c in row.get("Countries", "").split(";") if c.strip()]
    is_isolate = row.get("Is_Isolate", "").strip().lower() == "true"

    fam_id = row.get("Family_ID", "").strip()
    if fam_id:
        fam_row = cldf.get(fam_id, {})
        family  = fam_row.get("Name", "").strip() or None
    elif level == "Family":
        family = name          # this languoid IS the top-level family
    elif is_isolate:
        family = name          # isolate — treat as its own family
    else:
        family = None

    return {
        "iso3":          iso3,
        "name":          name,
        "type":          level,
        "family":        family,
        "countries":     countries,
        "country_codes": countries,
        "alt_names":     {},   # supplemented from INI when available
        "source":        "glottolog_cldf",
    }


# ---------------------------------------------------------------------------
# Cache builder — CLDF primary, local Glottolog tree fallback, web last resort
# ---------------------------------------------------------------------------

def _build_glottolog_path_index(gl_dir: Path, needed: set[str], verbose: bool) -> dict[str, Path]:
    """Use `find` to locate md.ini files for only the glottocodes we need.

    In glottolog each languoid lives in a directory named after its glottocode,
    containing a file called md.ini.  The glottocode is the *directory* name,
    not the filename.

    Returns {glottocode → Path to md.ini}.
    """
    import subprocess

    tree_dir = gl_dir / "languoids" / "tree"
    if not tree_dir.exists():
        raise FileNotFoundError(f"Glottolog tree not found: {tree_dir}")

    if verbose:
        print(f"[lang_cache] Scanning {tree_dir} with find …", flush=True)

    result = subprocess.run(
        ["find", str(tree_dir), "-name", "md.ini"],
        capture_output=True, text=True, check=True,
    )

    index: dict[str, Path] = {}
    for line in result.stdout.splitlines():
        p = Path(line)
        gc = p.parent.name   # directory name = glottocode
        if gc in needed:
            index[gc] = p

    return index


def _read_ini_file(path: Path) -> dict:
    """Read a glottolog INI file; return a dict with name, iso, level, countries, alt_names."""
    import configparser
    cp = configparser.ConfigParser()
    cp.read(str(path), encoding="utf-8")

    core = cp["core"] if "core" in cp else {}
    name      = core.get("name", "").strip()
    iso       = core.get("hid", "").strip()    # hid = ISO 639-3 in glottolog INI
    level     = core.get("level", "").strip().title()
    countries = [c.strip() for c in core.get("countries", "").split() if c.strip()]

    alt_names: dict[str, list[str]] = {}
    if "altnames" in cp:
        for key, val in cp["altnames"].items():
            names = [n.strip() for n in val.splitlines() if n.strip()]
            if names:
                alt_names[key] = names

    return {
        "name":          name or None,
        "iso":           iso if (iso and not iso.startswith("NOCODE")) else None,
        "level":         level or None,
        "country_codes": countries,
        "alt_names":     alt_names,
    }


def _find_ancestor_iso(ini_path: Path) -> str | None:
    """For a dialect node, walk up the Glottolog directory tree to find the nearest
    ancestor that carries an ISO 639-3 hid.  Stops at the top-level family node."""
    import configparser as _cp
    parts = ini_path.parts
    try:
        tree_idx = next(i for i, p in enumerate(parts) if p == "tree")
    except StopIteration:
        return None
    tree_path = Path(*parts[: tree_idx + 1])

    current = ini_path.parent.parent   # step up from the dialect directory
    while current != tree_path and (current / "md.ini").exists():
        c = _cp.ConfigParser()
        c.read(str(current / "md.ini"), encoding="utf-8")
        core = c["core"] if "core" in c else {}
        hid = core.get("hid", "").strip()
        if hid and not hid.startswith("NOCODE"):
            return hid
        current = current.parent
    return None


def _find_child_iso(family_dir: Path) -> str | None:
    """For a family node with no hid, return the ISO code of the first
    language-level child (alphabetical order, for determinism)."""
    import configparser as _cp
    import subprocess
    result = subprocess.run(
        ["find", str(family_dir), "-name", "md.ini", "-mindepth", "2", "-maxdepth", "4"],
        capture_output=True, text=True,
    )
    for line in sorted(result.stdout.splitlines()):
        p = Path(line)
        c = _cp.ConfigParser()
        c.read(str(p), encoding="utf-8")
        core = c["core"] if "core" in c else {}
        hid   = core.get("hid",   "").strip()
        level = core.get("level", "").strip().lower()
        if hid and not hid.startswith("NOCODE") and level == "language":
            return hid
    return None


def _family_name_from_path(ini_path: Path, gc: str, name_cache: dict[str, str]) -> str | None:
    """Infer top-level family name from directory position in the tree.

    Path layout: .../languoids/tree/<family_gc>/.../<gc>/md.ini
    The first directory under tree/ is the family glottocode.
    If it equals gc itself, this languoid IS the family — return None.
    """
    parts = ini_path.parts
    try:
        tree_idx = next(i for i, p in enumerate(parts) if p == "tree")
    except StopIteration:
        return None

    family_gc = parts[tree_idx + 1] if tree_idx + 1 < len(parts) else None
    if not family_gc or family_gc == gc:
        return None

    if family_gc in name_cache:
        return name_cache[family_gc]

    # Read the family's own md.ini to get its name
    family_ini_path = Path(*parts[:tree_idx + 2]) / "md.ini"
    if family_ini_path.exists():
        info = _read_ini_file(family_ini_path)
        name_cache[family_gc] = info["name"] or family_gc
    else:
        name_cache[family_gc] = family_gc

    return name_cache[family_gc]


def build_cache(
    glottocodes: list[str],
    *,
    glottolog_dir: Path | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Build or update lang_meta.json from the local Glottolog repository.

    Uses `find` to locate only the ~2000 INI files we need (not all 27k),
    then reads them directly with configparser. Fast even on network filesystems.

    Already-cached glottolog_local entries are skipped unless force=True.

    Args:
        glottocodes:   List of glottocodes to resolve.
        glottolog_dir: Path to local glottolog clone. Defaults to GLOTTOLOG_DIR.
        force:         Re-process entries even if already cached (overwrites
                       old glottolog_web entries with local data).
        verbose:       Print progress.
    """
    gl_dir = Path(glottolog_dir) if glottolog_dir else GLOTTOLOG_DIR
    cldf_available = CLDF_LANGUAGES_PATH.exists()
    tree_available = (gl_dir / "languoids" / "tree").exists()

    if not cldf_available and not tree_available:
        raise FileNotFoundError(
            f"Neither glottolog-cldf/ nor the Glottolog tree was found.\n"
            f"Clone at least one:\n"
            f"  git clone https://github.com/glottolog/glottolog-cldf.git\n"
            f"  git clone https://github.com/glottolog/glottolog  (tree only)"
        )
    if verbose:
        if cldf_available:
            print(f"[lang_cache] Primary source: CLDF ({CLDF_LANGUAGES_PATH})", flush=True)
        if tree_available:
            print(f"[lang_cache] Supplement/fallback: Glottolog tree ({gl_dir})", flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing cache
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)

    def _needs_update(gc: str) -> bool:
        if gc not in cache:
            return True
        src = cache[gc].get("source", "")
        if src == "not_found":
            return True
        if force and src != "glottolog_local":
            return True
        return False

    todo = [gc for gc in glottocodes if _needs_update(gc)]

    if verbose:
        already = len(glottocodes) - len(todo)
        print(f"[lang_cache] {already} already cached, {len(todo)} to resolve")

    if not todo:
        return cache

    # Locate INI files — used to supplement alt_names and as fallback when not in CLDF
    path_index: dict[str, Path] = {}
    if tree_available:
        path_index = _build_glottolog_path_index(gl_dir, set(todo), verbose)
        if verbose:
            print(f"[lang_cache] Found {len(path_index)}/{len(todo)} INI files", flush=True)

    gc2iso = _get_gc2iso()
    family_name_cache: dict[str, str] = {}

    for i, gc in enumerate(todo):
        if verbose and i % 250 == 0:
            print(f"  [{i+1}/{len(todo)}] …", flush=True)

        ini_path = path_index.get(gc)

        # --- Primary: CLDF lookup ---
        cldf_entry = _cldf_resolve(gc)
        if cldf_entry:
            if not cldf_entry["iso3"]:
                cldf_entry["iso3"] = gc2iso.get(gc)
            # Supplement with alt_names from the local INI file when available
            if ini_path:
                cldf_entry["alt_names"] = _read_ini_file(ini_path).get("alt_names", {})
            cache[gc] = cldf_entry

        elif ini_path is not None:
            # --- Fallback: local Glottolog tree INI files ---
            info = _read_ini_file(ini_path)
            iso3 = info["iso"] or gc2iso.get(gc) or None
            if not iso3:
                level = (info["level"] or "").lower()
                if level == "dialect":
                    iso3 = _find_ancestor_iso(ini_path)
                elif level == "family":
                    iso3 = _find_child_iso(ini_path.parent)
            family = _family_name_from_path(ini_path, gc, family_name_cache)
            cache[gc] = {
                "iso3":          iso3,
                "name":          info["name"],
                "type":          info["level"],
                "family":        family,
                "countries":     info["country_codes"],
                "country_codes": info["country_codes"],
                "alt_names":     info["alt_names"],
                "source":        "glottolog_local",
            }

        else:
            # --- Last resort: web scrape ---
            iso3 = gc2iso.get(gc)
            web  = _fetch_glottolog_web(gc)
            if web:
                if verbose:
                    print(f"  NOTE: {gc} not in CLDF or local tree, fetched from web: {web['name']}")
                cache[gc] = {
                    "iso3":          web["iso"] or iso3,
                    "name":          web["name"],
                    "type":          None,
                    "family":        web["family"],
                    "countries":     [],
                    "country_codes": [],
                    "alt_names":     {},
                    "source":        "glottolog_web",
                }
            else:
                if verbose:
                    print(f"  WARNING: {gc} not found in CLDF, local tree, or web")
                cache[gc] = {
                    "iso3":          iso3,
                    "name":          _iso3_to_name(iso3) if iso3 else None,
                    "type":          None,
                    "family":        None,
                    "countries":     [],
                    "country_codes": [],
                    "alt_names":     {},
                    "source":        "not_found",
                }

        if (i + 1) % 250 == 0:
            _save_cache(cache)

    _save_cache(cache)
    if verbose:
        print(f"[lang_cache] Saved {len(cache)} entries → {CACHE_PATH}")
    return cache


def _save_cache(cache: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    tmp.replace(CACHE_PATH)


# ---------------------------------------------------------------------------
# Lazy full-tree path index + on-demand ISO resolution
# ---------------------------------------------------------------------------

_FULL_PATH_INDEX: dict[str, Path] | None = None


def _get_full_path_index() -> dict[str, Path]:
    """Scan the Glottolog tree once and return a full glottocode → md.ini map."""
    global _FULL_PATH_INDEX
    if _FULL_PATH_INDEX is not None:
        return _FULL_PATH_INDEX
    tree_dir = GLOTTOLOG_DIR / "languoids" / "tree"
    if not tree_dir.exists():
        _FULL_PATH_INDEX = {}
        return _FULL_PATH_INDEX
    import subprocess
    result = subprocess.run(
        ["find", str(tree_dir), "-name", "md.ini"],
        capture_output=True, text=True,
    )
    _FULL_PATH_INDEX = {
        Path(line).parent.name: Path(line)
        for line in result.stdout.splitlines()
        if line.strip()
    }
    return _FULL_PATH_INDEX


_TREE_RESOLVE_CACHE: dict[str, str | None] = {}


def _resolve_iso3_via_tree(gc: str) -> str | None:
    """Resolve a glottocode to ISO 639-3 directly from the Glottolog tree.

    Handles dialects (walks up to nearest ancestor with a hid) and families
    (picks the first language-level child with a hid, alphabetically).
    Result is cached in memory for the lifetime of the process.
    """
    if gc in _TREE_RESOLVE_CACHE:
        return _TREE_RESOLVE_CACHE[gc]
    ini_path = _get_full_path_index().get(gc)
    if not ini_path:
        _TREE_RESOLVE_CACHE[gc] = None
        return None
    info = _read_ini_file(ini_path)
    iso3 = info["iso"]
    if not iso3:
        level = (info["level"] or "").lower()
        if level == "dialect":
            iso3 = _find_ancestor_iso(ini_path)
        elif level == "family":
            iso3 = _find_child_iso(ini_path.parent)
    _TREE_RESOLVE_CACHE[gc] = iso3
    return iso3


# ---------------------------------------------------------------------------
# Runtime loader
# ---------------------------------------------------------------------------

_CACHE: dict | None = None


def load_cache() -> dict[str, dict]:
    global _CACHE
    if _CACHE is None:
        if CACHE_PATH.exists():
            with open(CACHE_PATH, encoding="utf-8") as f:
                _CACHE = json.load(f)
        else:
            _CACHE = {}
    return _CACHE


def _safe(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "") else None


def resolve_lang(glottocode: str) -> tuple[str, str]:
    """Return (iso3_or_gc, display_name) using cache → CSV → gc fallback."""
    gc = _safe(glottocode) or "unk"
    entry = load_cache().get(gc, {})

    iso3 = _safe(entry.get("iso3")) or _get_gc2iso().get(gc)
    name = _safe(entry.get("name"))

    if not name and iso3:
        name = _iso3_to_name(iso3)

    return iso3 or gc, name or gc


def get_family(glottocode: str) -> str | None:
    """Return the top-level family name for a glottocode, or None."""
    return load_cache().get(glottocode, {}).get("family")


def get_countries(glottocode: str) -> list[str]:
    """Return list of country names for the given glottocode."""
    return load_cache().get(glottocode, {}).get("countries", [])


def get_alt_names(glottocode: str, source: str = "glottolog") -> list[str]:
    """Return alternative names from the given source.

    source: 'none' | 'glottolog' | 'multitree' | 'all'
    """
    if source == "none":
        return []
    alt = load_cache().get(glottocode, {}).get("alt_names", {})
    if source == "all":
        seen: set[str] = set()
        result: list[str] = []
        for names in alt.values():
            for n in names:
                if n not in seen:
                    seen.add(n)
                    result.append(n)
        return result
    return alt.get(source, [])


def format_lang_label(
    glottocode: str,
    base_name: str,
    *,
    include_country: bool = False,
    altname_source: str = "none",
) -> str:
    """Build the language label used in prompts.

    Examples (base_name="Japhug", include_country=True, altname_source="glottolog"):
      "Japhug (also known as Chabao) [China]"
    """
    label = base_name

    alts = get_alt_names(glottocode, source=altname_source)
    if alts:
        label += f" (also known as {', '.join(alts)})"

    if include_country:
        countries = get_countries(glottocode)
        if countries:
            label += f" [{', '.join(countries)}]"

    return label
