import json
import re
import sys
from pathlib import Path
import pyglottolog as glottolog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distals import distals
from polygloss_bench.lang_cache import _resolve_iso3_via_tree

model = distals.Distals()

DATA_DIR = Path(__file__).resolve().parent / 'data'
OUT_PATH = DATA_DIR / 'l2v_distances.json'

with open(DATA_DIR / 'meta.json', 'r') as f:
    meta = json.load(f)

# ISO 639-3 macrolanguage codes distals doesn't handle; map to a representative variety.
_MACRO_FALLBACK: dict[str, str] = {
    "nor": "nob",   # Norwegian → Bokmål
    "aka": "twi",   # Akan → Twi
    "din": "dip",   # Dinka → Northeastern Dinka
    "mon": "khk",   # Mongolian → Halh Mongolian
    "zap": "zai",   # Zapotec → Isthmus Zapotec
}

_GC_RE = re.compile(r'^[a-z]{4}\d{4}$')


def _to_iso3(key: str) -> str | None:
    """Return a 3-letter ISO 639-3 code suitable for distals, or None."""
    if len(key) == 3 and key.isalpha():
        return _MACRO_FALLBACK.get(key, key)
    if _GC_RE.match(key):
        iso3 = _resolve_iso3_via_tree(key)
        if iso3:
            return _MACRO_FALLBACK.get(iso3, iso3)
    return None


distances = {}
unresolvable = []

for lang_key, lang_info in meta['per_lang'].items():
    glottocode = lang_info.get('glottocode', lang_key)
    iso3 = _to_iso3(lang_key)
    if iso3 is None:
        distances[glottocode] = {'iso3': None, 'dist': -1.0}
        unresolvable.append(glottocode)
        continue
    try:
        dists = model.get_dists('eng', iso3, threshold=0.01)
        distances[glottocode] = {'iso3': iso3, 'dist': dists['typology']['lang2vec_knn']}
    except Exception as e:
        print(f"  Warning: {glottocode} ({iso3}): {e}")
        distances[glottocode] = {'iso3': iso3, 'dist': -1.0}

if unresolvable:
    print(f"No ISO code for {len(unresolvable)} languages (dist=-1.0): {unresolvable}")

with open(OUT_PATH, 'w') as f:
    json.dump(distances, f)

print(f"Wrote distances for {len(distances)} languages → {OUT_PATH}")
