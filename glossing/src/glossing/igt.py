"""Defines IGT model and convenience functions"""

from functools import reduce
from typing import Any, Dict, List, Optional

import regex as re


class IGT:
    """A single line of IGT"""

    SEP_TOKEN = "[SEP]"
    UNK_TOKEN = "[UNK]"

    def __init__(
        self,
        transcription: str,
        segmentation: Optional[str] = None,
        glosses: Optional[str] = None,
        pos_glosses: Optional[str] = None,
        translation: Optional[str] = None,
    ):
        self.transcription = transcription
        self.segmentation = segmentation
        self.glosses = glosses
        self.pos_glosses = pos_glosses
        self.translation = translation
        self.should_segment = True

    @classmethod
    def from_dict(cls, d: Dict[str, Optional[str]]):
        if "transcription" not in d or not isinstance(d["transcription"], str):
            raise ValueError("Dict must contain `transcription` key at minimum!")
        return cls(
            transcription=d["transcription"],  # type: ignore
            segmentation=d.get("segmentation", None),
            glosses=d.get("glosses", None),
            pos_glosses=d.get("pos_glosses", None),
            translation=d.get("translation", None),
        )

    def as_dict(self) -> dict[str, Any]:
        d = {"transcription": self.transcription, "translation": self.translation}
        if self.segmentation is not None:
            d["segmentation"] = self.segmentation
        if self.glosses is not None:
            d["glosses"] = self.glosses
        if self.pos_glosses is not None:
            d["pos_glosses"] = self.glosses
        return d

    def __repr__(self):
        return f"Trnsc:\t{self.transcription}\nSegm:\t{self.segmentation}\nGloss:\t{self.glosses}\nTrnsl:\t{self.translation}\n\n"

    # region Convenience Properties
    @property
    def word_glosses_list(self) -> List[str]:
        """Returns a list of the glosses, split by words"""
        if self.glosses is None:
            raise ValueError("`glosses` not set on example!")
        return gloss_string_to_word_glosses(self.glosses)

    @property
    def glosses_list(self) -> List[str]:
        """Returns a list of the glosses, split by morphemes and including word boundaries"""
        if self.glosses is None:
            raise ValueError("`glosses` not set on example!")
        return gloss_string_to_morpheme_glosses(self.glosses)

    @property
    def morphemes_list(self) -> List[str]:
        """Returns the segmented list of morphemes, if possible"""
        if self.segmentation is None:
            raise ValueError("Cannot provide morphemes for non-segmented IGT!")
        words = gloss_string_to_word_glosses(self.segmentation)
        words = [word.split("-") for word in words]
        words = [[morpheme for morpheme in word if morpheme != ""] for word in words]
        words = [word for word in words if word != []]
        morphemes = reduce(lambda a, b: a + [IGT.SEP_TOKEN] + b, words)
        return morphemes

    # endregion


# If any of these are included in a word, count it
WORD_WHITELIST = ("??", "'", "-")
_PUNCT_ONLY_RE = re.compile(r"\p{P}+")
_MORPH_SPLIT_RE = re.compile(r"[-=]")


def gloss_string_to_word_glosses(gloss_string: str) -> List[str]:
    words = gloss_string.split()
    return [
        w for w in words
        if _PUNCT_ONLY_RE.fullmatch(w) is None or any(s in w for s in WORD_WHITELIST)
    ]


def gloss_string_to_morpheme_glosses(gloss_string: str) -> List[str]:
    word_glosses = gloss_string_to_word_glosses(gloss_string)
    if not word_glosses:
        return []
    out: List[str] = []
    for idx, word in enumerate(word_glosses):
        if idx > 0:
            out.append(IGT.SEP_TOKEN)
        out.extend(_MORPH_SPLIT_RE.split(word))
    return out
