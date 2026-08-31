"""Text normalisation for ASR scoring.

Scoring raw model output against a reference punishes formatting differences
("Mr." vs "mister", "23" vs "twenty three") that have nothing to do with
recognition quality.  Every serious ASR benchmark therefore normalises both
sides before computing WER.  This module implements a Whisper-style English
normaliser with zero dependencies.

Two levels are provided:

``basic``    lowercase, strip punctuation/brackets, collapse whitespace.
             Language agnostic.  Use for non-English datasets.
``english``  ``basic`` + contraction expansion, abbreviation mapping,
             British/American spelling unification and spelled-number ->
             digit conversion.  Default for English datasets.

``identity`` is also available when you want to score exactly what came out of
the model (useful for measuring formatting/punctuation ability separately).
"""

from __future__ import annotations

import re
import unicodedata

_PUNCT = "!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~«»„“”‘’…—–‐‑‒―·¡¿"
_KEEP_APOSTROPHE = "'"

_BRACKETED = re.compile(r"[\(\[<{][^\)\]>}]*[\)\]>}]")  # (noise), [laughter], <unk>
_WS = re.compile(r"\s+")


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def basic_normalizer(text: str, remove_diacritics: bool = False) -> str:
    """Language agnostic normalisation."""
    text = text.lower()
    text = _BRACKETED.sub(" ", text)
    text = text.replace("’", "'").replace("ʼ", "'")
    if remove_diacritics:
        text = _strip_diacritics(text)
    text = "".join(" " if c in _PUNCT else c for c in text)
    return _WS.sub(" ", text).strip()


# --------------------------------------------------------------------------
# english specifics
# --------------------------------------------------------------------------

_CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not",
    "shan't": "shall not", "ain't": "is not", "y'all": "you all",
    "let's": "let us", "'tis": "it is", "'twas": "it was",
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "kinda": "kind of", "sorta": "sort of", "lemme": "let me",
    "gimme": "give me", "dunno": "do not know", "'cause": "because",
    "cuz": "because", "o'clock": "oclock",
}

# suffix rewrites applied after the whole-word table
_SUFFIXES = [
    ("n't", " not"), ("'ve", " have"), ("'ll", " will"), ("'re", " are"),
    ("'d", " would"), ("'m", " am"),
]

_ABBREVIATIONS = {
    "mr": "mister", "mrs": "missus", "ms": "miss", "dr": "doctor",
    "prof": "professor", "st": "street", "ave": "avenue", "rd": "road",
    "jr": "junior", "sr": "senior", "vs": "versus", "etc": "etcetera",
    "approx": "approximately", "dept": "department", "govt": "government",
    "co": "company", "corp": "corporation", "inc": "incorporated",
    "ltd": "limited", "univ": "university", "hr": "hour", "hrs": "hours",
    "min": "minute", "mins": "minutes", "sec": "second", "secs": "seconds",
    "okay": "ok", "alright": "all right",
}

_SPELLING = {
    "colour": "color", "favour": "favor", "honour": "honor",
    "labour": "labor", "neighbour": "neighbor", "behaviour": "behavior",
    "flavour": "flavor", "humour": "humor", "rumour": "rumor",
    "centre": "center", "theatre": "theater", "metre": "meter",
    "litre": "liter", "fibre": "fiber", "defence": "defense",
    "offence": "offense", "licence": "license", "practise": "practice",
    "analyse": "analyze", "organise": "organize", "recognise": "recognize",
    "realise": "realize", "apologise": "apologize", "grey": "gray",
    "travelling": "traveling", "cancelled": "canceled", "programme": "program",
    "cheque": "check", "aluminium": "aluminum", "judgement": "judgment",
}

FILLERS = {"uh", "um", "mm", "hm", "hmm", "mhm", "uhhuh", "erm", "er", "ah", "eh"}

_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}


def _words_to_digits(tokens: list[str]) -> list[str]:
    """Fold spelled-out numbers into digit strings.

    "twenty three thousand and five" -> "23005".  Only combinations that are
    unambiguous are merged: a unit may follow a tens word ("twenty three"), a
    scale word multiplies what precedes it.  Anything else starts a fresh
    number, so "nineteen ninety" stays two tokens rather than becoming 109.
    Consistency between reference and hypothesis is what matters here, not
    matching any particular house style.
    """
    out: list[str] = []
    group = 0          # value below the current scale word
    total = 0          # completed scale groups
    active = False
    last = ""          # unit | tens | hundred | scale

    def flush() -> None:
        nonlocal group, total, active, last
        if active:
            out.append(str(total + group))
        group = total = 0
        active = False
        last = ""

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _UNITS:
            if last in ("unit", "scale"):        # "one two", "thousand five"->new
                if last == "unit":
                    flush()
            group += _UNITS[tok]
            active, last = True, "unit"
        elif tok in _TENS:
            if last in ("unit", "tens"):
                flush()
            group += _TENS[tok]
            active, last = True, "tens"
        elif tok == "hundred" and active and last in ("unit", "tens"):
            group *= 100
            last = "hundred"
        elif tok in _SCALES and tok != "hundred" and active:
            total += (group or 1) * _SCALES[tok]
            group = 0
            last = "scale"
        elif tok == "and" and active and i + 1 < len(tokens) and (
            tokens[i + 1] in _UNITS or tokens[i + 1] in _TENS
        ):
            pass  # "two hundred and five" -- swallow the filler "and"
        else:
            flush()
            out.append(tok)
        i += 1
    flush()
    return out


_NUM_SUFFIX = re.compile(r"^(\d+)(st|nd|rd|th|s)$")

# "400mg" and "400 mg" are the same dosage, but as tokens they score as a
# substitution plus an insertion. Medical references write the compact form
# while most models emit the spaced one, so without this split a transcript
# that is word-for-word correct can score 57% WER on a drug-dosage line.
# Only real measurement units are split, so "covid19" is left alone.
_UNIT_COMPOUND = re.compile(
    r"^(\d+(?:\.\d+)?)(mg|mcg|ml|kg|g|l|iu|mm|cm|ms|hz|units?|tablets?|tabs?)$")


def english_normalizer(text: str, drop_fillers: bool = True,
                       spell_numbers: bool = True) -> str:
    text = basic_normalizer(text)

    tokens = text.split()
    expanded: list[str] = []
    for tok in tokens:
        if tok in _CONTRACTIONS:
            expanded.extend(_CONTRACTIONS[tok].split())
            continue
        for suffix, replacement in _SUFFIXES:
            if tok.endswith(suffix) and len(tok) > len(suffix):
                tok = tok[: -len(suffix)] + replacement
                break
        expanded.extend(tok.split())

    result: list[str] = []
    for tok in expanded:
        tok = tok.strip(_KEEP_APOSTROPHE)
        if not tok:
            continue
        if drop_fillers and tok in FILLERS:
            continue
        tok = _ABBREVIATIONS.get(tok, tok)
        tok = _SPELLING.get(tok, tok)
        m = _NUM_SUFFIX.match(tok)      # 1st -> 1, 1990s -> 1990
        if m:
            tok = m.group(1)
        tok = tok.replace(",", "")
        unit = _UNIT_COMPOUND.match(tok)   # 400mg -> 400 mg
        if unit:
            result.extend([unit.group(1), unit.group(2)])
            continue
        result.append(tok)

    if spell_numbers:
        result = _words_to_digits(result)

    return " ".join(result)


def identity_normalizer(text: str) -> str:
    return _WS.sub(" ", text).strip()


NORMALIZERS = {
    "identity": identity_normalizer,
    "basic": basic_normalizer,
    "english": english_normalizer,
}


def get_normalizer(name: str):
    try:
        return NORMALIZERS[name]
    except KeyError:
        raise ValueError(
            f"unknown normalizer {name!r}; choose from {sorted(NORMALIZERS)}"
        ) from None
