"""Kannada-aware text utilities: normalisation, sentence segmentation, tokenisation.

All functions are dependency-free (stdlib only) so that they run anywhere.
"""
import re
import unicodedata

KN_BLOCK = (0x0C80, 0x0CFF)
KN_DIGITS = {chr(0x0CE6 + i): str(i) for i in range(10)}   # ೦-೯ -> 0-9
ZWJ, ZWNJ = "‍", "‌"


def is_kannada_char(ch: str) -> bool:
    return KN_BLOCK[0] <= ord(ch) <= KN_BLOCK[1]


def kannada_ratio(text: str) -> float:
    """Share of non-whitespace characters in the Kannada Unicode block (language guard of [1])."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(is_kannada_char(c) for c in chars) / len(chars)


def normalize(text: str, map_digits: bool = True) -> str:
    """NFC normalisation + control-char removal (ZWJ/ZWNJ preserved) + optional
    Kannada->ASCII digit mapping so that '೧೯೮೭' and '1987' are the same token."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c in (ZWJ, ZWNJ, "\n", "\t")
                   or unicodedata.category(c)[0] != "C")
    if map_digits:
        text = "".join(KN_DIGITS.get(c, c) for c in text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


SECTION_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.M)
# sentence boundary: Latin full stop / danda / ? / ! followed by space or end; avoid
# splitting abbreviations such as 'ಕ್ರಿ.ಶ.' 'ಕಿ.ಮೀ.' (Kannada letter + '.' + Kannada letter)
_SENT_SPLIT = re.compile(r"(?<=[\.।॥\?\!])\s+(?=\S)")
_ABBREV = re.compile(r"(?:ಕ್ರಿ|ಶ|ಕಿ|ಮೀ|ಮಿ|ಪ್ರ|ಡಾ|ಸೆಂ|ಕ್ರಿಶ)\.$")


def split_sentences(text: str):
    out = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para or SECTION_RE.match(para):
            continue
        buf = ""
        for piece in _SENT_SPLIT.split(para):
            buf = (buf + " " + piece).strip() if buf else piece
            if _ABBREV.search(buf.split(" ")[-1]):
                continue          # abbreviation, keep accumulating
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return [s for s in out if len(s) >= 15]


_TOKEN_RE = re.compile(r"[ಀ-೿‌‍]+|[A-Za-z]+|[0-9]+")


def tokenize(text: str):
    """Script-run tokeniser (Kannada runs, Latin runs, digit runs), as in the evaluation tokeniser of [1]."""
    return [t.lower() for t in _TOKEN_RE.findall(normalize(text))]


# --- Morphology-robust matching -------------------------------------------------
# Kannada is agglutinative: ಹಂಪೆಯ / ಹಂಪೆಯಲ್ಲಿ / ಹಂಪೆಗೆ share the stem ಹಂಪೆ.  A light
# suffix stripper (no external stemmer is available for Kannada in pip-free settings)
# removes the most frequent case/plural/verbal suffixes. It is deliberately conservative.
_SUFFIXES = sorted([
    "ಗಳಲ್ಲಿ", "ಗಳನ್ನು", "ಗಳಿಂದ", "ಗಳಿಗೆ", "ಗಳ", "ಗಳು", "ದಲ್ಲಿ", "ಯಲ್ಲಿ", "ವನ್ನು", "ಯನ್ನು",
    "ನ್ನು", "ಲ್ಲಿ", "ದಿಂದ", "ಯಿಂದ", "ನಿಂದ", "ಕ್ಕೆ", "ಗೆ", "ದ", "ಯ", "ನ", "ವು", "ಯು", "ರು",
    "ವಾಗಿದೆ", "ಆಗಿದೆ", "ವಾಗಿತ್ತು", "ಾಗಿದೆ", "ಿದೆ", "ಿತು", "ಿದ್ದಾರೆ", "ಿದರು", "ಿದನು",
    "ವೆ", "ವೇ", "ಯೇ", "ಯೂ", "ವೂ", "ರ",
], key=len, reverse=True)


def light_stem(tok: str, min_len: int = 3) -> str:
    if not tok or not is_kannada_char(tok[0]):
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= min_len:
            return tok[: -len(suf)]
    return tok


def char_ngrams(text: str, n_min: int = 2, n_max: int = 4):
    s = " ".join(tokenize(text))
    grams = []
    for w in s.split():
        w = f"<{w}>"
        for n in range(n_min, n_max + 1):
            grams += [w[i:i + n] for i in range(max(0, len(w) - n + 1))]
    return grams
