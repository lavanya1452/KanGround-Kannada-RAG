# -*- coding: utf-8 -*-
"""Hallucination (unsupported-content) detectors for Kannada RAG responses.

All detectors return a HALLUCINATION SCORE in [0, 1] (higher = less supported by the
retrieved context).  Response-level scores are the max over response sentences, i.e. a
response is as unsupported as its least-supported sentence.

Baselines (metric families used by the reference paper, re-pointed at the context):
  * dense_sim_score   : 1 - max cosine(response sentence, context sentence) with the
                        retrieval encoder  (embedding-similarity family, cf. BERTScore)
  * lexical_overlap   : 1 - whole-word unigram precision of the response sentence w.r.t.
                        the context (surface-overlap family, cf. ROUGE-1 precision)
Proposed:
  * KGS (Kannada Grounding Score): morphology-robust content support (light stemming +
    character-trigram fuzzy match) combined with a strict check of *critical tokens*
    (numerals and rare/proper-noun-like tokens), which must match the context exactly
    up to inflection.  Weights and threshold are calibrated on the dev split.
"""
from __future__ import annotations
import math, re
from collections import Counter
import numpy as np

from kannada_text import tokenize, light_stem, normalize, is_kannada_char

# Function words / question words / very frequent verbs that carry no evidential content.
KN_STOP = set("""
ಈ ಆ ಇದು ಅದು ಇವು ಅವು ಇದರ ಅದರ ಇದನ್ನು ಅದನ್ನು ಮತ್ತು ಹಾಗೂ ಹಾಗು ಮತ್ತೆ ಎಂದು ಎಂಬ ಎಂಬುದು ಎಂದೂ ಎನ್ನುತ್ತಾರೆ
ಯಾವ ಯಾರು ಯಾರ ಎಷ್ಟು ಏನು ಏನೆಂದು ಯಾವಾಗ ಏಕೆ ಹೇಗೆ ಎಲ್ಲಿ ಯಾವುದು ಯಾವುವು ಯಾರೆಂದು ಎಷ್ಟನೇ ಏನಾಗಿತ್ತು
ಇದೆ ಇವೆ ಇತ್ತು ಇದ್ದು ಆಗಿದೆ ಆಗಿತ್ತು ಆಯಿತು ಆದ ಎಂದಾಗಿತ್ತು ಹೊಂದಿದೆ ಹೊಂದಿವೆ ಕರೆಯಲಾಗುತ್ತದೆ ಕರೆಯುತ್ತಾರೆ
ಸುಮಾರು ಒಟ್ಟು ಪ್ರತಿ ಅವರ ಅವನ ಅವಳ ಅವರು ಅವನು ಅವಳು ತನ್ನ ಒಂದು ಕೆಲವು ಎಲ್ಲ ಎಲ್ಲವೂ ಇಲ್ಲಿ ಅಲ್ಲಿ ಹೆಚ್ಚು
ಕ್ರಿ ಶ ಕಿ ಮೀ ವರ್ಷ ವರ್ಷದಲ್ಲಿ ವರ್ಷಗಳ ವರ್ಷಗಳಿಗೊಮ್ಮೆ ದೂರದಲ್ಲಿದೆ ದೂರದಲ್ಲಿ ಕಿಲೋಮೀಟರ್ ಮೀಟರ್ ಅಡಿ
""".split())
CRIT_DF_MAX = 0.03            # a content token is "rare" if it occurs in <= 3% of corpus chunks

_SENT = re.compile(r"(?<=[\.।॥\?\!])\s+")


def split_resp(text):
    return [s for s in _SENT.split(normalize(text)) if s.strip()] or [normalize(text)]


def _trigrams(tok):
    w = f"<{tok}>"
    return {w[i:i + 3] for i in range(len(w) - 2)}


def _dice(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


class CorpusStats:
    """Document frequencies of light stems over the chunk collection (for rarity)."""

    def __init__(self, chunk_texts):
        self.N = len(chunk_texts)
        self.df = Counter()
        for t in chunk_texts:
            self.df.update({light_stem(w) for w in tokenize(t)})

    def is_rare(self, stem):
        return self.df.get(stem, 0) / self.N <= CRIT_DF_MAX


def _content(tokens):
    return [t for t in tokens if t not in KN_STOP and (len(t) > 1 or t.isdigit())]


# ----------------------------------------------------------------------------- baselines
def lexical_overlap(response, context):
    ctx = set(tokenize(context))
    worst = 1.0
    for s in split_resp(response):
        toks = _content(tokenize(s))
        if toks:
            worst = min(worst, sum(t in ctx for t in toks) / len(toks))
    return 1.0 - worst


def dense_sim_score(response, context_sents, encoder, ctx_emb=None):
    if ctx_emb is None:
        ctx_emb = encoder.encode(context_sents)
    r = encoder.encode(split_resp(response))
    sims = r @ ctx_emb.T                      # (n_resp_sents, n_ctx_sents)
    return float(1.0 - sims.max(axis=1).min())


# ----------------------------------------------------------------------------- proposed
class KGS:
    """Kannada Grounding Score.  lam weights lexical support vs critical-token support."""

    def __init__(self, stats: CorpusStats, lam: float = 0.5, fuzzy: float = 0.7,
                 use_stem: bool = True, use_fuzzy: bool = True, use_critical: bool = True):
        self.stats, self.lam, self.fuzzy = stats, lam, fuzzy
        self.use_stem, self.use_fuzzy, self.use_critical = use_stem, use_fuzzy, use_critical

    def _norm(self, t):
        return light_stem(t) if self.use_stem else t

    def sentence_support(self, sent, ctx_tokens, ctx_norm, ctx_tri, question_norm=frozenset()):
        toks = _content(tokenize(sent))
        if not toks:
            return 1.0, 1.0, []
        sup_flags, crit_flags, unsupported = [], [], []
        for t in toks:
            n = self._norm(t)
            if t.isdigit():
                ok = t in ctx_tokens                      # numbers: exact match only
            else:
                ok = n in ctx_norm
                if not ok and self.use_fuzzy and is_kannada_char(t[0]) and len(t) >= 4:
                    tri = _trigrams(n)
                    ok = any(_dice(tri, c) >= self.fuzzy for c in ctx_tri)
            sup_flags.append(ok)
            crit = t.isdigit() or (self.stats.is_rare(light_stem(t)) and n not in question_norm)
            if crit:
                crit_flags.append(ok)
            if not ok:
                unsupported.append(t)
        s_lex = float(np.mean(sup_flags))
        s_crit = float(np.mean(crit_flags)) if (crit_flags and self.use_critical) else 1.0
        return s_lex, s_crit, unsupported

    def score(self, response, context, question=""):
        """Returns (hallucination_score, details)."""
        ctx_tokens = set(tokenize(context))
        ctx_norm = {self._norm(t) for t in ctx_tokens}
        ctx_tri = [_trigrams(n) for n in ctx_norm if len(n) >= 3] if self.use_fuzzy else []
        q_norm = frozenset(self._norm(t) for t in tokenize(question))
        worst, details = 1.0, []
        for s in split_resp(response):
            s_lex, s_crit, uns = self.sentence_support(s, ctx_tokens, ctx_norm, ctx_tri, q_norm)
            g = self.lam * s_lex + (1 - self.lam) * s_crit if self.use_critical else s_lex
            details.append(dict(sentence=s, s_lex=round(s_lex, 3), s_crit=round(s_crit, 3),
                                grounding=round(g, 3), unsupported=uns))
            worst = min(worst, g)
        return 1.0 - worst, details


def query_coverage(question, context, stats: CorpusStats | None = None):
    """Share of the question's content stems found in the context (answerability feature).
    Rare (entity-like) stems are weighted x2 because they identify *what* is asked about."""
    q = _content(tokenize(question))
    if not q:
        return 0.0
    ctx = {light_stem(t) for t in tokenize(context)}
    w = [2.0 if (stats and stats.is_rare(light_stem(t))) else 1.0 for t in q]
    hit = [wi for t, wi in zip(q, w) if light_stem(t) in ctx]
    return sum(hit) / sum(w)
