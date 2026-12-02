# -*- coding: utf-8 -*-
"""Retrieval components.

* Encoder         : dense sentence encoder. Uses sentence-transformers when installed
                    (default: the reference paper's paraphrase-multilingual-mpnet-base-v2),
                    otherwise falls back to an offline LSA encoder (character n-gram TF-IDF
                    + truncated SVD) so the whole project runs with numpy/scikit-learn only.
* DenseIndex      : exact cosine search (FAISS IndexFlatIP if available, else numpy).
* BM25            : Okapi BM25 over a pluggable Kannada tokeniser (whole words or light stems).
* rrf             : reciprocal-rank fusion (Cormack et al., 2009).
* select_reference: the two-floor passage-selection + abstention rule of the reference paper.
"""
from __future__ import annotations
import math
from collections import Counter
import numpy as np

from kannada_text import tokenize, light_stem, normalize

REFERENCE_ENCODER = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


class Encoder:
    """Dense encoder with graceful fallback.  `backend` tells which one actually ran."""

    def __init__(self, model_name: str | None = REFERENCE_ENCODER, fit_corpus=None,
                 lsa_dim: int = 256, seed: int = 0, allow_download: bool = True):
        self.model_name, self.backend, self._st = model_name, None, None
        if model_name and model_name != "lsa":
            try:
                from sentence_transformers import SentenceTransformer  # noqa
                self._st = SentenceTransformer(model_name, local_files_only=not allow_download)
                self.backend = f"sentence-transformers:{model_name}"
            except Exception as e:                                     # pragma: no cover
                self._err = repr(e)[:200]
        if self._st is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import TruncatedSVD
            assert fit_corpus is not None, "LSA fallback needs the corpus to fit on"
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                                          preprocessor=lambda s: " ".join(tokenize(s)))
            X = self._tfidf.fit_transform(fit_corpus)
            k = min(lsa_dim, X.shape[1] - 1, X.shape[0] - 1)
            self._svd = TruncatedSVD(n_components=k, random_state=seed).fit(X)
            self.backend = f"lsa-charngram(dim={k})"

    def encode(self, texts):
        texts = [normalize(t) for t in texts]
        if self._st is not None:
            v = self._st.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
            return np.asarray(v, dtype=np.float32)
        v = self._svd.transform(self._tfidf.transform(texts))
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        return v.astype(np.float32)


class DenseIndex:
    def __init__(self, encoder: Encoder, texts):
        self.enc = encoder
        self.emb = encoder.encode(texts)
        try:
            import faiss  # noqa
            self._faiss = faiss.IndexFlatIP(self.emb.shape[1]); self._faiss.add(self.emb)
        except Exception:
            self._faiss = None

    def search(self, query: str, k: int):
        q = self.enc.encode([query])
        if self._faiss is not None:
            s, i = self._faiss.search(q, k); return list(zip(i[0].tolist(), s[0].tolist()))
        s = self.emb @ q[0]
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    def scores(self, query: str):
        return self.emb @ self.enc.encode([query])[0]


def word_tokens(text):
    return tokenize(text)


def stem_tokens(text):
    return [light_stem(t) for t in tokenize(text)]


class BM25:
    def __init__(self, texts, tokenizer=stem_tokens, k1: float = 1.5, b: float = 0.75):
        self.tok, self.k1, self.b = tokenizer, k1, b
        self.docs = [Counter(tokenizer(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(w for d in self.docs for w in d)
        N = len(self.docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query: str):
        q = self.tok(query)
        s = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for w in q:
                f = d.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s

    def search(self, query: str, k: int):
        s = self.scores(query)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


def rrf(rankings, k: int = 60, top: int = 10):
    """rankings: list of [(doc_idx, score), ...] already sorted. Returns fused [(idx, rrf_score)]."""
    agg = Counter()
    for r in rankings:
        for rank, (i, _) in enumerate(r):
            agg[i] += 1.0 / (k + rank + 1)
    return agg.most_common(top)


def select_reference(dense_hits, tau_abs: float = 0.55, rho: float = 0.85):
    """Two-floor selection rule of the reference paper (Eqs. 1-2).
    Returns (selected_hits, abstain_flag)."""
    if not dense_hits or dense_hits[0][1] < tau_abs:
        return [], True
    top = dense_hits[0][1]
    return [(i, s) for i, s in dense_hits if s >= tau_abs and s >= rho * top], False
