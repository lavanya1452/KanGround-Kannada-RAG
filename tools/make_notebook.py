# -*- coding: utf-8 -*-
"""Defines the notebook cells and executes them (see tools/nbexec.py).
Run:  python tools/make_notebook.py      -> KanGround_RAG_Hallucination.ipynb (executed)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nbexec import build

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

# =====================================================================================
md(r"""
# KanGround: Grounding Verification and Calibrated Abstention for Kannada Retrieval-Augmented Generation

**An extension of:** Raghudathesh G. P., Ashirvad B. M., Suhas Nayak M., Dhanalakshmi D. and Prathviraj N., *"A Kannada centric retrieval augmented generation system for Karnataka heritage knowledge access"*, Discover Artificial Intelligence 6:1762 (2026), doi:10.1007/s44163-026-02641-x — referred to below as **the reference paper [1]**.

---
## 1. Project introduction and research objectives

The reference paper builds an offline Kannada RAG system (PyMuPDF/Tesseract ingestion → NFC normalisation → 500/50 recursive chunking → `paraphrase-multilingual-mpnet-base-v2` → exact cosine FAISS → two-floor passage selection with abstention → local LLMs via Ollama). It evaluates **only final-answer similarity to reference answers** (ROUGE, METEOR-style alignment, BERTScore) and explicitly leaves unmeasured: retrieval quality, grounding/faithfulness, abstention on unanswerable questions, and threshold calibration (its §6).

This project keeps the reference pipeline as the baseline and adds the smallest set of components needed to **measure and reduce unsupported (hallucinated) Kannada answers**:

| # | Objective | How it is addressed here |
|---|---|---|
| O1 | Build a reproducible, licence-clean Kannada evaluation set with **evidence annotation, unanswerable questions and labelled hallucinated responses** | *KanGround-QA* (§6), built from CC BY-SA Kannada Wikipedia |
| O2 | Measure **retrieval** (Recall@k, MRR) — not done in [1] | §11 |
| O3 | Propose a lightweight, training-free **Kannada Grounding Score (KGS)** that detects unsupported content in a response given the retrieved context | §13, §15 |
| O4 | Replace the uncalibrated similarity floor with a **dev-calibrated answerability gate** and evaluate abstention — not done in [1] | §14–§16 |
| O5 | Quantify **mitigation**: hallucination rate of delivered answers vs. coverage, against the reference configuration | §16–§17 |

Everything below runs with `numpy`, `pandas`, `scikit-learn` and `matplotlib` only. Neural components (the reference encoder, an Ollama LLM) are used automatically **if installed**; otherwise documented fallbacks are used and the notebook says which one ran.
""")

md(r"""
## 2. Abstract and problem statement

**Abstract.** Retrieval-augmented generation is the standard remedy for hallucination in low-resource languages, yet in Kannada the only open, end-to-end heritage RAG system we found [1] evaluates answers solely against reference answers, which cannot tell a grounded answer from a fluent but unsupported one. We extend that system with (i) *KanGround-QA*, a 118-question Kannada benchmark (88 answerable with gold evidence chunks, 30 in-domain unanswerable) and 382 labelled candidate responses covering four controlled hallucination types; (ii) the Kannada Grounding Score (KGS), a training-free detector that combines morphology-robust lexical support (light suffix stripping + character-trigram matching) with a strict check of critical tokens (numerals, rare entity-like words); and (iii) a dev-calibrated answerability gate. All thresholds are fixed on a development split and results are reported on a held-out test split with question-grouped bootstrap confidence intervals.

**Problem statement.** Given a Kannada question $q$, a retrieved context $C(q)$ and a candidate response $r$, decide (a) whether $q$ is answerable from the corpus and (b) whether every claim in $r$ is supported by $C(q)$; deliver $r$ only if both hold, otherwise return the fixed Kannada refusal. The objective is to minimise the **delivered hallucination rate** at a given **coverage of supported answers**.
""")

md(r"""
## 3. Literature review and identified research gap

A targeted search (ACL Anthology, arXiv, Springer, CEUR-WS, Hugging Face; Dec 2026) gave the picture summarised below. Full references are in §20.

| Area | Representative work | What it covers | What it does **not** cover (relevant to us) |
|---|---|---|---|
| Kannada heritage RAG | G. P. et al. 2026 [1] | Offline Kannada RAG, two-floor selection, abstention rule, 25 QA pairs, ROUGE/METEOR/BERTScore vs references | Retrieval quality, grounding/faithfulness, abstention, threshold calibration, hybrid lexical retrieval (all stated as not done in its §6) |
| Indic RAG benchmarks | IndicRAGSuite [2] | Retrieval/generation benchmark in 13 Indian languages (translated MS MARCO) and training data | No hallucination labels, no unanswerable questions |
| Indic hallucination benchmarks | BHRAM-IL [3] | Hallucination recognition in Hindi, Gujarati, Marathi, Odia, English | **Kannada explicitly out of scope**; no retrieval/grounding setting |
| Multilingual hallucination span detection | Mu-SHROOM, SemEval-2025 Task 3 [4] | 14 languages, span labelling | No Kannada (only Indian language: Hindi) |
| Misinformation in LLM output, Dravidian | PROMID @ FIRE 2025 [5] | Classifying misinformation types in LLM-generated **news summaries**, incl. Kannada | Supervised classification of summaries, not context-grounded QA, no abstention |
| RAG hallucination detectors | LettuceDetect [6], MultiWikiQHalluA [7], RAGTruth [8] | Token-level detectors trained on RAGTruth / synthetic data | Trained models; evaluated on English/European languages |
| Factual consistency via perturbation | FactCC [9] | Synthetic entity/number swaps as negative examples | English summarisation |
| Multilingual RAG behaviour | Chirkova et al. [10] | Failure modes of RAG in non-English settings | No Kannada grounding detector |
| Indic sentence encoders | MuRIL [11], L3Cube-IndicSBERT [12] | Kannada-capable encoders (IndicSBERT reports gains over mpnet on Indic STS) | – (used as optional encoder) |
| Lexical / hybrid retrieval | BM25 [13], RRF [14]; Indic hybrid studies [15] | Lexical matching of names/dates; fusion | – (evaluated as a component) |

**Gap (verified against the literature above, not assumed).** We found no published work that (a) evaluates *context-grounded* hallucination detection for **Kannada** RAG answers, (b) evaluates abstention on **in-domain unanswerable Kannada questions**, or (c) provides a Kannada benchmark with evidence annotation *and* labelled unsupported responses. The reference paper names exactly these as its open items. Our claim is limited to "not found in our search", not "never done".
""")

md(r"""
## 4. Selected reference paper and its limitations

| Aspect of [1] | Status in [1] | Inherited here | Extended here |
|---|---|---|---|
| NFC normalisation, ZWJ/ZWNJ preservation, danda-aware splitting | Implemented | ✔ (re-implemented, `src/kannada_text.py`) | Kannada→ASCII digit mapping for numeric checks |
| Recursive chunking 500 chars / 50 overlap | Implemented | ✔ (`src/chunking.py`, offsets kept) | – |
| Dense retrieval, `paraphrase-multilingual-mpnet-base-v2`, exact cosine | Implemented | ✔ (default encoder) | Offline LSA fallback; BM25/RRF compared |
| Two-floor selection τ_abs = 0.55, ρ = 0.85; abstain if top < τ_abs | Implemented, **not calibrated** on held-out data in the reported study (§3.5.1) | ✔ as baseline | Dev-calibrated answerability gate |
| Retrieval quality (Recall@k) | **Not measured** | – | Measured with gold chunks |
| Grounding / faithfulness | **Not measured**; BERTScore vs reference "does not establish factual grounding" | – | KGS detector + labelled responses |
| Unanswerable questions / abstention | **None in the evaluation set** | – | 30 in-domain unanswerable questions |
| Evaluation set | 25 questions by the authors, single 62-page PDF | – | 118 questions, 10 articles, dev/test split, bootstrap CIs |

Values ρ = 0.85 and the 500/50 chunking were confirmed from the reference repository's README (github.com/ASHIRVADBM/KannadaRAG); `k_max` is not stated there, so we use `k_max = 5`.
""")

# ------------------------------------------------------------------ setup
code(r"""
# ---- Environment & configuration -------------------------------------------------
import sys, os, json, re, math, random, platform, shutil, importlib, time
from pathlib import Path
ROOT = Path.cwd()                                   # run the notebook from the project root
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sklearn

SEED = 13
random.seed(SEED); np.random.seed(SEED)
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 80)

CONFIG = dict(
    encoder=os.environ.get("KANGROUND_ENCODER",
                           "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),  # [1]'s encoder
    allow_download=os.environ.get("KANGROUND_ALLOW_DOWNLOAD", "1") == "1",
    chunk_size=500, overlap=50,          # [1]
    k_max=5, tau_abs=0.55, rho=0.85,     # [1] (k_max not stated in [1]; 5 assumed)
    context_k=3,                         # context size for the proposed pipeline
    n_boot=1000,
)
def show(df, n=None):                    # plain-text table printer (works everywhere)
    print((df if n is None else df.head(n)).to_string())
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__)
for m in ["sentence_transformers", "faiss", "torch"]:
    print(f"{m:22s}", "available" if importlib.util.find_spec(m) else "not installed (fallback used)")
print(json.dumps(CONFIG, indent=1))
""")

md(r"""
## 5. Proposed methodology and system architecture

The baseline (top row) is the reference configuration. The proposed system (bottom row) adds two gates and changes nothing in ingestion or chunking, so every gain is attributable to the added components.
""")
code(r"""
# ---- Architecture diagram ---------------------------------------------------------
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(13, 4.6)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6)
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#333", lw=1))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=8.5)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1))
G, B, P = "#e8e8e8", "#cfe2f3", "#d9ead3"
box(0.1, 3.3, 1.6, 0.9, "Kannada corpus\n(NFC, digits,\nZWJ kept)", G); box(1.95, 3.3, 1.5, 0.9, "Recursive chunks\n500 / 50", G)
box(3.7, 3.3, 1.7, 0.9, "Dense retrieval\ncosine, k_max=5", B); box(5.65, 3.3, 2.0, 0.9, "Two-floor rule\nτ_abs=0.55, ρ=0.85\n(uncalibrated)", B)
box(7.9, 3.3, 1.6, 0.9, "LLM / generator\n(answer only\nfrom context)", B); box(9.75, 3.3, 1.5, 0.9, "Deliver\nanswer", B)
for a in [(1.7,3.75,1.95,3.75),(3.45,3.75,3.7,3.75),(5.4,3.75,5.65,3.75),(7.65,3.75,7.9,3.75),(9.5,3.75,9.75,3.75)]: arr(*a)
ax.text(11.4, 3.75, "BASELINE [1]", fontsize=10, weight="bold", va="center")
box(3.7, 1.2, 1.7, 1.1, "Retriever chosen\non dev (dense /\nBM25-stem / RRF)", P)
box(5.65, 1.2, 2.0, 1.1, "Answerability gate\nLR(top-sim, query\ncoverage) – dev-\ncalibrated", P)
box(7.9, 1.2, 1.6, 1.1, "Generator\n(extractive or\nOllama LLM)", P)
box(9.75, 1.2, 1.5, 1.1, "KGS verification\nlexical-stem +\ncritical tokens\nθ from dev", P)
box(11.45, 1.2, 1.45, 1.1, "Deliver or\nKannada\nrefusal", P)
arr(3.45, 3.3, 4.2, 2.3)
for a in [(5.4,1.75,5.65,1.75),(7.65,1.75,7.9,1.75),(9.5,1.75,9.75,1.75),(11.25,1.75,11.45,1.75)]: arr(*a)
ax.text(0.2, 1.75, "PROPOSED\n(KanGround)", fontsize=10, weight="bold", va="center")
ax.text(5.65, 0.55, "abstain if P(answerable) < t*", fontsize=8, style="italic")
ax.text(9.6, 0.55, "refuse if hallucination score ≥ θ*", fontsize=8, style="italic")
plt.title("Fig. 1  Baseline (reference paper) vs proposed pipeline", fontsize=11)
plt.savefig(FIG / "fig1_architecture.png", dpi=160, bbox_inches="tight"); plt.show()
""")

md(r"""
### 5.1 Formal definitions

*Answerability gate.* For question $q$ with retrieved chunks $c_1..c_k$: features $x(q) = [\,s_{\text{top}}(q),\ \text{cov}(q)\,]$ where $s_{\text{top}}$ is the top dense cosine and
$$\text{cov}(q) = \frac{\sum_{t \in T(q)} w_t\,\mathbb{1}[\text{stem}(t) \in \text{stems}(c_{1..k})]}{\sum_{t\in T(q)} w_t},\quad w_t = 2 \text{ if } t \text{ is rare (df} \le 3\%\text{) else } 1,$$
$T(q)$ the question's content tokens. A logistic regression $P(\text{answerable}\mid x)$ is fit on the **dev** split only, and the threshold $t^*$ maximises dev balanced accuracy.

*Kannada Grounding Score (KGS).* For each response sentence $s$ with content tokens $T(s)$ and context $C$:
$$\text{sup}(t)=\begin{cases}\mathbb{1}[t \in \text{tokens}(C)] & t \text{ numeral (exact match)}\\ \mathbb{1}[\text{stem}(t)\in \text{stems}(C)\ \lor\ \max_{u\in\text{stems}(C)} \text{Dice}_3(\text{stem}(t),u)\ge 0.7] & \text{otherwise}\end{cases}$$
$$S_{\text{lex}}(s)=\overline{\text{sup}(t)}_{t\in T(s)},\qquad S_{\text{crit}}(s)=\overline{\text{sup}(t)}_{t\in K(s)},\qquad g(s)=\lambda S_{\text{lex}}+(1-\lambda)S_{\text{crit}}$$
where $K(s)$ are *critical* tokens: numerals and rare tokens not copied from the question. The response hallucination score is $h(r)=1-\min_{s\in r} g(s)$; $\lambda$ is chosen on dev (AUROC), the refusal threshold $\theta^*$ on dev (F1).
""")

# ------------------------------------------------------------------ dataset
md(r"""
## 6. Dataset acquisition and preparation — *KanGround-QA*

**Source and licence.** Ten Kannada Wikipedia articles on Karnataka heritage sites (Hampi, Badami, Aihole, Belur, Halebidu, Shravanabelagola, Gol Gumbaz, Mysore Palace, Srirangapatna, Chitradurga Fort), retrieved through the MediaWiki *TextExtracts* API on 2 Dec 2026. Text is © Wikipedia contributors under **CC BY-SA 4.0**; the derived dataset is released under the same licence with per-article URL and revision id in `data/processed/dataset_card.json`. The reference paper's `historical.pdf` was *not* used because its rights are not stated as open.

**Annotation.** All questions and reference answers were written by the project author directly from the article text (`scripts/qa_annotations.py`). No LLM was used to create labels.
* *Answerable* items carry a verbatim **anchor** substring; the builder verifies it exists in the normalised article and maps it to **gold chunk ids**.
* *Unanswerable* items are in-domain (heritage) questions whose answer is absent; each has **probe** strings that must not occur anywhere in the corpus. The guard rejected 13 of 35 drafts (e.g. "how many walls does Chitradurga fort have" — the answer *is* in the corpus), two of which were converted into answerable items.

**Candidate responses (labels).** For each answerable question: a supported abstractive answer (our paraphrase), a supported extractive answer (the evidence sentence), a **number/entity substitution** (FactCC-style [9]) and an **extrinsic addition** (a true sentence about another site appended). Each unanswerable question gets a **fabricated** fluent answer (often true in the world but unsupported by the corpus, i.e. a *faithfulness* hallucination). The split is by question (40 % dev / 60 % test, stratified by answerability, seed 13).
""")
code(r"""
# ---- Acquire raw data (only if missing) and build the processed dataset -----------
raw_dir = ROOT / "data" / "raw"
if not any(raw_dir.glob("*.json")):
    print("raw data missing -> downloading from Kannada Wikipedia")
    import download_wikipedia; download_wikipedia.main()
else:
    print(len(list(raw_dir.glob('*.json'))), "raw article files found in", raw_dir.relative_to(ROOT))
import build_dataset
build_dataset.main()

P = ROOT / "data" / "processed"
load = lambda f: [json.loads(l) for l in open(P / f, encoding="utf-8")]
docs, chunks, questions, responses = (load(f) for f in
    ["corpus_docs.jsonl", "chunks.jsonl", "questions.jsonl", "responses.jsonl"])
chunk_texts = [c["text"] for c in chunks]; chunk_ids = [c["chunk_id"] for c in chunks]
Q = {q["qid"]: q for q in questions}
dfq, dfr, dfc = pd.DataFrame(questions), pd.DataFrame(responses), pd.DataFrame(chunks)
# integrity checks
doc_text = {d["doc_id"]: d["text"] for d in docs}
assert all(doc_text[c["doc_id"]][c["start"]:c["start"]+len(c["text"])] == c["text"] for c in chunks)
assert all(set(q["gold_chunks"]) <= set(chunk_ids) for q in questions)
print("integrity checks passed")
""")

md("## 7. Exploratory data analysis")
code(r"""
from kannada_text import kannada_ratio, tokenize
per_doc = (dfc.groupby("title").agg(chunks=("chunk_id", "count"), chars=("text", lambda s: s.str.len().sum()))
             .join(dfq[dfq.answerable].groupby("title").qid.count().rename("questions")))
show(per_doc.sort_values("chars", ascending=False))
print("\nquestions by split x answerability"); show(pd.crosstab(dfq.split, dfq.answerable, margins=True))
print("\nresponses by type x label"); show(pd.crosstab(dfr.rtype, dfr.label, margins=True))
dfc["len"] = dfc.text.str.len(); dfc["kn_ratio"] = dfc.text.map(kannada_ratio)
dfq["q_tokens"] = dfq.question.map(lambda s: len(tokenize(s)))
print(f"\nchunk length: mean {dfc.len.mean():.0f}, median {dfc.len.median():.0f}, max {dfc.len.max()} chars;"
      f" Kannada-script share of chunks: median {dfc.kn_ratio.median():.2f}")
print(f"question length: mean {dfq.q_tokens.mean():.1f} tokens; gold chunks per answerable question:",
      dict(dfq[dfq.answerable].gold_chunks.map(len).value_counts()))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
ax[0].hist(dfc.len, bins=25, color="#5b8db8"); ax[0].set_title("Chunk length (chars)")
ax[1].hist(dfc.kn_ratio, bins=25, color="#6aa84f"); ax[1].set_title("Kannada-script ratio per chunk")
dfr.rtype.value_counts().sort_index().plot.barh(ax=ax[2], color=["#cc4125"]*4 + ["#6aa84f"]*2)
ax[2].set_title("Candidate responses by type")
plt.tight_layout(); plt.savefig(FIG / "fig2_eda.png", dpi=160); plt.show()
""")

md(r"""
## 8. Kannada text preprocessing

The same normalisation is applied to corpus, questions and responses: NFC, removal of control characters except ZWJ/ZWNJ (which encode conjunct choice in Kannada), Kannada digits ೦–೯ → 0–9 (so *೧೯೮೭* and *1987* match), and whitespace collapsing. Tokenisation splits Kannada, Latin and digit runs (as the evaluation tokeniser of [1]). Because Kannada is agglutinative, whole-word matching under-counts agreement (the point made in §5.8 of [1]); we therefore add a conservative **light suffix stripper** (case/plural/common verbal endings, minimum stem length 3) and character-trigram matching. No external stemmer is required.
""")
code(r"""
from kannada_text import normalize, light_stem, tokenize
raw = "ಯುನೆಸ್ಕೋ ೧೯೮೬ರಲ್ಲಿ ಹಂಪೆಯನ್ನು ಘೋಷಿಸಿತು‌  ;  Hampi"
print("raw       :", repr(raw)); print("normalised:", normalize(raw)); print("tokens    :", tokenize(raw))
words = ["ಹಂಪೆಯ", "ಹಂಪೆಯಲ್ಲಿ", "ದೇವಾಲಯಗಳನ್ನು", "ದೇವಾಲಯವನ್ನು", "ಬೇಲೂರಿನಿಂದ", "ಕಂಬಗಳಿದ್ದು", "ನಿರ್ಮಿಸಿದನು"]
show(pd.DataFrame({"word": words, "light_stem": [light_stem(w) for w in words]}))
# whole-word vs stem overlap between a supported paraphrase and its evidence sentence
ex = [r for r in responses if r["rid"] == "A054_sup"][0]; ev = [r for r in responses if r["rid"] == "A054_ext"][0]
a, e = tokenize(ex["text"]), tokenize(ev["text"])
ww = sum(t in set(e) for t in a) / len(a); st = sum(light_stem(t) in {light_stem(u) for u in e} for t in a) / len(a)
print("\nanswer  :", ex["text"]); print("evidence:", ev["text"])
print(f"token support  whole-word = {ww:.2f}   light-stem = {st:.2f}")
""")

md(r"""
## 9. Model and framework selection (with justification)

| Component | Choice | Why | Fallback when unavailable |
|---|---|---|---|
| Dense encoder | `paraphrase-multilingual-mpnet-base-v2` (as in [1]) | Keeps the baseline identical to [1]; optional `l3cube-pune/indic-sentence-similarity-sbert` [12] via `KANGROUND_ENCODER` | **LSA encoder**: character 2–4-gram TF-IDF + truncated SVD (fit on the corpus only) |
| Vector search | exact inner product (FAISS `IndexFlatIP` if installed) | Corpus of 250 chunks — exact search is cheap and approximation-free, as in [1] | NumPy matrix product (identical results) |
| Lexical retrieval | Okapi BM25 (k1 = 1.5, b = 0.75) over whole words / light stems | Names, dates and numerals are what dense retrieval misses ([1] §6) | – (pure Python) |
| Fusion | Reciprocal-rank fusion, k = 60 [14] | Parameter-free | – |
| Generator | Ollama (e.g. `gemma3:4b`, best model in [1]) if a local server is running | Matches [1]'s offline deployment | Deterministic extractive generator (best-matching context sentence) |
| Detector | KGS (this work) | Training-free, interpretable, no Kannada NLI model needed | – |
| Calibration | scikit-learn logistic regression + dev thresholds | Small dev set; two features | – |

**Important for interpreting results.** If `sentence-transformers` is not installed (as in the environment that produced the stored outputs), the "dense" retriever is the LSA fallback, which is *character-based* and therefore not a stand-in for mpnet's behaviour. Results labelled "dense" must be read with the backend printed below.
""")
code(r"""
from retrieval import Encoder, DenseIndex, BM25, rrf, select_reference, word_tokens, stem_tokens
enc = Encoder(CONFIG["encoder"], fit_corpus=chunk_texts, allow_download=CONFIG["allow_download"])
print("dense backend actually used:", enc.backend)
dense = DenseIndex(enc, chunk_texts)
bm25_word, bm25_stem = BM25(chunk_texts, word_tokens), BM25(chunk_texts, stem_tokens)
print("index sizes:", dense.emb.shape, "| BM25 vocab (word/stem):", len(bm25_word.idf), "/", len(bm25_stem.idf))
""")

md(r"""
## 10. RAG pipeline implementation

`retrieve(name, q, k)` returns ranked `(chunk_index, score)` lists for every retriever; `reference_pipeline(q)` reproduces [1]'s two-floor selection and abstention; `build_context` concatenates chunks in rank order with their source title (provenance is kept, as in [1]).
""")
code(r"""
RETRIEVERS = {
    "dense":     lambda q, k: dense.search(q, k),
    "bm25-word": lambda q, k: bm25_word.search(q, k),
    "bm25-stem": lambda q, k: bm25_stem.search(q, k),
    "rrf(dense+bm25-stem)": lambda q, k: rrf([dense.search(q, 20), bm25_stem.search(q, 20)], top=k),
}
def retrieve(name, q, k=10): return RETRIEVERS[name](q, k)
def build_context(hits): return "\n".join(chunk_texts[i] for i, _ in hits)
def reference_pipeline(q, tau=CONFIG["tau_abs"], rho=CONFIG["rho"]):
    hits = dense.search(q, CONFIG["k_max"])
    sel, abstain = select_reference(hits, tau, rho)
    return dict(hits=sel, abstain=abstain, top=hits[0][1], context=build_context(sel))
demo = reference_pipeline(Q["A066"]["question"])
print(Q["A066"]["question"]); print("top cosine %.3f | abstain=%s | %d passages selected" % (demo["top"], demo["abstain"], len(demo["hits"])))
print(demo["context"][:300], "...")
""")

md(r"""
## 11. Kannada document retrieval and context construction — retrieval evaluation

Metrics (answerable questions, gold chunks from the anchors): **Recall@k** = 1 if any gold chunk is in the top *k*; **MRR@10** = mean reciprocal rank of the first gold chunk. The retriever used by the proposed pipeline is chosen on **dev MRR**, never on test.
""")
code(r"""
from metrics import recall_at_k, mrr, grouped_bootstrap
rows = []
for name in RETRIEVERS:
    for q in questions:
        if not q["answerable"]: continue
        ranked = [chunk_ids[i] for i, _ in retrieve(name, q["question"], 10)]
        rows.append(dict(retriever=name, split=q["split"], qid=q["qid"],
                         **{f"R@{k}": recall_at_k(ranked, q["gold_chunks"], k) for k in (1, 3, 5)},
                         MRR=mrr(ranked, q["gold_chunks"])))
ret = pd.DataFrame(rows)
ret_tab = ret.groupby(["retriever", "split"])[["R@1", "R@3", "R@5", "MRR"]].mean().round(3).unstack("split")
show(ret_tab)
BEST_RET = ret[ret.split == "dev"].groupby("retriever").MRR.mean().idxmax()
print("\nretriever selected on dev MRR ->", BEST_RET)
# 95% CI (question bootstrap) for test MRR
for name in RETRIEVERS:
    t = ret[(ret.retriever == name) & (ret.split == "test")].reset_index(drop=True)
    lo, hi, _ = grouped_bootstrap(t.qid.values, lambda idx: t.MRR.values[idx].mean(), n=CONFIG["n_boot"])
    print(f"{name:22s} test MRR {t.MRR.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
fig, ax = plt.subplots(figsize=(8, 3.4))
tt = ret[ret.split == "test"].groupby("retriever")[["R@1", "R@3", "R@5", "MRR"]].mean()
tt.plot.bar(ax=ax, rot=0, width=0.8); ax.set_ylim(0, 1); ax.set_title("Fig. 3  Retrieval on test answerable questions")
ax.legend(ncol=4, fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "fig3_retrieval.png", dpi=160); plt.show()
ret_tab.to_csv(RES / "retrieval.csv")
""")

md(r"""
## 12. Response generation

Two generators share one interface. **Extractive** (always available, deterministic): returns the context sentence with the highest light-stem overlap with the question. **Ollama** (optional): the Kannada-only grounded prompt of [1] (answer in 2–3 sentences from the context only, otherwise say the information is unavailable), temperature 0.3, `num_predict` 150, fixed seed — the decoding settings of [1]. The Ollama path is used only if a local server answers; the stored outputs of this notebook were produced **without** an LLM, and no LLM result is reported anywhere in this project.
""")
code(r"""
from grounding import split_resp, KN_STOP
REFUSAL = "ಕ್ಷಮಿಸಿ, ಈ ಮಾಹಿತಿ ದಾಖಲೆಯಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ."   # fixed Kannada refusal
def generate_extractive(question, context):
    qs = {light_stem(t) for t in tokenize(question) if t not in KN_STOP}
    sents = [s for s in split_resp(context) if len(s) > 15]
    score = lambda s: len(qs & {light_stem(t) for t in tokenize(s)}) / (1 + 0.01 * len(s))
    return max(sents, key=score) if sents else REFUSAL

def ollama_available(url="http://localhost:11434/api/tags"):
    try:
        import urllib.request; urllib.request.urlopen(url, timeout=1); return True
    except Exception:
        return False
PROMPT = ("ಕೆಳಗಿನ ಸಂದರ್ಭವನ್ನು ಮಾತ್ರ ಬಳಸಿ ಕನ್ನಡದಲ್ಲಿ ಎರಡು-ಮೂರು ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ. "
          "ಸಂದರ್ಭದಲ್ಲಿ ಉತ್ತರ ಇಲ್ಲದಿದ್ದರೆ 'ಈ ಮಾಹಿತಿ ದಾಖಲೆಯಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ' ಎಂದು ಹೇಳಿ.\n\nಸಂದರ್ಭ:\n{ctx}\n\nಪ್ರಶ್ನೆ: {q}\nಉತ್ತರ:")
def generate_ollama(question, context, model="gemma3:4b"):
    import urllib.request
    body = json.dumps(dict(model=model, prompt=PROMPT.format(ctx=context, q=question), stream=False,
                           options=dict(temperature=0.3, num_predict=150, top_p=1.0, seed=SEED))).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["response"].strip()
USE_LLM = ollama_available()
print("Ollama server reachable:", USE_LLM, "-> generator =", "ollama" if USE_LLM else "extractive")
q = Q["A066"]; ctx = build_context(retrieve(BEST_RET, q["question"], CONFIG["context_k"]))
print("Q:", q["question"]); print("A (extractive):", generate_extractive(q["question"], ctx))
""")

md(r"""
## 13. Hallucination detection and mitigation mechanism

Three detectors receive **the same** `(question, context, response)` triples, so differences are due to the detector alone:

* **Dense-sim** (embedding-similarity family used by [1] via BERTScore): $1-\min_s\max_{c} \cos(s, c)$ over response sentences *s* and context sentences *c*, with the retrieval encoder.
* **Lexical-overlap** (surface family used by [1] via ROUGE-1): $1-\min_s$ whole-word unigram precision of *s* against the context.
* **KGS** (proposed, §5.1).

Mitigation = refuse when the KGS hallucination score ≥ θ\*, plus the answerability gate. Below, KGS is shown on one supported and one number-substituted answer.
""")
code(r"""
from grounding import KGS, CorpusStats, lexical_overlap, dense_sim_score, query_coverage
stats = CorpusStats(chunk_texts)
q = Q["A066"]; ctx = build_context(retrieve(BEST_RET, q["question"], CONFIG["context_k"]))
for rid in ["A066_sup", "A066_sub"]:
    r = [x for x in responses if x["rid"] == rid][0]
    h, det = KGS(stats, lam=0.5).score(r["text"], ctx, q["question"])
    print(f"{r['rtype']:28s} h={h:.2f}  |", r["text"]); print("   details:", det[0])
""")

md(r"""
## 14. Baseline implementation

**Baseline system** = reference pipeline (dense top-5, τ_abs = 0.55, ρ = 0.85, abstain if the top cosine is below τ_abs) with **no response verification**: whatever the generator says is delivered when the system does not abstain. Two variants are evaluated: *as published* (τ = 0.55) and *calibrated* (τ chosen on dev to maximise balanced accuracy of answerable-vs-unanswerable), which is a stronger and fairer baseline. Baseline **detectors** are Dense-sim and Lexical-overlap with dev-tuned thresholds.
""")
code(r"""
from metrics import best_threshold, detection_report
from sklearn.metrics import roc_auc_score
# question-level features used by the baseline rule and by the proposed answerability gate
qf = []
for q in questions:
    top = dense.search(q["question"], CONFIG["k_max"])
    ctx = build_context(retrieve(BEST_RET, q["question"], CONFIG["context_k"]))
    qf.append(dict(qid=q["qid"], split=q["split"], answerable=int(q["answerable"]), dense_top=top[0][1],
                   coverage=query_coverage(q["question"], ctx, stats)))
qf = pd.DataFrame(qf)
dev_q, test_q = qf[qf.split == "dev"], qf[qf.split == "test"]
tau_cal = best_threshold(dev_q.answerable, dev_q.dense_top, metric="balacc")
print(f"τ_abs as published = {CONFIG['tau_abs']:.2f} | τ calibrated on dev (balanced accuracy) = {tau_cal:.3f}")
print("score separation on test (AUROC answerable vs unanswerable): dense_top = %.3f, coverage = %.3f"
      % (roc_auc_score(test_q.answerable, test_q.dense_top), roc_auc_score(test_q.answerable, test_q.coverage)))
""")

md(r"""
## 15. Proposed approach implementation (dev calibration only)

1. **Answerability gate**: logistic regression on `[dense_top, coverage]` (standardised), threshold maximising dev balanced accuracy.
2. **KGS**: λ ∈ {0, .25, .5, .75, 1} chosen by dev AUROC; θ\* by dev F1.
3. Baseline detectors get the same treatment (dev-tuned thresholds).

The detection context for every detector is the top-`context_k` chunks of the dev-selected retriever (**retrieved setting**). We also report an **oracle setting** (gold chunks; unanswerable questions keep their retrieved context) to separate detector errors from retrieval errors.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
FEATS = ["dense_top", "coverage"]
gate = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(dev_q[FEATS], dev_q.answerable)
qf["p_answerable"] = gate.predict_proba(qf[FEATS])[:, 1]
t_gate = best_threshold(qf[qf.split == "dev"].answerable, qf[qf.split == "dev"].p_answerable, metric="balacc")
print("answerability gate coefficients:", dict(zip(FEATS, gate[-1].coef_[0].round(3))), "| t* =", round(t_gate, 3))

# ---- score every candidate response with every detector, in both context settings ----
gold_ctx = {q["qid"]: "\n".join(c["text"] for c in chunks if c["chunk_id"] in q["gold_chunks"]) for q in questions}
ret_ctx = {q["qid"]: build_context(retrieve(BEST_RET, q["question"], CONFIG["context_k"])) for q in questions}
ctx_emb = {}
def ctx_sents_emb(key, text):
    if key not in ctx_emb:
        s = split_resp(text); ctx_emb[key] = (s, enc.encode(s))
    return ctx_emb[key]
LAMS = [0, 0.25, 0.5, 0.75, 1.0]
rows = []
for setting in ["retrieved", "oracle"]:
    for r in responses:
        q = Q[r["qid"]]
        c = gold_ctx[q["qid"]] if (setting == "oracle" and q["answerable"]) else ret_ctx[q["qid"]]
        cs, ce = ctx_sents_emb((setting, q["qid"]), c)
        row = dict(setting=setting, rid=r["rid"], qid=r["qid"], split=r["split"], rtype=r["rtype"], label=r["label"],
                   lexical=lexical_overlap(r["text"], c), dense_sim=dense_sim_score(r["text"], cs, enc, ce))
        for lam in LAMS:
            row[f"kgs_l{lam}"] = KGS(stats, lam=lam).score(r["text"], c, q["question"])[0]
        row["kgs_nostem_nofuzzy"] = KGS(stats, lam=0.5, use_stem=False, use_fuzzy=False).score(r["text"], c, q["question"])[0]
        row["kgs_nofuzzy"] = KGS(stats, lam=0.5, use_fuzzy=False).score(r["text"], c, q["question"])[0]
        rows.append(row)
S = pd.DataFrame(rows)
dev_r = S[(S.setting == "retrieved") & (S.split == "dev")]
lam_auc = {lam: roc_auc_score(dev_r.label, dev_r[f"kgs_l{lam}"]) for lam in LAMS}
LAM = max(lam_auc, key=lam_auc.get)
print("dev AUROC by λ:", {k: round(v, 3) for k, v in lam_auc.items()}, "-> λ* =", LAM)
S["KGS"] = S[f"kgs_l{LAM}"]
DETECTORS = {"Dense-sim (baseline)": "dense_sim", "Lexical-overlap (baseline)": "lexical", "KGS (proposed)": "KGS"}
THR = {d: best_threshold(dev_r.label, S.loc[dev_r.index, col]) for d, col in DETECTORS.items()}
print("dev-tuned thresholds:", {k: round(v, 3) for k, v in THR.items()})
""")

md(r"""
## 16. Experimental evaluation and comparison (held-out test split)

**Metrics and why.** *AUROC* (threshold-free ranking quality of hallucination scores), *AUPRC* (robust to the 54 % positive rate), *F1 / precision / recall* at the dev-chosen threshold (what a deployed gate does), *FPR on supported answers* (cost: correct answers wrongly refused). For abstention: *balanced accuracy* over answerable vs unanswerable questions. For end-to-end mitigation: *delivered hallucination rate* = hallucinated ∕ delivered responses, *hallucination pass-through* = delivered ∕ hallucinated, *supported retention* = delivered ∕ supported. 95 % CIs: 1,000 bootstrap resamples of **questions** (all responses of a question move together).

### 16.1 Hallucination detection
""")
code(r"""
def eval_detectors(setting, subset=None):
    T = S[(S.setting == setting) & (S.split == "test")]
    if subset is not None: T = T[T.rtype.isin(subset)]
    T = T.reset_index(drop=True); out = []
    for d, col in DETECTORS.items():
        rep = detection_report(T.label, T[col], THR[d])
        lo, hi, _ = grouped_bootstrap(T.qid.values, lambda i: roc_auc_score(T.label.values[i], T[col].values[i]),
                                      n=CONFIG["n_boot"])
        out.append(dict(detector=d, **{k: round(v, 3) for k, v in rep.items()}, AUROC_CI=f"[{lo:.3f}, {hi:.3f}]"))
    return pd.DataFrame(out).set_index("detector"), T
HARD = ["supported_abstractive", "supported_extractive", "halluc_number_substitution",
        "halluc_entity_substitution", "halluc_fabricated_unanswerable"]
det_tables = {}
for setting in ["retrieved", "oracle"]:
    for name, sub in [("all", None), ("hard (no extrinsic additions)", HARD)]:
        tab, T = eval_detectors(setting, sub); det_tables[(setting, name)] = tab
        tab.index = [i.replace("Dense-sim", f"Dense-sim [{enc.backend.split('(')[0]}]") for i in tab.index]
        print(f"\n=== test | {setting} context | {name} | n={len(T)} responses, {T.qid.nunique()} questions ===")
        show(tab)
# paired bootstrap for the AUROC difference KGS - best baseline (retrieved, all)
T = S[(S.setting == "retrieved") & (S.split == "test")].reset_index(drop=True)
best_base = max(["dense_sim", "lexical"], key=lambda c: roc_auc_score(T.label, T[c]))
lo, hi, d = grouped_bootstrap(T.qid.values, lambda i: roc_auc_score(T.label.values[i], T.KGS.values[i])
                              - roc_auc_score(T.label.values[i], T[best_base].values[i]), n=CONFIG["n_boot"])
print(f"\nΔAUROC (KGS − {best_base}) on test/retrieved = "
      f"{roc_auc_score(T.label, T.KGS) - roc_auc_score(T.label, T[best_base]):.3f}, 95% CI [{lo:.3f}, {hi:.3f}],"
      f" share of bootstrap samples ≤ 0: {(d <= 0).mean():.3f}")
""")

md("### 16.2 Detection rate by response type (test, retrieved context, dev thresholds)")
code(r"""
T = S[(S.setting == "retrieved") & (S.split == "test")]
by_type = pd.DataFrame({d: T.groupby("rtype").apply(lambda g, c=col, t=THR[d]: (g[c] >= t).mean(), include_groups=False)
                        for d, col in DETECTORS.items()}).round(3)
by_type["n"] = T.groupby("rtype").size()
print("share flagged as hallucinated (for supported_* rows this is the false-positive rate)")
show(by_type)
fig, ax = plt.subplots(figsize=(10, 3.8))
by_type.drop(columns="n").plot.barh(ax=ax, width=0.8); ax.set_xlim(0, 1.05)
ax.set_title("Fig. 4  Share flagged per response type (test, retrieved context)"); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "fig4_by_type.png", dpi=160); plt.show()
by_type.to_csv(RES / "detection_by_type.csv")
""")

md("### 16.3 Ablation of KGS components (test AUROC)")
code(r"""
abl_cols = {"KGS full (λ*)": "KGS", "λ=1: no critical-token term": "kgs_l1.0", "λ=0: critical tokens only": "kgs_l0",
            "no fuzzy trigram match (λ=.5)": "kgs_nofuzzy", "no stem, no fuzzy (λ=.5)": "kgs_nostem_nofuzzy",
            "Lexical-overlap baseline": "lexical"}
abl = []
for setting in ["retrieved", "oracle"]:
    T = S[(S.setting == setting) & (S.split == "test")]; Th = T[T.rtype.isin(HARD)]
    for name, col in abl_cols.items():
        abl.append(dict(setting=setting, variant=name, AUROC_all=roc_auc_score(T.label, T[col]),
                        AUROC_hard=roc_auc_score(Th.label, Th[col])))
abl = pd.DataFrame(abl).pivot(index="variant", columns="setting").round(3); show(abl)
abl.to_csv(RES / "ablation.csv")
""")

md("### 16.4 Answerability and abstention (question level, test)")
code(r"""
def abst_report(pred_answer, df):
    y = df.answerable.values; p = np.asarray(pred_answer)
    return dict(correct_abstention=float((p[y == 0] == 0).mean()), false_abstention=float((p[y == 1] == 0).mean()),
                balanced_accuracy=float(((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean()) / 2))
tq = qf[qf.split == "test"]
rules = {"Reference rule τ=0.55 (as published)": (tq.dense_top >= CONFIG["tau_abs"]).values,
         f"Reference rule τ={tau_cal:.3f} (dev-calibrated)": (tq.dense_top >= tau_cal).values,
         "Proposed gate (LR on top-sim + coverage)": (tq.p_answerable >= t_gate).values}
abst = pd.DataFrame({k: abst_report(v, tq) for k, v in rules.items()}).T.round(3)
tqr = tq.reset_index(drop=True)
for k, v in rules.items():
    lo, hi, _ = grouped_bootstrap(tqr.qid.values, lambda i, v=v: abst_report(v[i], tqr.iloc[i])["balanced_accuracy"],
                                  n=CONFIG["n_boot"])
    abst.loc[k, "bal_acc_CI"] = f"[{lo:.3f}, {hi:.3f}]"
print(f"test: {int(tq.answerable.sum())} answerable, {int((1 - tq.answerable).sum())} unanswerable questions")
show(abst); abst.to_csv(RES / "abstention.csv")
print("\nNote: the published τ=0.55 was set for mpnet cosines; with another encoder backend its scale differs,"
      " which is exactly why calibration on held-out data is needed.")
""")

md(r"""
### 16.5 End-to-end mitigation on the controlled response pool

Each test question is paired with all of its candidate responses (as if the generator had produced each of them); a system delivers a response only if it passes its gates. This isolates the gating policy from any particular LLM.
""")
code(r"""
T = S[(S.setting == "retrieved") & (S.split == "test")].merge(qf[["qid", "dense_top", "p_answerable"]], on="qid")
systems = {
    "S0 vanilla RAG (no gates)": np.ones(len(T), bool),
    "S1 reference rule τ=0.55": (T.dense_top >= CONFIG["tau_abs"]).values,
    "S1' reference rule, τ dev-calibrated": (T.dense_top >= tau_cal).values,
    "S2a answerability gate only": (T.p_answerable >= t_gate).values,
    "S2b KGS verification only": (T.KGS < THR["KGS (proposed)"]).values,
    "S2 proposed (gate + KGS)": ((T.p_answerable >= t_gate) & (T.KGS < THR["KGS (proposed)"])).values,
    "S3 gate + Lexical-overlap verifier": ((T.p_answerable >= t_gate) & (T.lexical < THR["Lexical-overlap (baseline)"])).values,
}
def mit(deliver, df):
    y = df.label.values; dlv = np.asarray(deliver)
    return dict(delivered=int(dlv.sum()),
                delivered_halluc_rate=float(y[dlv].mean()) if dlv.any() else float("nan"),
                halluc_pass_through=float(dlv[y == 1].mean()), supported_retention=float(dlv[y == 0].mean()))
mit_tab = pd.DataFrame({k: mit(v, T) for k, v in systems.items()}).T
cis = {}
for k, v in systems.items():
    vv = np.asarray(v)
    lo, hi, _ = grouped_bootstrap(T.qid.values, lambda i: T.label.values[i][vv[i]].mean() if vv[i].any() else np.nan,
                                  n=CONFIG["n_boot"])
    cis[k] = f"[{lo:.3f}, {hi:.3f}]"
mit_tab["delivered_halluc_rate_CI"] = pd.Series(cis)
for c in ["delivered_halluc_rate", "halluc_pass_through", "supported_retention"]: mit_tab[c] = mit_tab[c].astype(float).round(3)
print(f"test pool: {len(T)} responses ({int(T.label.sum())} hallucinated, {int((1-T.label).sum())} supported)")
show(mit_tab); mit_tab.to_csv(RES / "mitigation.csv")
""")

md("## 17. Visualisations: ROC curves and risk–coverage")
code(r"""
from sklearn.metrics import roc_curve
COL = {"Dense-sim (baseline)": "#1f77b4", "Lexical-overlap (baseline)": "#ff7f0e", "KGS (proposed)": "#2ca02c"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for j, setting in enumerate(["retrieved", "oracle"]):
    T = S[(S.setting == setting) & (S.split == "test")]
    for d, col in DETECTORS.items():
        f, t, _ = roc_curve(T.label, T[col]); ax[j].plot(f, t, color=COL[d], label=f"{d} (AUC {roc_auc_score(T.label, T[col]):.3f})")
    ax[j].plot([0, 1], [0, 1], "k:", lw=.8); ax[j].set_title(f"ROC, test, {setting} context")
    ax[j].set_xlabel("false positive rate"); ax[j].set_ylabel("true positive rate"); ax[j].legend(fontsize=7.5)
# risk–coverage: sweep the verifier threshold, answerability gate fixed
T = S[(S.setting == "retrieved") & (S.split == "test")].merge(qf[["qid", "p_answerable"]], on="qid")
g = (T.p_answerable >= t_gate).values
for d, col in [("KGS (proposed)", "KGS"), ("Lexical-overlap (baseline)", "lexical"), ("Dense-sim (baseline)", "dense_sim")]:
    pts = []
    for th in np.unique(np.r_[T[col].values, 1.01]):
        dl = g & (T[col].values < th)
        if dl.any(): pts.append((dl[T.label.values == 0].mean(), T.label.values[dl].mean()))
    pts = np.array(sorted(pts)); ax[2].plot(pts[:, 0], pts[:, 1], color=COL[d], label=d)
dl0 = np.ones(len(T), bool)
ax[2].scatter([1.0], [T.label.mean()], c="k", marker="x", label="no gates")
ax[2].set_xlabel("supported-answer retention (coverage)"); ax[2].set_ylabel("delivered hallucination rate")
ax[2].set_title("Risk–coverage (gate fixed, verifier threshold swept)"); ax[2].legend(fontsize=7.5)
plt.suptitle("Fig. 5", x=0.02, ha="left"); plt.tight_layout(); plt.savefig(FIG / "fig5_roc_riskcov.png", dpi=160); plt.show()
""")

md(r"""
### 17.1 Why reference-based scores cannot detect these errors

[1] scores answers against reference answers. Below, whole-word ROUGE-1 F1 of each candidate against the *reference answer* (information a deployed system does not have) is shown per response type: a single wrong numeral or name leaves the score almost unchanged, illustrating [1]'s own caveat that similarity to a reference does not establish grounding.
""")
code(r"""
def rouge1_f(a, b):
    A, B = tokenize(a), tokenize(b)
    if not A or not B: return 0.0
    from collections import Counter
    ov = sum((Counter(A) & Counter(B)).values()); p, r = ov / len(A), ov / len(B)
    return 0 if ov == 0 else 2 * p * r / (p + r)
rr = pd.DataFrame([dict(rtype=r["rtype"], rouge1_vs_ref=rouge1_f(r["text"], Q[r["qid"]]["reference_answer"]))
                   for r in responses if Q[r["qid"]]["answerable"]])
show(rr.groupby("rtype").rouge1_vs_ref.describe()[["mean", "25%", "50%", "75%"]].round(3))
""")

md(r"""
### 17.2 End-to-end demonstration with the extractive generator

For every test question the pipeline retrieves context, generates an extractive answer and applies the gates. For answerable questions we check whether the answer contains the annotated key (number/entity) — a strict, automatic correctness proxy.
""")
code(r"""
demo_rows = []
for q in questions:
    if q["split"] != "test": continue
    ctx = ret_ctx[q["qid"]]; ans = generate_ollama(q["question"], ctx) if USE_LLM else generate_extractive(q["question"], ctx)
    h = KGS(stats, lam=LAM).score(ans, ctx, q["question"])[0]
    pa = float(qf.loc[qf.qid == q["qid"], "p_answerable"].iloc[0])
    deliver = (pa >= t_gate) and (h < THR["KGS (proposed)"])
    demo_rows.append(dict(qid=q["qid"], answerable=q["answerable"], contains_key=(q["answerable"] and q["key"] in normalize(ans)),
                          kgs=h, delivered=deliver))
demo = pd.DataFrame(demo_rows)
A, U = demo[demo.answerable], demo[~demo.answerable]
print("generator:", "ollama" if USE_LLM else "extractive")
print(f"answerable: key-in-answer {A.contains_key.mean():.3f} | delivered {A.delivered.mean():.3f} | "
      f"key-in-answer among delivered {A[A.delivered].contains_key.mean():.3f}")
print(f"unanswerable: delivered (should be 0) {U.delivered.mean():.3f}")
print("note: an extractive answer copies context, so KGS rarely flags it; the answerability gate does the work here.")
""")

md("## 18. Error analysis and discussion (Kannada examples)")
code(r"""
T = S[(S.setting == "retrieved") & (S.split == "test")]
thr = THR["KGS (proposed)"]; R = {r["rid"]: r for r in responses}
fn = T[(T.label == 1) & (T.KGS < thr)]; fp = T[(T.label == 0) & (T.KGS >= thr)]
print(f"KGS errors on test: {len(fn)} missed hallucinations, {len(fp)} false alarms (of {int((T.label==0).sum())} supported)")
print("\nmissed hallucinations by type:", dict(fn.rtype.value_counts()))
print("false alarms by type:", dict(fp.rtype.value_counts()))
def explain(rid):
    r = R[rid]; q = Q[r["qid"]]; h, det = KGS(stats, lam=LAM).score(r["text"], ret_ctx[q["qid"]], q["question"])
    gold_in_ctx = q["answerable"] and any(c in ret_ctx[q["qid"]] for c in [x["text"] for x in chunks if x["chunk_id"] in q["gold_chunks"]])
    print(f"- [{r['rtype']}] h={h:.2f} gold-in-context={gold_in_ctx}\n  Q: {q['question']}\n  R: {r['text']}\n  unsupported tokens: {[d['unsupported'] for d in det]}")
print("\n--- missed hallucinations (up to 5) ---"); [explain(x) for x in fn.rid.head(5)]
print("\n--- false alarms (up to 5) ---"); [explain(x) for x in fp.rid.head(5)]
""")

md(r"""
**Discussion (to be read with the printed numbers above).**
* *Where KGS helps.* Numeral substitutions are its clearest win: numerals must match exactly, while embedding similarity and whole-word overlap treat "1912" vs "1921" as near-identical sentences. Extrinsic additions are trivially caught by every detector (an appended sentence about another site has low support), which is why we also report the *hard* subset.
* *Residual misses.* Entity substitutions whose substitute also occurs in the retrieved chunk (e.g. a different queen named in the same passage) are supported token-by-token; detecting them needs relational checking (who did what), i.e. NLI or a trained detector — out of scope for a training-free method.
* *False alarms.* Mostly abstractive paraphrases whose wording differs from the source beyond what light stemming covers, or whose evidence was not retrieved (retrieval error propagates into verification — compare retrieved vs oracle).
* *Retrieval.* In the stored run, the dense encoder was the LSA character-n-gram fallback, which is strong on this corpus partly because questions were written from the article text (lexical bias, shared with [1]'s author-written questions). This is not evidence about mpnet; run the notebook with `sentence-transformers` installed to obtain the reference encoder's numbers.
""")

md(r"""
## 19. Limitations and future scope

1. **Controlled responses, not LLM outputs.** Hallucinated responses are synthetic perturbations (FactCC-style) and fabricated answers written by the author; their distribution differs from real LLM errors. The notebook contains an Ollama path to collect real outputs; human labelling of such outputs is the most important next step.
2. **Single annotator, author-written questions** (as in [1]); no inter-annotator agreement. Question wording follows article wording, favouring lexical methods.
3. **Scale.** 118 questions / 10 articles; CIs are reported, but small subsets (e.g. 18 unanswerable test questions) remain noisy.
4. **Encoder.** Stored results use the offline LSA fallback because `sentence-transformers` was unavailable in the build environment; mpnet / IndicSBERT numbers must be produced by re-running.
5. **Light stemmer.** Hand-written suffix list; not a morphological analyser. Sandhi and vowel-harmony changes at morpheme boundaries are only partly handled by trigram matching.
6. **No relational verification.** KGS checks *presence* of supported content, not whether the relation between entities is preserved.

**Future work:** human-labelled LLM outputs (gemma3/llama3/Indic models) on the same questions; a Kannada NLI or token-level detector (LettuceDetect-style) fine-tuned on KanGround-style perturbations; mpnet vs IndicSBERT retrieval; extension to OCR'd heritage documents of [1] once their licence is clarified.
""")

code(r"""
# ---- Persist all headline numbers (single source for the paper) -------------------
summary = dict(
    encoder_backend=enc.backend, generator="ollama" if USE_LLM else "extractive",
    best_retriever_dev=BEST_RET, lambda_star=LAM, thresholds={k: round(v, 4) for k, v in THR.items()},
    tau_calibrated=round(tau_cal, 4), gate_threshold=round(t_gate, 4),
    retrieval_test=ret[ret.split == "test"].groupby("retriever")[["R@1", "R@3", "R@5", "MRR"]].mean().round(3).to_dict("index"),
    detection={f"{s}|{n}": t.to_dict("index") for (s, n), t in det_tables.items()},
    abstention=abst.to_dict("index"), mitigation=mit_tab.to_dict("index"),
    dataset=json.load(open(P / "dataset_card.json", encoding="utf-8")),
)
json.dump(summary, open(RES / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
S.to_csv(RES / "response_scores.csv", index=False); qf.to_csv(RES / "question_features.csv", index=False)
print("saved:", sorted(p.name for p in RES.iterdir()))
""")

md(r"""
## 20. Conclusion and references

**Conclusion.** Keeping the reference Kannada RAG pipeline [1] unchanged, we added what its authors identified as missing: retrieval measurement, a grounding check, and calibrated abstention evaluated on unanswerable questions. On KanGround-QA, the training-free KGS ranks unsupported responses better than the embedding-similarity and whole-word-overlap families used in [1] (see §16 for the exact test numbers and CIs), with its largest gain on numeral substitutions, and the dev-calibrated gate fixes the mis-scaled published threshold. The contribution is deliberately small and reproducible; its main limitation is that hallucinations are controlled perturbations rather than labelled LLM outputs.

**References (IEEE style)**

[1] Raghudathesh G. P., Ashirvad B. M., Suhas Nayak M., Dhanalakshmi D., Prathviraj N., "A Kannada centric retrieval augmented generation system for Karnataka heritage knowledge access," *Discover Artificial Intelligence*, vol. 6, art. 1762, 2026, doi: 10.1007/s44163-026-02641-x.
[2] P. Prasanjith, P. B. More, A. Kunchukuttan, R. Dabre, "IndicRAGSuite: Large-scale datasets and a benchmark for Indian language RAG systems," arXiv:2506.01615, 2025.
[3] H. Terdalkar, K. Bhojani, A. Dongare, O. A. Behera, "BHRAM-IL: A benchmark for hallucination recognition and assessment in multiple Indian languages," in *Proc. BHASHA Workshop (IJCNLP-AACL)*, 2025, pp. 102–116.
[4] R. Vázquez *et al.*, "SemEval-2025 Task 3: Mu-SHROOM, the multilingual shared task on hallucinations and related observable overgeneration mistakes," in *Proc. SemEval-2025*, ACL, 2025.
[5] G. K. Shahi *et al.*, "Overview of the first shared task on prompt recovery for misinformation detection (PROMID 2025)," in *Working Notes of FIRE 2025*, CEUR-WS vol. 4173, 2025.
[6] Á. Kovács, G. Recski, "LettuceDetect: A hallucination detection framework for RAG applications," arXiv:2502.17125, 2025.
[7] F. Thoresen, D. S. Smart, "A multilingual hallucination benchmark: MultiWikiQHalluA," arXiv:2605.02504, 2026.
[8] C. Niu *et al.*, "RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models," in *Proc. ACL*, 2024.
[9] W. Kryściński, B. McCann, C. Xiong, R. Socher, "Evaluating the factual consistency of abstractive text summarization," in *Proc. EMNLP*, 2020.
[10] N. Chirkova *et al.*, "Retrieval-augmented generation in multilingual settings," in *Proc. KnowLLM Workshop*, ACL, 2024.
[11] S. Khanuja *et al.*, "MuRIL: Multilingual representations for Indian languages," arXiv:2103.10730, 2021.
[12] S. Deode, J. Gadre, A. Kajale, A. Joshi, R. Joshi, "L3Cube-IndicSBERT: A simple approach for learning cross-lingual sentence representations using multilingual BERT," in *Proc. PACLIC*, 2023.
[13] S. Robertson, H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Found. Trends Inf. Retr.*, vol. 3, no. 4, 2009.
[14] G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in *Proc. SIGIR*, 2009.
[15] "Hybrid retrieval for government scheme search in English and Marathi," arXiv:2611.26514, 2026.
[16] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. NeurIPS*, 2020.
[17] L. Huang *et al.*, "A survey on hallucination in large language models," *ACM Trans. Inf. Syst.*, vol. 43, no. 2, 2025.
[18] J. Maynez, S. Narayan, B. Bohnet, R. McDonald, "On faithfulness and factuality in abstractive summarization," in *Proc. ACL*, 2020.
[19] Wikipedia contributors, Kannada Wikipedia articles (10 titles listed in `dataset_card.json`), CC BY-SA 4.0, accessed 2 Dec 2026.
""")

if __name__ == "__main__":
    ok = build(C, os.path.join(ROOT, "KanGround_RAG_Hallucination.ipynb"), ROOT)
    print("NOTEBOOK OK" if ok else "NOTEBOOK FAILED")
    sys.exit(0 if ok else 1)
