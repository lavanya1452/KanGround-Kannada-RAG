# KanGround — Grounding verification and calibrated abstention for Kannada RAG

Extension of G. P. et al., *"A Kannada centric retrieval augmented generation system for Karnataka
heritage knowledge access"*, Discover Artificial Intelligence 6:1762 (2026) — "the reference paper".

The reference paper evaluated only answer-vs-reference similarity and listed retrieval quality,
grounding, abstention and threshold calibration as unmeasured. This project adds:

1. **KanGround-QA** — 118 Kannada questions (88 answerable with gold evidence chunks, 30 in-domain
   unanswerable) over 10 CC BY-SA Kannada Wikipedia heritage articles, plus 382 labelled candidate
   responses (supported abstractive / extractive; number substitution, entity substitution,
   extrinsic addition, fabricated answer).
2. **KGS (Kannada Grounding Score)** — training-free detector of unsupported content:
   light-stem + character-trigram support and an exact check of numerals / rare tokens.
3. **Dev-calibrated answerability gate** replacing the uncalibrated similarity floor.

## Headline results (held-out test split, stored run; 95 % question-bootstrap CIs)

| | Dense-sim* | Lexical-overlap | **KGS** |
|---|---|---|---|
| AUROC, retrieved context | 0.894 | 0.892 | **0.934** [0.903, 0.964] |
| AUROC, retrieved, hard subset (no extrinsic additions) | 0.819 | 0.828 | **0.890** |
| Number-substitution detection rate | 0.769 | 0.769 | **1.000** |
| False alarms on supported abstractive answers | 0.585 | 0.453 | **0.340** |

ΔAUROC (KGS − best baseline) = +0.040, 95 % CI [0.012, 0.063].
End-to-end on the controlled response pool: delivered hallucination rate 0.539 (no gates) →
0.516 (reference rule τ = 0.55) → **0.084** (gate + KGS), keeping 71.7 % of supported answers.

\*The stored run used the offline LSA character-n-gram encoder because `sentence-transformers` was
not installed in the build environment. Install it and re-run to get the mpnet baseline numbers.
No LLM output is evaluated in the stored run (see Limitations).

## Layout
```
KanGround_RAG_Hallucination.ipynb   main notebook (executed, outputs included)
src/            kannada_text.py (normalise/tokenise/stem), chunking.py, retrieval.py,
                grounding.py (detectors), metrics.py
scripts/        qa_annotations.py (hand-written QA), build_dataset.py, download_wikipedia.py
tools/          make_notebook.py + nbexec.py (regenerates and executes the notebook without Jupyter)
data/raw/       10 Wikipedia extracts (JSON, with revision ids)
data/processed/ corpus_docs, chunks, questions, responses (.jsonl), dataset_card.json
results/        summary.json and CSV tables produced by the notebook
figures/        fig1–fig5 (PNG)
paper/          IEEE-style paper (Markdown source)
```

## Setup and execution
Requirements: Python ≥ 3.10, ~1 GB RAM, CPU only. Runtime ≈ 1 minute (fallback encoder).
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook KanGround_RAG_Hallucination.ipynb    # run all cells from the project root
# or, without Jupyter (re-executes every cell and rewrites the .ipynb with fresh outputs):
python tools/make_notebook.py
```
Optional components (auto-detected; fallbacks are used otherwise):
* `pip install sentence-transformers` → reference encoder `paraphrase-multilingual-mpnet-base-v2`.
  Other encoder: `export KANGROUND_ENCODER=l3cube-pune/indic-sentence-similarity-sbert`.
  Offline only: `export KANGROUND_ALLOW_DOWNLOAD=0` (uses the local HF cache).
* A running Ollama server (`ollama pull gemma3:4b`) → the notebook's generator switches to the LLM
  with the reference paper's decoding settings (T = 0.3, 150 tokens, fixed seed).

## Dataset
Rebuild deterministically: `python scripts/build_dataset.py` (validates every evidence anchor,
the absence of every unanswerable answer, and the script-validity of every perturbed response).
Re-download the articles: `python scripts/download_wikipedia.py --force` (warns if Wikipedia
revisions changed since the paper). Split: 40 % dev / 60 % test by question, seed 13.

## Licences
Code: MIT (`LICENSE`). Data: CC BY-SA 4.0 (`LICENSE_DATA.md`).

## Limitations (short)
Hallucinated responses are controlled perturbations, not labelled LLM outputs; single author-annotator;
118 questions; light hand-written stemmer; KGS checks support of content, not relations between
entities (entity swaps inside the same passage are its main miss).
