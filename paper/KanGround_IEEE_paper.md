# KanGround: Grounding Verification and Calibrated Abstention for Kannada Retrieval-Augmented Generation

*Author(s): [to be completed] — Affiliation: [to be completed]*

**Abstract** — Retrieval-augmented generation (RAG) is the usual remedy for hallucination in low-resource languages, but the only open, end-to-end Kannada heritage RAG system we found evaluates answers solely against reference answers, which cannot separate a grounded answer from a fluent unsupported one, and leaves retrieval quality, grounding and abstention unmeasured. We extend that system without changing its ingestion or chunking. We contribute (i) KanGround-QA, a CC BY-SA benchmark of 118 Kannada questions over ten Kannada Wikipedia heritage articles (88 answerable with gold evidence chunks, 30 in-domain unanswerable) and 382 labelled candidate responses covering number substitution, entity substitution, extrinsic addition and fabricated answers; (ii) the Kannada Grounding Score (KGS), a training-free detector combining morphology-robust lexical support (light suffix stripping and character-trigram matching) with an exact check of critical tokens (numerals and rare, entity-like words); and (iii) a dev-calibrated answerability gate. All parameters are fixed on a development split. On the held-out test split, KGS reaches AUROC 0.934 (95 % CI 0.903–0.964) with retrieved context, against 0.894 for embedding similarity and 0.892 for whole-word overlap (ΔAUROC +0.040, CI 0.012–0.063), detects all number substitutions, and lowers false alarms on paraphrased correct answers from 0.453–0.585 to 0.340. Gating a controlled response pool with the answerability gate and KGS reduces the delivered hallucination rate from 0.516 (reference configuration) to 0.084 while retaining 71.7 % of supported answers. Hallucinations are controlled perturbations rather than labelled LLM outputs, and the stored run used an offline character-n-gram encoder in place of the reference neural encoder; both limits are discussed.

**Index Terms** — Kannada, retrieval-augmented generation, hallucination detection, faithfulness, abstention, low-resource languages, morphologically rich languages, evaluation.

## I. Introduction

Large language models answer fluently in Kannada but are prone to unsupported statements when the topic is poorly represented in their training data [17]. RAG conditions generation on retrieved passages [16], and G. P. et al. [1] built a fully offline Kannada RAG system for Karnataka heritage: hybrid PDF/OCR ingestion, Unicode NFC normalisation, 500-character recursive chunks, a multilingual sentence encoder, exact cosine search, a two-floor passage-selection rule that abstains when no passage clears an absolute similarity floor, and local LLMs served through Ollama.

The evaluation in [1] compares final answers to reference answers with ROUGE, an alignment F-measure and BERTScore. Its authors state plainly that this cannot show whether the right evidence was retrieved or whether answers are grounded in it, that no unanswerable questions were included so abstention was never exercised, and that the thresholds were not calibrated on held-out data ([1], §6). They also observe that BERTScore stays high and flat while ROUGE collapses, and that neither metric family validates itself in a morphologically rich language ([1], §5.8).

This paper takes those open items as its research gap and asks: *with the reference pipeline otherwise unchanged, can a simple, training-free component reliably detect unsupported content in Kannada RAG answers, and can calibrated abstention reduce the hallucination rate of delivered answers?* Our contributions are:

1. **KanGround-QA**, a reproducible Kannada benchmark with gold evidence chunks, in-domain unanswerable questions and labelled supported and hallucinated responses (Sect. V).
2. **KGS**, a detector that handles Kannada agglutination with light stemming and trigram matching and treats numerals and rare tokens as critical (Sect. IV).
3. A **dev-calibrated answerability gate** and the first retrieval, abstention and grounding measurements for this system configuration (Sects. VI–VII).

## II. Related Work

*Kannada and Indic RAG.* G. P. et al. [1] is the reference system. IndicRAGSuite [2] provides a translated MS MARCO retrieval and generation benchmark for 13 Indian languages and large training sets, without hallucination labels or unanswerable questions. Chirkova et al. [10] document multilingual RAG failure modes such as drift into English.

*Hallucination benchmarks in Indian languages.* BHRAM-IL [3] evaluates hallucination in Hindi, Gujarati, Marathi, Odia and English, explicitly leaves Kannada out of scope, and does not use retrieval. Mu-SHROOM [4] covers span-level hallucination detection in 14 languages; Hindi is the only Indian language. PROMID at FIRE 2025 [5] includes Kannada, but as supervised classification of misinformation types in LLM-generated news summaries rather than context-grounded QA.

*RAG hallucination detectors.* LettuceDetect [6] trains token-level classifiers on RAGTruth [8]; MultiWikiQHalluA [7] extends the approach with synthetic data, evaluating European languages. FactCC [9] introduced entity and number swaps as synthetic inconsistencies, which we adopt for controlled negatives. These detectors need training data and models that do not exist for Kannada; KGS is training-free.

*Encoders and lexical retrieval.* MuRIL [11] and L3Cube-IndicSBERT [12] are Kannada-capable encoders; IndicSBERT reports gains over the multilingual mpnet model used in [1]. BM25 [13] and reciprocal-rank fusion [14] are standard ways to recover names and dates that dense retrieval misses, a weakness [1] names explicitly.

*Gap.* In our search we found no work that evaluates context-grounded hallucination detection or abstention for Kannada RAG, or a Kannada benchmark with evidence annotation and labelled unsupported responses. We claim only that we did not find one.

## III. Research Gap, Motivation and Problem Statement

Table I lists what [1] measured and what this work adds.

**TABLE I. Inherited vs. new components**

| Component | In [1] | This work |
|---|---|---|
| NFC normalisation, ZWJ/ZWNJ kept, danda-aware splitting | Implemented | Inherited; adds Kannada→ASCII digit mapping |
| Recursive chunking 500/50 | Implemented | Inherited (offsets retained) |
| Dense retrieval (mpnet), exact cosine | Implemented | Inherited; offline fallback; BM25 and RRF compared |
| Two-floor rule τ_abs = 0.55, ρ = 0.85 | Implemented; not calibrated on held-out data in the reported study | Baseline; replaced by a calibrated gate |
| Retrieval evaluation | Not measured | Recall@k, MRR with gold chunks |
| Grounding evaluation | Not measured | KGS with labelled responses |
| Unanswerable questions | None | 30 questions |
| Evaluation set | 25 questions, one PDF | 118 questions, 10 articles, dev/test split, bootstrap CIs |

**Problem statement.** Given a Kannada question *q*, retrieved context *C(q)* and candidate response *r*, decide (a) whether *q* can be answered from the corpus and (b) whether all content of *r* is supported by *C(q)*. Deliver *r* only if both hold, otherwise return a fixed Kannada refusal. The goal is to minimise the hallucination rate of delivered answers at a given coverage of supported answers.

## IV. Proposed Methodology and System Architecture

### A. Architecture

Fig. 1 (`figures/fig1_architecture.png`) contrasts the two pipelines. The baseline is [1]: dense top-*k_max* retrieval (*k_max* = 5, which [1] does not state), keep passages with similarity ≥ τ_abs and ≥ ρ·max, abstain if none clears τ_abs, and deliver the generator's output unchecked. The proposed pipeline keeps ingestion and chunking. It uses the retriever selected on dev mean reciprocal rank, an answerability gate, the generator, and a KGS verification gate.

### B. Kannada preprocessing

Text is NFC-normalised. Control characters are removed except ZWJ/ZWNJ, Kannada digits are mapped to ASCII so that numerals match across scripts, and whitespace is collapsed. Tokens are Kannada, Latin and digit runs. A conservative light stemmer removes frequent case, plural and verbal suffixes, keeping stems of at least three characters; no external Kannada stemmer is required.

### C. Kannada Grounding Score

For a response sentence *s* with content tokens *T(s)* (stop-words removed) and context *C*, a token is supported, sup(*t*) = 1, if:

- *t* is a numeral and appears exactly in *C*; or
- *t* is not a numeral and stem(*t*) ∈ stems(*C*), or the character-trigram Dice coefficient between stem(*t*) and some context stem is ≥ 0.7.

The scores are

S_lex(s) = mean_{t∈T(s)} sup(t), S_crit(s) = mean_{t∈K(s)} sup(t), g(s) = λ·S_lex(s) + (1 − λ)·S_crit(s), (1)

where *K(s)* are the critical tokens: numerals and rare tokens (document frequency ≤ 3 % of chunks) not copied from the question. The response hallucination score is

h(r) = 1 − min_{s∈r} g(s). (2)

λ is chosen from {0, 0.25, 0.5, 0.75, 1} by dev AUROC; the refusal threshold θ* by dev F1.

### D. Answerability gate

The gate uses two features: the top dense cosine *s_top(q)* and the query coverage

cov(q) = Σ_{t∈T(q)} w_t·1[stem(t) ∈ stems(C_k(q))] / Σ_{t∈T(q)} w_t, (3)

with *w_t* = 2 for rare tokens and 1 otherwise. A standardised logistic regression estimating P(answerable | *s_top*, cov) is fit on dev only, and its threshold *t** maximises dev balanced accuracy.

### E. Baseline detectors

Both baselines are re-pointed at the context rather than at a reference answer, so they receive the same (question, context, response) triples as KGS.

- **Dense-sim** (the embedding-similarity family behind BERTScore in [1]): 1 − min over response sentences of the maximum cosine to any context sentence.
- **Lexical-overlap** (the ROUGE family): 1 − min over response sentences of whole-word unigram precision against the context.

Each baseline's threshold is also tuned on dev.

## V. Dataset Description — KanGround-QA

**Source.** Ten Kannada Wikipedia articles (Hampi, Badami, Aihole, Belur, Halebidu, Shravanabelagola, Gol Gumbaz, Mysore Palace, Srirangapatna, Chitradurga Fort) were retrieved through the MediaWiki TextExtracts API on 2 Dec 2026. They total 90,268 characters after cleaning and are licensed CC BY-SA 4.0; URLs and revision ids are recorded. The source PDF of [1] was not reused because its licence is not stated as open.

**Annotation.** The author wrote all questions and reference answers from the article text; no LLM produced labels. Each answerable item carries a verbatim anchor substring. The builder verifies the anchor and maps it to gold chunks: 84 items have one gold chunk, 4 have two. Each unanswerable item has probe strings that must be absent from the whole corpus. This guard rejected 13 of 35 drafts, two of which turned out to be answerable and were converted.

**Responses.** For each answerable question there are four candidates:

- a supported abstractive answer (the author's paraphrase);
- a supported extractive answer (the evidence sentence);
- a number or entity substitution (FactCC-style [9]);
- an extrinsic addition (a true sentence about another site appended).

Each unanswerable question has one fluent fabricated answer, often true in the world but unsupported by the corpus. A script-validity check rejects perturbations that produce malformed Kannada; it caught and led to fixing two broken substitutions.

**TABLE II. Dataset statistics**

| Item | Count |
|---|---|
| Articles / chunks (500/50) | 10 / 250 (mean 403 chars) |
| Questions (answerable / unanswerable) | 118 (88 / 30) |
| Dev / test questions | 47 (35 / 12) / 71 (53 / 18) |
| Responses: supported abstractive / extractive | 88 / 88 |
| Responses: number / entity substitution | 47 / 41 |
| Responses: extrinsic addition / fabricated | 88 / 30 |
| Hallucinated / total responses | 206 / 382 |

## VI. Experimental Setup

**Software and hardware.** All components run on CPU with NumPy, pandas, scikit-learn and Matplotlib; the full notebook takes about one minute.

**Encoder.** `sentence-transformers` was unavailable in the build environment, so the "dense" encoder in every reported number is the documented offline fallback: character 2–4-gram TF-IDF with truncated SVD (249 dimensions) fit on the corpus. It is character-based and not a proxy for mpnet's behaviour. The notebook switches to mpnet automatically when it is installed.

**Generator.** No LLM was evaluated. Detection and mitigation use the controlled response pool, and a deterministic extractive generator demonstrates the end-to-end path.

**Protocol.** All choices (retriever, λ, θ*, τ_cal, *t**) are made on dev; every reported number is on test. 95 % confidence intervals come from 1,000 bootstrap resamples of questions, so all responses of a question move together.

**Metrics.**

- Retrieval: Recall@{1, 3, 5}, MRR@10.
- Detection: AUROC, AUPRC, and F1/precision/recall/FPR at the dev threshold.
- Abstention: balanced accuracy over answerable and unanswerable questions.
- Mitigation: delivered hallucination rate (hallucinated ÷ delivered), hallucination pass-through, and supported-answer retention.

## VII. Results and Discussion

### A. Retrieval

**TABLE III. Retrieval on test answerable questions (n = 53)**

| Retriever | R@1 | R@3 | R@5 | MRR [95 % CI] |
|---|---|---|---|---|
| Dense (LSA char-n-gram fallback) | 0.830 | 0.925 | 0.943 | 0.886 [0.814, 0.950] |
| RRF (dense + BM25-stem) | 0.792 | 0.868 | 0.943 | 0.849 [0.762, 0.925] |
| BM25, light stems | 0.755 | 0.868 | 0.887 | 0.812 [0.718, 0.903] |
| BM25, whole words | 0.679 | 0.811 | 0.849 | 0.762 [0.659, 0.857] |

Light stemming improves BM25 at every cut-off (MRR 0.762 → 0.812), consistent with agglutination hurting whole-word matching. The character-n-gram encoder is the best single retriever and was selected on dev; fusing it with BM25 did not help here. Because questions were written from the articles, lexical methods are favoured — a bias shared with [1]'s author-written questions. These numbers say nothing about mpnet.

### B. Hallucination detection

**TABLE IV. Detection on the test split (230 responses, 71 questions), thresholds from dev**

| Context | Subset | Detector | AUROC [95 % CI] | AUPRC | F1 | FPR |
|---|---|---|---|---|---|---|
| Retrieved | All | Dense-sim | 0.894 [0.867, 0.924] | 0.909 | 0.825 | 0.349 |
| Retrieved | All | Lexical-overlap | 0.892 [0.861, 0.923] | 0.882 | 0.835 | 0.264 |
| Retrieved | All | **KGS** | **0.934** [0.903, 0.964] | **0.940** | **0.885** | **0.208** |
| Retrieved | Hard | Dense-sim | 0.819 [0.770, 0.871] | 0.667 | 0.714 | 0.349 |
| Retrieved | Hard | Lexical-overlap | 0.828 [0.781, 0.875] | 0.670 | 0.723 | 0.264 |
| Retrieved | Hard | **KGS** | **0.890** [0.836, 0.940] | **0.813** | **0.808** | **0.208** |
| Oracle | All | Dense-sim | 0.912 | 0.928 | 0.834 | 0.321 |
| Oracle | All | Lexical-overlap | 0.918 | 0.914 | 0.867 | 0.274 |
| Oracle | All | **KGS** | **0.973** [0.955, 0.988] | **0.977** | **0.926** | **0.132** |

"Hard" excludes extrinsic additions, which every detector flags. Dense-sim uses the LSA backend. With retrieved context, KGS improves AUROC over the best baseline by 0.040 (paired bootstrap 95 % CI 0.012–0.063; 0.6 % of resamples ≤ 0). The dev-selected λ* = 0.25 weights the critical-token term most. The gap widens with oracle context (0.973 vs 0.918), showing that some KGS errors are inherited from retrieval.

**TABLE V. Share flagged per response type (test, retrieved context)**

| Type (n) | Dense-sim | Lexical | KGS |
|---|---|---|---|
| Number substitution (26) | 0.769 | 0.769 | **1.000** |
| Entity substitution (27) | **0.815** | 0.667 | 0.741 |
| Extrinsic addition (53) | 1.000 | 1.000 | 1.000 |
| Fabricated, unanswerable (18) | **1.000** | **1.000** | 0.944 |
| Supported abstractive — false alarm (53) | 0.585 | 0.453 | **0.340** |
| Supported extractive — false alarm (53) | 0.113 | 0.075 | 0.075 |

Requiring numerals to match exactly catches every number substitution, which both baselines treat as near-identical sentences. Entity substitutions are the main weakness: when the substitute also occurs in the retrieved passage (for example a second station or king mentioned nearby), every token is supported and only relational checking could catch the error. False alarms on paraphrases fall but remain substantial (0.340).

**Ablation (test AUROC, retrieved / oracle).**

| Variant | Retrieved | Oracle |
|---|---|---|
| Full KGS | 0.934 | 0.973 |
| Without the critical-token term (λ = 1) | 0.914 | 0.938 |
| Critical tokens only (λ = 0) | 0.915 | 0.966 |
| Without fuzzy matching | 0.927 | 0.968 |
| Without stemming and fuzzy matching | 0.919 | 0.961 |
| Lexical-overlap baseline | 0.892 | 0.918 |

The critical-token term contributes most; stemming and trigram matching add smaller, consistent gains.

**Why reference-based scores miss these errors.** Whole-word ROUGE-1 F1 against the reference answer averages 0.846 for number substitutions and 0.840 for entity substitutions, against 1.0 for the correct paraphrase. A wrong numeral or name barely moves the score, empirically supporting [1]'s caveat that similarity to a reference does not establish grounding.

### C. Abstention

**TABLE VI. Question-level abstention on test (53 answerable, 18 unanswerable)**

| Rule | Correct abstention | False abstention | Balanced accuracy [95 % CI] |
|---|---|---|---|
| Reference τ = 0.55 (as published) | 0.667 | 0.151 | 0.758 [0.635, 0.880] |
| Reference rule, τ dev-calibrated (0.703) | 0.944 | 0.660 | 0.642 [0.561, 0.722] |
| Proposed gate (LR: top-sim + coverage) | 0.667 | 0.113 | 0.777 [0.651, 0.897] |

The proposed gate gives the best point estimate, but its CI overlaps the published rule's, so we do not claim a significant gain. Simply recalibrating the single cosine threshold on 47 dev questions overfits: it abstains on two-thirds of answerable test questions. The gate relies mostly on query coverage (standardised coefficient 1.33 against 0.08 for the top cosine). The published τ was set for mpnet cosines and happened to suit the fallback encoder reasonably; with a different encoder its scale has no fixed meaning, which is why calibration on held-out data matters.

### D. End-to-end mitigation (comparative analysis)

Each test question is paired with all of its candidate responses, as if the generator had produced each one. This isolates the gating policy from any particular LLM.

**TABLE VII. Gating the test response pool (230 responses: 124 hallucinated, 106 supported)**

| System | Delivered | Delivered hallucination rate [95 % CI] | Pass-through | Supported retention |
|---|---|---|---|---|
| S0 vanilla RAG | 230 | 0.539 [0.522, 0.563] | 1.000 | 1.000 |
| S1 reference rule τ = 0.55 | 186 | 0.516 [0.505, 0.532] | 0.774 | 0.849 |
| S1′ reference rule, τ calibrated | 73 | 0.507 [0.500, 0.522] | 0.298 | 0.340 |
| S2a answerability gate only | 194 | 0.515 [0.505, 0.530] | 0.806 | 0.887 |
| S2b KGS only | 92 | 0.087 [0.037, 0.141] | 0.065 | 0.792 |
| S3 gate + Lexical-overlap verifier | 86 | 0.163 [0.101, 0.213] | 0.113 | 0.679 |
| **S2 gate + KGS (proposed)** | 83 | **0.084** [0.034, 0.141] | **0.056** | 0.717 |

Question-level abstention alone barely changes the delivered hallucination rate, because most hallucinations in the pool answer answerable questions. Response verification is what reduces it. Against the same gate with a lexical verifier, KGS lowers the delivered hallucination rate (0.084 vs 0.163) while retaining more supported answers (0.717 vs 0.679). Fig. 2 (`figures/fig5_roc_riskcov.png`) shows that KGS dominates both baselines along the whole risk–coverage curve.

With the deterministic extractive generator, the end-to-end pipeline contains the annotated key in 60.4 % of answers to answerable test questions. It still delivers answers to 33 % of unanswerable questions, because a sentence copied from context is grounded even when it does not answer the question. KGS checks support, not relevance; the answerability gate must handle that case.

## VIII. Limitations

1. **Controlled responses.** Hallucinations are synthetic perturbations and author-written fabrications, not labelled LLM outputs; real error distributions may differ. The notebook includes an Ollama path with [1]'s decoding settings, but no LLM result is reported.
2. **Annotation.** There is a single annotator (the author), with question wording close to article wording; no inter-annotator agreement was measured.
3. **Scale.** The benchmark has 118 questions; the 18 unanswerable test questions give wide abstention CIs.
4. **Encoder.** All stored numbers use the LSA fallback; mpnet and IndicSBERT results require re-running the notebook.
5. **Stemmer.** The hand-written suffix list misses some forms (e.g. the honorific *-ರವರು* in "ದಬೂಲ್ರವರು"), which causes false alarms. We did not tune it on test errors.
6. **No relational verification.** KGS cannot detect swaps between entities that both occur in the context.

## IX. Conclusion and Future Work

Keeping the Kannada heritage RAG pipeline of [1] unchanged, we added the measurements its authors identified as missing and a small, training-free grounding verifier. On a new licence-clean Kannada benchmark, KGS ranks unsupported responses better than the embedding-similarity and surface-overlap metric families used in [1]; its clearest gain is on numeral errors. Combined with an answerability gate, it cuts the delivered hallucination rate of a controlled response pool from 0.516 to 0.084 at 71.7 % retention of supported answers.

Future work:

- collect human-labelled outputs from Kannada-capable LLMs on the same questions;
- compare mpnet, IndicSBERT and MuRIL retrieval;
- train a Kannada NLI or token-level detector on KanGround-style perturbations to handle relational errors;
- extend the benchmark to [1]'s OCR'd heritage documents once their licence permits.

**Reproducibility.** Code (MIT), data (CC BY-SA 4.0), the executed notebook, `results/summary.json` and all figures are in the project bundle. `python tools/make_notebook.py` regenerates every number in this paper.

## References

[1] Raghudathesh G. P., Ashirvad B. M., Suhas Nayak M., Dhanalakshmi D., and Prathviraj N., "A Kannada centric retrieval augmented generation system for Karnataka heritage knowledge access," *Discover Artificial Intelligence*, vol. 6, art. 1762, 2026, doi: 10.1007/s44163-026-02641-x.
[2] P. Prasanjith, P. B. More, A. Kunchukuttan, and R. Dabre, "IndicRAGSuite: Large-scale datasets and a benchmark for Indian language RAG systems," arXiv:2506.01615, 2025.
[3] H. Terdalkar, K. Bhojani, A. Dongare, and O. A. Behera, "BHRAM-IL: A benchmark for hallucination recognition and assessment in multiple Indian languages," in *Proc. 1st Workshop BHASHA*, Mumbai, India, 2025, pp. 102–116.
[4] R. Vázquez *et al.*, "SemEval-2025 Task 3: Mu-SHROOM, the multilingual shared-task on hallucinations and related observable overgeneration mistakes," in *Proc. 19th Int. Workshop on Semantic Evaluation (SemEval-2025)*, Vienna, Austria, 2025.
[5] G. K. Shahi *et al.*, "Overview of the first shared task on prompt recovery for misinformation detection (PROMID 2025)," in *Working Notes of FIRE 2025*, CEUR-WS, vol. 4173, 2025.
[6] Á. Kovács and G. Recski, "LettuceDetect: A hallucination detection framework for RAG applications," arXiv:2502.17125, 2025.
[7] F. Thoresen and D. S. Smart, "A multilingual hallucination benchmark: MultiWikiQHalluA," arXiv:2605.02504, 2026.
[8] C. Niu *et al.*, "RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models," in *Proc. 62nd Annu. Meeting ACL*, 2024.
[9] W. Kryściński, B. McCann, C. Xiong, and R. Socher, "Evaluating the factual consistency of abstractive text summarization," in *Proc. EMNLP*, 2020.
[10] N. Chirkova, D. Rau, H. Déjean, T. Formal, S. Clinchant, and V. Nikoulina, "Retrieval-augmented generation in multilingual settings," in *Proc. 1st Workshop KnowLLM*, ACL, 2024, pp. 177–188.
[11] S. Khanuja *et al.*, "MuRIL: Multilingual representations for Indian languages," arXiv:2103.10730, 2021.
[12] S. Deode, J. Gadre, A. Kajale, A. Joshi, and R. Joshi, "L3Cube-IndicSBERT: A simple approach for learning cross-lingual sentence representations using multilingual BERT," in *Proc. PACLIC 37*, 2023.
[13] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Found. Trends Inf. Retr.*, vol. 3, no. 4, pp. 333–389, 2009.
[14] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in *Proc. 32nd ACM SIGIR*, 2009.
[15] "Hybrid retrieval for government scheme search in English and Marathi," arXiv:2611.26514, 2026.
[16] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. NeurIPS*, vol. 33, 2020, pp. 9459–9474.
[17] L. Huang *et al.*, "A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions," *ACM Trans. Inf. Syst.*, vol. 43, no. 2, 2025.
[18] J. Maynez, S. Narayan, B. Bohnet, and R. McDonald, "On faithfulness and factuality in abstractive summarization," in *Proc. 58th Annu. Meeting ACL*, 2020, pp. 1906–1919.
[19] Wikipedia contributors, Kannada Wikipedia articles (ten titles listed in the dataset card), CC BY-SA 4.0, accessed 2 Dec. 2026.
