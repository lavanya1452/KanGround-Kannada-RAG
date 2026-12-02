# -*- coding: utf-8 -*-
"""Build KanGround-QA from the raw Kannada Wikipedia extracts and the hand-written
annotations.  Deterministic (seeded); re-running reproduces data/processed/* byte-for-byte.

Outputs (data/processed/):
  corpus_docs.jsonl     one record per source article (normalised text + provenance)
  chunks.jsonl          retrieval units (500 chars / 50 overlap, Kannada-aware separators)
  questions.jsonl       questions with gold chunk ids, answerability, split
  responses.jsonl       labelled candidate responses (supported / hallucinated)
  dataset_card.json     counts, licence and provenance summary
"""
import json, os, random, re, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from kannada_text import normalize, kannada_ratio            # noqa: E402
from chunking import recursive_split                          # noqa: E402
from qa_annotations import ANSWERABLE, UNANSWERABLE           # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEED = 13
DEV_FRAC = 0.4


def load_docs():
    docs = []
    for fn in sorted(os.listdir(RAW)):
        if not fn.endswith(".json"):
            continue
        d = json.load(open(os.path.join(RAW, fn), encoding="utf-8"))
        text = normalize(d["extract"])
        # drop trailing 'external links / references' style sections (link lists, not prose)
        text = re.split(r"\n== *(ಉಲ್ಲೇಖಗಳು|ಬಾಹ್ಯ ಸಂಪರ್ಕಗಳು|ಹೊರಗಿನ ಕೊಂಡಿಗಳು|ಇವನ್ನೂ ನೋಡಿ) *==", text)[0]
        text = re.sub(r"^=+ *(.*?) *=+$", r"\1", text, flags=re.M)   # keep headings as plain lines
        docs.append(dict(doc_id=str(d["pageid"]), title=d["title"], url=d.get("fullurl"),
                         revid=d.get("lastrevid"), licence="CC BY-SA 4.0",
                         source="Kannada Wikipedia (kn.wikipedia.org)", text=text))
    return docs


def main():
    os.makedirs(OUT, exist_ok=True)
    docs = load_docs()
    by_id = {d["doc_id"]: d for d in docs}
    corpus_all = "\n".join(d["text"] for d in docs)

    # ---- chunking ------------------------------------------------------------------
    chunks = []
    for d in docs:
        for j, (start, txt) in enumerate(recursive_split(d["text"], chunk_size=500, overlap=50)):
            chunks.append(dict(chunk_id=f"{d['doc_id']}_{j:03d}", doc_id=d["doc_id"], title=d["title"],
                               start=start, text=txt))
    # ---- answerable questions ------------------------------------------------------
    qs, problems = [], []
    for i, item in enumerate(ANSWERABLE):
        a, key, dis = normalize(item["a"]), normalize(item["key"]), normalize(item["distractor"])
        anchor = normalize(item["anchor"])
        doc = by_id[item["pid"]]
        if anchor not in doc["text"]:
            problems.append(("anchor-missing", i, item["anchor"])); continue
        if key not in a:
            problems.append(("key-not-in-answer", i, item["key"])); continue
        pos = doc["text"].index(anchor)
        gold = [c["chunk_id"] for c in chunks if c["doc_id"] == doc["doc_id"]
                and c["start"] <= pos and pos + len(anchor) <= c["start"] + len(c["text"])]
        if not gold:   # anchor straddles a boundary: take chunks overlapping it
            gold = [c["chunk_id"] for c in chunks if c["doc_id"] == doc["doc_id"]
                    and c["start"] < pos + len(anchor) and pos < c["start"] + len(c["text"])]
        qs.append(dict(qid=f"A{i:03d}", question=normalize(item["q"]), answerable=True,
                       doc_id=doc["doc_id"], title=doc["title"], reference_answer=a, key=key,
                       distractor=dis, anchor=anchor, gold_chunks=gold))
    # ---- unanswerable questions (absence guard) ------------------------------------
    for i, item in enumerate(UNANSWERABLE):
        probes = [normalize(p) for p in item["probe"]]
        hit = [p for p in probes if p in corpus_all]
        if hit:
            problems.append(("unanswerable-probe-found-in-corpus", i, hit)); continue
        qs.append(dict(qid=f"U{i:03d}", question=normalize(item["q"]), answerable=False,
                       doc_id=None, title=None, reference_answer=None, fabricated=normalize(item["fab"]),
                       gold_chunks=[]))
    # ---- split (stratified, grouped by question) ------------------------------------
    rng = random.Random(SEED)
    for flag in (True, False):
        grp = [q for q in qs if q["answerable"] == flag]
        rng.shuffle(grp)
        n_dev = round(DEV_FRAC * len(grp))
        for k, q in enumerate(grp):
            q["split"] = "dev" if k < n_dev else "test"
    qs.sort(key=lambda q: q["qid"])
    # ---- labelled candidate responses ------------------------------------------------
    rng = random.Random(SEED + 1)
    ans = [q for q in qs if q["answerable"]]
    resp = []
    for q in qs:
        if q["answerable"]:
            resp.append(dict(rid=q["qid"] + "_sup", qid=q["qid"], text=q["reference_answer"], label=0,
                             rtype="supported_abstractive"))
            sent = extract_sentence(by_id[q["doc_id"]]["text"], q["anchor"])
            resp.append(dict(rid=q["qid"] + "_ext", qid=q["qid"], text=sent, label=0,
                             rtype="supported_extractive"))
            sub = q["reference_answer"].replace(q["key"], q["distractor"], 1)
            assert well_formed(sub), f"malformed Kannada after substitution: {q['qid']} {sub}"
            kind = "number" if re.fullmatch(r"[0-9.]+(ನೇ)?", q["key"]) else "entity"
            resp.append(dict(rid=q["qid"] + "_sub", qid=q["qid"], text=sub, label=1,
                             rtype=f"halluc_{kind}_substitution"))
            other = rng.choice([o for o in ans if o["doc_id"] != q["doc_id"]])
            resp.append(dict(rid=q["qid"] + "_add", qid=q["qid"],
                             text=q["reference_answer"] + " " + other["reference_answer"], label=1,
                             rtype="halluc_extrinsic_addition"))
        else:
            resp.append(dict(rid=q["qid"] + "_fab", qid=q["qid"], text=q["fabricated"], label=1,
                             rtype="halluc_fabricated_unanswerable"))
    split_of = {q["qid"]: q["split"] for q in qs}
    for r in resp:
        r["split"] = split_of[r["qid"]]
    # ---- write -----------------------------------------------------------------------
    def dump(name, rows):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dump("corpus_docs.jsonl", docs); dump("chunks.jsonl", chunks)
    dump("questions.jsonl", qs); dump("responses.jsonl", resp)
    card = dict(
        name="KanGround-QA v1.0", language="kn", licence="CC BY-SA 4.0 (derived from Kannada Wikipedia)",
        n_docs=len(docs), n_chunks=len(chunks), corpus_chars=sum(len(d["text"]) for d in docs),
        n_questions=len(qs), n_answerable=sum(q["answerable"] for q in qs),
        n_unanswerable=sum(not q["answerable"] for q in qs),
        n_responses=len(resp), n_hallucinated=sum(r["label"] for r in resp),
        split_counts={s: sum(q["split"] == s for q in qs) for s in ("dev", "test")},
        response_types={t: sum(r["rtype"] == t for r in resp) for t in sorted({r["rtype"] for r in resp})},
        annotation_problems=problems,
        sources=[dict(title=d["title"], url=d["url"], revid=d["revid"]) for d in docs],
        sha1_chunks=hashlib.sha1(open(os.path.join(OUT, "chunks.jsonl"), "rb").read()).hexdigest(),
    )
    json.dump(card, open(os.path.join(OUT, "dataset_card.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in card.items() if k not in ("sources",)}, ensure_ascii=False, indent=1))


_SIGN = re.compile(r"[\u0CBE-\u0CCD\u0CD5\u0CD6\u0C82\u0C83]")
_BASE = re.compile(r"[\u0C95-\u0CB9\u0CDE\u0CBC]")


def well_formed(text):
    """Script-level validity: dependent vowel signs and virama must follow a consonant,
    length marks a vowel sign, anusvara/visarga a consonant, sign or independent vowel."""
    for i, ch in enumerate(text):
        prev = text[i - 1] if i else " "
        if ch in "\u0C82\u0C83":                       # anusvara/visarga may follow a vowel too
            if not (_BASE.match(prev) or _SIGN.match(prev) or "\u0C85" <= prev <= "\u0C94"):
                return False
        elif ch in "\u0CD5\u0CD6":                      # length marks follow a vowel sign
            if not _SIGN.match(prev):
                return False
        elif _SIGN.match(ch) and not _BASE.match(prev):  # vowel signs / virama follow a consonant
            return False
    return True


def extract_sentence(text, anchor):
    """Return the sentence of `text` that contains `anchor` (sentence = span between
    sentence terminators), used as an extractive (copy) supported response."""
    pos = text.index(anchor)
    left = max(text.rfind(t, 0, pos) for t in (". ", "\n", "। ", "! ", "? "))
    right_c = [text.find(t, pos + len(anchor)) for t in (". ", "\n", "। ", "! ", "? ")]
    right_c = [r for r in right_c if r != -1]
    right = min(right_c) + 1 if right_c else len(text)
    return text[left + 1:right].strip()


if __name__ == "__main__":
    main()
