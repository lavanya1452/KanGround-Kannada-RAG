# -*- coding: utf-8 -*-
"""Recursive character splitter with a Kannada-aware separator hierarchy.

Re-implements the behaviour of LangChain's RecursiveCharacterTextSplitter as configured in
the reference paper [1] (500 chars, 50 overlap; paragraph -> line -> sentence (Latin '.',
danda '।', double danda '॥') -> word -> hard cut) without the LangChain dependency, and
additionally returns the character offset of every chunk so that gold evidence can be
located exactly.
"""
SEPARATORS = ["\n\n", "\n", "॥", "।", ". ", " ", ""]


def _split_keep(text, sep):
    if sep == "":
        return list(text)
    parts = text.split(sep)
    out = [p + sep for p in parts[:-1]] + [parts[-1]]
    return [p for p in out if p]


def _recursive(text, size, seps):
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s == "" or s in text), "")
    rest = seps[seps.index(sep) + 1:] if sep in seps else []
    pieces = []
    for p in _split_keep(text, sep):
        pieces.extend([p] if len(p) <= size else _recursive(p, size, rest or [""]))
    return pieces


def recursive_split(text, chunk_size=500, overlap=50):
    """Return list of (start_offset, chunk_text)."""
    pieces = _recursive(text, chunk_size, SEPARATORS)
    chunks, cur, cur_start, pos = [], "", 0, 0
    for p in pieces:
        if cur and len(cur) + len(p) > chunk_size:
            chunks.append((cur_start, cur))
            # start next chunk with an overlap tail of the previous one (on a space if possible)
            tail = cur[-overlap:] if overlap else ""
            sp = tail.find(" ")
            tail = tail[sp + 1:] if 0 <= sp < len(tail) - 1 else tail
            cur_start = cur_start + len(cur) - len(tail)
            cur = tail
        if not cur:
            cur_start = pos
        cur += p
        pos += len(p)
    if cur.strip():
        chunks.append((cur_start, cur))
    out = []
    for s, c in chunks:
        lead = len(c) - len(c.lstrip())
        c2 = c.strip()
        if len(c2) >= 20:
            out.append((s + lead, c2))
    return out
