"""Hybrid retrieval: Gemini semantic search + BM25, fused with RRF, diversified with MMR."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from common import DIMENSIONS, INDEX_FILE, PARENT_FILE, VECTOR_FILE, embed, gemini_client, read_jsonl

SEMANTIC_TOP_K = 20
BM25_TOP_K = 20
RRF_K = 60
FINAL_TOP_K = 5
MMR_LAMBDA = 0.7


def tokenize(text):
    text = re.sub(r"cut[\s\-‐-―]*off", "cutoff", text.lower())  # "cut-off" = "cutoff"
    return re.findall(r"\b\w+\b", text)


def load_resources():
    """Returns (gemini_client, children, parent_map, vectors, bm25)."""
    children = read_jsonl(INDEX_FILE)
    parent_map = {parent["parent_id"]: parent for parent in read_jsonl(PARENT_FILE)}
    vectors = np.load(VECTOR_FILE).astype(np.float32)

    # These catch stale files, e.g. chunker.py re-run without embedder.py.
    if not children:
        raise ValueError("No child chunks found. Run extractor, chunker and embedder first.")
    if vectors.shape != (len(children), DIMENSIONS):
        raise ValueError(f"Vector/index mismatch: expected {(len(children), DIMENSIONS)}, "
                         f"got {vectors.shape}. Re-run embedder.py.")
    orphans = [c["child_id"] for c in children if c["parent_id"] not in parent_map]
    if orphans:
        raise ValueError(f"Children without a parent, e.g. {orphans[0]}. Re-run chunker.py and embedder.py.")

    bm25 = BM25Okapi([tokenize(child["text"]) for child in children])
    print(f"Loaded children: {len(children)} | parents: {len(parent_map)} | vectors: {vectors.shape}")
    return gemini_client(), children, parent_map, vectors, bm25


def retrieve(query, client, children, parent_map, vectors, bm25, sources=None):
    """Top chunks for the query, at most one child per parent, each with its parent's text.

    sources: optional set of file names; only chunks from those files are searched.
    """
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty")
    allowed = np.ones(len(children), dtype=bool) if sources is None else np.array(
        [child.get("source") in sources for child in children])

    # Vectors are unit length, so the dot product is cosine similarity.
    cosine = np.where(allowed, vectors @ embed(client, query, "RETRIEVAL_QUERY"), -np.inf)
    semantic = np.argsort(-cosine, kind="stable")[:SEMANTIC_TOP_K]
    semantic = semantic[allowed[semantic]]  # fewer than SEMANTIC_TOP_K allowed chunks
    bm25_scores = np.where(allowed, bm25.get_scores(tokenize(query)), 0)
    keyword = sorted(np.flatnonzero(bm25_scores > 0), key=lambda i: (-bm25_scores[i], i))[:BM25_TOP_K]

    # Reciprocal rank fusion.
    fused = {}
    for ranking in (semantic, keyword):
        for rank, index in enumerate(ranking, start=1):
            fused[int(index)] = fused.get(int(index), 0.0) + 1.0 / (RRF_K + rank)
    ranked = sorted(fused, key=lambda i: (-fused[i], i))
    best = fused[ranked[0]]

    # Keep the best-ranked child of each parent.
    candidates, seen = [], set()
    for index in ranked:
        if children[index]["parent_id"] not in seen:
            seen.add(children[index]["parent_id"])
            candidates.append(index)

    # Maximum marginal relevance: trade relevance against similarity to what is already picked.
    selected = []
    while candidates and len(selected) < FINAL_TOP_K:
        def mmr(i):
            redundancy = max((float(vectors[i] @ vectors[j]) for j in selected), default=0.0)
            return MMR_LAMBDA * fused[i] / best - (1 - MMR_LAMBDA) * redundancy
        pick = max(candidates, key=mmr)
        selected.append(pick)
        candidates.remove(pick)

    results = []
    for index in selected:
        child = children[index]
        parent = parent_map[child["parent_id"]]
        results.append({
            "child_id": child["child_id"], "parent_id": child["parent_id"],
            "source": child.get("source"), "source_type": child.get("source_type"),
            "child_text": child["text"], "parent_text": parent["text"],
            "page_start": child.get("page_start"), "page_end": child.get("page_end"),
            "parent_page_start": parent.get("page_start"), "parent_page_end": parent.get("page_end"),
            "relevance_score": fused[index] / best,
        })
    return results
