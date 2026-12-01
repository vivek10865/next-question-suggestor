"""Step 3: embed every child chunk with Gemini, cached in SQLite so re-runs only pay for new text."""

import hashlib
import sqlite3

import numpy as np

from common import (CACHE_FILE, CHILD_FILE, DIMENSIONS, EMBEDDING_MODEL, INDEX_FILE, VECTOR_FILE,
                    embed, gemini_client, read_jsonl, write_jsonl)


def load_children():
    children = read_jsonl(CHILD_FILE)
    if not children:
        raise ValueError("No child records found")
    for number, child in enumerate(children, start=1):
        for field in ("child_id", "parent_id", "text"):
            if not child.get(field):
                raise ValueError(f"Missing '{field}' in line {number}")
    if len({c["child_id"] for c in children}) != len(children):
        raise ValueError("Duplicate child_id values found")
    return children


def main():
    children = load_children()
    client = gemini_client()
    print(f"Child chunks: {len(children)} | Model: {EMBEDDING_MODEL} | Dimensions: {DIMENSIONS}")

    vectors, hits = [], 0
    with sqlite3.connect(CACHE_FILE) as db:
        db.execute("CREATE TABLE IF NOT EXISTS embedding_cache (cache_key TEXT PRIMARY KEY, "
                   "model TEXT NOT NULL, dimensions INTEGER NOT NULL, embedding BLOB NOT NULL)")

        for position, child in enumerate(children, start=1):
            text = child["text"].strip()
            key = hashlib.sha256(f"{EMBEDDING_MODEL}|{DIMENSIONS}|{text}".encode("utf-8")).hexdigest()
            row = db.execute("SELECT embedding FROM embedding_cache WHERE cache_key = ?", (key,)).fetchone()
            vector = np.frombuffer(row[0], dtype=np.float32) if row else None

            if vector is not None and len(vector) == DIMENSIONS:
                hits += 1
                status = "CACHE"
            else:
                vector = embed(client, text, "RETRIEVAL_DOCUMENT")
                db.execute("INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?, ?)",
                           (key, EMBEDDING_MODEL, DIMENSIONS, vector.astype(np.float32).tobytes()))
                db.commit()  # commit per row so a crash keeps the embeddings already paid for
                status = "GEMINI"

            vectors.append(vector)
            print(f"[{position}/{len(children)}] {child['child_id']} | {status}")

    matrix = np.stack(vectors).astype(np.float32)
    np.save(VECTOR_FILE, matrix)
    write_jsonl(INDEX_FILE, children)
    print(f"\nNew API calls: {len(children) - hits} | Cache hits: {hits} | Vectors: {matrix.shape}")


if __name__ == "__main__":
    main()
