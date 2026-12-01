"""Paths, settings and helpers shared by every pipeline step."""

import json
import os
import sys
import time
from pathlib import Path

import truststore
truststore.inject_into_ssl()  # use the OS certificate store (corporate proxies)

# Windows pipes default to cp1252, which crashes on model output like "‑".
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
DATA_DIR = BASE_DIR / "data" / "processed"
PARENT_FILE = DATA_DIR / "parents.jsonl"
CHILD_FILE = DATA_DIR / "children.jsonl"
INDEX_FILE = DATA_DIR / "embedding_index.jsonl"
VECTOR_FILE = DATA_DIR / "child_embeddings.npy"
CACHE_FILE = DATA_DIR / "embedding_cache.sqlite3"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "2000"))
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "60"))
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "1"))


def gemini_client():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY missing in .env")
    return genai.Client(api_key=GEMINI_API_KEY)


def embed(client, text, task_type, retries=8):
    """Unit-length Gemini embedding. task_type: RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY."""
    for attempt in range(1, retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL, contents=text,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIMENSIONS))
            if not response.embeddings:
                raise ValueError("Gemini returned no embedding")
            vector = np.asarray(response.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if vector.shape != (DIMENSIONS,) or norm == 0 or not np.isfinite(norm):
                raise ValueError(f"Invalid embedding, shape {vector.shape}")
            return vector / norm
        except Exception as error:
            if attempt == retries:
                raise
            # The free tier allows 30,000 embedding tokens a minute; wait for the window to reset.
            delay = 20 if "RESOURCE_EXHAUSTED" in str(error) else 2
            print(f"  Embedding attempt {attempt} failed, retrying in {delay} seconds...")
            time.sleep(delay)


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
