"""
Search the SOP manual: the retrieval part of RAG.

Three ways to search, so you can compare them:
  - vector:  embed the question and find chunks with the most similar meaning
  - keyword: count shared words, which is good at exact terms like "Schedule H1" or "COD"
  - hybrid:  a mix of both (the default), usually the most reliable

With about 100 chunks, a plain Python loop is fast enough: no vector database needed.
For tens of thousands of chunks you'd use pgvector or a vector store instead.
"""

import math
import os
import re

import httpx
from fastapi import HTTPException

from app.db import fetch_all

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm")
VECTOR_WEIGHT = 0.7

STOPWORDS = set("""a an the and or of to in on for is are was were be been can could should would what which who when
where how do does did if it its this that with from by at as not no any our your their there than then into about
must may will customer customers order orders""".split())

_chunks: list[dict] | None = None


def chunks() -> list[dict]:
    """Load all chunks once and keep them in memory."""
    global _chunks
    if _chunks is None:
        try:
            _chunks = fetch_all("SELECT id, page, section, content, embedding FROM sop_chunks ORDER BY id")
        except Exception:
            raise HTTPException(status_code=503, detail="The SOP manual isn't indexed. Run scripts/index_sop.py.")
        for c in _chunks:
            c["norm"] = math.sqrt(sum(x * x for x in c["embedding"])) or 1.0
            c["words"] = set(words(c["section"] + " " + c["content"]))
    return _chunks


def reload():
    global _chunks
    _chunks = None


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9%]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def embed_query(text: str) -> list[float]:
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": [text]}, timeout=60)
    except httpx.ConnectError:
        raise RuntimeError(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        raise RuntimeError(f"Embedding model '{EMBED_MODEL}' not found. Run: ollama pull {EMBED_MODEL}")
    r.raise_for_status()
    return r.json()["embeddings"][0]


def cosine(a: list[float], b: list[float], b_norm: float) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    a_norm = math.sqrt(sum(x * x for x in a)) or 1.0
    return dot / (a_norm * b_norm)


def search(query: str, k: int = 4, mode: str = "hybrid") -> list[dict]:
    if mode not in ("vector", "keyword", "hybrid"):
        raise HTTPException(status_code=422, detail="mode must be vector, keyword or hybrid")
    cs = chunks()
    q_words = set(words(query))
    q_vec = embed_query(query) if mode != "keyword" else None

    scored = []
    for c in cs:
        kw = len(q_words & c["words"]) / (len(q_words) or 1)
        vec = cosine(q_vec, c["embedding"], c["norm"]) if q_vec else 0.0
        score = {"vector": vec, "keyword": kw, "hybrid": VECTOR_WEIGHT * vec + (1 - VECTOR_WEIGHT) * kw}[mode]
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"page": c["page"], "section": c["section"], "text": c["content"], "score": round(s, 3)}
            for s, c in scored[:k]]
