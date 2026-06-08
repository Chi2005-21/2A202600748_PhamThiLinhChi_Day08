"""
local_index.py — Shared index singleton for all tasks.

Loads TF-IDF embeddings + BM25 index from disk.
Used by task4–task10 and evaluation pipeline.
"""
from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
STANDARDIZED_DIR = DATA_DIR / "standardized"
INDEX_DIR = DATA_DIR / "index"

# ── Globals (loaded once) ─────────────────────────────────────────────────
_CHUNKS: list[dict] | None = None
_EMBEDDINGS: list[list[float]] | None = None
_VOCAB: dict[str, int] | None = None
_BM25 = None
_DOCS: dict[str, dict] | None = None


# ── Tokenizer ────────────────────────────────────────────────────────────
def tokenize(text: str) -> list[str]:
    """Simple Vietnamese-friendly tokenizer: lowercase + word boundary split."""
    return re.findall(r"\b[\w]+\b", text.lower())


# ── Index loader ──────────────────────────────────────────────────────────
def _load_index() -> None:
    global _CHUNKS, _EMBEDDINGS, _VOCAB, _BM25, _DOCS

    if _CHUNKS is not None:
        return

    if not (INDEX_DIR / "index.json").exists():
        _bootstrap_index()

    with open(INDEX_DIR / "index.json", encoding="utf-8") as f:
        idx = json.load(f)
    with open(INDEX_DIR / "embeddings.pkl", "rb") as f:
        emb = pickle.load(f)

    _CHUNKS = idx["chunks"]
    _VOCAB = idx["vocab"]
    _EMBEDDINGS = emb["embeddings"]

    try:
        from rank_bm25 import BM25Okapi
        _BM25 = BM25Okapi([tokenize(c["content"]) for c in _CHUNKS])
    except ImportError:
        _BM25 = None

    _DOCS = {}
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        _DOCS[md_file.name] = {
            "content": content,
            "metadata": {
                "source": md_file.name,
                "source_label": md_file.stem,
                "type": "legal" if "legal" in str(md_file) else "news",
            },
        }


def _bootstrap_index() -> None:
    """Build index from standardized docs if not present."""
    from src.task4_chunking_indexing import task4_chunking_indexing
    task4_chunking_indexing()


# ── Public accessors ──────────────────────────────────────────────────────
def get_chunks() -> list[dict]:
    _load_index()
    return _CHUNKS  # type: ignore[return-value]


def get_embeddings() -> list[list[float]]:
    _load_index()
    return _EMBEDDINGS  # type: ignore[return-value]


def get_vocab() -> dict[str, int]:
    _load_index()
    return _VOCAB  # type: ignore[return-value]


def get_bm25():
    _load_index()
    return _BM25


def get_docs() -> dict[str, dict]:
    _load_index()
    return _DOCS  # type: ignore[return-value]


def ensure_chunks() -> list[dict]:
    """Convenience: return chunks, building index if needed."""
    _load_index()
    return _CHUNKS  # type: ignore[return-value]


def embed_query(query: str) -> list[float]:
    """Embed query using same TF-IDF vocab as corpus."""
    _load_index()
    tokens = tokenize(query)
    vocab = _VOCAB
    vec = [0.0] * len(vocab)
    tf: dict[str, int] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    for t, count in tf.items():
        if t in vocab:
            vec[vocab[t]] = count / len(tokens) if tokens else 0.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]