"""Shared configuration for the RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# Base project folders used by the ingest, retrieval, and result scripts.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
NEW_ITEMS_DIR = DATA_DIR / "new_items"
QUERIES_DIR = DATA_DIR / "queries"
RESULTS_DIR = PROJECT_ROOT / "results"

# Separate on-disk stores keep the starter corpus and added items isolated.
CHROMA_STARTER_PATH = str(PROJECT_ROOT / "chroma_text")
CHROMA_NEW_PATH = str(PROJECT_ROOT / "chroma_text_new")

STARTER_COLLECTION = "wiki_starter"
NEW_COLLECTION = "wiki_new_items"


# Candidate Wikipedia datasets for the starter corpus.
# The script tries them in order so it can still run if one snapshot is unavailable.
HF_DATASET_CANDIDATES = [
    ("wikimedia/wikipedia", "20231101.simple"),
    ("wikimedia/wikipedia", "20240501.simple"),
    ("wikipedia", "20220301.simple"),
]

# Number and size limits for starter Wikipedia passages.
STARTER_CORPUS_SIZE = 5000
MIN_PASSAGE_CHARS = 200
MAX_PASSAGE_CHARS = 1500


# Embedding model shared by ingestion, new items, and queries.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDING_BATCH_SIZE = 64


# Retrieval settings required by the assignment.
TOP_K = 4
DISTANCE_METRIC = "cosine"


@dataclass
class GeneratorConfig:
    """Settings for the OpenAI-compatible chat endpoint."""

    base_url: str = field(
        default_factory=lambda: os.environ.get(
            "GENERATOR_BASE_URL", "http://localhost:11434/v1"
        )
    )
    api_key: str = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY", "ollama")
    )
    model: str = field(
        default_factory=lambda: os.environ.get(
            "GENERATOR_MODEL", "llama3.2:3b"
        )
    )
    temperature: float = 0.0
    max_tokens: int = 400
    request_timeout: float = 120.0


GENERATOR = GeneratorConfig()


def describe() -> str:
    """Return the active configuration as a readable log string."""
    return (
        f"Embedding model : {EMBEDDING_MODEL_NAME}\n"
        f"Generator model : {GENERATOR.model} via {GENERATOR.base_url}\n"
        f"Top-k           : {TOP_K}\n"
        f"Distance        : {DISTANCE_METRIC}\n"
        f"Starter corpus  : {CHROMA_STARTER_PATH} (collection '{STARTER_COLLECTION}')\n"
        f"Added items     : {CHROMA_NEW_PATH} (collection '{NEW_COLLECTION}')"
    )
