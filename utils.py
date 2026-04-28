"""Small shared helpers for ingestion, retrieval, generation, and reporting."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from sentence_transformers import SentenceTransformer

import config


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the embedding model once and reuse it for the whole process."""
    return SentenceTransformer(config.EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert text strings into embedding vectors."""
    if not texts:
        return []
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return vectors.tolist()


_WS_RE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Normalize whitespace in a string."""
    return _WS_RE.sub(" ", text).strip()


def first_two_sentences(text: str) -> str:
    """Extract the first two sentences for compact results tables."""
    if not text:
        return ""

    # Protect common abbreviations before splitting on sentence endings.
    protected = text
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "U.S.", "U.K.", "e.g.", "i.e.", "vs."):
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))

    parts = re.split(r"(?<=[.!?])\s+", protected, maxsplit=2)
    snippet = " ".join(parts[:2]) if parts else protected
    return snippet.replace("<DOT>", ".").strip()


def short(text: str, width: int = 120) -> str:
    """Trim long text so markdown tables stay readable."""
    text = clean(text)
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def load_queries(path: str | Path) -> list[dict]:
    """Load query definitions from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}")
    return data


def _escape_md(cell: str) -> str:
    """Keep markdown table cells on one line."""
    return clean(cell).replace("|", "\\|")


def write_markdown_table(
    path: str | Path,
    header: list[str],
    rows: Iterable[list[str]],
    title: str | None = None,
    preamble: str | None = None,
) -> None:
    """Write one markdown table to a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    if title:
        lines.append(f"# {title}\n")
    if preamble:
        lines.append(preamble.rstrip() + "\n")

    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in rows:
        assert len(row) == len(header), (
            f"row has {len(row)} cells but header has {len(header)}"
        )
        lines.append("| " + " | ".join(_escape_md(c) for c in row) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_sources(hits: list[dict], show_origin: bool = False) -> str:
    """Format retrieved sources for the results table."""
    lines = []
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata") or {}
        title = meta.get("title", "?")
        url = meta.get("url", "")
        origin = meta.get("origin", "starter")
        score = h.get("similarity", 0.0)
        tag = f" ({origin})" if show_origin else ""
        lines.append(f"[{i}] {title}{tag} — {url} (sim={score:.3f})")
    return "<br>".join(lines)


__all__ = [
    "get_embedder",
    "embed_texts",
    "clean",
    "short",
    "first_two_sentences",
    "load_queries",
    "write_markdown_table",
    "format_sources",
]
