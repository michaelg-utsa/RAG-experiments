"""Dense retrieval over one or more local NumPy-backed collections."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

import config
from utils import embed_texts


class LocalCollection:
    """Small persistent collection with a Chroma-like API."""

    def __init__(self, root: str, name: str):
        self.name = name
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)

        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._emb: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._load()

    @property
    def _emb_path(self) -> Path:
        return self.dir / "embeddings.npy"

    @property
    def _ids_path(self) -> Path:
        return self.dir / "ids.json"

    @property
    def _docs_path(self) -> Path:
        return self.dir / "documents.json"

    @property
    def _metas_path(self) -> Path:
        return self.dir / "metadatas.json"

    def _load(self) -> None:
        """Load collection files from disk when they already exist."""
        if not (self._emb_path.exists()
                and self._ids_path.exists()
                and self._docs_path.exists()
                and self._metas_path.exists()):
            return

        self._emb = np.load(self._emb_path)
        self._ids = json.loads(self._ids_path.read_text(encoding="utf-8"))
        self._docs = json.loads(self._docs_path.read_text(encoding="utf-8"))
        self._metas = json.loads(self._metas_path.read_text(encoding="utf-8"))

        assert len(self._ids) == len(self._docs) == len(self._metas) == self._emb.shape[0], (
            f"corrupt collection '{self.name}': "
            f"ids={len(self._ids)}, docs={len(self._docs)}, "
            f"metas={len(self._metas)}, emb={self._emb.shape[0]}"
        )

    def _save(self) -> None:
        """Persist the collection arrays and metadata to disk."""
        np.save(self._emb_path, self._emb)
        self._ids_path.write_text(json.dumps(self._ids), encoding="utf-8")
        self._docs_path.write_text(json.dumps(self._docs), encoding="utf-8")
        self._metas_path.write_text(json.dumps(self._metas), encoding="utf-8")

    def count(self) -> int:
        """Return the number of stored documents."""
        return len(self._ids)

    def add(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        """Add documents, embeddings, and metadata to the collection."""
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError(
                f"add(): length mismatch — ids={len(ids)}, "
                f"embeddings={len(embeddings)}, documents={len(documents)}, "
                f"metadatas={len(metadatas)}"
            )

        new_emb = np.asarray(embeddings, dtype=np.float32)
        if new_emb.ndim != 2:
            raise ValueError(f"embeddings must be 2-D, got shape {new_emb.shape}")

        if self._emb.size == 0:
            self._emb = new_emb
        else:
            if new_emb.shape[1] != self._emb.shape[1]:
                raise ValueError(
                    f"embedding dim mismatch: existing {self._emb.shape[1]}, new {new_emb.shape[1]}"
                )
            self._emb = np.concatenate([self._emb, new_emb], axis=0)

        self._ids.extend(ids)
        self._docs.extend(documents)
        self._metas.extend(metadatas)
        self._save()

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str] | None = None,
    ) -> dict:
        """Return the nearest documents for each query embedding."""
        if self._emb.size == 0:
            return {
                "ids": [[] for _ in query_embeddings],
                "documents": [[] for _ in query_embeddings],
                "metadatas": [[] for _ in query_embeddings],
                "distances": [[] for _ in query_embeddings],
            }

        q = np.asarray(query_embeddings, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self._emb.shape[1]:
            raise ValueError(
                f"query_embeddings shape {q.shape} incompatible with "
                f"corpus dim {self._emb.shape[1]}"
            )

        # Normalize query and stored embeddings, then compare with one matrix multiply.
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        e_norm = self._emb / (np.linalg.norm(self._emb, axis=1, keepdims=True) + 1e-12)
        sims = q_norm @ e_norm.T
        dists = 1.0 - sims

        # Keep the closest results, then sort them by distance.
        k = min(n_results, dists.shape[1])
        top_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        top_idx = np.take_along_axis(
            top_idx,
            np.argsort(np.take_along_axis(dists, top_idx, axis=1), axis=1),
            axis=1,
        )

        out_ids: list[list[str]] = []
        out_docs: list[list[str]] = []
        out_metas: list[list[dict]] = []
        out_dists: list[list[float]] = []
        for qi in range(top_idx.shape[0]):
            idxs = top_idx[qi].tolist()
            out_ids.append([self._ids[i] for i in idxs])
            out_docs.append([self._docs[i] for i in idxs])
            out_metas.append([self._metas[i] for i in idxs])
            out_dists.append([float(dists[qi, i]) for i in idxs])

        return {
            "ids": out_ids,
            "documents": out_docs,
            "metadatas": out_metas,
            "distances": out_dists,
        }


@lru_cache(maxsize=None)
def _get_client(path: str):
    """Keep compatibility with the older Chroma-based structure."""
    os.makedirs(path, exist_ok=True)
    return path


@lru_cache(maxsize=None)
def _get_collection_cached(path: str, name: str) -> LocalCollection:
    """Reuse collection objects instead of reloading files repeatedly."""
    return LocalCollection(path, name)


def get_collection(path: str, name: str) -> LocalCollection:
    """Open or create a local collection."""
    return _get_collection_cached(path, name)


@dataclass
class Hit:
    """One retrieved passage and its score."""

    id: str
    document: str
    metadata: dict
    distance: float
    similarity: float

    def to_dict(self) -> dict:
        """Convert the hit into the dictionary shape used downstream."""
        return {
            "id": self.id,
            "document": self.document,
            "metadata": self.metadata,
            "distance": self.distance,
            "similarity": self.similarity,
        }


def _query_collection(collection: LocalCollection, query_embedding: list[float], k: int) -> list[Hit]:
    """Run one top-k search against one collection."""
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]

    hits: list[Hit] = []
    for _id, doc, meta, dist in zip(ids, docs, metas, dists):
        hits.append(
            Hit(
                id=_id,
                document=doc,
                metadata=meta or {},
                distance=float(dist),
                similarity=float(1.0 - dist),
            )
        )
    return hits


def retrieve(
    query: str,
    *,
    collections: Sequence[LocalCollection] | None = None,
    k: int = config.TOP_K,
) -> list[dict]:
    """Embed a query, search the selected collections, and return the best hits."""
    if collections is None:
        collections = [get_collection(config.CHROMA_STARTER_PATH, config.STARTER_COLLECTION)]

    [query_embedding] = embed_texts([query])

    # Search each collection, merge the hits, and re-rank by cosine distance.
    per_collection_k = k if len(collections) == 1 else max(k, 2 * k // len(collections))
    merged: list[Hit] = []
    for coll in collections:
        merged.extend(_query_collection(coll, query_embedding, per_collection_k))

    merged.sort(key=lambda h: h.distance)
    return [h.to_dict() for h in merged[:k]]


__all__ = ["retrieve", "get_collection", "Hit", "LocalCollection"]
