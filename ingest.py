"""Build the starter Wikipedia collection for the RAG pipeline."""

from __future__ import annotations

import sys
import time

from datasets import load_dataset
from tqdm import tqdm

import config
from retriever import get_collection
from utils import clean, embed_texts


BATCH_SIZE = 500


def _load_wikipedia():
    """Load the first available Simple English Wikipedia dataset candidate."""
    last_exc: Exception | None = None

    for repo, cfg in config.HF_DATASET_CANDIDATES:
        try:
            print(f"[ingest] trying dataset {repo} / {cfg} …", flush=True)
            ds = load_dataset(repo, cfg, split="train")
            print(f"[ingest]   ok — loaded dataset ({len(ds)} rows)", flush=True)
            return ds, repo, cfg
        except Exception as exc:  # noqa: BLE001
            print(f"[ingest]   failed: {type(exc).__name__}: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            last_exc = exc

    raise RuntimeError(
        "Could not load any of the candidate Wikipedia datasets. "
        f"Last error: {last_exc}"
    )


def _iter_filtered(ds, n: int):
    """Yield cleaned Wikipedia passages after length filtering."""
    kept = 0
    for row in ds:
        text = clean(row.get("text", ""))
        if not (config.MIN_PASSAGE_CHARS <= len(text) <= 20000):
            continue

        # Long articles are shortened because MiniLM only uses a limited context window.
        if len(text) > config.MAX_PASSAGE_CHARS:
            text = text[: config.MAX_PASSAGE_CHARS].rstrip() + " …"

        _id = str(row.get("id", f"wiki_{kept}"))
        title = clean(row.get("title", ""))
        url = row.get("url") or f"https://simple.wikipedia.org/wiki/{title.replace(' ', '_')}"
        yield _id, title, url, text

        kept += 1
        if kept >= n:
            return


def _reset_collection():
    """Delete any old starter collection and open a fresh one."""
    import shutil
    shutil.rmtree(config.CHROMA_STARTER_PATH, ignore_errors=True)

    # Clear cached collection objects so this run sees the fresh on-disk state.
    from retriever import _get_collection_cached
    _get_collection_cached.cache_clear()

    return get_collection(config.CHROMA_STARTER_PATH, config.STARTER_COLLECTION)


def _flush(collection, batch: list[tuple[str, str, str, str]], repo: str, cfg: str) -> None:
    """Embed one batch of passages and add it to the collection."""
    ids = [t[0] for t in batch]
    titles = [t[1] for t in batch]
    urls = [t[2] for t in batch]
    texts = [t[3] for t in batch]

    embeddings = embed_texts(texts)
    metadatas = [
        {
            "title": title,
            "url": url,
            "origin": "starter",
            "source_dataset": f"{repo}/{cfg}",
        }
        for title, url in zip(titles, urls)
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )


def main() -> None:
    print("=" * 72)
    print("Starter corpus ingest — Track A (Text RAG)")
    print("=" * 72)
    print(config.describe())
    print()

    ds, repo, cfg = _load_wikipedia()
    collection = _reset_collection()

    t0 = time.time()
    batch: list[tuple[str, str, str, str]] = []
    total = 0

    pbar = tqdm(total=config.STARTER_CORPUS_SIZE, desc="embed+insert", unit="passage")
    for tpl in _iter_filtered(ds, config.STARTER_CORPUS_SIZE):
        batch.append(tpl)
        if len(batch) >= BATCH_SIZE:
            _flush(collection, batch, repo, cfg)
            pbar.update(len(batch))
            total += len(batch)
            batch.clear()

    if batch:
        _flush(collection, batch, repo, cfg)
        pbar.update(len(batch))
        total += len(batch)
    pbar.close()

    elapsed = time.time() - t0
    count = collection.count()
    print(f"\n[ingest] inserted {total} passages in {elapsed:.1f}s")
    print(f"[ingest] final collection '{config.STARTER_COLLECTION}' count: {count}")

    if count != total:
        print(
            f"[ingest] WARNING: count mismatch (inserted {total}, collection reports {count}). "
            f"Duplicate ids in the stream can cause this; not fatal."
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[ingest] interrupted", file=sys.stderr)
        sys.exit(130)
