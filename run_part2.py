"""Run Part 2 new-item and cross-corpus queries."""

from __future__ import annotations

import json
import sys
import time

import config
from generator import generate
from retriever import get_collection, retrieve
from run_part1 import judge_grounded
from utils import (
    embed_texts,
    first_two_sentences,
    format_sources,
    load_queries,
    short,
)


def ingest_new_items() -> int:
    """Rebuild the new-items collection from data/new_items/*.txt."""
    files = sorted(config.NEW_ITEMS_DIR.glob("*.txt"))
    if len(files) < 5:
        raise RuntimeError(
            f"Expected ≥5 .txt files in {config.NEW_ITEMS_DIR}, found {len(files)}."
        )
    print(f"[part2] found {len(files)} new .txt files to ingest")

    # Wipe the old collection so repeated runs produce the same result.
    import shutil
    shutil.rmtree(config.CHROMA_NEW_PATH, ignore_errors=True)
    from retriever import _get_collection_cached
    _get_collection_cached.cache_clear()
    print(f"[part2] wiped {config.CHROMA_NEW_PATH}")

    coll = get_collection(config.CHROMA_NEW_PATH, config.NEW_COLLECTION)

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []

    for fp in files:
        text = fp.read_text(encoding="utf-8").strip()
        if not text:
            print(f"[part2] skipping empty file {fp.name}")
            continue

        # Use the first non-empty line as the local article title.
        first_line = next((ln for ln in text.splitlines() if ln.strip()), fp.stem)
        title = first_line.strip()
        url = f"file://{fp.resolve()}"

        ids.append(fp.stem)
        docs.append(text)
        metas.append({
            "title": title,
            "url": url,
            "origin": "new_item",
            "source_file": fp.name,
        })
        print(f"[part2]   + {fp.name}  title='{title[:60]}'")

    embeddings = embed_texts(docs)
    coll.add(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)

    final = coll.count()
    print(f"[part2] new-items collection now holds {final} passages\n")
    return final


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Build a markdown table string for one section of the results file."""
    from utils import _escape_md

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in rows:
        assert len(r) == len(header)
        lines.append("| " + " | ".join(_escape_md(c) for c in r) + " |")
    return "\n".join(lines)


def main() -> None:
    print("=" * 72)
    print("Part 2 — new items + cross-corpus queries")
    print("=" * 72)
    print(config.describe())
    print()

    starter = get_collection(config.CHROMA_STARTER_PATH, config.STARTER_COLLECTION)
    if starter.count() == 0:
        print(
            "ERROR: starter collection is empty. Run `python ingest.py` first.",
            file=sys.stderr,
        )
        sys.exit(1)

    ingest_new_items()
    new_items = get_collection(config.CHROMA_NEW_PATH, config.NEW_COLLECTION)

    queries = load_queries(config.QUERIES_DIR / "part2_queries.json")
    targeted = [q for q in queries if q.get("kind") == "targeted"]
    cross = [q for q in queries if q.get("kind") == "cross"]

    if len(targeted) != 5 or len(cross) != 5:
        print(
            f"WARNING: expected 5 targeted + 5 cross queries, "
            f"got {len(targeted)} + {len(cross)}",
            file=sys.stderr,
        )
    print(f"Loaded {len(targeted)} targeted + {len(cross)} cross-corpus queries\n")

    rows_targeted: list[list[str]] = []
    rows_cross: list[list[str]] = []
    raw_records: list[dict] = []

    def run_batch(items, collections_for_retrieval, row_list, kind_label: str):
        """Run one group of queries and store table rows plus raw records."""
        for q in items:
            qid = q["id"]
            text = q["query"]
            print(f"[{qid}] ({kind_label}) {text}")

            t0 = time.time()
            hits = retrieve(text, collections=collections_for_retrieval, k=config.TOP_K)
            gen = generate(text, hits)
            dt = time.time() - t0

            snippet = first_two_sentences(gen.answer)
            verdict, reason = judge_grounded(gen.answer, hits)

            # Summarize whether results came from the starter collection, new items, or both.
            origins = [h.get("metadata", {}).get("origin", "?") for h in hits]
            if all(o == "starter" for o in origins):
                origin_mix = "starter only"
            elif all(o == "new_item" for o in origins):
                origin_mix = "new items only"
            else:
                n_new = sum(1 for o in origins if o == "new_item")
                origin_mix = f"mixed ({n_new}/{len(origins)} new)"

            print(f"    → grounded={verdict} ({reason})  origin={origin_mix}  [{dt:.1f}s]")

            sims_col = ", ".join(f"{h['similarity']:.3f}" for h in hits)
            row_list.append([
                f"{qid}<br>{short(text, 80)}",
                format_sources(hits, show_origin=True),
                sims_col,
                short(snippet, 300),
                origin_mix,
                verdict,
            ])
            raw_records.append({
                "id": qid,
                "kind": kind_label,
                "query": text,
                "hits": hits,
                "origin_mix": origin_mix,
                "answer": gen.answer,
                "used_fallback": gen.used_fallback,
                "error": gen.error,
                "grounded": verdict,
                "reason": reason,
            })

    run_batch(targeted, [new_items], rows_targeted, "targeted")
    run_batch(cross, [starter, new_items], rows_cross, "cross")

    header = [
        "Query id / text",
        "Top-k sources (title — url, origin, sim)",
        "Similarity scores",
        "Answer (first two sentences)",
        "Origin mix",
        "Grounded?",
    ]
    preamble_targeted = (
        f"_Retrieval restricted to the new-items collection (**{new_items.count()}** passages)._  \n"
        f"_These queries are designed to be answerable **only** from the 5 added .txt files._\n"
    )
    preamble_cross = (
        f"_Retrieval spans both collections: **{starter.count()}** starter + "
        f"**{new_items.count()}** new items, merged and re-ranked by distance._  \n"
        f"_These queries are deliberately broad; a healthy result shows both origins represented._\n"
    )

    # Write both Part 2 result tables into one markdown file.
    out_md = config.RESULTS_DIR / "part2_results.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []
    parts.append("# Part 2 — New Items + Cross-Corpus Queries\n")
    parts.append(
        f"_Embedding model: `{config.EMBEDDING_MODEL_NAME}`_  \n"
        f"_Generator: `{config.GENERATOR.model}` @ `{config.GENERATOR.base_url}`_  \n"
        f"_Top-k: **{config.TOP_K}**, distance: **{config.DISTANCE_METRIC}**_\n"
    )
    parts.append("\n## 2a. Targeted queries (new items only)\n")
    parts.append(preamble_targeted)
    parts.append("\n" + _table(header, rows_targeted))
    parts.append("\n## 2b. Cross-corpus queries (starter + new items)\n")
    parts.append(preamble_cross)
    parts.append("\n" + _table(header, rows_cross))
    out_md.write_text("\n".join(parts) + "\n", encoding="utf-8")

    out_json = config.RESULTS_DIR / "part2_results.json"
    out_json.write_text(json.dumps(raw_records, indent=2), encoding="utf-8")

    print(f"\nWrote {out_md}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[run_part2] interrupted", file=sys.stderr)
        sys.exit(130)
