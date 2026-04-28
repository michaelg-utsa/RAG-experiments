"""Run Part 1 queries against the starter Wikipedia collection."""

from __future__ import annotations

import json
import sys
import time

import config
from generator import generate
from retriever import get_collection, retrieve
from utils import (
    first_two_sentences,
    format_sources,
    load_queries,
    short,
    write_markdown_table,
)


def judge_grounded(answer: str, hits: list[dict]) -> tuple[str, str]:
    """Use simple checks to label whether an answer is grounded in retrieved context."""
    if not answer.strip():
        return "no", "empty answer"

    # A refusal is grounded when the retrieved context does not contain the answer.
    refusal = "I do not know based on the provided context"
    if refusal in answer:
        return "yes", "refusal — generator correctly declined to speculate"

    first_two = first_two_sentences(answer).lower()
    stopwords = {
        "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
        "of", "to", "in", "for", "on", "at", "by", "with", "from",
        "as", "that", "this", "it", "its", "be", "been", "being",
        "has", "have", "had", "not", "no", "if", "then", "than",
        "which", "who", "what", "where", "when", "how", "why",
    }

    ans_terms = {
        w.strip(".,;:()[]\"'!?") for w in first_two.split()
    } - stopwords
    ans_terms = {w for w in ans_terms if len(w) > 2}

    # Check whether the answer cites one of the retrieved passages.
    cited_indices = {
        i for i in range(1, len(hits) + 1) if f"[{i}]" in answer
    }
    has_citation = bool(cited_indices)

    # Short answers are judged mainly by whether they cite a valid source.
    if len(ans_terms) < 5:
        if has_citation:
            return "yes", f"short answer with valid citation(s) {sorted(cited_indices)}"
        return "no", f"short answer without citation (only {len(ans_terms)} content terms)"

    # Longer answers need term overlap with the retrieved passages.
    context_text = " ".join((h.get("document") or "").lower() for h in hits)
    context_terms = set(
        w.strip(".,;:()[]\"'!?") for w in context_text.split()
    )
    overlap = len(ans_terms & context_terms) / max(1, len(ans_terms))

    if has_citation and overlap >= 0.5:
        return "yes", f"{int(overlap * 100)}% term overlap, citation present"
    if overlap >= 0.7:
        return "yes", f"{int(overlap * 100)}% term overlap (no explicit citation)"
    return "no", f"{int(overlap * 100)}% term overlap, citation={has_citation}"


def main() -> None:
    print("=" * 72)
    print("Part 1 — starter corpus queries")
    print("=" * 72)
    print(config.describe())
    print()

    starter = get_collection(config.CHROMA_STARTER_PATH, config.STARTER_COLLECTION)
    count = starter.count()
    if count == 0:
        print(
            "ERROR: starter collection is empty. Run `python ingest.py` first.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"Starter collection loaded: {count} passages\n")

    queries = load_queries(config.QUERIES_DIR / "part1_queries.json")
    print(f"Loaded {len(queries)} Part-1 queries\n")

    rows: list[list[str]] = []
    raw_records: list[dict] = []

    for q in queries:
        qid = q["id"]
        text = q["query"]
        print(f"[{qid}] {text}")

        t0 = time.time()
        hits = retrieve(text, collections=[starter], k=config.TOP_K)
        gen = generate(text, hits)
        dt = time.time() - t0

        snippet = first_two_sentences(gen.answer)
        verdict, reason = judge_grounded(gen.answer, hits)
        print(f"    → grounded={verdict} ({reason})  [{dt:.1f}s]")

        sources_col = format_sources(hits, show_origin=False)
        sims_col = ", ".join(f"{h['similarity']:.3f}" for h in hits)

        rows.append([
            f"{qid}<br>{short(text, 80)}",
            sources_col,
            sims_col,
            short(snippet, 300),
            verdict,
        ])
        raw_records.append({
            "id": qid,
            "query": text,
            "hits": hits,
            "answer": gen.answer,
            "used_fallback": gen.used_fallback,
            "error": gen.error,
            "grounded": verdict,
            "reason": reason,
        })

    # Write a markdown table for the report and a JSON file for reuse.
    preamble = (
        f"_Starter corpus: **{count}** passages from Simple English Wikipedia._  \n"
        f"_Embedding model: `{config.EMBEDDING_MODEL_NAME}`_  \n"
        f"_Generator: `{config.GENERATOR.model}` @ `{config.GENERATOR.base_url}`_  \n"
        f"_Top-k: **{config.TOP_K}**, distance: **{config.DISTANCE_METRIC}**_\n"
    )
    header = [
        "Query id / text",
        "Top-k sources (title — url, sim)",
        "Similarity scores",
        "Answer (first two sentences)",
        "Grounded?",
    ]

    out_md = config.RESULTS_DIR / "part1_results.md"
    write_markdown_table(
        out_md,
        header=header,
        rows=rows,
        title="Part 1 — Starter Corpus Queries",
        preamble=preamble,
    )

    out_json = config.RESULTS_DIR / "part1_results.json"
    out_json.write_text(json.dumps(raw_records, indent=2), encoding="utf-8")

    print(f"\nWrote {out_md}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[run_part1] interrupted", file=sys.stderr)
        sys.exit(130)
