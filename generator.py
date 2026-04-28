"""Build grounded prompts and call the configured chat model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

import config


# System instructions enforce grounded answers and source citations.
SYSTEM_PROMPT = (
    "You are a retrieval-augmented question answerer. "
    "Answer the user question using ONLY the numbered context passages provided. "
    "If the context does not contain the answer, reply exactly: "
    "\"I do not know based on the provided context.\" "
    "Cite every factual claim by bracket number, e.g. [1], that matches the context item you used. "
    "After your answer, add a line 'Sources:' followed by the title and URL of each "
    "context passage you cited, one per line, in the order they were cited."
)


def format_context_block(hits: Sequence[dict]) -> str:
    """Format retrieved passages into numbered context blocks."""
    if not hits:
        return "(no context retrieved)"

    blocks: list[str] = []
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata") or {}
        title = meta.get("title") or "(untitled)"
        url = meta.get("url") or "(no url)"
        passage = (hit.get("document") or "").strip()

        # Limit long passages so the prompt stays a manageable size.
        if len(passage) > 900:
            passage = passage[:900].rstrip() + " …"

        blocks.append(f"[{i}] title: {title}, url: {url}\n    {passage}")
    return "\n\n".join(blocks)


def build_prompt(query: str, hits: Sequence[dict]) -> list[dict]:
    """Create the messages list expected by the chat completions API."""
    context = format_context_block(hits)
    user_content = (
        f"Context:\n{context}\n\n"
        f"User query: {query}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


@dataclass
class GenerationResult:
    """Result object returned by the generator."""

    answer: str
    used_fallback: bool
    error: str | None = None

    def to_dict(self) -> dict:
        """Convert the result into a serializable dictionary."""
        return {"answer": self.answer, "used_fallback": self.used_fallback, "error": self.error}


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Create the OpenAI-compatible client once and reuse it."""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=config.GENERATOR.base_url,
            api_key=config.GENERATOR.api_key,
            timeout=config.GENERATOR.request_timeout,
        )
    return _client


def _extractive_fallback(query: str, hits: Sequence[dict]) -> str:
    """Return the top retrieved passage when the LLM endpoint fails."""
    if not hits:
        return "I do not know based on the provided context."

    top = hits[0]
    meta = top.get("metadata") or {}
    title = meta.get("title", "(untitled)")
    url = meta.get("url", "")
    passage = (top.get("document") or "").strip()

    if len(passage) > 400:
        passage = passage[:400].rstrip() + " …"

    return (
        "[EXTRACTIVE FALLBACK — LLM endpoint unreachable]\n"
        f"Top passage that would have been given to the generator:\n"
        f"{passage}\n\n"
        f"Sources:\n{title} — {url}"
    )


def generate(query: str, hits: Sequence[dict]) -> GenerationResult:
    """Generate a grounded answer from retrieved passages."""
    messages = build_prompt(query, hits)

    try:
        client = _get_client()
        resp = client.chat.completions.create(
            model=config.GENERATOR.model,
            messages=messages,
            temperature=config.GENERATOR.temperature,
            max_tokens=config.GENERATOR.max_tokens,
        )
        answer = (resp.choices[0].message.content or "").strip()
        if not answer:
            raise APIError("empty response", request=None, body=None)  # type: ignore[arg-type]
        return GenerationResult(answer=answer, used_fallback=False)
    except (APIConnectionError, APITimeoutError, APIError, Exception) as exc:  # noqa: BLE001
        # Keep the full batch running even if the generator endpoint is unavailable.
        return GenerationResult(
            answer=_extractive_fallback(query, hits),
            used_fallback=True,
            error=f"{type(exc).__name__}: {exc}",
        )


__all__ = ["generate", "build_prompt", "format_context_block", "SYSTEM_PROMPT", "GenerationResult"]
