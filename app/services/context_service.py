from typing import Any


def is_table_of_contents_chunk(text: str) -> bool:
    """Identify table-of-contents and navigation chunks."""

    normalised = text.lower().strip()

    indicators = [
        "contents",
        "table of contents",
        "how to use this handbook",
    ]

    if any(indicator in normalised for indicator in indicators):
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if len(lines) <= 2 and lines:
        heading = lines[-1]

        if len(heading.split()) <= 12:
            if heading[:1].isdigit() or heading[:1] in "•":
                return True

    return False


def _get_score(chunk: dict[str, Any]) -> float:
    """Safely retrieve a chunk's hybrid relevance score."""

    try:
        return float(chunk.get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _get_rank(
    chunk: dict[str, Any],
    rank_name: str,
) -> float:
    """Return a retrieval rank, placing missing ranks last."""

    rank = chunk.get(rank_name)

    if rank is None:
        return float("inf")

    try:
        return float(rank)
    except (TypeError, ValueError):
        return float("inf")


def _chunk_sort_key(chunk: dict[str, Any]) -> tuple:
    """Rank individual chunks using hybrid relevance."""

    return (
        -_get_score(chunk),
        _get_rank(chunk, "bm25_rank"),
        _get_rank(chunk, "dense_rank"),
        chunk.get("document_name", ""),
        chunk.get("page_number", 0),
    )


def _select_chunks(
    chunks: list[dict[str, Any]],
    max_chunks: int,
) -> list[dict[str, Any]]:
    """
    Select the strongest evidence across all retrieved pages.

    Relevant chunks from different pages can be selected together.
    """

    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than zero.")

    unique_chunks = []
    seen_chunks = set()

    for chunk in chunks:
        text = chunk.get("text", "").strip()

        if not text:
            continue

        if is_table_of_contents_chunk(text):
            continue

        chunk_key = (
            chunk.get("document_name"),
            chunk.get("page_number"),
            text,
        )

        if chunk_key in seen_chunks:
            continue

        seen_chunks.add(chunk_key)
        unique_chunks.append(chunk)

    # Rank all chunks together instead of selecting only one page.
    unique_chunks.sort(key=_chunk_sort_key)

    return unique_chunks[:max_chunks]


def prepare_context(
    retrieved_chunks: list[dict[str, Any]],
    max_chunks: int = 3,
) -> dict[str, Any]:
    """Prepare evidence-focused context and source references."""

    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than zero.")

    if not retrieved_chunks:
        return {
            "context": "",
            "sources": [],
            "status": "not_found",
        }

    selected_chunks = _select_chunks(
        chunks=retrieved_chunks,
        max_chunks=max_chunks,
    )

    if not selected_chunks:
        return {
            "context": "",
            "sources": [],
            "status": "not_found",
        }

    context_parts = []
    sources = []
    seen_sources = set()

    for chunk in selected_chunks:
        document_name = chunk["document_name"]
        page_number = chunk["page_number"]
        text = chunk["text"].strip()

        context_parts.append(text)

        source_key = (
            document_name,
            page_number,
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append(
                {
                    "document_name": document_name,
                    "page_number": page_number,
                    "relevance_score": round(
                        _get_score(chunk),
                        4,
                    ),
                }
            )

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "status": "success",
    }
