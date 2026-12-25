import logging
from typing import Any

from app.core.config import settings
from app.services.retrieval_service import retrieve_relevant_chunks
from app.services.context_service import prepare_context
from app.services.generation_service import generate_answer

logger = logging.getLogger(__name__)


async def answer_question(
    question: str,
    limit: int | None = None,
) -> dict[str, Any]:
    """
    Answer an English employee question using English HR policy evidence.

    Returns a verified English answer and the original PDF
    source references.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    retrieval_limit = limit if limit is not None else settings.retrieval_limit

    if retrieval_limit <= 0:
        raise ValueError("limit must be greater than zero.")

    # Step 1: Retrieve relevant English policy chunks.
    retrieved_chunks = await retrieve_relevant_chunks(
        question=question,
        limit=retrieval_limit,
    )

    logger.warning(
        "Retrieved %d English policy chunks.",
        len(retrieved_chunks),
    )

    for index, chunk in enumerate(retrieved_chunks, start=1):
        logger.warning(
            "Retrieved #%d | Page: %s | BM25 rank: %s | "
            "Dense rank: %s | Score: %.6f",
            index,
            chunk.get("page_number"),
            chunk.get("bm25_rank"),
            chunk.get("dense_rank"),
            chunk.get("score", 0.0),
        )

    logger.warning(
        "CONFIG DEBUG | retrieval_limit=%s | context_limit=%s",
        settings.retrieval_limit,
        settings.context_limit,
    )

    # Step 2: Prepare evidence-focused context.
    prepared = prepare_context(
        retrieved_chunks=retrieved_chunks,
        max_chunks=settings.context_limit,
    )

    logger.warning(
        "CONTEXT DEBUG | selected chunks=%d | context characters=%d",
        len(prepared["context"].split("\n\n")),
        len(prepared["context"]),
    )

    logger.warning(
        "Selected English context status: %s | Sources: %s",
        prepared["status"],
        [source["page_number"] for source in prepared["sources"]],
    )

    if prepared["status"] == "not_found":
        return {
            "question": question,
            "answer": "Not Found",
            "sources": [],
            "status": "not_found",
        }

    # Step 3: Generate a verified English answer.
    answer = await generate_answer(
        question=question,
        context=prepared["context"],
    )

    if not answer or answer.strip().casefold() == "not found":
        logger.warning("No verified English policy answer was generated.")

        return {
            "question": question,
            "answer": "Not Found",
            "sources": [],
            "status": "not_found",
        }

    # Step 4: Return the English answer and original PDF citations.
    logger.info("English answer generated successfully.")
    return {
        "question": question,
        "answer": answer.strip(),
        "sources": prepared["sources"],
        "status": "success",
    }
