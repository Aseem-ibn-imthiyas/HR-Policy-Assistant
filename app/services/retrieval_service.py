import time
from threading import Lock
from typing import Any

from app.services.embedding_service import generate_embedding
from app.services.vector_store import VectorStore
from app.services.bm25_service import BM25Index, expand_query

# Hybrid retrieval configuration
DENSE_LIMIT = 10

DENSE_WEIGHT = 1.0
BM25_WEIGHT = 2.0

RRF_K = 60


# Reusable BM25 index cache
_bm25_index: BM25Index | None = None
_bm25_lock = Lock()


def invalidate_bm25_cache() -> None:
    """Invalidate the cached BM25 index after document updates."""

    global _bm25_index

    with _bm25_lock:
        _bm25_index = None


def get_bm25_index(vector_store: VectorStore) -> BM25Index:
    """Return the cached BM25 index, building it only when necessary."""

    global _bm25_index

    with _bm25_lock:
        if _bm25_index is None:
            start = time.perf_counter()

            print("BM25 CACHE: Building new index from Qdrant.")

            all_chunks = vector_store.get_all_chunks()
            _bm25_index = BM25Index(all_chunks)

            elapsed = (time.perf_counter() - start) * 1000

            print(
                f"BM25 CACHE: Index created with {len(all_chunks)} chunks. "
                f"Build time: {elapsed:.2f} ms"
            )
        else:
            print("BM25 CACHE: Reusing existing index.")

        return _bm25_index


def chunk_key(chunk: dict[str, Any]) -> tuple:
    """Generate a consistent identity for an English policy chunk."""

    return (
        chunk["document_name"],
        chunk["page_number"],
        chunk["text"],
    )


def combine_hybrid_results(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Combine dense and BM25 rankings using weighted RRF."""

    dense_ranks = {
        chunk_key(result): rank for rank, result in enumerate(dense_results, start=1)
    }

    bm25_ranks = {
        chunk_key(result): rank for rank, result in enumerate(bm25_results, start=1)
    }

    candidate_keys = set(dense_ranks) | set(bm25_ranks)

    results = []

    for key in candidate_keys:
        dense_rank = dense_ranks.get(key)
        bm25_rank = bm25_ranks.get(key)

        rrf_score = 0.0

        if dense_rank is not None:
            rrf_score += DENSE_WEIGHT / (RRF_K + dense_rank)

        if bm25_rank is not None:
            rrf_score += BM25_WEIGHT / (RRF_K + bm25_rank)

        results.append(
            {
                "document_name": key[0],
                "page_number": key[1],
                "text": key[2],
                "score": rrf_score,
                "rrf_score": rrf_score,
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
            }
        )

    results.sort(
        key=lambda result: (
            -result["rrf_score"],
            result["page_number"],
            result["document_name"],
            result["text"],
        )
    )

    return results[:limit]


async def retrieve_relevant_chunks(
    question: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """
    Retrieve English HR policy chunks using
    cached BM25 and dense hybrid retrieval.
    """

    total_start = time.perf_counter()

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    question = question.strip()

    timings = {}

    # Step 1: Generate the question embedding.
    start = time.perf_counter()

    query_embedding = await generate_embedding(question)

    timings["Embedding"] = (time.perf_counter() - start) * 1000

    # Step 2: Expand English terminology.
    start = time.perf_counter()

    bm25_query = expand_query(question)

    timings["Query expansion"] = (time.perf_counter() - start) * 1000

    vector_store = VectorStore()

    try:
        # Step 3: Dense vector retrieval.
        start = time.perf_counter()

        dense_results = vector_store.search(
            query_embedding=query_embedding,
            limit=max(DENSE_LIMIT, limit),
        )

        timings["Dense retrieval"] = (time.perf_counter() - start) * 1000

        # Step 4: Retrieve the cached BM25 index.
        start = time.perf_counter()

        bm25_index = get_bm25_index(vector_store)

        timings["BM25 index access"] = (time.perf_counter() - start) * 1000

        # Step 5: BM25 lexical retrieval.
        start = time.perf_counter()

        bm25_results = bm25_index.search(bm25_query)

        timings["BM25 search"] = (time.perf_counter() - start) * 1000

        # Step 6: Combine dense and lexical rankings.
        start = time.perf_counter()

        results = combine_hybrid_results(
            dense_results=dense_results,
            bm25_results=bm25_results,
            limit=limit,
        )

        timings["Hybrid ranking"] = (time.perf_counter() - start) * 1000

        return results

    finally:
        start = time.perf_counter()

        vector_store.close()

        timings["Vector store close"] = (time.perf_counter() - start) * 1000

        total_elapsed = (time.perf_counter() - total_start) * 1000

        print("\n--- RETRIEVAL PERFORMANCE ---")

        for stage, elapsed in timings.items():
            print(f"{stage:<22}: {elapsed:>10.2f} ms")

        print("-" * 36)
        print(f"{'Total retrieval':<22}: {total_elapsed:>10.2f} ms")
        print("--- END RETRIEVAL PERFORMANCE ---\n")
