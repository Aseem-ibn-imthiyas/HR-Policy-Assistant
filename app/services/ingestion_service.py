from pathlib import Path

from app.ingestion.pdf_processor import extract_pdf_pages
from app.ingestion.text_chunker import chunk_text
from app.services.embedding_service import generate_embedding
from app.services.vector_store import VectorStore
from app.services.retrieval_service import invalidate_bm25_cache

# English section of the current handbook.
ENGLISH_PAGE_START = 1
ENGLISH_PAGE_END = 13


async def ingest_pdf(file_path: str | Path) -> dict:
    """
    Extract, chunk, embed and replace English handbook content
    in the local Qdrant vector database.
    """

    pdf_path = Path(file_path)

    # Step 1: Extract all PDF pages.
    pages = extract_pdf_pages(pdf_path)

    if not pages:
        raise ValueError("No pages found in the PDF.")

    # Step 2: Retain English pages only.
    english_pages = [
        page
        for page in pages
        if ENGLISH_PAGE_START <= page["page_number"] <= ENGLISH_PAGE_END
    ]

    if not english_pages:
        raise ValueError("No English pages found in the PDF.")

    # Step 3: Split English content into chunks.
    chunks = chunk_text(english_pages)

    if not chunks:
        raise ValueError("No readable English text chunks found.")

    # Step 4: Generate embeddings.
    embeddings = []

    for chunk in chunks:
        embedding = await generate_embedding(chunk["text"])
        embeddings.append(embedding)

    # Step 5: Replace existing document chunks.
    vector_store = VectorStore()

    try:
        vector_store.replace_document_chunks(
            chunks,
            embeddings,
        )

        # Step 6: Invalidate BM25 cache after successful replacement.
        invalidate_bm25_cache()

    finally:
        vector_store.close()

    # Step 7: Return ingestion summary.
    return {
        "document_name": pdf_path.name,
        "total_pdf_pages": len(pages),
        "english_pages_indexed": len(english_pages),
        "first_english_page": ENGLISH_PAGE_START,
        "last_english_page": ENGLISH_PAGE_END,
        "total_chunks": len(chunks),
        "total_embeddings": len(embeddings),
        "status": "success",
    }
