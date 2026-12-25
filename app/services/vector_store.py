from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]

configured_qdrant_path = Path(settings.qdrant_path)

QDRANT_PATH = (
    configured_qdrant_path
    if configured_qdrant_path.is_absolute()
    else PROJECT_ROOT / configured_qdrant_path
)

COLLECTION_NAME = settings.qdrant_collection
VECTOR_SIZE = settings.vector_size

SCROLL_BATCH_SIZE = 100


class VectorStore:
    """
    Manage local Qdrant vector storage for HR policy documents.
    """

    def __init__(self):
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(path=str(QDRANT_PATH))

        self._create_collection()

    def _create_collection(self) -> None:
        """Create the HR policy collection if it does not exist."""

        if not self.client.collection_exists(COLLECTION_NAME):
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

    @staticmethod
    def _generate_point_id(chunk: dict[str, Any]) -> str:
        """Generate a deterministic Qdrant point ID."""

        return str(
            uuid5(
                NAMESPACE_URL,
                f"{chunk['document_name']}:{chunk['chunk_id']}",
            )
        )

    def _build_points(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> list[models.PointStruct]:
        """Build and validate Qdrant points."""

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")

        points = []

        for chunk, embedding in zip(chunks, embeddings):

            if len(embedding) != VECTOR_SIZE:
                raise ValueError(f"Invalid embedding dimensions: {len(embedding)}")

            points.append(
                models.PointStruct(
                    id=self._generate_point_id(chunk),
                    vector=embedding,
                    payload={
                        "document_name": chunk["document_name"],
                        "page_number": chunk["page_number"],
                        "text": chunk["text"],
                        "token_count": chunk["token_count"],
                        "chunk_id": chunk["chunk_id"],
                    },
                )
            )

        return points

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks, embeddings and metadata."""

        points = self._build_points(chunks, embeddings)

        if points:
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
            )

    def replace_document_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """
        Replace the indexed chunks of one document.

        New points are inserted first. Obsolete points belonging
        to the same document are deleted afterwards.
        """

        if not chunks:
            raise ValueError("No chunks provided for document replacement.")

        document_names = {chunk["document_name"] for chunk in chunks}

        if len(document_names) != 1:
            raise ValueError("All chunks must belong to the same document.")

        document_name = next(iter(document_names))

        # Step 1: Build and validate all replacement points.
        points = self._build_points(chunks, embeddings)

        new_point_ids = {str(point.id) for point in points}

        # Step 2: Insert or update the replacement points.
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
        )

        # Step 3: Find existing points for this document.
        document_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_name",
                    match=models.MatchValue(value=document_name),
                )
            ]
        )

        offset = None
        obsolete_point_ids = []

        while True:
            existing_points, next_offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=document_filter,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in existing_points:
                if str(point.id) not in new_point_ids:
                    obsolete_point_ids.append(point.id)

            if next_offset is None:
                break

            offset = next_offset

        # Step 4: Delete only obsolete points from this document.
        if obsolete_point_ids:
            self.client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.PointIdsList(points=obsolete_point_ids),
            )

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant policy chunks."""

        if len(query_embedding) != VECTOR_SIZE:
            raise ValueError("Invalid query embedding dimensions.")

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "score": point.score,
                **point.payload,
            }
            for point in results.points
        ]

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """
        Retrieve all indexed policy chunks from Qdrant.

        Uses pagination and retrieves payloads only.
        Vector embeddings are not downloaded.
        """

        all_chunks = []
        offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                if not point.payload:
                    continue

                all_chunks.append(dict(point.payload))

            if next_offset is None:
                break

            offset = next_offset

        return all_chunks

    def close(self) -> None:
        """Close the Qdrant client."""
        self.client.close()
