import httpx

from app.core.config import settings
from app.core.ollama_client import get_embedding_client


async def generate_embedding(text: str) -> list[float]:
    """Generate a policy embedding using local Ollama."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    payload = {
        "model": settings.embedding_model,
        "prompt": text.strip(),
    }

    try:
        try:
            # Reuse the shared client during FastAPI operation.
            client = get_embedding_client()

            response = await client.post(
                f"{settings.ollama_base_url}/api/embeddings",
                json=payload,
            )

        except RuntimeError:
            # Support standalone ingestion outside FastAPI lifespan.
            async with httpx.AsyncClient(
                timeout=120.0,
                trust_env=False,
            ) as client:
                response = await client.post(
                    f"{settings.ollama_base_url}/api/embeddings",
                    json=payload,
                )

        response.raise_for_status()

        result = response.json()
        embedding = result["embedding"]

        if len(embedding) != settings.vector_size:
            raise ValueError(f"Unexpected embedding dimensions: {len(embedding)}")

        return embedding

    except httpx.HTTPError as error:
        raise RuntimeError(f"Unable to communicate with Ollama: {error}") from error
