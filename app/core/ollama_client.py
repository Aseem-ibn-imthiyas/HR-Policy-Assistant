import httpx

_embedding_client: httpx.AsyncClient | None = None
_generation_client: httpx.AsyncClient | None = None


async def initialize_ollama_clients() -> None:
    """Initialize reusable asynchronous Ollama HTTP clients."""

    global _embedding_client, _generation_client

    if _embedding_client is not None or _generation_client is not None:
        raise RuntimeError("Ollama clients are already initialized.")

    _embedding_client = httpx.AsyncClient(
        timeout=120.0,
        trust_env=False,
    )

    _generation_client = httpx.AsyncClient(
        timeout=180.0,
        trust_env=False,
    )


async def close_ollama_clients() -> None:
    """Close reusable Ollama HTTP clients."""

    global _embedding_client, _generation_client

    clients = [_embedding_client, _generation_client]

    _embedding_client = None
    _generation_client = None

    for client in clients:
        if client is not None:
            await client.aclose()


def get_embedding_client() -> httpx.AsyncClient:
    """Return the initialized embedding HTTP client."""

    if _embedding_client is None:
        raise RuntimeError("Embedding HTTP client is not initialized.")

    return _embedding_client


def get_generation_client() -> httpx.AsyncClient:
    """Return the initialized generation HTTP client."""

    if _generation_client is None:
        raise RuntimeError("Generation HTTP client is not initialized.")

    return _generation_client
