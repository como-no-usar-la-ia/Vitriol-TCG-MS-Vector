"""Abstract base class for embedding providers."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract embedding provider interface."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        ...

    @abstractmethod
    async def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        ...

    @abstractmethod
    def get_dimensions(self) -> int:
        """Return the embedding dimensions for this provider."""
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name identifier."""
        ...

    async def close(self) -> None:
        """Cleanup resources."""
        pass
