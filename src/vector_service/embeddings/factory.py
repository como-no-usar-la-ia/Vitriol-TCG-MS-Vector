"""Factory for creating embedding providers."""

import logging

from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


def create_embedding_provider(
    provider_name: str = "bge-m3",
    model_name: str = "BAAI/bge-m3",
    cache_dir: str | None = None,
    glm_api_key: str = "",
    glm_api_url: str = "https://open.bigmodel.cn/api/paas/v4/embeddings",
    glm_model_name: str = "embedding-3",
    dimensions: int = 1024,
) -> EmbeddingProvider:
    """Create an embedding provider based on configuration.

    Args:
        provider_name: "bge-m3" or "glm"
        model_name: HuggingFace model name for local providers
        cache_dir: Cache directory for model downloads
        glm_api_key: API key for GLM provider
        glm_api_url: API URL for GLM provider
        glm_model_name: Model name for GLM provider
        dimensions: Embedding dimensions

    Returns:
        Configured EmbeddingProvider instance
    """
    if provider_name == "bge-m3":
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        logger.info("Creating BGE-M3 provider", extra={"model": model_name})
        return BGEM3Provider(model_name=model_name, cache_dir=cache_dir)

    elif provider_name == "glm":
        if not glm_api_key:
            raise ValueError("GLM API key is required for GLM provider")

        from vector_service.embeddings.glm import GLMProvider

        logger.info("Creating GLM provider", extra={"model": glm_model_name})
        return GLMProvider(
            api_key=glm_api_key,
            api_url=glm_api_url,
            model_name=glm_model_name,
            dimensions=dimensions,
        )

    else:
        raise ValueError(f"Unknown embedding provider: {provider_name}")
