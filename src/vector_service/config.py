"""Configuration for Vector Indexer Service."""

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from mtcg_common.config import BaseServiceSettings


class Settings(BaseServiceSettings):
    """Vector Indexer Service settings."""

    model_config = SettingsConfigDict(
        env_prefix="VECTOR_",
        env_file=".env",
        extra="ignore",
    )

    # HTTP API
    api_port: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_API_PORT", "8006")),
        description="Vector service API port",
    )

    # Embedding provider
    embedding_provider: str = Field(
        default_factory=lambda: os.environ.get("VECTOR_EMBEDDING_PROVIDER", "bge-m3"),
        description="Embedding provider: bge-m3, glm",
    )
    embedding_dimensions: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_EMBEDDING_DIMENSIONS", "1024")),
        description="Embedding vector dimensions",
    )
    embedding_model_name: str = Field(
        default_factory=lambda: os.environ.get("VECTOR_EMBEDDING_MODEL_NAME", "BAAI/bge-m3"),
        description="HuggingFace model name for local embeddings",
    )

    # GLM API (fallback provider)
    glm_api_key: str = Field(
        default_factory=lambda: os.environ.get("VECTOR_GLM_API_KEY", ""),
        description="GLM/Zhipu API key for cloud embeddings",
    )
    glm_api_url: str = Field(
        default_factory=lambda: os.environ.get(
            "VECTOR_GLM_API_URL", "https://open.bigmodel.cn/api/paas/v4/embeddings"
        ),
        description="GLM API endpoint",
    )
    glm_model_name: str = Field(
        default_factory=lambda: os.environ.get("VECTOR_GLM_MODEL_NAME", "embedding-3"),
        description="GLM embedding model name",
    )

    # Indexing
    index_batch_size: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_INDEX_BATCH_SIZE", "100")),
        description="Batch size for embedding generation",
    )
    index_db_batch_size: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_INDEX_DB_BATCH_SIZE", "500")),
        description="Batch size for DB upserts",
    )

    # HuggingFace cache
    hf_cache_dir: str = Field(
        default_factory=lambda: os.environ.get("HF_HOME", "/app/.cache/huggingface"),
        description="HuggingFace model cache directory",
    )

    # NATS consumer
    nats_max_deliver: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_NATS_MAX_DELIVER", "10")),
        description="Max delivery attempts for NATS messages",
    )
    nats_ack_wait_seconds: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_NATS_ACK_WAIT_SECONDS", "60")),
        description="ACK wait timeout (seconds). Higher than other services due to embedding generation time.",
    )
    consumer_fetch_size: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_CONSUMER_FETCH_SIZE", "5")),
        description="Number of messages to fetch per batch",
    )
    consumer_timeout_ms: int = Field(
        default_factory=lambda: int(os.environ.get("VECTOR_CONSUMER_TIMEOUT_MS", "5000")),
        description="Fetch timeout in milliseconds",
    )

    # Logging
    log_format: Literal["json", "text"] = Field(
        default_factory=lambda: os.environ.get("VECTOR_LOG_FORMAT", "json"),
        description="Log format (json or text)",
    )

    # Observability
    environment: str = Field(
        default_factory=lambda: os.environ.get("ENVIRONMENT", "development"),
        description="Environment (development, staging, production)",
    )

    # Multi-tenancy
    default_tenant_id: str = Field(
        default_factory=lambda: os.environ.get("VECTOR_DEFAULT_TENANT_ID", "default"),
        description="Default tenant ID for MVP",
    )

    def get_nats_client_id(self) -> str:
        """Get NATS client ID."""
        return super().get_nats_client_id(service_name="vector")


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
