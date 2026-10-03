"""SQLAlchemy models for Vector Indexer Service.

Imports shared catalog models from mtcg_common and defines Vector-specific models.

WHY CatalogEmbedding is defined here (not in mtcg-common):
- CatalogEmbedding uses pgvector.sqlalchemy.Vector type for the embedding column
- pgvector is only installed in services that need it (Catalog, Vector)
- If defined in mtcg-common, services without pgvector (like Search) would fail to import
- This is a deliberate design decision to avoid forcing pgvector dependency on all services

Models defined locally:
- CatalogEmbedding: Vector embeddings (requires pgvector)
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

# Import shared catalog models from mtcg_common
from mtcg_common.db.catalog import (
    Base,
    CatalogItem,
    Game,
)
from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(UTC)


EMBEDDING_DIM = 1024


class CatalogEmbedding(Base):
    """Vector embeddings for semantic search.

    WHY THIS MODEL IS DEFINED LOCALLY (not in mtcg-common):
    - The 'embedding' column uses pgvector.sqlalchemy.Vector type
    - pgvector is only installed in Catalog and Vector services
    - Other services (Search, BFF, etc.) don't have pgvector and would fail on import
    - This allows shared catalog models without forcing pgvector on all services

    Maps to: catalog_embedding
    """

    __tablename__ = "catalog_embedding"
    __table_args__ = {'extend_existing': True}  # Allow multiple definitions for Alembic

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    catalog_item_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("catalog_item.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    # Vector embedding with pgvector type
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    embedding_version: Mapped[int] = mapped_column(default=1)
    filters: Mapped[dict] = mapped_column(JSONB, default=dict)
    doc_text: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Relationships - unidirectional (no back_populates in CatalogItem)
    # This avoids the need to define the relationship in mtcg-common
    catalog_item: Mapped["CatalogItem"] = relationship(
        "CatalogItem",
        foreign_keys=[catalog_item_id],
        lazy="raise",  # Vector Service doesn't need to load CatalogItem
    )


__all__ = [
    # Shared models (from mtcg-common)
    "Base",
    "CatalogItem",
    "Game",
    # Local models (defined here due to pgvector dependency)
    "CatalogEmbedding",
    # Constants
    "EMBEDDING_DIM",
]
