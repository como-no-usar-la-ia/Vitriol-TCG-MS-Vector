"""Tests for EmbeddingRepository."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


class TestEmbeddingRepository:
    """Test embedding repository operations."""

    def test_import(self):
        """Verify the repository can be imported."""
        from vector_service.db.repository import EmbeddingRepository
        assert EmbeddingRepository is not None

    def test_models_import(self):
        """Verify models can be imported."""
        from vector_service.db.models import CatalogItem, CatalogEmbedding, Game, EMBEDDING_DIM
        assert EMBEDDING_DIM == 1024
        assert CatalogItem.__tablename__ == "catalog_item"
        assert CatalogEmbedding.__tablename__ == "catalog_embedding"
        assert Game.__tablename__ == "game"
