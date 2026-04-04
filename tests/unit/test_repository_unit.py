"""Tests unitarios de EmbeddingRepository — lógica sin DB.

Los métodos que requieren PostgreSQL+pgvector (semantic_search, upsert, etc.)
quedan documentados como integration tests pendientes. Aquí testeamos la
inicialización, validación de inputs y lógica que no necesita sesión real.
"""

from unittest.mock import AsyncMock

import pytest

from vector_service.db.repository import EmbeddingRepository


class TestRepositoryInit:
    """Tests de inicialización del repository."""

    def test_init_stores_session(self):
        """El session se almacena correctamente."""
        session = AsyncMock()
        repo = EmbeddingRepository(session)
        assert repo.session is session


class TestUpsertInputValidation:
    """Tests de validación de inputs para upsert_embeddings."""

    @pytest.mark.asyncio
    async def test_empty_items_returns_zero(self):
        """Lista vacía → {created: 0, updated: 0} sin tocar la DB."""
        session = AsyncMock()
        repo = EmbeddingRepository(session)
        result = await repo.upsert_embeddings([])
        assert result == {"created": 0, "updated": 0}
        # No se ejecutó ninguna query
        session.execute.assert_not_called()


class TestSemanticSearchCollectionEmpty:
    """Tests de edge cases de semantic_search_in_collection."""

    @pytest.mark.asyncio
    async def test_empty_ids_returns_empty(self):
        """Lista vacía de IDs → lista vacía sin query."""
        session = AsyncMock()
        repo = EmbeddingRepository(session)
        result = await repo.semantic_search_in_collection(
            query_embedding=[0.1] * 1024,
            catalog_item_ids=[],
        )
        assert result == []
        session.execute.assert_not_called()


class TestRepositoryDocstring:
    """Verificar que los métodos documentados existen."""

    def test_has_all_public_methods(self):
        """Todos los métodos públicos del repository existen."""
        expected_methods = [
            "semantic_search",
            "semantic_search_in_collection",
            "upsert_embeddings",
            "delete_redundant_embeddings",
            "get_unindexed_items",
            "get_stale_translation_items",
            "count_stale_translation_items",
            "get_all_items_for_reindex",
            "count_catalog_items",
            "count_embeddings",
            "get_game_by_code",
            "get_item_by_id",
        ]
        for method_name in expected_methods:
            assert hasattr(EmbeddingRepository, method_name), (
                f"Falta método {method_name} en EmbeddingRepository"
            )
