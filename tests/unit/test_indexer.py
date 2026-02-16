"""Tests for VectorIndexer service."""

import pytest
from datetime import date, datetime, UTC
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from vector_service.services.indexer import VectorIndexer


def _make_card(**overrides):
    """Create a mock CatalogItem."""
    card = MagicMock()
    card.id = overrides.get("id", uuid4())
    card.game_id = overrides.get("game_id", uuid4())
    card.canonical_name = overrides.get("canonical_name", "Lightning Bolt")
    card.set_code = overrides.get("set_code", "LEA")
    card.collector_number = overrides.get("collector_number", "161")
    card.rarity = overrides.get("rarity", "common")
    card.type_line = overrides.get("type_line", "Instant")
    card.oracle_text = overrides.get("oracle_text", "Lightning Bolt deals 3 damage to any target.")
    card.mana_cost = overrides.get("mana_cost", "{R}")
    card.cmc = overrides.get("cmc", 1.0)
    card.attributes = overrides.get("attributes", {"colors": ["R"], "keywords": []})
    card.image_uri = overrides.get("image_uri", "https://example.com/bolt.jpg")
    card.released_at = overrides.get("released_at", date(1993, 8, 5))
    card.is_reprint = overrides.get("is_reprint", False)
    return card


class TestBuildDocument:
    """Test document building for embeddings."""

    def setup_method(self):
        self.provider = MagicMock()
        self.provider.get_model_name.return_value = "test-model"
        self.provider.get_dimensions.return_value = 1024
        self.indexer = VectorIndexer(provider=self.provider)

    def test_basic_document(self):
        card = _make_card()
        doc = self.indexer.build_document(card)

        assert "Lightning Bolt" in doc
        assert "Instant" in doc
        assert "{R}" in doc
        assert "3 damage" in doc
        assert "Red" in doc
        assert "LEA" in doc

    def test_creature_with_power_toughness(self):
        card = _make_card(
            canonical_name="Tarmogoyf",
            type_line="Creature — Lhurgoyf",
            oracle_text="Tarmogoyf's power is equal to the number of card types among cards in all graveyards and its toughness is that number plus 1.",
            mana_cost="{1}{G}",
            attributes={"colors": ["G"], "power": "*", "toughness": "1+*", "keywords": []},
        )
        doc = self.indexer.build_document(card)

        assert "Tarmogoyf" in doc
        assert "Creature" in doc
        assert "Power/Toughness: */1+*" in doc
        assert "Green" in doc

    def test_colorless_card(self):
        card = _make_card(
            canonical_name="Sol Ring",
            type_line="Artifact",
            oracle_text="{T}: Add {C}{C}.",
            mana_cost="{1}",
            attributes={"colors": [], "keywords": []},
        )
        doc = self.indexer.build_document(card)

        assert "Sol Ring" in doc
        assert "Artifact" in doc
        assert "Colors:" not in doc

    def test_card_with_keywords(self):
        card = _make_card(
            canonical_name="Baneslayer Angel",
            type_line="Creature — Angel",
            attributes={
                "colors": ["W"],
                "keywords": ["Flying", "First strike", "Lifelink"],
                "power": "5",
                "toughness": "5",
            },
        )
        doc = self.indexer.build_document(card)

        assert "Flying" in doc
        assert "First strike" in doc
        assert "Lifelink" in doc

    def test_no_oracle_text(self):
        card = _make_card(
            canonical_name="Forest",
            type_line="Basic Land — Forest",
            oracle_text=None,
            mana_cost=None,
            cmc=0,
            attributes={"colors": []},
        )
        doc = self.indexer.build_document(card)

        assert "Forest" in doc
        assert "Basic Land" in doc


class TestBuildFilters:
    """Test filter building."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(provider=self.provider)

    def test_basic_filters(self):
        card = _make_card()
        filters = self.indexer.build_filters(card)

        assert filters["set_code"] == "LEA"
        assert filters["rarity"] == "common"
        assert filters["colors"] == ["R"]
        assert filters["cmc"] == 1.0

    def test_creature_filter(self):
        card = _make_card(type_line="Creature — Human Wizard")
        filters = self.indexer.build_filters(card)
        assert filters["is_creature"] is True
        assert "is_spell" not in filters

    def test_spell_filter(self):
        card = _make_card(type_line="Instant")
        filters = self.indexer.build_filters(card)
        assert filters["is_spell"] is True

    def test_land_filter(self):
        card = _make_card(type_line="Basic Land — Forest")
        filters = self.indexer.build_filters(card)
        assert filters["is_land"] is True


class TestIndexBatch:
    """Test batch indexing."""

    @pytest.mark.asyncio
    async def test_empty_batch(self):
        provider = MagicMock()
        indexer = VectorIndexer(provider=provider)

        session = AsyncMock()
        result = await indexer.index_batch(session, [])
        assert result == {"created": 0, "updated": 0}

    @pytest.mark.asyncio
    async def test_index_batch_calls_provider(self):
        provider = AsyncMock()
        provider.embed = AsyncMock(return_value=[[0.1] * 1024])
        provider.get_model_name.return_value = "test-model"
        indexer = VectorIndexer(provider=provider)

        card = _make_card()

        with patch("vector_service.services.indexer.EmbeddingRepository") as mock_repo_cls:
            mock_repo = AsyncMock()
            mock_repo.upsert_embeddings.return_value = {"created": 1, "updated": 0}
            mock_repo_cls.return_value = mock_repo

            session = AsyncMock()
            result = await indexer.index_batch(session, [card])

            assert result["created"] == 1
            provider.embed.assert_called_once()
            mock_repo.upsert_embeddings.assert_called_once()

    @pytest.mark.asyncio
    async def test_index_batch_builds_correct_data(self):
        provider = MagicMock()
        embedding = [0.5] * 1024
        provider.embed = AsyncMock(return_value=[embedding])
        provider.get_model_name.return_value = "bge-m3"
        indexer = VectorIndexer(provider=provider)

        card = _make_card()

        with patch("vector_service.services.indexer.EmbeddingRepository") as mock_repo_cls:
            mock_repo = AsyncMock()
            mock_repo.upsert_embeddings.return_value = {"created": 1, "updated": 0}
            mock_repo_cls.return_value = mock_repo

            session = AsyncMock()
            await indexer.index_batch(session, [card])

            call_args = mock_repo.upsert_embeddings.call_args[0][0]
            assert len(call_args) == 1
            assert call_args[0]["catalog_item_id"] == card.id
            assert call_args[0]["embedding"] == embedding
            assert call_args[0]["embedding_model"] == "bge-m3"
            assert "Lightning Bolt" in call_args[0]["doc_text"]
