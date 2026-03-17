"""Tests for VectorIndexer service."""

import pytest
from datetime import date, datetime, UTC
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from vector_service.services.indexer import VectorIndexer

# UUID fijo para simular el juego MTG en los tests
MTG_GAME_ID = UUID("aaaaaaaa-0000-0000-0000-000000000001")


def _make_card(**overrides):
    """Create a mock CatalogItem."""
    card = MagicMock()
    card.id = overrides.get("id", uuid4())
    card.game_id = overrides.get("game_id", MTG_GAME_ID)
    card.canonical_name = overrides.get("canonical_name", "Lightning Bolt")
    card.set_code = overrides.get("set_code", "LEA")
    card.collector_number = overrides.get("collector_number", "161")
    card.rarity = overrides.get("rarity", "common")
    card.type_line = overrides.get("type_line", "Instant")
    card.oracle_text = overrides.get("oracle_text", "Lightning Bolt deals 3 damage to any target.")
    card.mana_cost = overrides.get("mana_cost", "{R}")
    card.cmc = overrides.get("cmc", 1.0)
    attrs = overrides.get("attributes", {"colors": ["R"], "keywords": []})
    card.attributes = attrs
    card.image_uri = overrides.get("image_uri", "https://example.com/bolt.jpg")
    card.released_at = overrides.get("released_at", date(1993, 8, 5))
    card.is_reprint = overrides.get("is_reprint", False)
    card.printed_name_es = overrides.get("printed_name_es", None)
    card.printed_name_fr = overrides.get("printed_name_fr", None)
    card.printed_name_it = overrides.get("printed_name_it", None)
    card.printed_name_pt = overrides.get("printed_name_pt", None)
    card.printed_name_de = overrides.get("printed_name_de", None)
    # Configurar métodos del modelo para que devuelvan valores reales
    card.get_colors.return_value = attrs.get("colors", [])
    card.get_color_identity.return_value = attrs.get("color_identity", attrs.get("colors", []))
    card.get_keywords.return_value = attrs.get("keywords", [])
    card.get_loyalty.return_value = attrs.get("loyalty")
    return card


class TestBuildDocument:
    """Test document building for embeddings."""

    def setup_method(self):
        self.provider = MagicMock()
        self.provider.get_model_name.return_value = "test-model"
        self.provider.get_dimensions.return_value = 1024
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={MTG_GAME_ID: "mtg"},
        )

    def test_basic_document(self):
        card = _make_card()
        doc = self.indexer.build_document(card)

        # Semantic content preserved
        assert "Instant" in doc
        assert "{R}" in doc
        assert "3 damage" in doc
        assert "Red" in doc
        # Non-semantic metadata removed from doc_text
        assert "Set:" not in doc
        assert "Rarity:" not in doc
        assert "Keywords:" not in doc

    def test_document_has_no_e5_prefix(self):
        """build_document no agrega prefijo E5; el provider lo hace."""
        card = _make_card()
        doc = self.indexer.build_document(card)
        assert not doc.startswith("passage: "), (
            "build_document no debe agregar 'passage: '; "
            "el provider agrega el prefijo correcto en embed()"
        )

    def test_creature_with_power_toughness(self):
        card = _make_card(
            canonical_name="Tarmogoyf",
            type_line="Creature — Lhurgoyf",
            oracle_text="Tarmogoyf's power is equal to the number of card types among cards in all graveyards and its toughness is that number plus 1.",
            mana_cost="{1}{G}",
            attributes={"colors": ["G"], "power": "*", "toughness": "1+*", "keywords": []},
        )
        doc = self.indexer.build_document(card)

        # Card name is replaced with "this card" in oracle text
        assert "this card's power" in doc
        assert "Creature" in doc
        assert "P/T: */1+*" in doc
        assert "Green" in doc

    def test_colorless_card(self):
        card = _make_card(
            canonical_name="Chromatic Lantern",
            type_line="Artifact",
            oracle_text="Lands you control have \"{T}: Add one mana of any color.\"\n{T}: Add one mana of any color.",
            mana_cost="{3}",
            attributes={"colors": [], "keywords": []},
        )
        doc = self.indexer.build_document(card)

        assert "Artifact" in doc
        assert "one mana of any color" in doc
        assert "Colors:" not in doc

    def test_card_with_keywords_in_oracle(self):
        card = _make_card(
            canonical_name="Baneslayer Angel",
            type_line="Creature — Angel",
            oracle_text="Flying, first strike, lifelink, protection from Demons and from Dragons",
            mana_cost="{3}{W}{W}",
            attributes={
                "colors": ["W"],
                "keywords": ["Flying", "First strike", "Lifelink"],
                "power": "5",
                "toughness": "5",
            },
        )
        doc = self.indexer.build_document(card)

        # Keywords are now extracted and added as a separate field
        assert "Keywords:" in doc  # New behavior: keywords are extracted
        assert "flying" in doc.lower()
        assert "first strike" in doc.lower()
        assert "lifelink" in doc.lower()
        assert "Creature" in doc

    def test_vanilla_land_returns_none(self):
        """Basic lands without oracle_text are too __REDACTADO_INTERNAL_API_SECRET__ for useful embeddings."""
        card = _make_card(
            canonical_name="Forest",
            type_line="Basic Land — Forest",
            oracle_text=None,
            mana_cost=None,
            cmc=0,
            attributes={"colors": []},
        )
        assert self.indexer.build_document(card) is None

    def test_junk_card_returns_none(self):
        """Cards without oracle_text and junk type_line produce no document."""
        card = _make_card(
            canonical_name="1999 World Championships Ad",
            type_line="Card",
            oracle_text=None,
            mana_cost=None,
            attributes={"colors": []},
        )
        assert self.indexer.build_document(card) is None

    def test_junk_double_face_card_returns_none(self):
        card = _make_card(
            canonical_name="Some Decklist",
            type_line="Card // Card",
            oracle_text=None,
            mana_cost=None,
            attributes={"colors": []},
        )
        assert self.indexer.build_document(card) is None

    def test_card_with_oracle_text_above_min_length(self):
        """Cards with enough semantic content are indexed regardless of type_line."""
        card = _make_card(
            canonical_name="Some Card",
            type_line="Enchantment",
            oracle_text="At the beginning of your upkeep, draw a card.",
            mana_cost="{2}{U}",
            attributes={"colors": ["U"]},
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "draw a card" in doc

    def test_short_doc_text_returns_none(self):
        """Cards whose assembled doc_text is too __REDACTADO_INTERNAL_API_SECRET__ produce no embedding."""
        card = _make_card(
            canonical_name="Sol Ring",
            type_line="Artifact",
            oracle_text="{T}: Add {C}{C}.",
            mana_cost="{1}",
            attributes={"colors": [], "keywords": []},
        )
        doc = self.indexer.build_document(card)
        assert doc is None  # "Artifact\nMana: {1}\n{T}: Add {C}{C}." = 35 chars < 50


class TestBuildFilters:
    """Test filter building."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={MTG_GAME_ID: "mtg"},
        )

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
        indexer = VectorIndexer(provider=provider, game_registry={MTG_GAME_ID: "mtg"})

        session = AsyncMock()
        result = await indexer.index_batch(session, [])
        assert result == {"created": 0, "updated": 0, "skipped": 0}

    @pytest.mark.asyncio
    async def test_index_batch_calls_provider(self):
        provider = AsyncMock()
        provider.embed = AsyncMock(return_value=[[0.1] * 1024])
        provider.get_model_name.return_value = "test-model"
        indexer = VectorIndexer(provider=provider, game_registry={MTG_GAME_ID: "mtg"})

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
        indexer = VectorIndexer(provider=provider, game_registry={MTG_GAME_ID: "mtg"})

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
            # Card name is replaced with "this card" in oracle text
            assert "this card deals 3 damage" in call_args[0]["doc_text"]
            assert "Instant" in call_args[0]["doc_text"]


class TestJunkFilters:
    """Tests para filtros de cartas no jugables."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={MTG_GAME_ID: "mtg"},
        )

    def test_conspiracy_card_returns_none(self):
        """Cartas de tipo Conspiracy deben ser filtradas."""
        card = _make_card(
            canonical_name="Brago's Favor",
            type_line="Conspiracy",
            oracle_text="Hidden agenda. Start the game with this conspiracy face down as you draft.",
            mana_cost=None,
            attributes={"layout": "normal", "colors": []},
        )
        assert self.indexer.build_document(card) is None

    def test_host_layout_returns_none(self):
        """Cartas con layout=host (Unstable) deben ser filtradas."""
        card = _make_card(
            canonical_name="Amateur Auteur",
            type_line="Creature — Human",
            oracle_text="When Amateur Auteur dies, destroy target enchantment.",
            mana_cost="{1}{W}",
            attributes={"layout": "host", "colors": ["W"]},
        )
        assert self.indexer.build_document(card) is None

    def test_dungeon_returns_none(self):
        """Cartas de tipo Dungeon (AFR) deben ser filtradas."""
        card = _make_card(
            canonical_name="Dungeon of the Mad Mage",
            type_line="Dungeon",
            oracle_text="Yawning Portal — You take 1 damage.",
            mana_cost=None,
            attributes={"layout": "normal", "colors": []},
        )
        assert self.indexer.build_document(card) is None

    def test_mtg_document_includes_translations(self):
        """Documento MTG incluye nombres traducidos cuando están disponibles."""
        card = _make_card(
            canonical_name="Lightning Bolt",
            type_line="Instant",
            oracle_text="Lightning Bolt deals 3 damage to any target.",
            mana_cost="{R}",
            attributes={"colors": ["R"], "keywords": []},
            printed_name_es="Rayo",
            printed_name_de="Blitzschlag",
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Names:" in doc
        assert "Lightning Bolt" in doc
        assert "Rayo" in doc
        assert "Blitzschlag" in doc

    def test_mtg_document_no_names_section_when_no_translations(self):
        """Documento MTG no incluye sección Names cuando no hay traducciones."""
        card = _make_card(
            canonical_name="Lightning Bolt",
            type_line="Instant",
            oracle_text="Lightning Bolt deals 3 damage to any target.",
            mana_cost="{R}",
            attributes={"colors": ["R"], "keywords": []},
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Names:" not in doc
