"""Tests for VectorIndexer service."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

from vector_service.services.indexer import VectorIndexer

# UUIDs fijos para simular juegos en los tests
MTG_GAME_ID = UUID("aaaaaaaa-0000-0000-0000-000000000001")
POKEMON_GAME_ID = UUID("bbbbbbbb-0000-0000-0000-000000000002")
YUGIOH_GAME_ID = UUID("cccccccc-0000-0000-0000-000000000003")
LAIREN_GAME_ID = UUID("dddddddd-0000-0000-0000-000000000004")
GENERIC_GAME_ID = UUID("eeeeeeee-0000-0000-0000-000000000005")


def _make_card(**overrides):
    """Create a SimpleNamespace that mimics CatalogItem.

    Usa SimpleNamespace en vez de MagicMock para que acceder a atributos
    no definidos lance AttributeError en vez de devolver silenciosamente
    un mock truthy.
    """
    attrs = overrides.get("attributes", {"colors": ["R"], "keywords": []})
    defaults = {
        "id": uuid4(),
        "game_id": MTG_GAME_ID,
        "canonical_name": "Lightning Bolt",
        "set_code": "LEA",
        "collector_number": "161",
        "rarity": "common",
        "type_line": "Instant",
        "oracle_text": "Lightning Bolt deals 3 damage to any target.",
        "mana_cost": "{R}",
        "cmc": 1.0,
        "attributes": attrs,
        "image_uri": "https://example.com/bolt.jpg",
        "released_at": date(1993, 8, 5),
        "is_reprint": False,
        "printed_name_es": None,
        "printed_name_fr": None,
        "printed_name_it": None,
        "printed_name_pt": None,
        "printed_name_de": None,
    }
    defaults.update(overrides)
    card = SimpleNamespace(**defaults)
    # Métodos que el indexer llama:
    card.get_colors = lambda: attrs.get("colors", [])
    card.get_color_identity = lambda: attrs.get("color_identity", attrs.get("colors", []))
    card.get_keywords = lambda: attrs.get("keywords", [])
    card.get_loyalty = lambda: attrs.get("loyalty")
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
        provider = MagicMock()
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


# ---------------------------------------------------------------------------
# P1.1 — Builders multi-TCG
# ---------------------------------------------------------------------------

class TestPokemonBuilder:
    """Tests para _build_pokemon_document."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={POKEMON_GAME_ID: "pokemon"},
        )

    def test_pokemon_basic_card(self):
        """Builder Pokemon genera documento con energy type, stage, HP."""
        card = _make_card(
            game_id=POKEMON_GAME_ID,
            canonical_name="Pikachu",
            type_line="Pokémon — Basic",
            oracle_text="When you play this Pokémon from your hand onto your Bench, you may flip a coin.",
            attributes={
                "types": ["Lightning"],
                "subtypes": ["Basic"],
                "hp": 60,
                "weaknesses": [{"type": "Fighting", "value": "×2"}],
                "retreatCost": ["Colorless"],
                "attacks": [
                    {
                        "name": "Thunder Jolt",
                        "cost": ["Lightning", "Colorless"],
                        "damage": "30",
                        "text": "Flip a coin. If tails, this Pokémon does 10 damage to itself.",
                    }
                ],
            },
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Type: Pokémon — Basic" in doc
        assert "Energy: Lightning" in doc
        assert "Stage: Basic" in doc
        assert "HP: 60" in doc
        assert "Weakness: Fighting ×2" in doc
        assert "Retreat cost: 1" in doc
        assert "Attack: Thunder Jolt" in doc
        assert "Lightning, Colorless" in doc
        assert "30 damage" in doc

    def test_pokemon_without_weakness(self):
        """Sin weaknesses, no aparece sección Weakness."""
        card = _make_card(
            game_id=POKEMON_GAME_ID,
            canonical_name="Eevee",
            type_line="Pokémon — Basic",
            oracle_text="A playful Pokémon that can evolve into many different forms.",
            attributes={
                "types": ["Colorless"],
                "subtypes": ["Basic"],
                "hp": 50,
            },
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Weakness:" not in doc
        assert "Resistance:" not in doc

    def test_pokemon_with_resistance(self):
        """Resistance se incluye cuando existe."""
        card = _make_card(
            game_id=POKEMON_GAME_ID,
            canonical_name="Lugia",
            type_line="Pokémon — Basic",
            oracle_text="A legendary Pokémon said to have the power to calm storms.",
            attributes={
                "types": ["Psychic"],
                "subtypes": ["Basic"],
                "hp": 130,
                "resistances": [{"type": "Fighting", "value": "-30"}],
            },
        )
        doc = self.indexer.build_document(card)
        assert "Resistance: Fighting -30" in doc

    def test_pokemon_multi_energy_type(self):
        """Pokemon con múltiples energy types."""
        card = _make_card(
            game_id=POKEMON_GAME_ID,
            canonical_name="Dragonite",
            type_line="Pokémon — Stage 2",
            oracle_text="It is said to make its home somewhere in the sea. It guides crews of shipwrecks to shore.",
            attributes={
                "types": ["Dragon", "Lightning"],
                "subtypes": ["Stage 2"],
                "hp": 160,
            },
        )
        doc = self.indexer.build_document(card)
        assert "Energy: Dragon, Lightning" in doc

    def test_pokemon_attack_without_cost(self):
        """Attack sin cost ni damage solo muestra nombre y texto."""
        card = _make_card(
            game_id=POKEMON_GAME_ID,
            canonical_name="Mew",
            type_line="Pokémon — Basic",
            oracle_text="A mythical Pokémon that can learn any move.",
            attributes={
                "types": ["Psychic"],
                "subtypes": ["Basic"],
                "hp": 50,
                "attacks": [{"name": "Miracle Burst", "text": "Choose 1 of your opponent's Pokémon's attacks."}],
            },
        )
        doc = self.indexer.build_document(card)
        assert "Attack: Miracle Burst" in doc
        assert "damage" not in doc.lower().split("attack:")[1].split("\n")[0].lower()


class TestYugiohBuilder:
    """Tests para _build_yugioh_document."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={YUGIOH_GAME_ID: "yugioh"},
        )

    def test_yugioh_monster_card(self):
        """Builder Yu-Gi-Oh genera documento con attribute, race, level, ATK/DEF."""
        card = _make_card(
            game_id=YUGIOH_GAME_ID,
            canonical_name="Blue-Eyes White Dragon",
            type_line="Monster — Dragon",
            oracle_text="This legendary dragon is a powerful engine of destruction.",
            attributes={
                "attribute": "LIGHT",
                "race": "Dragon",
                "level": 8,
                "atk": 3000,
                "def": 2500,
            },
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Type: Monster — Dragon" in doc
        assert "Attribute: LIGHT" in doc
        assert "Race: Dragon" in doc
        assert "Level: 8" in doc
        assert "ATK: 3000 / DEF: 2500" in doc

    def test_yugioh_link_monster(self):
        """Link monster muestra Link en vez de Level, DEF puede estar ausente."""
        card = _make_card(
            game_id=YUGIOH_GAME_ID,
            canonical_name="Firewall Dragon",
            type_line="Monster — Cyberse / Link",
            oracle_text="Once while face-up on the field, you can Special Summon a monster.",
            attributes={
                "attribute": "DARK",
                "race": "Cyberse",
                "linkval": 4,
                "atk": 2500,
            },
        )
        doc = self.indexer.build_document(card)
        assert "Link: 4" in doc
        assert "Level:" not in doc
        assert "ATK: 2500" in doc
        assert "DEF:" not in doc

    def test_yugioh_spell_card(self):
        """Spell card sin stats de monstruo."""
        card = _make_card(
            game_id=YUGIOH_GAME_ID,
            canonical_name="Dark Hole",
            type_line="Spell — Normal",
            oracle_text="Destroy all monsters on the field.",
            attributes={"race": "Normal"},
        )
        doc = self.indexer.build_document(card)
        assert "Type: Spell — Normal" in doc
        assert "ATK:" not in doc
        assert "Level:" not in doc

    def test_yugioh_keyword_extraction(self):
        """Keywords de Yu-Gi-Oh se extraen del oracle text."""
        card = _make_card(
            game_id=YUGIOH_GAME_ID,
            canonical_name="Ash Blossom",
            type_line="Monster — Zombie / Tuner",
            oracle_text="When a card effect that includes any of these effects is activated: Special summon, add from deck, or send to gy — negate that effect.",
            attributes={
                "attribute": "FIRE",
                "race": "Zombie",
                "level": 3,
                "atk": 0,
                "def": 0,
            },
        )
        doc = self.indexer.build_document(card)
        assert "Keywords:" in doc
        assert "Special Summon" in doc
        assert "Negate" in doc

    def test_yugioh_card_name_replaced_in_oracle(self):
        """El nombre de la carta se reemplaza con 'this card' en oracle."""
        card = _make_card(
            game_id=YUGIOH_GAME_ID,
            canonical_name="Sangan",
            type_line="Monster — Fiend",
            oracle_text="If Sangan is sent from the field to the GY: add 1 monster with 1500 or less ATK.",
            attributes={
                "attribute": "DARK",
                "race": "Fiend",
                "level": 3,
                "atk": 1000,
                "def": 600,
            },
        )
        doc = self.indexer.build_document(card)
        assert "this card" in doc
        assert "Sangan" not in doc.split("\n")[-1]


class TestLairenBuilder:
    """Tests para _build_lairen_document."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={LAIREN_GAME_ID: "lairen"},
        )

    def test_lairen_basic_card(self):
        """Builder Lairen incluye type_line y atributos escalares."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            canonical_name="Guerrero Sombra",
            type_line="Unidad — Guerrero",
            oracle_text="Cuando esta carta entra al campo, destruye un recurso objetivo.",
            attributes={
                "cost": 3,
                "faction": "Oscuridad",
                "power": 4,
                "health": 3,
            },
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Type: Unidad — Guerrero" in doc
        assert "Cost: 3" in doc
        assert "Faction: Oscuridad" in doc
        assert "Power: 4" in doc
        assert "Health: 3" in doc

    def test_lairen_skips_metadata_attrs(self):
        """Lairen ignora atributos no semánticos (layout, image_uris, etc.)."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            canonical_name="Hechicero",
            type_line="Unidad — Mago",
            oracle_text="Puedes jugar un hechizo adicional este turno.",
            attributes={
                "cost": 2,
                "layout": "normal",
                "image_uris": "https://example.com/img.png",
                "legalities": {"standard": "legal"},
                "prices": {"usd": "1.50"},
                "purchase_uris": {"tcgplayer": "https://example.com"},
            },
        )
        doc = self.indexer.build_document(card)
        assert "Layout:" not in doc
        assert "Image Uris:" not in doc
        assert "Legalities:" not in doc
        assert "Prices:" not in doc
        assert "Purchase Uris:" not in doc

    def test_lairen_list_attributes(self):
        """Atributos tipo lista se incluyen separados por coma."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            canonical_name="Paladín",
            type_line="Unidad — Paladin",
            oracle_text="Gana +1 de poder por cada aliado en el campo.",
            attributes={
                "cost": 4,
                "traits": ["Caballero", "Santo"],
            },
        )
        doc = self.indexer.build_document(card)
        assert "Traits: Caballero, Santo" in doc

    def test_lairen_empty_and_false_values_skipped(self):
        """Strings vacíos y False se omiten."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            canonical_name="Explorador",
            type_line="Unidad — Explorador",
            oracle_text="Puedes buscar en tu mazo una carta de terreno.",
            attributes={
                "cost": 1,
                "nickname": "",
                "is_elite": False,
                "faction": "Luz",
            },
        )
        doc = self.indexer.build_document(card)
        assert "Nickname:" not in doc
        assert "Is Elite:" not in doc
        assert "Faction: Luz" in doc

    # ── Campos explícitos Lairen ───────────────────────────────────────────

    def test_lairen_subtypes_list(self):
        """subtypes=['DRAGON', 'ETERNO'] → 'Tribus: DRAGON, ETERNO' en el documento."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura - DRAGON ETERNO",
            oracle_text="Cuando entra al campo inflige 1 daño a cada criatura enemiga.",
            attributes={"subtypes": ["DRAGON", "ETERNO"], "power": 2, "defense": 1},
        )
        doc = self.indexer.build_document(card)
        assert "Tribus: DRAGON, ETERNO" in doc

    def test_lairen_subtypes_single(self):
        """subtypes=['PIRATA'] → 'Tribus: PIRATA'."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura - PIRATA",
            oracle_text="Una criatura pirata con habilidades de saqueo y pillaje.",
            attributes={"subtypes": ["PIRATA"], "power": 1, "defense": 1},
        )
        doc = self.indexer.build_document(card)
        assert "Tribus: PIRATA" in doc

    def test_lairen_element_attr_silently_ignored(self):
        """Cartas legacy con 'element' en attrs no lo muestran en el documento."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura",
            oracle_text="Una criatura con atributo element legacy en sus datos.",
            attributes={"element": "fire", "power": 2, "defense": 1},
        )
        doc = self.indexer.build_document(card)
        # element ya no es un campo válido — se omite silenciosamente
        assert "Element:" not in doc

    def test_lairen_power_defense_pair(self):
        """Con power y defense → formato 'P/D: 5/5'."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura Legendaria",
            oracle_text="Cuando esta criatura entra al campo, destruye otra criatura objetivo.",
            attributes={"power": 5, "defense": 5},
        )
        doc = self.indexer.build_document(card)
        assert "P/D: 5/5" in doc

    def test_lairen_power_zero_not_skipped(self):
        """power=0 no se omite (fix: 0==False en Python)."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura Vegetal",
            oracle_text="Defensa. Al ser destruida puede generar dos tokens de Hiedra.",
            attributes={"power": 0, "defense": 4},
        )
        doc = self.indexer.build_document(card)
        assert "P/D: 0/4" in doc
        assert "P/D:" in doc  # se muestra el par, no se omite por power=0

    def test_lairen_only_power_no_defense(self):
        """Solo power (sin defense) → 'Power: N' en vez de par."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura",
            oracle_text="Una criatura básica con solo un stat de ataque definido aquí.",
            attributes={"power": 3},
        )
        doc = self.indexer.build_document(card)
        assert "Power: 3" in doc
        assert "P/D:" not in doc

    def test_lairen_keywords_formatted(self):
        """keywords=['haste','equip'] → 'Keywords: Haste, Equip' (title case)."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Artefacto - Equipamiento",
            oracle_text="La criatura equipada gana +2/+0 y tiene la habilidad de atravesar.",
            attributes={"keywords": ["equip"], "power_bonus": 2, "defense_bonus": 0},
        )
        doc = self.indexer.build_document(card)
        assert "Keywords: Equip" in doc

    def test_lairen_effect_type_formatted(self):
        """effect_type='token_generation' → 'Effect: Token Generation' (readable)."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Hechizo",
            oracle_text="Genera dos tokens de Criatura de Pantano con el poder de uno.",
            attributes={"effect_type": "token_generation"},
        )
        doc = self.indexer.build_document(card)
        assert "Effect: Token Generation" in doc

    def test_lairen_mana_cost_and_cmc(self):
        """mana_cost y cmc del CatalogItem se incluyen en el documento."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Interrupción",
            oracle_text="Contrarresta el hechizo o habilidad objetivo del adversario.",
            mana_cost="2",
            cmc=2.0,
            attributes={},
        )
        doc = self.indexer.build_document(card)
        assert "Cost: 2" in doc
        assert "CMC: 2" in doc

    def test_lairen_power_bonus(self):
        """power_bonus/defense_bonus → 'Bonus: +2/+0'."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Artefacto - Equipamiento",
            oracle_text="La criatura equipada gana un bono de poder en combate total.",
            attributes={"power_bonus": 2, "defense_bonus": 0},
        )
        doc = self.indexer.build_document(card)
        assert "Bonus: +2/+0" in doc

    def test_lairen_damage(self):
        """damage=2 → 'Damage: 2' en el documento."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Hechizo",
            oracle_text="Inflige 2 puntos de daño a cualquier objetivo del adversario.",
            attributes={"damage": 2, "effect_type": "damage"},
        )
        doc = self.indexer.build_document(card)
        assert "Damage: 2" in doc

    def test_lairen_tokens_nested_dict(self):
        """tokens dict anidado → 'Tokens: 2x 1/1'."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Hechizo",
            oracle_text="Genera dos tokens de Criatura de Pantano 1/1 en el campo.",
            attributes={
                "tokens": {"count": 2, "power": 1, "defense": 1},
                "effect_type": "token_generation",
            },
        )
        doc = self.indexer.build_document(card)
        assert "Tokens: 2x 1/1" in doc

    def test_lairen_transform_into_with_stats(self):
        """transform_into dict anidado → 'Transforms into: Nombre (P/D)'."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura - Huevo",
            oracle_text="Al comienzo de tu tercer turno se transforma en un dragón.",
            attributes={
                "power": 0,
                "defense": 3,
                "transform_into": {"name": "Dragón de Fuego", "power": 4, "defense": 4},
                "effect_type": "transform",
            },
        )
        doc = self.indexer.build_document(card)
        assert "Transforms into: Dragón de Fuego (4/4)" in doc

    def test_lairen_transform_into_name_only(self):
        """transform_into sin stats → solo el nombre."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura",
            oracle_text="Esta criatura puede transformarse en algo más poderoso.",
            attributes={
                "power": 1,
                "defense": 1,
                "transform_into": {"name": "Forma Ascendida"},
            },
        )
        doc = self.indexer.build_document(card)
        assert "Transforms into: Forma Ascendida" in doc
        # Sin stats no debe aparecer el par (P/D)
        assert "Forma Ascendida (" not in doc

    def test_lairen_explicit_fields_before_fallback(self):
        """Campos explícitos (subtypes, P/D) aparecen antes que los attrs del fallback."""
        card = _make_card(
            game_id=LAIREN_GAME_ID,
            type_line="Criatura - DRAGON",
            oracle_text="Cuando entra al campo, puede atacar inmediatamente al rival.",
            attributes={
                "subtypes": ["DRAGON"],
                "power": 3,
                "defense": 2,
                "faction": "Llamas Eternas",  # fallback attr
            },
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        tribes_pos = doc.find("Tribus:")
        pd_pos = doc.find("P/D:")
        faction_pos = doc.find("Faction:")
        assert tribes_pos < pd_pos < faction_pos


class TestGenericBuilder:
    """Tests para _build_generic_document (fallback)."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={},  # Sin registry → todo va a generic
        )

    def test_generic_card(self):
        """Builder genérico usa type, keywords, cost y oracle."""
        card = _make_card(
            game_id=GENERIC_GAME_ID,
            canonical_name="Fireball",
            type_line="Spell — Fire",
            oracle_text="Deal 6 fire damage to target creature or player.",
            mana_cost="{3}{R}{R}",
            attributes={"keywords": ["Burn", "Direct Damage"]},
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Type: Spell — Fire" in doc
        assert "Keywords: Burn, Direct Damage" in doc
        assert "Cost: {3}{R}{R}" in doc
        assert "Deal 6 fire damage" in doc

    def test_generic_card_name_replaced_in_oracle(self):
        """El nombre de la carta se reemplaza con 'this card' en oracle."""
        card = _make_card(
            game_id=GENERIC_GAME_ID,
            canonical_name="Fireball",
            type_line="Spell — Fire",
            oracle_text="Fireball deals 6 fire damage to target creature or player divided as you choose.",
            mana_cost="{3}{R}{R}",
            attributes={"keywords": ["Burn"]},
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "this card" in doc
        assert "Fireball" not in doc

    def test_generic_without_optional_fields(self):
        """Sin keywords ni mana_cost, solo type y oracle."""
        card = _make_card(
            game_id=GENERIC_GAME_ID,
            canonical_name="Basic Strike",
            type_line="Action",
            oracle_text="Deal 2 damage to target unit. This is a basic action available to all players.",
            mana_cost=None,
            attributes={},
        )
        doc = self.indexer.build_document(card)
        assert doc is not None
        assert "Type: Action" in doc
        assert "Keywords:" not in doc
        assert "Cost:" not in doc

    def test_generic_unknown_game_dispatches(self):
        """game_id no registrado en registry → usa builder genérico."""
        indexer = VectorIndexer(provider=MagicMock(), game_registry={})
        card = _make_card(
            game_id=GENERIC_GAME_ID,
            canonical_name="Mystery Card",
            type_line="Unknown Type",
            oracle_text="This is a card from an unknown game with enough text to pass the minimum length threshold.",
            attributes={},
        )
        doc = indexer.build_document(card)
        assert doc is not None
        assert "Type: Unknown Type" in doc


# ---------------------------------------------------------------------------
# P1.2 — build_filters completo
# ---------------------------------------------------------------------------

class TestBuildFiltersComplete:
    """Tests para filtros faltantes de build_filters."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={MTG_GAME_ID: "mtg"},
        )

    def test_enchantment_filter(self):
        card = _make_card(
            type_line="Enchantment",
            oracle_text="At the beginning of your upkeep, draw a card.",
            attributes={"colors": ["U"]},
        )
        filters = self.indexer.build_filters(card)
        assert filters["is_enchantment"] is True

    def test_artifact_filter(self):
        card = _make_card(
            canonical_name="Sol Ring",
            type_line="Artifact",
            oracle_text="{T}: Add {C}{C}.",
            attributes={"colors": []},
        )
        filters = self.indexer.build_filters(card)
        assert filters["is_artifact"] is True

    def test_planeswalker_filter(self):
        card = _make_card(
            canonical_name="Jace, the Mind Sculptor",
            type_line="Planeswalker — Jace",
            oracle_text="+2: Look at the top card of target player's library.",
            attributes={"colors": ["U"], "loyalty": "3"},
        )
        filters = self.indexer.build_filters(card)
        assert filters["is_planeswalker"] is True

    def test_battle_filter(self):
        card = _make_card(
            canonical_name="Invasion of Fiora",
            type_line="Battle — Siege",
            oracle_text="As Invasion of Fiora enters the battlefield, choose a player.",
            attributes={"colors": ["B", "W"]},
        )
        filters = self.indexer.build_filters(card)
        assert filters["is_battle"] is True

    def test_legal_in_filter(self):
        """legal_in contiene formatos donde el status es 'legal'."""
        card = _make_card(
            attributes={
                "colors": ["R"],
                "legalities": {
                    "standard": "legal",
                    "modern": "legal",
                    "commander": "banned",
                    "legacy": "legal",
                    "vintage": "restricted",
                },
            },
        )
        filters = self.indexer.build_filters(card)
        assert "standard" in filters["legal_in"]
        assert "modern" in filters["legal_in"]
        assert "legacy" in filters["legal_in"]
        assert "commander" not in filters["legal_in"]
        assert "vintage" not in filters["legal_in"]

    def test_game_id_in_filters(self):
        """game_id siempre se incluye como string."""
        card = _make_card()
        filters = self.indexer.build_filters(card)
        assert filters["game_id"] == str(MTG_GAME_ID)

    def test_multi_type_card(self):
        """Carta con múltiples tipos activa varios filtros."""
        card = _make_card(
            type_line="Artifact Creature — Golem",
            oracle_text="Modular — Sunburst",
            attributes={"colors": []},
        )
        filters = self.indexer.build_filters(card)
        assert filters["is_creature"] is True
        assert filters["is_artifact"] is True
        assert "is_land" not in filters

    def test_no_legalities_no_legal_in_filter(self):
        """Sin legalities, no se incluye legal_in."""
        card = _make_card(attributes={"colors": ["R"]})
        filters = self.indexer.build_filters(card)
        assert "legal_in" not in filters


# ---------------------------------------------------------------------------
# P1.2b — build_filters Lairen
# ---------------------------------------------------------------------------

class TestBuildFiltersLairen:
    """Tests para build_filters() con cartas de Lairen TCG."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={LAIREN_GAME_ID: "lairen"},
        )

    def _make_lairen_card(self, **overrides):
        """Carta Lairen con game_id correcto."""
        defaults = {
            "game_id": LAIREN_GAME_ID,
            "attributes": {},
        }
        defaults.update(overrides)
        return _make_card(**defaults)

    # ── Flags de tipo ──────────────────────────────────────────────────────

    @pytest.mark.parametrize("type_line", [
        "Criatura",
        "Criatura Legendaria",
        "Criatura Vegetal",
        "Criatura - Huevo",
    ])
    def test_criatura_flag(self, type_line: str):
        card = self._make_lairen_card(type_line=type_line)
        filters = self.indexer.build_filters(card)
        assert filters["is_creature"] is True

    @pytest.mark.parametrize("type_line", [
        "Hechizo",
        "Hechizo de Destierro",
        "Golpe de Batalla",
    ])
    def test_hechizo_flag(self, type_line: str):
        card = self._make_lairen_card(type_line=type_line)
        filters = self.indexer.build_filters(card)
        assert filters["is_spell"] is True

    def test_interrupcion_flag(self):
        card = self._make_lairen_card(type_line="Interrupción")
        filters = self.indexer.build_filters(card)
        assert filters["is_interrupt"] is True

    def test_interrupcion_sin_tilde(self):
        card = self._make_lairen_card(type_line="Interrupcion")
        filters = self.indexer.build_filters(card)
        assert filters["is_interrupt"] is True

    @pytest.mark.parametrize("type_line", [
        "Artefacto",
        "Artefacto - Equipamiento",
    ])
    def test_artefacto_flag(self, type_line: str):
        card = self._make_lairen_card(type_line=type_line)
        filters = self.indexer.build_filters(card)
        assert filters["is_artifact"] is True

    def test_encantamiento_flag(self):
        card = self._make_lairen_card(type_line="Encantamiento")
        filters = self.indexer.build_filters(card)
        assert filters["is_enchantment"] is True

    @pytest.mark.parametrize("type_line", [
        "Maldición",
        "Maldicion",
    ])
    def test_maldicion_flag(self, type_line: str):
        card = self._make_lairen_card(type_line=type_line)
        filters = self.indexer.build_filters(card)
        assert filters["is_curse"] is True

    # ── Filtro de subtipo/tribu ────────────────────────────────────────────

    @pytest.mark.parametrize("subtypes,expected", [
        (["DRAGON"], ["DRAGON"]),
        (["PIRATA"], ["PIRATA"]),
        (["DRAGON", "ETERNO"], ["DRAGON", "ETERNO"]),
        (["MAGO", "RAPIDA"], ["MAGO", "RAPIDA"]),
    ])
    def test_subtypes_filter(self, subtypes: list, expected: list):
        card = self._make_lairen_card(
            type_line="Criatura",
            attributes={"subtypes": subtypes},
        )
        filters = self.indexer.build_filters(card)
        assert filters["subtypes"] == expected

    def test_no_subtypes_when_absent(self):
        card = self._make_lairen_card(type_line="Hechizo", attributes={})
        filters = self.indexer.build_filters(card)
        assert "subtypes" not in filters

    def test_element_attr_not_stored_in_filters(self):
        """Cartas legacy con 'element' no generan filtro en JSONB."""
        card = self._make_lairen_card(
            type_line="Criatura",
            attributes={"element": "fire"},
        )
        filters = self.indexer.build_filters(card)
        assert "element" not in filters

    # ── MTG flags no aparecen en Lairen ───────────────────────────────────

    def test_no_mtg_flags_in_lairen(self):
        """Flags MTG (is_land, is_planeswalker) no se generan para Lairen."""
        card = self._make_lairen_card(type_line="Criatura Legendaria")
        filters = self.indexer.build_filters(card)
        assert "is_land" not in filters
        assert "is_planeswalker" not in filters
        assert "is_battle" not in filters

    # ── Filtro legal_in derivado de prohibited ────────────────────────────

    _ALL_FORMATS = [
        "dominacion", "antiguo", "alianza",
        "guardian", "escudero", "sellado", "draft", "alquimia",
    ]
    _BAN_FORMATS = {"dominacion", "antiguo", "alianza"}

    def test_legal_in_not_prohibited(self):
        """Carta no prohibida es legal en los 8 formatos Lairen."""
        card = self._make_lairen_card(
            type_line="Hechizo",
            attributes={"prohibited": False},
        )
        filters = self.indexer.build_filters(card)
        assert set(filters["legal_in"]) == set(self._ALL_FORMATS)

    def test_legal_in_prohibited(self):
        """Carta prohibida excluye dominacion/antiguo/alianza."""
        card = self._make_lairen_card(
            type_line="Criatura",
            attributes={"prohibited": True},
        )
        filters = self.indexer.build_filters(card)
        legal_set = set(filters["legal_in"])
        assert legal_set == set(self._ALL_FORMATS) - self._BAN_FORMATS
        assert "dominacion" not in legal_set
        assert "antiguo" not in legal_set
        assert "alianza" not in legal_set

    def test_legal_in_absent_prohibited_defaults_to_all(self):
        """Sin clave prohibited, la carta es legal en todos los formatos."""
        card = self._make_lairen_card(
            type_line="Hechizo",
            attributes={},
        )
        filters = self.indexer.build_filters(card)
        assert set(filters["legal_in"]) == set(self._ALL_FORMATS)

    # ── Campos compartidos siguen presentes ───────────────────────────────

    def test_shared_fields_present(self):
        """game_id, set_code y rarity siempre se incluyen."""
        card = self._make_lairen_card(
            type_line="Criatura",
            set_code="BASE",
            rarity="common",
        )
        filters = self.indexer.build_filters(card)
        assert filters["game_id"] == str(LAIREN_GAME_ID)
        assert filters["set_code"] == "BASE"
        assert filters["rarity"] == "common"


# ---------------------------------------------------------------------------
# P1.3 — _clean_oracle_text directo
# ---------------------------------------------------------------------------

class TestCleanOracleText:
    """Tests directos para _clean_oracle_text."""

    def setup_method(self):
        self.provider = MagicMock()
        self.indexer = VectorIndexer(
            provider=self.provider,
            game_registry={MTG_GAME_ID: "mtg"},
        )

    def test_truncate_at_500_chars(self):
        """Oracle text > 500 chars se trunca con '...'."""
        long_text = "A" * 600
        result = self.indexer._clean_oracle_text(long_text, "Test Card")
        assert len(result) == 503  # 500 + "..."
        assert result.endswith("...")

    def test_exactly_500_chars_not_truncated(self):
        """Oracle text de exactamente 500 chars no se trunca."""
        text = "A" * 500
        result = self.indexer._clean_oracle_text(text, "")
        assert len(result) == 500
        assert not result.endswith("...")

    def test_card_name_with_regex_special_chars(self):
        """Nombre con caracteres regex (paréntesis, +) se escapa correctamente."""
        oracle = "Jace+1 (the Mind) deals damage equal to Jace+1 (the Mind)'s loyalty."
        result = self.indexer._clean_oracle_text(oracle, "Jace+1 (the Mind)")
        assert "this card" in result
        assert "Jace+1" not in result

    def test_whitespace_normalization(self):
        """Múltiples espacios y newlines se normalizan."""
        text = "Deal   damage.\n\n\nThen   draw."
        result = self.indexer._clean_oracle_text(text, "")
        assert "Deal damage. Then draw." == result

    def test_empty_card_name_no_replacement(self):
        """Sin card_name, no se hace reemplazo."""
        text = "Lightning Bolt deals 3 damage."
        result = self.indexer._clean_oracle_text(text, "")
        assert "Lightning Bolt" in result


# ---------------------------------------------------------------------------
# P1.4 — _extract_keywords_by_boundary directo
# ---------------------------------------------------------------------------

class TestExtractKeywordsByBoundary:
    """Tests directos para _extract_keywords_by_boundary."""

    def test_fear_not_in_appear(self):
        """'fear' no se detecta dentro de 'appear' (boundary check)."""
        keywords = frozenset({"fear"})
        result = VectorIndexer._extract_keywords_by_boundary(
            "When this creature appears on the battlefield", keywords
        )
        assert result == []

    def test_rush_not_in_flourish(self):
        """'rush' no se detecta dentro de 'flourish'."""
        keywords = frozenset({"rush"})
        result = VectorIndexer._extract_keywords_by_boundary(
            "The garden flourishes in spring", keywords
        )
        assert result == []

    def test_actual_keyword_detected(self):
        """Keyword real con word boundaries se detecta."""
        keywords = frozenset({"flying", "haste"})
        result = VectorIndexer._extract_keywords_by_boundary(
            "Flying, haste, protection from red", keywords
        )
        assert "Flying" in result
        assert "Haste" in result

    def test_case_insensitive(self):
        """Matching es case-insensitive, output en title case."""
        keywords = frozenset({"trample"})
        result = VectorIndexer._extract_keywords_by_boundary(
            "This creature has TRAMPLE ability", keywords
        )
        assert result == ["Trample"]

    def test_sorted_output(self):
        """Keywords se devuelven ordenadas alfabéticamente."""
        keywords = frozenset({"haste", "flying", "trample"})
        result = VectorIndexer._extract_keywords_by_boundary(
            "Flying, trample, haste", keywords
        )
        assert result == ["Flying", "Haste", "Trample"]

    def test_empty_text_returns_empty(self):
        """Texto vacío devuelve lista vacía."""
        keywords = frozenset({"flying"})
        result = VectorIndexer._extract_keywords_by_boundary("", keywords)
        assert result == []
