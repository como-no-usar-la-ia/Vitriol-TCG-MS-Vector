"""Core indexing logic for vector embeddings."""

import logging
import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from vector_service.db.models import CatalogItem
from vector_service.db.repository import EmbeddingRepository
from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class VectorIndexer:
    """Service for generating and storing card embeddings.

    Supports multi-game document building via a game_id→code registry.
    Each game has its own document builder that knows the semantics of that
    game's attributes (colors in MTG, energy types in Pokémon, etc.).

    Usage:
        game_registry = {
            UUID("...mtg-uuid..."): "mtg",
            UUID("...pokemon-uuid..."): "pokemon",
            UUID("...yugioh-uuid..."): "yugioh",
            UUID("...lairen-uuid..."): "lairen",
        }
        indexer = VectorIndexer(provider=provider, game_registry=game_registry)
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        game_registry: dict[UUID, str] | None = None,
        batch_size: int = 100,
        db_batch_size: int = 500,
    ):
        self.provider = provider
        self.game_registry = game_registry or {}  # game_id → game_code
        self.batch_size = batch_size
        self.db_batch_size = db_batch_size

    # -------------------------------------------------------------------------
    # Junk filters (shared across all games)
    # -------------------------------------------------------------------------

    _JUNK_TYPE_LINES = frozenset({
        "Card", "Card // Card", "Stickers", "Emblem // Card",
        "Token", "Token Creature", "Token Artifact", "Token Enchantment",
        "Token Land", "Token Planeswalker",
        "Double-Faced Token", "Emblem", "Card // Token",
        "Adventure Card", "Dungeon Card", "Hero Card",
        "Plane", "Phenomenon", "Scheme", "Vanguard",
        "Artifact — Contraption", "Artifact — Fortification",
        "Conspiracy",                 # Draft-only, van en command zone (29 cartas, layout=normal)
        "Conspiracy — Secret Mission",  # Variante (1 carta, layout=normal)
        "Hero",                       # Magic Origins promo no jugable (16 cartas, layout=normal)
        "Dungeon",                    # AFR dungeons, van en command zone (8 cartas, layout=normal)
    })

    _JUNK_LAYOUTS = frozenset({
        "token", "emblem", "stickers", "double_faced_token",
        "art_series", "planar", "scheme", "vanguard",
        "host",    # Unstable host creatures (silver-border/acorn, 29 cartas)
        "augment", # Unstable augment cards (silver-border/acorn, 17 cartas)
    })

    MIN_DOC_LENGTH = 50

    # -------------------------------------------------------------------------
    # Shared helpers
    # -------------------------------------------------------------------------

    def _has_semantic_content(self, card: CatalogItem) -> bool:
        """Return False for tokens, emblems, and other non-playable entries."""
        type_line = card.type_line or ""
        layout = card.attributes.get("layout", "")

        if layout.lower() in self._JUNK_LAYOUTS:
            return False
        if type_line in self._JUNK_TYPE_LINES or not type_line:
            return False
        type_lower = type_line.lower()
        if type_lower.startswith("token") or "token" in type_lower:
            return False
        return True

    def _clean_oracle_text(self, oracle_text: str, card_name: str) -> str:
        """Normalize oracle text for embedding.

        - Keeps reminder text in parentheses: it explains keywords semantically.
          e.g. "Flying (This creature can't be blocked except by creatures with
          flying or reach.)" — the parenthetical is signal, not noise.
        - Replaces self-references with "this card" to reduce identity noise.
        - Caps at 500 chars to avoid oracle dominating the embedding.
        """
        cleaned = oracle_text

        if card_name:
            escaped = re.escape(card_name)
            cleaned = re.sub(escaped, "this card", cleaned, flags=re.IGNORECASE)

        cleaned = " ".join(cleaned.split())

        if len(cleaned) > 500:
            cleaned = cleaned[:500] + "..."

        return cleaned.strip()

    @staticmethod
    def _extract_keywords_by_boundary(text: str, keyword_set: frozenset[str]) -> list[str]:
        """Extract keywords using word-boundary matching to prevent false positives.

        Uses \\b regex anchors instead of substring 'in' checks.
        Prevents matches like "rush" inside "flourish" or "fear" inside "appear".
        """
        text_lower = text.lower()
        found = set()
        for kw in keyword_set:
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, text_lower):
                found.add(kw.title())
        return sorted(found)

    # -------------------------------------------------------------------------
    # Entry point: build_document dispatches to per-game builder
    # -------------------------------------------------------------------------

    def build_document(self, card: CatalogItem) -> str | None:
        """Build a semantic passage for embedding, dispatching by game.

        Returns None for non-indexable cards or documents too __REDACTADO_INTERNAL_API_SECRET__ to be useful.

        Returns plain text WITHOUT E5 prefixes. The embedding provider is
        responsible for adding the correct prefix ("passage: " for documents,
        "query: " for searches) since it knows the model's requirements.
        """
        if not self._has_semantic_content(card):
            return None

        game_code = self.game_registry.get(card.game_id, "generic")

        builders = {
            "mtg":     self._build_mtg_document,
            "pokemon": self._build_pokemon_document,
            "yugioh":  self._build_yugioh_document,
            "lairen":  self._build_lairen_document,
        }

        builder = builders.get(game_code, self._build_generic_document)
        doc = builder(card)

        if not doc or len(doc) < self.MIN_DOC_LENGTH:
            return None

        return doc

    # -------------------------------------------------------------------------
    # MTG builder
    # -------------------------------------------------------------------------

    # Full MTG keyword list (Comprehensive Rules §702).
    # Using the official list avoids the false-positive problem of a __REDACTADO_INTERNAL_API_SECRET__ list.
    _MTG_KEYWORDS = frozenset({
        "flying", "haste", "trample", "vigilance", "deathtouch",
        "lifelink", "first strike", "double strike", "reach",
        "hexproof", "indestructible", "flash", "menace", "ward",
        "protection", "prowess", "defender", "shadow", "fear",
        "intimidate", "cascade", "convoke", "delve", "raid",
        "affinity", "annihilator", "banding", "bushido", "buyback",
        "champion", "changeling", "cipher", "conspire", "crew",
        "cumulative upkeep", "cycling", "dash", "dredge", "echo",
        "embalm", "entwine", "epic", "equip", "eternalize", "evoke",
        "evolve", "exalted", "exploit", "extort", "fabricate",
        "fading", "flanking", "flashback", "forecast", "fortify",
        "fuse", "graft", "gravestorm", "haunt", "hideaway",
        "improvise", "infect", "kicker", "landfall", "level up",
        "living weapon", "madness", "megamorph", "miracle", "modular",
        "morph", "myriad", "ninjutsu", "offering", "outlast",
        "overload", "persist", "phasing", "poisonous", "proliferate",
        "provoke", "rampage", "rebound", "regenerate", "reinforce",
        "replicate", "retrace", "ripple", "scavenge", "shroud",
        "soulbond", "soulshift", "splice", "split second", "storm",
        "sunburst", "surge", "suspend", "totem armor", "transfigure",
        "transmute", "tribute", "undying", "unearth", "unleash",
        "vanishing", "wither",
    })

    _MTG_COLOR_NAMES = {
        "W": "White", "U": "Blue", "B": "Black",
        "R": "Red", "G": "Green", "C": "Colorless",
    }

    def _build_mtg_document(self, card: CatalogItem) -> str:
        """Build document for Magic: The Gathering cards.

        Field priority:
        1. Type line        — identity anchor ("Creature — Elf Warrior")
        2. Color identity   — broader than colors, better for Commander queries
        3. Colors           — for explicit color-based queries
        4. Keywords         — Scryfall-provided list first (authoritative),
                              oracle-text extraction as fallback
        5. Mana cost + CMC  — for cost-based queries
        6. P/T / Loyalty    — for stat-based queries
        7. Oracle text      — cleaned, reminder text preserved
        """
        parts = []

        # Nombres traducidos — mejoran búsqueda semántica cross-language
        name_parts = [card.canonical_name]
        for lang in ("es", "fr", "it", "pt", "de"):
            val = getattr(card, f"printed_name_{lang}", None)
            if val:
                name_parts.append(val)
        if len(name_parts) > 1:
            parts.append(f"Names: {' | '.join(name_parts)}")

        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        color_identity = card.get_color_identity()
        if color_identity:
            ci_text = ", ".join(self._MTG_COLOR_NAMES.get(c, c) for c in color_identity)
            parts.append(f"Color identity: {ci_text}")

        colors = card.get_colors()
        if colors:
            color_text = ", ".join(self._MTG_COLOR_NAMES.get(c, c) for c in colors)
            parts.append(f"Colors: {color_text}")

        # Prefer Scryfall-provided keywords (already clean and canonical).
        # Fall back to regex extraction only when attributes list is empty.
        scryfall_keywords = card.get_keywords()
        if scryfall_keywords:
            parts.append(f"Keywords: {', '.join(scryfall_keywords)}")
        else:
            extracted = self._extract_keywords_by_boundary(
                card.oracle_text or "", self._MTG_KEYWORDS
            )
            if extracted:
                parts.append(f"Keywords: {', '.join(extracted)}")

        if card.mana_cost:
            parts.append(f"Mana: {card.mana_cost}")
        if card.cmc is not None:
            cmc_val = int(card.cmc) if card.cmc == int(card.cmc) else card.cmc
            parts.append(f"CMC: {cmc_val}")

        power = card.attributes.get("power")
        toughness = card.attributes.get("toughness")
        if power is not None and toughness is not None:
            parts.append(f"P/T: {power}/{toughness}")

        loyalty = card.get_loyalty()
        if loyalty:
            parts.append(f"Loyalty: {loyalty}")

        if card.oracle_text:
            cleaned = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned:
                parts.append(cleaned)

        return "\n".join(parts)

    # -------------------------------------------------------------------------
    # Pokémon builder
    # -------------------------------------------------------------------------

    def _build_pokemon_document(self, card: CatalogItem) -> str:
        """Build document for Pokémon TCG cards.

        Pokémon has no colors — energy types and subtypes carry that role.
        Key fields: card type, stage, HP, energy type, weakness,
        resistance, retreat cost, attacks (name + cost + damage + text).
        """
        parts = []

        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        # Energy type = closest analog to MTG colors
        energy_type = card.attributes.get("types", [])
        if energy_type:
            energy_str = ", ".join(energy_type) if isinstance(energy_type, list) else energy_type
            parts.append(f"Energy: {energy_str}")

        subtypes = card.attributes.get("subtypes", [])
        if subtypes:
            parts.append(f"Stage: {', '.join(subtypes)}")

        hp = card.attributes.get("hp")
        if hp:
            parts.append(f"HP: {hp}")

        weaknesses = card.attributes.get("weaknesses", [])
        if weaknesses:
            w_text = ", ".join(
                f"{w.get('type', '')} {w.get('value', '')}".strip()
                for w in weaknesses
            )
            parts.append(f"Weakness: {w_text}")

        resistances = card.attributes.get("resistances", [])
        if resistances:
            r_text = ", ".join(
                f"{r.get('type', '')} {r.get('value', '')}".strip()
                for r in resistances
            )
            parts.append(f"Resistance: {r_text}")

        retreat = card.attributes.get("retreatCost", [])
        if retreat:
            parts.append(f"Retreat cost: {len(retreat)}")

        # Attacks carry most of the card's semantic content
        for attack in card.attributes.get("attacks", []):
            attack_name = attack.get("name", "")
            attack_text = attack.get("text", "")
            attack_damage = attack.get("damage", "")
            cost_str = ", ".join(attack.get("cost", []))
            line = f"Attack: {attack_name}"
            if cost_str:
                line += f" ({cost_str})"
            if attack_damage:
                line += f" — {attack_damage} damage"
            if attack_text:
                line += f" — {attack_text}"
            parts.append(line)

        if card.oracle_text:
            cleaned = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned:
                parts.append(cleaned)

        return "\n".join(parts)

    # -------------------------------------------------------------------------
    # Yu-Gi-Oh! builder
    # -------------------------------------------------------------------------

    _YUGIOH_KEYWORDS = frozenset({
        "destroy", "negate", "banish", "special summon", "normal summon",
        "tribute", "flip", "union", "tuner", "synchro", "xyz", "link",
        "pendulum", "fusion", "ritual", "gemini", "toon", "spirit",
        "cannot be destroyed", "unaffected", "quick effect",
        "cannot be targeted",
    })

    def _build_yugioh_document(self, card: CatalogItem) -> str:
        """Build document for Yu-Gi-Oh! cards.

        No colors in Yu-Gi-Oh. Key dimensions: card type (Monster/Spell/Trap),
        monster race (Dragon, Spellcaster, etc.), attribute (FIRE/WATER/etc.),
        level/rank/link rating, ATK/DEF, and effect text.
        """
        parts = []

        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        # Attribute = closest analog to MTG colors (FIRE, WATER, EARTH, etc.)
        attribute = card.attributes.get("attribute")
        if attribute:
            parts.append(f"Attribute: {attribute}")

        race = card.attributes.get("race")
        if race:
            parts.append(f"Race: {race}")

        level = card.attributes.get("level")
        if level is not None:
            parts.append(f"Level: {level}")

        link_val = card.attributes.get("linkval")
        if link_val is not None:
            parts.append(f"Link: {link_val}")

        atk = card.attributes.get("atk")
        def_ = card.attributes.get("def")
        if atk is not None:
            stat = f"ATK: {atk}"
            if def_ is not None:
                stat += f" / DEF: {def_}"
            parts.append(stat)

        extracted = self._extract_keywords_by_boundary(
            card.oracle_text or "", self._YUGIOH_KEYWORDS
        )
        if extracted:
            parts.append(f"Keywords: {', '.join(extracted)}")

        if card.oracle_text:
            cleaned = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned:
                parts.append(cleaned)

        return "\n".join(parts)

    # -------------------------------------------------------------------------
    # Lairen builder
    # -------------------------------------------------------------------------

    # Campos manejados explícitamente — se excluyen del fallback genérico
    # para evitar duplicación.
    _LAIREN_EXPLICIT_ATTRS = frozenset({
        "subtypes", "power", "defense", "keywords", "effect_type",
        "power_bonus", "defense_bonus", "damage", "tokens", "transform_into",
    })

    # Campos no semánticos que se omiten también en el fallback.
    # "element" fue un campo inventado en las cartas demo — no existe en el juego real.
    _LAIREN_SKIP_ATTRS = frozenset({
        "layout", "image_uris", "legalities", "prices", "purchase_uris", "element",
    })

    def _build_lairen_document(self, card: CatalogItem) -> str:
        """Build document for Lairen TCG cards.

        Field priority:
        1. Type line        — ancla de identidad ("Criatura - DRAGON")
        2. Subtypes/Tribus  — tribus de la carta (DRAGON, PIRATA, MAGO, etc.)
        3. Power/Defense    — stats de criatura (maneja power=0 correctamente)
        4. Keywords         — habilidades (prisa, defensor, equip)
        5. Effect type      — categoría semántica del efecto
        6. Cost / CMC       — mana_cost + cmc del CatalogItem
        7. Bonus stats      — power_bonus/defense_bonus para buffs
        8. Damage           — puntos de daño de hechizos
        9. Tokens           — generación de tokens (dict anidado)
        10. Transform into  — transformación (dict anidado)
        11. Fallback attrs  — atributos escalares desconocidos (datos del scraper)
        12. Oracle text     — texto de efecto, limpiado y acotado
        """
        parts = []

        # 1. Type line
        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        # 2. Subtypes/Tribus (las tribus de la carta — DRAGON, PIRATA, MAGO, etc.)
        subtypes = card.attributes.get("subtypes", [])
        if subtypes:
            parts.append(f"Tribus: {', '.join(str(s) for s in subtypes)}")

        # 3. Power/Defense (stats de criatura — None ≠ 0, ambos se muestran)
        power = card.attributes.get("power")
        defense = card.attributes.get("defense")
        if power is not None and defense is not None:
            parts.append(f"P/D: {power}/{defense}")
        elif power is not None:
            parts.append(f"Power: {power}")
        elif defense is not None:
            parts.append(f"Defense: {defense}")

        # 4. Keywords
        keywords = card.attributes.get("keywords", [])
        if keywords:
            parts.append(f"Keywords: {', '.join(str(k).title() for k in keywords)}")

        # 5. Effect type (formateado para legibilidad semántica)
        effect_type = card.attributes.get("effect_type")
        if effect_type:
            parts.append(f"Effect: {effect_type.replace('_', ' ').title()}")

        # 6. Cost / CMC (campos de nivel superior de CatalogItem)
        if card.mana_cost:
            parts.append(f"Cost: {card.mana_cost}")
        if card.cmc is not None:
            cmc_val = int(card.cmc) if card.cmc == int(card.cmc) else card.cmc
            parts.append(f"CMC: {cmc_val}")

        # 7. Bonus stats (buffs de equipamientos y hechizos)
        power_bonus = card.attributes.get("power_bonus")
        defense_bonus = card.attributes.get("defense_bonus")
        if power_bonus is not None or defense_bonus is not None:
            pb = power_bonus if power_bonus is not None else 0
            db = defense_bonus if defense_bonus is not None else 0
            parts.append(f"Bonus: +{pb}/+{db}")

        # 8. Damage (para hechizos de daño directo)
        damage = card.attributes.get("damage")
        if damage is not None:
            parts.append(f"Damage: {damage}")

        # 9. Tokens (dict anidado — no capturado por el loop genérico)
        tokens = card.attributes.get("tokens")
        if tokens and isinstance(tokens, dict):
            count = tokens.get("count", "")
            t_power = tokens.get("power", "")
            t_defense = tokens.get("defense", "")
            if count and t_power != "" and t_defense != "":
                parts.append(f"Tokens: {count}x {t_power}/{t_defense}")

        # 10. Transform into (dict anidado — describe la forma transformada)
        transform_into = card.attributes.get("transform_into")
        if transform_into and isinstance(transform_into, dict):
            name = transform_into.get("name", "")
            if name:
                t_str = f"Transforms into: {name}"
                tp = transform_into.get("power")
                td = transform_into.get("defense")
                if tp is not None and td is not None:
                    t_str += f" ({tp}/{td})"
                parts.append(t_str)

        # 11. Fallback para atributos escalares desconocidos.
        # Cubre campos del scraper (metalairen.com.ar) que no están en el schema
        # base. Se excluyen los ya manejados explícitamente y los no semánticos.
        handled = self._LAIREN_EXPLICIT_ATTRS | self._LAIREN_SKIP_ATTRS
        for key, value in card.attributes.items():
            if key in handled:
                continue
            # bool es subclase de int — excluir flags booleanos del fallback
            if isinstance(value, bool):
                continue
            if isinstance(value, (str, int, float)) and value != "":
                label = key.replace("_", " ").title()
                parts.append(f"{label}: {value}")
            elif isinstance(value, list) and value:
                label = key.replace("_", " ").title()
                parts.append(f"{label}: {', '.join(str(v) for v in value)}")

        # 12. Oracle text
        if card.oracle_text:
            cleaned = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned:
                parts.append(cleaned)

        return "\n".join(parts)

    # -------------------------------------------------------------------------
    # Generic builder (fallback for unknown game codes)
    # -------------------------------------------------------------------------

    def _build_generic_document(self, card: CatalogItem) -> str:
        """Fallback builder for games not registered in game_registry."""
        parts = []

        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        keywords = card.get_keywords()
        if keywords:
            parts.append(f"Keywords: {', '.join(keywords)}")

        if card.mana_cost:
            parts.append(f"Cost: {card.mana_cost}")

        if card.oracle_text:
            cleaned = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned:
                parts.append(cleaned)

        return "\n".join(parts)

    # -------------------------------------------------------------------------
    # Filters (unchanged — game_id already present for cross-game isolation)
    # -------------------------------------------------------------------------

    def build_filters(self, card: CatalogItem) -> dict:
        """Build pre-computed filters for hybrid search."""
        filters = {
            "game_id": str(card.game_id),
            "set_code": card.set_code,
        }
        if card.rarity:
            filters["rarity"] = card.rarity
        if card.cmc is not None:
            filters["cmc"] = float(card.cmc)

        colors = card.get_colors()
        if colors:
            filters["colors"] = colors

        game_code = self.game_registry.get(card.game_id, "generic")
        type_line = card.type_line or ""
        filters.update(self._build_type_flags(type_line, game_code))

        # Filtros adicionales por juego
        if game_code == "lairen":
            subtypes = card.attributes.get("subtypes", [])
            if subtypes:
                filters["subtypes"] = subtypes
            # Derivar legal_in desde prohibited: las cartas prohibidas no son
            # legales en los formatos con ban list (dominacion/antiguo/alianza).
            _all = [
                "dominacion", "antiguo", "alianza",
                "guardian", "escudero", "sellado", "draft", "alquimia",
            ]
            _ban_formats = {"dominacion", "antiguo", "alianza"}
            is_prohibited = bool(card.attributes.get("prohibited", False))
            filters["legal_in"] = [f for f in _all if not (is_prohibited and f in _ban_formats)]
        else:
            legalities = card.attributes.get("legalities", {})
            if legalities:
                legal_in = [fmt for fmt, status in legalities.items() if status == "legal"]
                if legal_in:
                    filters["legal_in"] = legal_in

        return filters

    def _build_type_flags(self, type_line: str, game_code: str) -> dict:
        """Construye flags de tipo de carta según el juego."""
        if game_code == "lairen":
            return self._lairen_type_flags(type_line)
        return self._mtg_type_flags(type_line)

    def _mtg_type_flags(self, type_line: str) -> dict:
        """Flags de tipo para Magic: The Gathering (type_lines en inglés)."""
        flags = {}
        if "Creature" in type_line:
            flags["is_creature"] = True
        if "Instant" in type_line or "Sorcery" in type_line:
            flags["is_spell"] = True
        if "Land" in type_line:
            flags["is_land"] = True
        if "Enchantment" in type_line:
            flags["is_enchantment"] = True
        if "Artifact" in type_line:
            flags["is_artifact"] = True
        if "Planeswalker" in type_line:
            flags["is_planeswalker"] = True
        if "Battle" in type_line:
            flags["is_battle"] = True
        return flags

    def _lairen_type_flags(self, type_line: str) -> dict:
        """Flags de tipo para Lairen TCG (type_lines en español).

        Ejemplos de type_lines Lairen:
            "Criatura", "Criatura Legendaria", "Criatura Vegetal", "Criatura - Huevo"
            "Hechizo", "Hechizo de Destierro"
            "Interrupción"
            "Artefacto - Equipamiento"
            "Encantamiento"
            "Maldición"
            "Golpe de Batalla"
        """
        flags = {}
        if "Criatura" in type_line:
            flags["is_creature"] = True
        if "Hechizo" in type_line or "Golpe de Batalla" in type_line:
            flags["is_spell"] = True
        if "Interrupción" in type_line or "Interrupcion" in type_line:
            flags["is_interrupt"] = True
        if "Artefacto" in type_line:
            flags["is_artifact"] = True
        if "Encantamiento" in type_line:
            flags["is_enchantment"] = True
        if "Maldición" in type_line or "Maldicion" in type_line:
            flags["is_curse"] = True
        return flags

    # -------------------------------------------------------------------------
    # Indexing pipeline (unchanged from original)
    # -------------------------------------------------------------------------

    async def index_batch(
        self,
        session: AsyncSession,
        cards: list[CatalogItem],
    ) -> dict:
        """Generate embeddings for a batch of cards and store them."""
        if not cards:
            return {"created": 0, "updated": 0, "skipped": 0}

        indexable_cards = []
        documents = []
        skipped = 0

        for card in cards:
            doc = self.build_document(card)
            if doc is None:
                skipped += 1
                continue
            indexable_cards.append(card)
            documents.append(doc)

        if not documents:
            return {"created": 0, "updated": 0, "skipped": skipped}

        embeddings = await self.provider.embed(documents)

        model_name = self.provider.get_model_name()
        upsert_data = [
            {
                "catalog_item_id": card.id,
                "embedding": embedding,
                "embedding_model": model_name,
                "doc_text": doc,
                "filters": self.build_filters(card),
            }
            for card, doc, embedding in zip(indexable_cards, documents, embeddings)
        ]

        repo = EmbeddingRepository(session)
        result = await repo.upsert_embeddings(upsert_data)
        result["skipped"] = skipped
        return result

    async def index_all(
        self,
        session: AsyncSession,
        game_id: UUID | None = None,
        progress_callback=None,
        force: bool = False,
    ) -> dict:
        """Index all unindexed catalog items."""
        repo = EmbeddingRepository(session)

        total_items = await repo.count_catalog_items(game_id)
        existing_embeddings = await repo.count_embeddings(game_id)
        remaining = total_items - existing_embeddings

        logger.info(
            "Starting indexing",
            extra={
                "total_catalog_items": total_items,
                "existing_embeddings": existing_embeddings,
                "remaining": remaining,
            },
        )

        total_created = 0
        total_updated = 0
        total_skipped = 0

        while True:
            if force:
                items = await repo.get_all_items_for_reindex(
                    game_id=game_id,
                    limit=self.batch_size,
                    offset=total_created + total_updated + total_skipped,
                )
            else:
                items = await repo.get_unindexed_items(
                    game_id=game_id,
                    limit=self.batch_size,
                    offset=total_skipped,
                )

            if not items:
                break

            stats = await self.index_batch(session, items)
            total_created += stats["created"]
            total_updated += stats["updated"]
            total_skipped += stats.get("skipped", 0)

            indexed_so_far = total_created + total_updated
            progress_total = total_items if force else remaining
            logger.info(
                "Batch indexed",
                extra={
                    "batch_size": len(items),
                    "indexed_so_far": indexed_so_far,
                    "remaining": progress_total - indexed_so_far,
                },
            )

            if progress_callback:
                progress_callback(indexed_so_far, progress_total)

        logger.info(
            "Indexing complete",
            extra={
                "total_created": total_created,
                "total_updated": total_updated,
            },
        )

        return {"created": total_created, "updated": total_updated}

    async def index_card(
        self,
        session: AsyncSession,
        card_id: UUID,
    ) -> dict:
        """Index a single card by ID."""
        repo = EmbeddingRepository(session)
        card = await repo.get_item_by_id(card_id)

        if not card:
            raise ValueError(f"Catalog item {card_id} not found")

        return await self.index_batch(session, [card])
