"""Core indexing logic for vector embeddings."""

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from vector_service.db.models import CatalogItem
from vector_service.db.repository import EmbeddingRepository
from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class VectorIndexer:
    """Service for generating and storing card embeddings."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        batch_size: int = 100,
        db_batch_size: int = 500,
    ):
        self.provider = provider
        self.batch_size = batch_size
        self.db_batch_size = db_batch_size

    # Type lines that carry no semantic meaning for search
    _JUNK_TYPE_LINES = frozenset({
        # Non-game items
        "Card", "Card // Card", "Stickers", "Emblem // Card",
        # Tokens
        "Token", "Token Creature", "Token Artifact", "Token Enchantment",
        "Token Land", "Token Planeswalker",
        "Double-Faced Token", "Emblem", "Card // Token",
        # Special items
        "Adventure Card", "Dungeon Card", "Hero Card",
        "Plane", "Phenomenon", "Scheme", "Vanguard",
        # Generic/placeholder types
        "Artifact — Contraption", "Artifact — Fortification",
    })

    # Layouts that are never actual play cards
    _JUNK_LAYOUTS = frozenset({
        "token", "emblem", "stickers", "double_faced_token",
        "art_series", "planar", "scheme", "vanguard",
    })

    # Minimum doc_text length for a useful embedding.
    # Below this, embeddings are too generic and pollute search results.
    MIN_DOC_LENGTH = 50

    def _has_semantic_content(self, card: CatalogItem) -> bool:
        """Check if a card has enough content to produce a useful embedding.

        Filters out tokens, emblems, ads, decklists, blank cards, checklists, bios,
        and other non-game entries whose embeddings pollute search.
        """
        type_line = card.type_line or ""
        layout = card.attributes.get("layout", "")

        # Junk layouts are never indexable
        if layout.lower() in self._JUNK_LAYOUTS:
            return False

        # Junk type lines are never indexable (ads, decklists, checklists, bios, tokens)
        if type_line in self._JUNK_TYPE_LINES or not type_line:
            return False

        # Token detection by type_line content
        type_lower = type_line.lower()
        if type_lower.startswith("token") or "token" in type_lower:
            return False

        return True

    def build_document(self, card: CatalogItem) -> str | None:
        """Build a semantic text document from a card for embedding.

        PRIORITIZES IDENTITY OVER MENTION:
        1. Type line first (most important for filtering)
        2. Colors (critical for "blue cards" type queries)
        3. Keywords (flying, haste, trample, etc.)
        4. Mana cost
        5. P/T for creatures
        6. Cleaned oracle text (reduced, without card name mentions)

        Returns None for cards without meaningful semantic content
        (tokens, emblems, ads, decklists, blank cards).
        """
        if not self._has_semantic_content(card):
            return None

        parts = []

        # 1. Type line — most important for identity
        if card.type_line:
            parts.append(f"Type: {card.type_line}")

        # 2. Colors — critical for color-based queries
        colors = card.attributes.get("colors", [])
        if colors:
            color_names = {
                "W": "White", "U": "Blue", "B": "Black",
                "R": "Red", "G": "Green", "C": "Colorless",
            }
            color_text = ", ".join(color_names.get(c, c) for c in colors)
            parts.append(f"Colors: {color_text}")

        # 3. Keywords — extracted from oracle_text and type_line
        keywords = self._extract_keywords(card)
        if keywords:
            parts.append(f"Keywords: {', '.join(keywords)}")

        # 4. Mana cost — relevant for cost-based queries
        if card.mana_cost:
            parts.append(f"Mana: {card.mana_cost}")

        # 5. Power/Toughness for creatures
        power = card.attributes.get("power")
        toughness = card.attributes.get("toughness")
        if power is not None and toughness is not None:
            parts.append(f"P/T: {power}/{toughness}")

        # 6. Oracle text — cleaned and reduced
        if card.oracle_text:
            cleaned_oracle = self._clean_oracle_text(card.oracle_text, card.canonical_name)
            if cleaned_oracle:
                parts.append(cleaned_oracle)

        doc = "\n".join(parts)

        # Embeddings from very __REDACTADO_INTERNAL_API_SECRET__ texts are too generic and pollute results
        if len(doc) < self.MIN_DOC_LENGTH:
            return None

        return doc

    def _extract_keywords(self, card: CatalogItem) -> list[str]:
        """Extract keyword abilities from card text and type_line."""
        # Common MTG keywords
        KEYWORDS = {
            "flying", "haste", "trample", "vigilance", "deathtouch",
            "lifelink", "first strike", "double strike", "reach",
            "hexproof", "indestructible", "flash", "menace", "ward",
            "protection", "prowess", "defender", "shadow", "fear",
            "intimidate", "rush", "blitz", "cascade", "convoke",
            "delve", "ferocious", "prowess", "raid", "surge",
        }

        found_keywords = set()

        # Search in type_line
        type_line = (card.type_line or "").lower()
        for kw in KEYWORDS:
            if kw in type_line:
                found_keywords.add(kw.title())

        # Search in oracle_text
        oracle = (card.oracle_text or "").lower()
        for kw in KEYWORDS:
            if kw in oracle:
                found_keywords.add(kw.title())

        return sorted(found_keywords)

    def _clean_oracle_text(self, oracle_text: str, card_name: str) -> str:
        """Clean oracle text for embedding.

        - Removes card name mentions (reduces noise for identity)
        - Removes reminder text in parentheses
        - Limits length to prevent oracle from dominating the embedding
        """
        import re

        # Remove reminder text (parentheses)
        cleaned = re.sub(r"\([^)]*\)", "", oracle_text)

        # Remove card name mentions (case-insensitive)
        if card_name:
            # Escape special regex chars in card name
            escaped_name = re.escape(card_name)
            cleaned = re.sub(escaped_name, "this card", cleaned, flags=re.IGNORECASE)

        # Remove excessive whitespace
        cleaned = " ".join(cleaned.split())

        # Limit length to prevent oracle from dominating (max ~500 chars)
        if len(cleaned) > 500:
            cleaned = cleaned[:500] + "..."

        return cleaned.strip()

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

        colors = card.attributes.get("colors", [])
        if colors:
            filters["colors"] = colors

        type_line = card.type_line or ""
        if "Creature" in type_line:
            filters["is_creature"] = True
        if "Instant" in type_line or "Sorcery" in type_line:
            filters["is_spell"] = True
        if "Land" in type_line:
            filters["is_land"] = True
        if "Enchantment" in type_line:
            filters["is_enchantment"] = True
        if "Artifact" in type_line:
            filters["is_artifact"] = True
        if "Planeswalker" in type_line:
            filters["is_planeswalker"] = True
        if "Battle" in type_line:
            filters["is_battle"] = True

        # Add legal_in from Scryfall data
        legalities = card.attributes.get("legalities", {})
        if legalities:
            legal_in = [fmt for fmt, status in legalities.items() if status == "legal"]
            if legal_in:
                filters["legal_in"] = legal_in

        return filters

    async def index_batch(
        self,
        session: AsyncSession,
        cards: list[CatalogItem],
    ) -> dict:
        """Generate embeddings for a batch of cards and store them.

        Returns:
            Dict with created/updated counts.
        """
        if not cards:
            return {"created": 0, "updated": 0, "skipped": 0}

        # Build documents, filtering out cards without semantic content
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

        # Generate embeddings
        embeddings = await self.provider.embed(documents)

        # Prepare upsert data
        model_name = self.provider.get_model_name()
        upsert_data = []
        for card, doc, embedding in zip(indexable_cards, documents, embeddings):
            upsert_data.append({
                "catalog_item_id": card.id,
                "embedding": embedding,
                "embedding_model": model_name,
                "doc_text": doc,
                "filters": self.build_filters(card),
            })

        # Store in DB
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
        """Index all unindexed catalog items.

        Args:
            session: DB session
            game_id: Optional game filter
            progress_callback: Optional callback(indexed, total) for progress

        Returns:
            Dict with total created/updated counts.
        """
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
            # Fetch batch of items (all if force, else only unindexed)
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
                    # Skipped items never get embeddings, so they stay in the
                    # unindexed set. Advance offset past them to avoid loops.
                    offset=total_skipped,
                )

            if not items:
                break

            # Process in embedding batches
            stats = await self.index_batch(session, items)
            total_created += stats["created"]
            total_updated += stats["updated"]
            total_skipped += stats.get("skipped", 0)

            indexed_so_far = total_created + total_updated
            logger.info(
                "Batch indexed",
                extra={
                    "batch_size": len(items),
                    "indexed_so_far": indexed_so_far,
                    "remaining": remaining - indexed_so_far,
                },
            )

            if progress_callback:
                progress_callback(indexed_so_far, remaining)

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
