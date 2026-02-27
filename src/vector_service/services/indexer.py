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
        "Card", "Card // Card", "Stickers", "Emblem // Card",
    })

    # Minimum doc_text length for a useful embedding.
    # Below this, embeddings are too generic and pollute search results.
    MIN_DOC_LENGTH = 50

    def _has_semantic_content(self, card: CatalogItem) -> bool:
        """Check if a card has enough content to produce a useful embedding.

        Filters out ads, decklists, blank cards, checklists, bios,
        and other non-game entries whose embeddings pollute search.
        """
        type_line = card.type_line or ""

        # Junk type lines are never indexable (ads, decklists, checklists, bios)
        if type_line in self._JUNK_TYPE_LINES or not type_line:
            return False

        return True

    def build_document(self, card: CatalogItem) -> str | None:
        """Build a semantic text document from a card for embedding.

        Focuses on mechanics-relevant content (type, mana, oracle text,
        colors, P/T) to maximize semantic search quality. Name-based
        search uses /search/by-translated-name instead.

        Returns None for cards without meaningful semantic content
        (ads, decklists, blank cards).
        """
        if not self._has_semantic_content(card):
            return None

        parts = []

        # Type line — semantically useful ("Creature — Elf", "Instant")
        if card.type_line:
            parts.append(card.type_line)

        # Mana cost — relevant for cost-based queries
        if card.mana_cost:
            parts.append(f"Mana: {card.mana_cost}")

        # Oracle text — the core of semantic search
        if card.oracle_text:
            parts.append(card.oracle_text)

        # Colors from attributes
        colors = card.attributes.get("colors", [])
        if colors:
            color_names = {
                "W": "White", "U": "Blue", "B": "Black",
                "R": "Red", "G": "Green", "C": "Colorless",
            }
            color_text = ", ".join(color_names.get(c, c) for c in colors)
            parts.append(f"Colors: {color_text}")

        # Power/Toughness for creatures
        power = card.attributes.get("power")
        toughness = card.attributes.get("toughness")
        if power is not None and toughness is not None:
            parts.append(f"Power/Toughness: {power}/{toughness}")

        doc = "\n".join(parts)

        # Embeddings from very __REDACTADO_INTERNAL_API_SECRET__ texts are too generic and pollute results
        if len(doc) < self.MIN_DOC_LENGTH:
            return None

        return doc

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
