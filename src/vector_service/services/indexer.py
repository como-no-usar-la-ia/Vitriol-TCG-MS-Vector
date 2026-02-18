"""Core indexing logic for vector embeddings."""

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from vector_service.db.models import CatalogItem
from vector_service.db.repository import EmbeddingRepository
from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)

# Bilingual keyword map: English → Spanish equivalents
# Allows semantic search in either language to match correctly
_KEYWORD_TRANSLATIONS = {
    "Haste": "Prisa, Celeridad",
    "Flying": "Volar, Vuelo",
    "Trample": "Arrollar, Atropellar",
    "Lifelink": "Vínculo vital",
    "Deathtouch": "Toque mortal, Toque letal",
    "First Strike": "Daño primero, Golpe primero",
    "Double Strike": "Doble daño, Doble golpe",
    "Flash": "Destello",
    "Vigilance": "Vigilancia",
    "Reach": "Alcance",
    "Menace": "Amenazar",
    "Indestructible": "Indestructible",
    "Hexproof": "Antimaleficio, Resistencia a magia",
    "Ward": "Protección, Resguardo",
    "Defender": "Defensor",
    "Treasure": "Tesoro",
}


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

    def build_document(self, card: CatalogItem) -> str:
        """Build a canonical text document from a card for embedding.

        Combines name, type, mana cost, oracle text, and attributes
        into a single searchable document.
        """
        parts = []

        # Card name (most important)
        parts.append(card.canonical_name)

        # Type line
        if card.type_line:
            parts.append(card.type_line)

        # Mana cost
        if card.mana_cost:
            parts.append(f"Mana: {card.mana_cost}")

        # Oracle text (card abilities)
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

        # Keywords with bilingual translations
        keywords = card.attributes.get("keywords", [])
        if keywords:
            parts.append(f"Keywords: {', '.join(keywords)}")
            # Add Spanish translations for cross-language search
            translations = []
            for kw in keywords:
                tr = _KEYWORD_TRANSLATIONS.get(kw)
                if tr:
                    translations.append(tr)
            if translations:
                parts.append(f"Palabras clave: {', '.join(translations)}")

        # Rarity
        if card.rarity:
            parts.append(f"Rarity: {card.rarity}")

        # Set
        parts.append(f"Set: {card.set_code}")

        return "\n".join(parts)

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
            return {"created": 0, "updated": 0}

        # Build documents
        documents = []
        for card in cards:
            doc = self.build_document(card)
            documents.append(doc)

        # Generate embeddings
        embeddings = await self.provider.embed(documents)

        # Prepare upsert data
        model_name = self.provider.get_model_name()
        upsert_data = []
        for card, doc, embedding in zip(cards, documents, embeddings):
            upsert_data.append({
                "catalog_item_id": card.id,
                "embedding": embedding,
                "embedding_model": model_name,
                "doc_text": doc,
                "filters": self.build_filters(card),
            })

        # Store in DB
        repo = EmbeddingRepository(session)
        return await repo.upsert_embeddings(upsert_data)

    async def index_all(
        self,
        session: AsyncSession,
        game_id: UUID | None = None,
        progress_callback=None,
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
        offset = 0

        while True:
            # Fetch batch of unindexed items
            items = await repo.get_unindexed_items(
                game_id=game_id,
                limit=self.batch_size,
                offset=0,  # Always 0 because indexed items are filtered out
            )

            if not items:
                break

            # Process in embedding batches
            stats = await self.index_batch(session, items)
            total_created += stats["created"]
            total_updated += stats["updated"]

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
