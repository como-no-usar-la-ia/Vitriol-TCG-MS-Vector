"""Repository for embedding CRUD operations."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from vector_service.db.models import CatalogEmbedding, CatalogItem, Game


class EmbeddingRepository:
    """Repository for catalog embedding operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_game_by_code(self, code: str) -> Game | None:
        result = await self.session.execute(select(Game).where(Game.code == code))
        return result.scalar_one_or_none()

    async def count_catalog_items(self, game_id: UUID | None = None) -> int:
        """Count UNIQUE catalog items by canonical_name (not reprints)."""
        stmt = select(func.count(func.distinct(CatalogItem.canonical_name))).select_from(CatalogItem)
        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def count_embeddings(self, game_id: UUID | None = None) -> int:
        stmt = select(func.count()).select_from(CatalogEmbedding)
        if game_id:
            stmt = stmt.join(CatalogItem).where(CatalogItem.game_id == game_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def get_unindexed_items(
        self,
        game_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[CatalogItem]:
        """Get catalog items that don't have embeddings yet.

        Returns only ONE card per canonical_name. Skips canonical_names where
        ANY reprint already has an embedding (avoids re-indexing reprints).
        """
        # Subquery: canonical_names that already have at least one embedding
        indexed_names_subq = (
            select(CatalogItem.canonical_name)
            .join(CatalogEmbedding, CatalogEmbedding.catalog_item_id == CatalogItem.id)
            .distinct()
        ).scalar_subquery()

        stmt = (
            select(CatalogItem)
            .distinct(CatalogItem.canonical_name)
            .where(CatalogItem.canonical_name.not_in(indexed_names_subq))
        )
        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)
        stmt = stmt.order_by(CatalogItem.canonical_name, CatalogItem.set_code).offset(offset).limit(limit)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_item_by_id(self, item_id: UUID) -> CatalogItem | None:
        result = await self.session.execute(
            select(CatalogItem).where(CatalogItem.id == item_id)
        )
        return result.scalar_one_or_none()

    async def upsert_embeddings(
        self,
        items: list[dict],
    ) -> dict:
        """Upsert embeddings for catalog items.

        Each item dict: {catalog_item_id, embedding, embedding_model, doc_text, filters}
        """
        created = 0
        updated = 0

        for item_data in items:
            catalog_item_id = item_data["catalog_item_id"]

            # Check if embedding exists
            result = await self.session.execute(
                select(CatalogEmbedding).where(
                    CatalogEmbedding.catalog_item_id == catalog_item_id
                )
            )
            existing = result.scalar_one_or_none()

            if existing:
                existing.embedding = item_data["embedding"]
                existing.embedding_model = item_data["embedding_model"]
                existing.doc_text = item_data.get("doc_text")
                existing.filters = item_data.get("filters", {})
                existing.updated_at = datetime.now(UTC)
                updated += 1
            else:
                emb = CatalogEmbedding(
                    id=uuid4(),
                    catalog_item_id=catalog_item_id,
                    embedding=item_data["embedding"],
                    embedding_model=item_data["embedding_model"],
                    embedding_version=1,
                    doc_text=item_data.get("doc_text"),
                    filters=item_data.get("filters", {}),
                    created_at=datetime.now(UTC),
                    updated_at=datetime.now(UTC),
                )
                self.session.add(emb)
                created += 1

        await self.session.commit()
        return {"created": created, "updated": updated}

    async def semantic_search(
        self,
        query_embedding: list[float],
        limit: int = 20,
        game_id: UUID | None = None,
    ) -> list[dict]:
        """Search for similar cards using cosine distance.

        Only one embedding per canonical_name exists in the DB
        (enforced by get_unindexed_items), so results are inherently unique.
        """
        from pgvector.sqlalchemy import Vector

        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        stmt = (
            select(
                CatalogItem,
                CatalogEmbedding.embedding.cosine_distance(
                    text(f"'{embedding_str}'::vector")
                ).label("distance"),
            )
            .join(CatalogEmbedding)
            .where(CatalogEmbedding.embedding.isnot(None))
        )

        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)

        stmt = stmt.order_by("distance").limit(limit)
        result = await self.session.execute(stmt)

        items = []
        for row in result.all():
            item, distance = row
            items.append({
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "set_code": item.set_code,
                "collector_number": item.collector_number,
                "rarity": item.rarity,
                "type_line": item.type_line,
                "mana_cost": item.mana_cost,
                "image_uri": item.image_uri,
                "similarity": round(1.0 - distance, 4),
            })

        return items

    async def semantic_search_in_collection(
        self,
        query_embedding: list[float],
        catalog_item_ids: list[UUID],
        limit: int = 20,
        game_id: UUID | None = None,
    ) -> list[dict]:
        """Search for similar cards within a specific set of catalog items.

        Same as semantic_search() but restricted to the given catalog_item_ids,
        so results only come from the user's collection.
        """
        if not catalog_item_ids:
            return []

        from pgvector.sqlalchemy import Vector

        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        stmt = (
            select(
                CatalogItem,
                CatalogEmbedding.embedding.cosine_distance(
                    text(f"'{embedding_str}'::vector")
                ).label("distance"),
            )
            .join(CatalogEmbedding)
            .where(
                CatalogEmbedding.embedding.isnot(None),
                CatalogItem.id.in_(catalog_item_ids),
            )
        )

        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)

        stmt = stmt.order_by("distance").limit(limit)
        result = await self.session.execute(stmt)

        items = []
        for row in result.all():
            item, distance = row
            items.append({
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "set_code": item.set_code,
                "collector_number": item.collector_number,
                "rarity": item.rarity,
                "type_line": item.type_line,
                "mana_cost": item.mana_cost,
                "image_uri": item.image_uri,
                "similarity": round(1.0 - distance, 4),
            })

        return items
