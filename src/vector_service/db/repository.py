"""Repository for embedding CRUD operations."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select, text, delete
from sqlalchemy.dialects.postgresql import insert as pg_insert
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

    async def get_all_items_for_reindex(
        self,
        game_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[CatalogItem]:
        """Get ALL catalog items (one per canonical_name) for forced re-indexing."""
        stmt = (
            select(CatalogItem)
            .distinct(CatalogItem.canonical_name)
        )
        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)
        stmt = stmt.order_by(CatalogItem.canonical_name, CatalogItem.set_code).offset(offset).limit(limit)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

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

    @staticmethod
    def _stale_condition():
        """SQLAlchemy OR condition: any available translation missing from doc_text."""
        from sqlalchemy import or_
        conditions = []
        for lang in ("es", "fr", "it", "pt", "de"):
            col = getattr(CatalogItem, f"printed_name_{lang}")
            conditions.append(
                col.isnot(None)
                & (func.strpos(CatalogEmbedding.doc_text, func.left(col, 10)) == 0)
            )
        return or_(*conditions)

    async def count_stale_translation_items(self, game_id: UUID | None = None) -> int:
        """Count catalog items whose embeddings are missing any available translation."""
        stmt = (
            select(func.count(func.distinct(CatalogItem.canonical_name)))
            .join(CatalogEmbedding, CatalogEmbedding.catalog_item_id == CatalogItem.id)
            .where(self._stale_condition())
        )
        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def get_stale_translation_items(
        self,
        game_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[CatalogItem]:
        """Get catalog items whose embeddings are missing any available translation.

        Returns ONE item per canonical_name. Prefers the item with the longest
        existing doc_text (most complete).
        """
        stmt = (
            select(CatalogItem)
            .join(CatalogEmbedding, CatalogEmbedding.catalog_item_id == CatalogItem.id)
            .where(self._stale_condition())
            .distinct(CatalogItem.canonical_name)
            .order_by(
                CatalogItem.canonical_name,
                func.length(CatalogEmbedding.doc_text).desc(),
            )
            .offset(offset)
            .limit(limit)
        )
        if game_id:
            stmt = stmt.where(CatalogItem.game_id == game_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_redundant_embeddings(self, game_id: UUID | None = None) -> int:
        """Delete duplicate embeddings, keeping ONE per canonical_name.

        Keeps the embedding with the longest doc_text (most complete translation data).
        Returns the number of deleted rows.
        """
        # Subquery: best embedding ID per canonical_name
        # DISTINCT ON (canonical_name) picks the first row per group after ORDER BY
        best_ids_subq = (
            select(CatalogEmbedding.id)
            .join(CatalogItem, CatalogEmbedding.catalog_item_id == CatalogItem.id)
            .distinct(CatalogItem.canonical_name)
            .order_by(
                CatalogItem.canonical_name,
                func.length(CatalogEmbedding.doc_text).desc(),
            )
        )
        if game_id:
            best_ids_subq = best_ids_subq.where(CatalogItem.game_id == game_id)
        best_ids_subq = best_ids_subq.scalar_subquery()

        # Delete all embeddings NOT in the best set
        if game_id:
            delete_stmt = (
                delete(CatalogEmbedding)
                .where(
                    CatalogEmbedding.id.not_in(best_ids_subq),
                    CatalogEmbedding.catalog_item_id.in_(
                        select(CatalogItem.id).where(CatalogItem.game_id == game_id)
                    ),
                )
            )
        else:
            delete_stmt = delete(CatalogEmbedding).where(
                CatalogEmbedding.id.not_in(best_ids_subq)
            )

        result = await self.session.execute(delete_stmt)
        await self.session.commit()
        return result.rowcount

    async def get_item_by_id(self, item_id: UUID) -> CatalogItem | None:
        result = await self.session.execute(
            select(CatalogItem).where(CatalogItem.id == item_id)
        )
        return result.scalar_one_or_none()

    async def upsert_embeddings(
        self,
        items: list[dict],
    ) -> dict:
        """Upsert embeddings en batch usando INSERT ON CONFLICT.

        Each item dict: {catalog_item_id, embedding, embedding_model, doc_text, filters}
        """
        if not items:
            return {"created": 0, "updated": 0}

        now = datetime.now(UTC)
        rows = [
            {
                "id": uuid4(),
                "catalog_item_id": item_data["catalog_item_id"],
                "embedding": item_data["embedding"],
                "embedding_model": item_data["embedding_model"],
                "embedding_version": 1,
                "doc_text": item_data.get("doc_text"),
                "filters": item_data.get("filters", {}),
                "created_at": now,
                "updated_at": now,
            }
            for item_data in items
        ]

        stmt = pg_insert(CatalogEmbedding).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["catalog_item_id"],
            set_={
                "embedding": stmt.excluded.embedding,
                "embedding_model": stmt.excluded.embedding_model,
                "doc_text": stmt.excluded.doc_text,
                "filters": stmt.excluded.filters,
                "updated_at": stmt.excluded.updated_at,
            },
        )

        result = await self.session.execute(stmt)
        await self.session.commit()

        # PostgreSQL no distingue inserts de updates en ON CONFLICT,
        # reportamos total como created para compatibilidad
        total = result.rowcount
        return {"created": total, "updated": 0}

    async def semantic_search(
        self,
        query_embedding: list[float],
        limit: int = 20,
        game_id: UUID | None = None,
        min_similarity: float = 0.0,
        filters: dict | None = None,
    ) -> list[dict]:
        """Search for similar cards using cosine distance with optional pre-filters.

        Only one embedding per canonical_name exists in the DB
        (enforced by get_unindexed_items), so results are inherently unique.

        Args:
            query_embedding: Embedding vector for the search query
            limit: Maximum number of results
            game_id: Optional game UUID filter
            min_similarity: Minimum similarity threshold (0.0-1.0). Results below this are filtered out.
            filters: Optional pre-filters applied before vector search:
                - colors: list[str] - Card colors (W,U,B,R,G,C)
                - color_mode: str - "exact", "include", or "any"
                - card_type: str - "creature", "instant", "sorcery", "land"
                - min_cmc: float - Minimum CMC
                - max_cmc: float - Maximum CMC
                - set_code: str - Set code filter
                - rarity: str - Rarity filter
        """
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

        # Apply pre-filters on JSONB column
        if filters:
            # Color filter
            if filters.get("colors"):
                colors = filters["colors"]
                color_mode = filters.get("color_mode", "include")

                if color_mode == "exact":
                    # Must have exactly these colors
                    stmt = stmt.where(
                        CatalogEmbedding.filters["colors"].as_mro().eq(colors)
                    )
                elif color_mode == "include":
                    # Must include all these colors
                    for color in colors:
                        stmt = stmt.where(
                            CatalogEmbedding.filters["colors"].contains([color])
                        )
                # "any" mode: just having one of the colors is fine (no additional filter)

            # Card type filter (using is_creature, is_spell, is_land flags)
            # Soporta tipos MTG (EN) y Lairen (ES).
            card_type = filters.get("card_type")
            if card_type:
                type_mapping = {
                    # MTG — tipos en inglés
                    "creature": "is_creature",
                    "instant": "is_spell",
                    "sorcery": "is_spell",
                    "land": "is_land",
                    "spell": "is_spell",
                    "enchantment": "is_enchantment",
                    "artifact": "is_artifact",
                    "planeswalker": "is_planeswalker",
                    # Lairen — tipos en español (sin tilde, __REDACTADO_PASSWORDS__)
                    "criatura": "is_creature",
                    "hechizo": "is_spell",
                    "interrupcion": "is_interrupt",
                    "artefacto": "is_artifact",
                    "encantamiento": "is_enchantment",
                    "maldicion": "is_curse",
                }
                type_flag = type_mapping.get(card_type.lower())
                if type_flag:
                    stmt = stmt.where(
                        CatalogEmbedding.filters[type_flag].as_boolean() == True
                    )

            # CMC filters
            if filters.get("min_cmc") is not None:
                stmt = stmt.where(
                    (CatalogEmbedding.filters["cmc"].as_float() >= filters["min_cmc"])
                    | (CatalogEmbedding.filters["cmc"].is_(None))  # Allow null CMC
                )
            if filters.get("max_cmc") is not None:
                stmt = stmt.where(
                    (CatalogEmbedding.filters["cmc"].as_float() <= filters["max_cmc"])
                    | (CatalogEmbedding.filters["cmc"].is_(None))
                )

            # Set code filter
            if filters.get("set_code"):
                stmt = stmt.where(
                    CatalogEmbedding.filters["set_code"].as_string() == filters["set_code"].upper()
                )

            # Rarity filter
            if filters.get("rarity"):
                stmt = stmt.where(
                    CatalogEmbedding.filters["rarity"].as_string() == filters["rarity"].lower()
                )

            # Format legality filter
            if filters.get("legal_in"):
                for fmt in filters["legal_in"]:
                    stmt = stmt.where(
                        CatalogEmbedding.filters["legal_in"].contains([fmt])
                    )

            # Subtype/tribu filter (Lairen TCG — DRAGON, PIRATA, MAGO, etc.)
            if filters.get("subtype"):
                stmt = stmt.where(
                    CatalogEmbedding.filters["subtypes"].contains([filters["subtype"].upper()])
                )

        # Filter by minimum similarity (distance = 1 - similarity)
        if min_similarity > 0:
            stmt = stmt.where(
                CatalogEmbedding.embedding.cosine_distance(
                    text(f"'{embedding_str}'::vector")
                ) < (1.0 - min_similarity)
            )

        stmt = stmt.order_by("distance").limit(limit)
        result = await self.session.execute(stmt)

        items = []
        for row in result.all():
            item, distance = row
            result_dict = {
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "set_code": item.set_code,
                "collector_number": item.collector_number,
                "rarity": item.rarity,
                "type_line": item.type_line,
                "mana_cost": item.mana_cost,
                "image_uri": item.image_uri,
                "oracle_text": item.oracle_text,
                "cmc": item.cmc,
                "similarity": round(1.0 - distance, 4),
            }
            # Extraer colores y stats del modelo
            colors = item.get_colors() if hasattr(item, "get_colors") else []
            if colors:
                result_dict["colors"] = colors
            power = item.attributes.get("power") if item.attributes else None
            toughness = item.attributes.get("toughness") if item.attributes else None
            if power is not None and toughness is not None:
                result_dict["power"] = power
                result_dict["toughness"] = toughness
            items.append(result_dict)

        return items

    async def semantic_search_in_collection(
        self,
        query_embedding: list[float],
        catalog_item_ids: list[UUID],
        limit: int = 20,
        game_id: UUID | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Search for similar cards within a specific set of catalog items.

        Same as semantic_search() but restricted to the given catalog_item_ids,
        so results only come from the user's collection.

        Args:
            query_embedding: Embedding vector for the search query
            catalog_item_ids: List of catalog item UUIDs to search within
            limit: Maximum number of results
            game_id: Optional game UUID filter
            min_similarity: Minimum similarity threshold (0.0-1.0). Results below this are filtered out.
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

        # Filter by minimum similarity (distance = 1 - similarity)
        if min_similarity > 0:
            stmt = stmt.where(
                CatalogEmbedding.embedding.cosine_distance(
                    text(f"'{embedding_str}'::vector")
                ) < (1.0 - min_similarity)
            )

        stmt = stmt.order_by("distance").limit(limit)
        result = await self.session.execute(stmt)

        items = []
        for row in result.all():
            item, distance = row
            result_dict = {
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "set_code": item.set_code,
                "collector_number": item.collector_number,
                "rarity": item.rarity,
                "type_line": item.type_line,
                "mana_cost": item.mana_cost,
                "image_uri": item.image_uri,
                "oracle_text": item.oracle_text,
                "cmc": item.cmc,
                "similarity": round(1.0 - distance, 4),
            }
            colors = item.get_colors() if hasattr(item, "get_colors") else []
            if colors:
                result_dict["colors"] = colors
            power = item.attributes.get("power") if item.attributes else None
            toughness = item.attributes.get("toughness") if item.attributes else None
            if power is not None and toughness is not None:
                result_dict["power"] = power
                result_dict["toughness"] = toughness
            items.append(result_dict)

        return items
