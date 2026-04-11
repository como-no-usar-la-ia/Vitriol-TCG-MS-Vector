"""HTTP API routes for Vector Indexer Service."""

import logging
import time
from collections import OrderedDict
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from vector_service.api.dependencies import DbSessionDep
from vector_service.security import (
    sanitize_search_query,
    format_search_results,
    PromptInjectionError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vector", tags=["Vector"])
health_router = APIRouter(tags=["Health"])


# Cache LRU con TTL para query embeddings
_QUERY_CACHE_MAX = 1000
_QUERY_CACHE_TTL = 300  # 5 minutos
_query_cache: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()


def _get_cached_embedding(query: str) -> list[float] | None:
    """Obtener embedding cacheado si existe y no expiró."""
    entry = _query_cache.get(query)
    if entry is None:
        return None
    ts, embedding = entry
    if time.monotonic() - ts > _QUERY_CACHE_TTL:
        _query_cache.pop(query, None)
        return None
    # Mover al final (más reciente)
    _query_cache.move_to_end(query)
    return embedding


def _cache_embedding(query: str, embedding: list[float]) -> None:
    """Guardar embedding en cache, evictando el más viejo si hay overflow."""
    _query_cache[query] = (time.monotonic(), embedding)
    _query_cache.move_to_end(query)
    while len(_query_cache) > _QUERY_CACHE_MAX:
        _query_cache.popitem(last=False)


class EmbedRequest(BaseModel):
    text: str
    texts: list[str] | None = None


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dimensions: int


class StatusResponse(BaseModel):
    total_catalog_items: int
    total_embeddings: int
    coverage_percent: float
    embedding_model: str


class SemanticSearchRequest(BaseModel):
    query: str
    limit: int = 20
    game_id: UUID | None = None
    min_similarity: float = Field(0.5, ge=0.0, le=1.0, description="Minimum similarity threshold")
    # Pre-filters for semantic search (applied before vector search)
    colors: list[str] | None = Field(None, description="Color filter (W,U,B,R,G,C)")
    color_mode: str = Field("include", description="Color mode: exact, include, any")
    card_type: str | None = Field(None, description="Filter by card type: creature, instant, sorcery, land, etc.")
    min_cmc: float | None = Field(None, ge=0, le=20, description="Minimum CMC")
    max_cmc: float | None = Field(None, ge=0, le=20, description="Maximum CMC")
    set_code: str | None = Field(None, description="Filter by set code")
    rarity: str | None = Field(None, description="Filter by rarity")
    legal_in: list[str] | None = Field(None, description="Filter by format legality (e.g., ['standard', 'modern'])")
    subtype: str | None = Field(None, description="Filtro de subtipo/tribu para Lairen (DRAGON, PIRATA, MAGO, etc.)")


class SemanticSearchResponse(BaseModel):
    items: list[dict]
    query: str
    total: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str


@router.post("/embed", response_model=EmbedResponse)
async def embed_text(request: EmbedRequest, session: DbSessionDep):
    """Generate embeddings for text (for query-time embedding)."""
    from vector_service.main import get_provider

    provider = get_provider()
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider not initialized",
        )

    # Sanitize input texts
    texts = request.texts or [request.text]
    try:
        texts = [sanitize_search_query(text) for text in texts]
    except (PromptInjectionError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input: {str(e)}",
        )

    embeddings = await provider.embed(texts)

    return EmbedResponse(
        embeddings=embeddings,
        model=provider.get_model_name(),
        dimensions=provider.get_dimensions(),
    )


@router.get("/status", response_model=StatusResponse)
async def get_status(session: DbSessionDep):
    """Get indexing status."""
    from vector_service.db.repository import EmbeddingRepository
    from vector_service.main import get_provider

    repo = EmbeddingRepository(session)
    total_items = await repo.count_catalog_items()
    total_embeddings = await repo.count_embeddings()

    coverage = (total_embeddings / total_items * 100) if total_items > 0 else 0.0

    provider = get_provider()
    model_name = provider.get_model_name() if provider else "not loaded"

    return StatusResponse(
        total_catalog_items=total_items,
        total_embeddings=total_embeddings,
        coverage_percent=round(coverage, 2),
        embedding_model=model_name,
    )


@router.post("/search", response_model=SemanticSearchResponse)
async def semantic_search(request: SemanticSearchRequest, session: DbSessionDep):
    """Semantic search using embeddings with optional pre-filters.

    Filters are applied BEFORE the vector search to improve precision:
    - colors: Filter by card colors (W,U,B,R,G,C)
    - card_type: Filter by type (creature, instant, sorcery, land)
    - min_cmc/max_cmc: Filter by converted mana cost
    - set_code: Filter by set code
    - rarity: Filter by rarity
    """
    from vector_service.db.repository import EmbeddingRepository
    from vector_service.main import get_provider

    # Sanitize search query
    try:
        sanitized_query = sanitize_search_query(request.query)
    except (PromptInjectionError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid search query: {str(e)}",
        )

    provider = get_provider()
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider not initialized",
        )

    # Cache de query embeddings para evitar re-computar el mismo texto
    query_embedding = _get_cached_embedding(sanitized_query)
    if query_embedding is None:
        query_embedding = await provider.embed_single(sanitized_query)
        _cache_embedding(sanitized_query, query_embedding)

    # Build filters dict for repository
    filters = {}
    if request.colors:
        filters["colors"] = request.colors
        filters["color_mode"] = request.color_mode
    if request.card_type:
        filters["card_type"] = request.card_type
    if request.min_cmc is not None:
        filters["min_cmc"] = request.min_cmc
    if request.max_cmc is not None:
        filters["max_cmc"] = request.max_cmc
    if request.set_code:
        filters["set_code"] = request.set_code
    if request.rarity:
        filters["rarity"] = request.rarity
    if request.legal_in:
        filters["legal_in"] = request.legal_in
    if request.subtype:
        filters["subtype"] = request.subtype

    repo = EmbeddingRepository(session)
    items = await repo.semantic_search(
        query_embedding=query_embedding,
        limit=request.limit,
        game_id=request.game_id,
        min_similarity=request.min_similarity,
        filters=filters if filters else None,
    )

    # Format results to clearly mark as data
    formatted_results = format_search_results(items)

    return SemanticSearchResponse(
        items=formatted_results["results"],
        query=sanitized_query,
        total=formatted_results["metadata"]["count"],
    )


class CollectionSearchRequest(BaseModel):
    query: str
    catalog_item_ids: list[str]
    limit: int = 20
    game_id: UUID | None = None
    min_similarity: float = Field(0.5, ge=0.0, le=1.0, description="Minimum similarity threshold")


@router.post("/search-collection", response_model=SemanticSearchResponse)
async def semantic_search_in_collection(
    request: CollectionSearchRequest, session: DbSessionDep
):
    """Semantic search restricted to a set of catalog item IDs (user's collection)."""
    from uuid import UUID as _UUID

    from vector_service.db.repository import EmbeddingRepository
    from vector_service.main import get_provider

    if not request.catalog_item_ids:
        return SemanticSearchResponse(items=[], query=request.query, total=0)

    try:
        sanitized_query = sanitize_search_query(request.query)
    except (PromptInjectionError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid search query: {str(e)}",
        )

    provider = get_provider()
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider not initialized",
        )

    query_embedding = _get_cached_embedding(sanitized_query)
    if query_embedding is None:
        query_embedding = await provider.embed_single(sanitized_query)
        _cache_embedding(sanitized_query, query_embedding)

    catalog_uuids = [_UUID(cid) for cid in request.catalog_item_ids]

    repo = EmbeddingRepository(session)
    items = await repo.semantic_search_in_collection(
        query_embedding=query_embedding,
        catalog_item_ids=catalog_uuids,
        limit=request.limit,
        game_id=request.game_id,
        min_similarity=request.min_similarity,
    )

    formatted_results = format_search_results(items)

    return SemanticSearchResponse(
        items=formatted_results["results"],
        query=sanitized_query,
        total=formatted_results["metadata"]["count"],
    )


@health_router.get("/health", tags=["Health"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service="vector-service",
        version="0.1.0",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
