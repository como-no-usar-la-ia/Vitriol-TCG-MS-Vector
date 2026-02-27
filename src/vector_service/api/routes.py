"""HTTP API routes for Vector Indexer Service."""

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


router = APIRouter(prefix="/vector", tags=["Vector"])
health_router = APIRouter(tags=["Health"])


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
    """Semantic search using embeddings."""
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

    query_embedding = await provider.embed_single(sanitized_query)

    repo = EmbeddingRepository(session)
    items = await repo.semantic_search(
        query_embedding=query_embedding,
        limit=request.limit,
        game_id=request.game_id,
        min_similarity=request.min_similarity,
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

    query_embedding = await provider.embed_single(sanitized_query)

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
