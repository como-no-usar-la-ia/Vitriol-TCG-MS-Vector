"""Vector Indexer Service entry point."""

import asyncio
import signal
import sys
from contextlib import asynccontextmanager
from uuid import UUID

import click
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from mtcg_common.logging import configure_logging, get_logger
from mtcg_common.metrics import (
    PrometheusASGIMiddleware,
    init_metrics,
    metrics_endpoint,
)
from sqlalchemy import select

from vector_service.api import dependencies as api_deps
from vector_service.api.routes import health_router, router
from vector_service.config import get_settings
from vector_service.database import (
    async_session_maker,
    get_db_session,
    init_db,
)
from vector_service.database import (
    close_db as close_db_engine,
)

settings = get_settings()

configure_logging(
    service_name="vector-service",
    environment=settings.environment if hasattr(settings, "environment") else "development",
    log_level=settings.log_level,
    json_format=True,
)

logger = get_logger(__name__)

# Global embedding provider (initialized lazily)
_provider = None


def get_provider():
    """Get the global embedding provider instance, initializing on first call."""
    if _provider is None:
        _init_provider()
    return _provider


def _init_provider():
    """Initialize the embedding provider."""
    global _provider
    from vector_service.embeddings.factory import create_embedding_provider

    _provider = create_embedding_provider(
        provider_name=settings.embedding_provider,
        model_name=settings.embedding_model_name,
        cache_dir=settings.hf_cache_dir,
        glm_api_key=settings.glm_api_key,
        glm_api_url=settings.glm_api_url,
        glm_model_name=settings.glm_model_name,
        dimensions=settings.embedding_dimensions,
    )
    return _provider


async def get_db():
    """Get database session (FastAPI dependency)."""
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    logger.info("Starting Vector Indexer Service...")

    # Initialize metrics
    init_metrics(
        service_name="vector-service",
        service_version="0.1.0",
        environment=settings.environment,
    )

    try:
        await init_db()
        logger.info("Database connection established")
    except Exception as e:
        logger.error("Failed to connect to database", error=str(e))
        raise

    yield

    logger.info("Shutting down Vector Indexer Service...")
    if _provider:
        await _provider.close()
    await close_db_engine()


app = FastAPI(
    title="Vector Indexer Service",
    description="Embedding generation and semantic search for card catalog",
    version="0.1.0",
    lifespan=lifespan,
)

# Prometheus metrics middleware (must be first to track all requests)
app.add_middleware(PrometheusASGIMiddleware, app_name="vector-service")

app.include_router(router)
app.include_router(health_router)

app.dependency_overrides[api_deps.get_db_session] = get_db


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/")
async def root():
    return {
        "service": "vector-service",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/metrics")
async def metrics():
    """Metrics endpoint for observability."""
    return await metrics_endpoint()


# CLI
@click.group()
def cli():
    """Vector Indexer Service CLI."""
    pass


@cli.command()
@click.option("--host", default=settings.api_host, help="Host to bind to")
@click.option("--port", default=settings.api_port, help="Port to bind to")
@click.option("--log-level", default=settings.log_level, help="Log level")
def serve(host: str, port: int, log_level: str):
    """Start the Vector Indexer Service HTTP server."""

    def signal_handler(sig, frame):
        logger.info("Received shutdown signal")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    uvicorn.run(
        "vector_service.main:app",
        host=host,
        port=port,
        log_level=log_level.lower(),
    )


@cli.command("index-all")
@click.option("--game", default=None, help="Game code (mtg, lairen). All if not specified.")
@click.option("--batch-size", default=None, type=int, help="Batch size for embedding generation")
@click.option("--force", is_flag=True, default=False, help="Re-index all items, even if already indexed.")
def index_all(game: str | None, batch_size: int | None, force: bool):
    """Index all catalog items with embeddings."""

    async def do_index():
        from vector_service.db.models import Game
        from vector_service.services.indexer import VectorIndexer

        provider = _init_provider()
        bs = batch_size or settings.index_batch_size

        async with get_db_session() as session:
            # Cargar registry de juegos para el dispatch del builder
            games_result = await session.execute(select(Game))
            all_games = games_result.scalars().all()
            game_registry = {g.id: g.code for g in all_games}

            indexer = VectorIndexer(
                provider=provider,
                game_registry=game_registry,
                batch_size=bs,
                db_batch_size=settings.index_db_batch_size,
            )

            game_id = None
            if game:
                result = await session.execute(select(Game).where(Game.code == game))
                game_record = result.scalar_one_or_none()
                if not game_record:
                    logger.error(f"Game '{game}' not found in database")
                    return
                game_id = game_record.id
                logger.info(f"Indexing game: {game}", extra={"game_id": str(game_id)})

            def progress(indexed, total):
                pct = f"{indexed/total*100:.1f}%" if total else "?"
                click.echo(f"  Progress: {indexed}/{total} ({pct})")

            stats = await indexer.index_all(
                session=session,
                game_id=game_id,
                progress_callback=progress,
                force=force,
            )

            click.echo(f"Indexing complete: {stats['created']} created, {stats['updated']} updated")

        await provider.close()

    asyncio.run(do_index())


@cli.command("cleanup-duplicates")
@click.option("--game", default=None, help="Game code (mtg, lairen). All if not specified.")
@click.option("--dry-run", is_flag=True, default=False, help="Show count without deleting.")
def cleanup_duplicates(game: str | None, dry_run: bool):
    """Remove duplicate embeddings, keeping ONE per canonical_name (longest doc_text)."""

    async def do_cleanup():
        from vector_service.db.models import Game as GameModel
        from vector_service.db.repository import EmbeddingRepository

        async with get_db_session() as session:
            game_id = None
            if game:
                result = await session.execute(select(GameModel).where(GameModel.code == game))
                game_record = result.scalar_one_or_none()
                if not game_record:
                    click.echo(f"Game '{game}' not found")
                    return
                game_id = game_record.id

            repo = EmbeddingRepository(session)

            total_embeddings = await repo.count_embeddings(game_id)
            total_unique = await repo.count_catalog_items(game_id)
            duplicates = total_embeddings - total_unique

            click.echo(f"Total embeddings:    {total_embeddings}")
            click.echo(f"Unique names:        {total_unique}")
            click.echo(f"Duplicates to delete: {duplicates}")

            if dry_run:
                click.echo("(dry-run, no changes made)")
                return

            if duplicates <= 0:
                click.echo("No duplicates found.")
                return

            deleted = await repo.delete_redundant_embeddings(game_id)
            click.echo(f"Deleted {deleted} duplicate embeddings.")

    asyncio.run(do_cleanup())


@cli.command("index-card")
@click.argument("card_id")
def index_card(card_id: str):
    """Index a single card by UUID."""

    async def do_index():
        from vector_service.db.models import Game
        from vector_service.services.indexer import VectorIndexer

        provider = _init_provider()

        try:
            uuid = UUID(card_id)
        except ValueError:
            click.echo(f"Invalid UUID: {card_id}")
            return

        async with get_db_session() as session:
            # Cargar registry de juegos para el dispatch del builder
            games_result = await session.execute(select(Game))
            all_games = games_result.scalars().all()
            game_registry = {g.id: g.code for g in all_games}

            indexer = VectorIndexer(
                provider=provider,
                game_registry=game_registry,
                batch_size=1,
                db_batch_size=settings.index_db_batch_size,
            )

            try:
                stats = await indexer.index_card(session, uuid)
                click.echo(f"Card indexed: {stats}")
            except ValueError as e:
                click.echo(f"Error: {e}")

        await provider.close()

    asyncio.run(do_index())


@cli.command("consumer")
@click.option("--max-reconnect", default=None, type=int, help="Max NATS reconnection attempts")
def consumer(max_reconnect: int | None) -> None:
    """Start NATS consumer for catalog resolved events."""

    async def run_consumer() -> None:
        from vector_service.nats.client import close_nats_service, get_nats_service
        from vector_service.nats.consumer import CatalogResolvedConsumer

        await init_db()
        nats_service = await get_nats_service()

        consumer_instance = CatalogResolvedConsumer(
            js=nats_service.jetstream,
        )

        def signal_handler(sig, frame):
            logger.info("Received shutdown signal")
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        try:
            logger.info("Starting vector indexer consumer...")
            await consumer_instance.start()
        except KeyboardInterrupt:
            logger.info("Received interrupt, shutting down...")
            await consumer_instance.stop()
            await close_nats_service()
            await close_db_engine()

    asyncio.run(run_consumer())


@cli.command("status")
def show_status():
    """Show indexing status."""

    async def do_status():
        from vector_service.db.repository import EmbeddingRepository

        async with get_db_session() as session:
            repo = EmbeddingRepository(session)
            total_items = await repo.count_catalog_items()
            total_embeddings = await repo.count_embeddings()
            coverage = (total_embeddings / total_items * 100) if total_items > 0 else 0.0

            click.echo(f"Catalog items:  {total_items}")
            click.echo(f"Embeddings:     {total_embeddings}")
            click.echo(f"Coverage:       {coverage:.1f}%")
            click.echo(f"Remaining:      {total_items - total_embeddings}")

    asyncio.run(do_status())


if __name__ == "__main__":
    cli()
