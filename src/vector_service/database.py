"""Database connection and session management."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from vector_service.config import get_settings

logger = logging.getLogger(__name__)

# postgres puede tardar en estar listo al arrancar el stack: se reintenta
# con backoff exponencial antes de rendirse y dejar morir el proceso.
INIT_DB_MAX_ATTEMPTS = 30
INIT_DB_BASE_DELAY_SECONDS = 2.0
INIT_DB_MAX_DELAY_SECONDS = 30.0

settings = get_settings()

engine = create_async_engine(
    settings.database_url.replace("postgresql://", "postgresql+asyncpg://"),
    echo=settings.log_level == "DEBUG",
    pool_pre_ping=True,
)

async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get a database session with automatic cleanup."""
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db(
    max_attempts: int = INIT_DB_MAX_ATTEMPTS,
    delay_seconds: float = INIT_DB_BASE_DELAY_SECONDS,
) -> None:
    """Initialize database connection, retrying with exponential backoff."""
    from sqlalchemy import text

    for attempt in range(1, max_attempts + 1):
        try:
            async with engine.begin() as conn:
                await conn.execute(text("SELECT 1"))
            return
        except Exception as exc:
            if attempt >= max_attempts:
                logger.error(f"Database connection failed after {attempt} attempts: {exc}")
                raise
            wait = min(delay_seconds * 2 ** (attempt - 1), INIT_DB_MAX_DELAY_SECONDS)
            logger.warning(
                f"Database not ready (attempt {attempt}/{max_attempts}), "
                f"retrying in {wait:.0f}s: {exc}"
            )
            await asyncio.sleep(wait)


async def close_db() -> None:
    """Close database connections."""
    await engine.dispose()
