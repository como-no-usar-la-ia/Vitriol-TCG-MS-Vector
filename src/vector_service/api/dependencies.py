"""FastAPI dependencies for Vector Indexer Service."""

from typing import Annotated, AsyncGenerator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get database session for this request."""
    from vector_service.database import get_db_session as db_session_ctx

    async with db_session_ctx() as session:
        yield session


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
