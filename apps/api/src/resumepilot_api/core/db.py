from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from resumepilot_api.core.config import settings

# The engine owns the connection pool. One per process.
engine = create_async_engine(settings.database_url, pool_pre_ping=True)

# A factory that hands out short-lived sessions (one per request).
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: opens a DB session for the request, closes it after."""
    async with SessionLocal() as db:
        yield db
