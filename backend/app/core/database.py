"""SQLAlchemy 2.0 async database engine, session management, and Base model."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncGenerator

from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


def get_database_url() -> str:
    """Resolve database URL with proper async driver prefix.

    Returns:
        str: Validated async database connection URL.
    """
    url = settings.DATABASE_URL
    # Ensure postgresql URLs use asyncpg driver
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            url = url.replace(prefix, "postgresql+asyncpg://", 1)

    # Hosted Postgres URLs carry libpq options that asyncpg does not accept
    if url.startswith("postgresql+asyncpg://"):
        parsed = make_url(url)
        query = dict(parsed.query)
        sslmode = query.pop("sslmode", None)
        query.pop("channel_binding", None)
        if sslmode:
            query.setdefault("ssl", sslmode)
        url = parsed.set(query=query).render_as_string(hide_password=False)
    return url


def create_engine_instance():
    """Create the SQLAlchemy async engine with appropriate pool configuration."""
    db_url = get_database_url()
    is_sqlite = db_url.startswith("sqlite")

    engine_kwargs = {
        "echo": False,
        "future": True,
    }

    if not is_sqlite:
        engine_kwargs.update(
            {
                "pool_size": 10,
                "max_overflow": 20,
                "pool_pre_ping": True,
                "pool_recycle": 3600,
            }
        )
        if "-pooler." in db_url:
            # A transaction pooler shares connections, so statement names must be unique
            engine_kwargs["connect_args"] = {
                "statement_cache_size": 0,
                "prepared_statement_cache_size": 0,
                "prepared_statement_name_func": lambda: f"__asyncpg_{uuid.uuid4()}__",
            }

    new_engine = create_async_engine(db_url, **engine_kwargs)

    if is_sqlite:
        # SQLite ignores ON DELETE rules unless this is enabled per connection
        @event.listens_for(new_engine.sync_engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return new_engine


engine = create_engine_instance()

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async database session per request.

    Yields:
        AsyncSession: Scoped database session.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Create all registered database tables if they do not already exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database schema verified and initialized.")
