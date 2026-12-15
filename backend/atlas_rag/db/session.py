"""Connection and session management for the ATLAS application database only."""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from atlas_rag.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Create a process-wide engine; external source databases use separate adapters."""

    database_url = get_settings().database_url
    if database_url is None:
        raise RuntimeError("ATLAS_DATABASE_URL must be configured to use the database")
    return create_engine(database_url.get_secret_value(), pool_pre_ping=True)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Return a cached session factory for the application database."""

    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_session() -> Generator[Session, None, None]:
    """Yield a session and roll back on errors; always release its connection."""

    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
