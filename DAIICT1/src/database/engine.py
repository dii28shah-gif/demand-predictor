"""
Database engine and session factory.
Supports DuckDB (dev) and PostgreSQL (prod).
"""
from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from loguru import logger

from src.utils.config import settings, PROJECT_ROOT
from src.database.models import Base


def _build_url() -> str:
    """Build the database URL from settings."""
    cfg = settings.database
    if cfg.engine == "duckdb":
        db_path = PROJECT_ROOT / cfg.duckdb_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"duckdb:///{db_path}"
    elif cfg.postgres_url:
        return cfg.postgres_url
    raise ValueError(f"Unsupported DB engine: {cfg.engine}")


_url = _build_url()
logger.info("Database URL: {}", _url.split("@")[-1] if "@" in _url else _url)

engine = create_engine(
    _url,
    echo=settings.app.debug,
    pool_pre_ping=True if "postgresql" in _url else False,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialised.")


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Context-managed DB session with auto-rollback on error."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for DB sessions."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
