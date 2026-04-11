"""
Structured logging with loguru.
"""
from __future__ import annotations

import sys
from loguru import logger

from src.utils.config import settings


def setup_logging() -> None:
    """Configure loguru logger for the application."""
    logger.remove()  # remove default handler
    logger.add(
        sys.stderr,
        level=settings.app.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    logger.add(
        "logs/app_{time:YYYY-MM-DD}.log",
        rotation="10 MB",
        retention="30 days",
        level="DEBUG",
        enqueue=True,
    )
    logger.info("Logging initialised — level={}", settings.app.log_level)


setup_logging()
