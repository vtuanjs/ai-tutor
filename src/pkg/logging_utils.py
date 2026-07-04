"""Dependency-free logging setup shared across entrypoints in this repo."""

import logging
import logging.handlers
from pathlib import Path
from typing import Iterable


def configure_rotating_file_logging(
    log_file: Path,
    log_format: str,
    level: str,
    noisy_loggers: Iterable[str],
    max_bytes: int,
    backup_count: int,
    filters: Iterable[logging.Filter] = (),
) -> None:
    """Attach level/handlers to the root logger, idempotently.

    Safe to call more than once for the same `log_file` (e.g. a module
    reimported under uvicorn's `--reload`) — detects an already-attached
    handler pointed at the same path and skips re-adding it, so log lines
    don't get duplicated.
    """
    root_logger = logging.getLogger()

    def add_handler(handler: logging.Handler) -> None:
        handler.setFormatter(logging.Formatter(log_format))
        for log_filter in filters:
            handler.addFilter(log_filter)
        root_logger.addHandler(handler)

    root_logger.setLevel(level.upper())
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(logging.WARNING)

    already_configured = any(
        isinstance(h, logging.FileHandler) and h.baseFilename == str(log_file.resolve())
        for h in root_logger.handlers
    )
    if already_configured:
        return

    if not root_logger.handlers:
        # No pre-existing console handler (e.g. `just start`) — add one so
        # console output isn't lost, stamped with the same filters.
        add_handler(logging.StreamHandler())

    add_handler(
        logging.handlers.RotatingFileHandler(
            log_file,
            mode="a",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
    )
