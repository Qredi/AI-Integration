"""Structural logging for the agent service.

Minimal stdlib-based logger so the rest of the logger config lives inoperational layers. Keeps a single configured logger name so callers can
attach handlers from where the app boots (main.py).
"""
from __future__ import annotations

import logging

_LOG_NAME = "agent_service"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the app logger. Always returns the same logger instance under
    the app namespace; extra names append as children for module-level filtering.
    """
    if name:
        return logging.getLogger(f"{_LOG_NAME}.{name}")
    return logging.getLogger(_LOG_NAME)


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
    logging.getLogger(_LOG_NAME).setLevel(level)