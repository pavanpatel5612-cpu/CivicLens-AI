"""Logging setup.

This file configures simple logging for the project.
Logs help us debug and understand what the system is doing.
"""

import logging
from pathlib import Path


def setup_logger(
    name: str = "civiclens",
    log_file: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create and configure a logger.

    Args:
        name: Logger name.
        log_file: Optional path to a log file. If provided, logs are also written to file.
        level: Logging level (default: INFO).

    Returns:
        A configured Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if setup_logger is called again.
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler (shows logs in terminal)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler (saves logs to a file)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "civiclens") -> logging.Logger:
    """Get a logger by name.

    If the logger has no handlers yet, a default logger is created.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
