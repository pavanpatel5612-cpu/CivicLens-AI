"""Database connection helpers.

This file creates/connects to the SQLite database.
It also provides a simple way to initialize the database.
"""

import sqlite3
from pathlib import Path

from civiclens.config import DB_PATH
from civiclens.database.schema import create_tables
from civiclens.utils.logging import get_logger

logger = get_logger(__name__)


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a connection to the SQLite database.

    Args:
        db_path: Optional custom database path. Useful for tests.
                 If not provided, the default DB_PATH from config is used.

    Returns:
        A sqlite3 connection object.
    """
    path = Path(db_path) if db_path else DB_PATH

    # Make sure the parent folder exists (e.g., the data/ folder).
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        connection = sqlite3.connect(str(path))
        # Return rows as dict-like objects (access columns by name).
        connection.row_factory = sqlite3.Row
        return connection
    except sqlite3.Error as e:
        logger.error("Failed to connect to database at %s: %s", path, e)
        raise


def init_db(db_path: str | Path | None = None) -> None:
    """Initialize the database by creating required tables.

    Args:
        db_path: Optional custom database path.
    """
    connection = get_connection(db_path)
    try:
        create_tables(connection)
        logger.info("Database initialized at %s", db_path or DB_PATH)
    except sqlite3.Error:
        logger.exception("Failed to initialize database")
        raise
    finally:
        connection.close()
