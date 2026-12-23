"""Database schema.

This file defines the SQLite tables used by the project.
Keeping the schema in one file makes the data structure easy to understand.
"""

CREATE_COMPLAINTS_TABLE = """
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_text TEXT NOT NULL,
    category TEXT,
    image_path TEXT,
    severity TEXT,
    priority_score REAL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def create_tables(connection) -> None:
    """Create all database tables if they do not already exist.

    Args:
        connection: An open sqlite3 connection.
    """
    cursor = connection.cursor()
    cursor.execute(CREATE_COMPLAINTS_TABLE)
    connection.commit()
