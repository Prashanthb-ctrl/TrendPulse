"""SQLite persistence for bookmarks. All queries use parameter binding (no string-built SQL)."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _db_path():
    return os.getenv("TRENDPULSE_DB") or str(ROOT / "trendpulse.db")


@contextmanager
def _db():
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    try:
        with conn:  # commits on success, rolls back on error
            yield conn
    finally:
        conn.close()


def init_db():
    with _db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL CHECK (kind IN ('topic', 'article')),
                ref TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (kind, ref)
            )""")


def add_bookmark(kind, ref, title, url=""):
    with _db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO bookmarks (kind, ref, title, url) VALUES (?, ?, ?, ?)",
            (kind, str(ref)[:300], str(title)[:300], str(url)[:500]),
        )


def remove_bookmark(bookmark_id):
    with _db() as conn:
        conn.execute("DELETE FROM bookmarks WHERE id = ?", (int(bookmark_id),))


def list_bookmarks():
    with _db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM bookmarks ORDER BY created_at DESC, id DESC")]
