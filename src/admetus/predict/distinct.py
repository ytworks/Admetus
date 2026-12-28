"""Exact run-wide counts independent of prediction cache eviction."""

from __future__ import annotations

import sqlite3


class DistinctCount:
    """Keep a small set in memory, then spill to a private temporary database.

    SQLite's empty filename gives each connection a temporary database that
    disappears on close. Use BLOB keys so even undecodable input cells read
    with surrogateescape can be counted without losing their identity.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._seen: set[str] = set()
        self._db: sqlite3.Connection | None = None

    def add(self, value: str) -> None:
        if self._db is None:
            self._seen.add(value)
            if len(self._seen) <= self._limit:
                return
            self._db = sqlite3.connect("")
            self._db.execute("CREATE TABLE seen (value BLOB PRIMARY KEY) WITHOUT ROWID")
            self._db.executemany(
                "INSERT INTO seen VALUES (?)",
                ((text.encode("utf-8", "surrogatepass"),) for text in self._seen),
            )
            self._seen.clear()
            return
        self._db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (value.encode("utf-8", "surrogatepass"),))

    def __len__(self) -> int:
        # Only successful insertions change this private table.
        return len(self._seen) if self._db is None else self._db.total_changes

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
