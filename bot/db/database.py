"""SQLite connection management, migrations, transactions and backups."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite

from ..timeutil import now_iso

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class Tx:
    """Thin wrapper around the connection used inside an explicit transaction."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Cursor:
        return await self._conn.execute(sql, params)

    async def executemany(
        self, sql: str, params_seq: Iterable[Sequence[Any]]
    ) -> aiosqlite.Cursor:
        return await self._conn.executemany(sql, params_seq)

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[aiosqlite.Row]:
        cur = await self._conn.execute(sql, params)
        try:
            return list(await cur.fetchall())
        finally:
            await cur.close()

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Row | None:
        cur = await self._conn.execute(sql, params)
        try:
            return await cur.fetchone()
        finally:
            await cur.close()

    async def scalar(self, sql: str, params: Sequence[Any] = ()) -> Any:
        row = await self.fetchone(sql, params)
        return row[0] if row is not None else None


class Database:
    """One aiosqlite connection guarded by a lock; writes are explicit transactions."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        if self._conn is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.path, isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA foreign_keys=ON")
        await conn.execute("PRAGMA busy_timeout=5000")
        self._conn = conn
        await self._apply_migrations()
        logger.info("Database ready at %s", self.path)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database.connect() must be awaited first")
        return self._conn

    # ------------------------------------------------------------- migrations
    async def _apply_migrations(self) -> None:
        conn = self.conn
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_version ("
            " version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        async with self._lock:
            applied = {
                row["version"]
                for row in await _rows(
                    conn, "SELECT version FROM schema_version"
                )
            }
            for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
                version = sql_file.name
                if version in applied:
                    continue
                await self._apply_sql_unlocked(sql_file, version)

    async def apply_sql_file(self, sql_file: Path, version: str | None = None) -> None:
        """Apply one .sql file and record it (used by features too).

        Acquires the write lock. ``version`` defaults to the file name (feature
        migrations pass a namespaced name).
        """
        async with self._lock:
            await self._apply_sql_unlocked(sql_file, version or sql_file.name)

    async def _apply_sql_unlocked(self, sql_file: Path, version: str) -> None:
        """Apply one migration while the caller holds the lock."""
        sql = await asyncio.to_thread(sql_file.read_text, encoding="utf-8")
        conn = self.conn
        # executescript issues an implicit COMMIT before running, which is fine
        # because we are in autocommit mode outside a transaction.
        await conn.executescript(sql)
        await conn.execute(
            "INSERT OR IGNORE INTO schema_version(version, applied_at) VALUES (?, ?)",
            (version, now_iso()),
        )

    async def is_migration_applied(self, version: str) -> bool:
        row = await self.fetchone(
            "SELECT 1 FROM schema_version WHERE version = ?", (version,)
        )
        return row is not None

    # ----------------------------------------------------------------- reads
    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[aiosqlite.Row]:
        async with self._lock:
            return await _rows(self.conn, sql, params)

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Row | None:
        async with self._lock:
            return await _one(self.conn, sql, params)

    async def scalar(self, sql: str, params: Sequence[Any] = ()) -> Any:
        row = await self.fetchone(sql, params)
        return row[0] if row is not None else None

    # ---------------------------------------------------------------- writes
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        async with self._lock:
            await self.conn.execute(sql, params)

    @asynccontextmanager
    async def atomic(self) -> AsyncIterator[Tx]:
        """Serialize a multi-statement write inside BEGIN IMMEDIATE/COMMIT."""
        async with self._lock:
            conn = self.conn
            await conn.execute("BEGIN IMMEDIATE")
            tx = Tx(conn)
            try:
                yield tx
            except BaseException:
                await conn.rollback()
                raise
            else:
                await conn.commit()

    # ---------------------------------------------------------------- backup
    async def backup(self, backup_dir: str | Path, keep: int = 14) -> Path:
        """Online backup (sqlite3 backup API) and rotate old copies."""
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = now_iso().replace("-", "").replace(":", "").replace("T", "-")
        dest = backup_dir / f"bot-{stamp}.db"
        await asyncio.to_thread(_backup_sync, self.path, dest)

        existing = sorted(backup_dir.glob("bot-*.db"), reverse=True)
        for old in existing[max(1, keep):]:
            try:
                old.unlink()
            except OSError:
                logger.warning("Could not delete old backup %s", old)
        logger.info("Database backed up to %s", dest)
        return dest


async def _rows(
    conn: aiosqlite.Connection, sql: str, params: Sequence[Any] = ()
) -> list[aiosqlite.Row]:
    cur = await conn.execute(sql, params)
    try:
        return list(await cur.fetchall())
    finally:
        await cur.close()


async def _one(
    conn: aiosqlite.Connection, sql: str, params: Sequence[Any] = ()
) -> aiosqlite.Row | None:
    cur = await conn.execute(sql, params)
    try:
        return await cur.fetchone()
    finally:
        await cur.close()


def _backup_sync(source: Path, dest: Path) -> None:
    src = sqlite3.connect(str(source))
    try:
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
