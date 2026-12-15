"""SQLite connection management, migrations, transactions and backups."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite

from ..timeutil import now_iso

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

READ_POOL_SIZE = 4
LOCK_TIMEOUT_SECONDS = 30.0
SLOW_QUERY_SECONDS = 2.0
_TIMEOUT_ERRORS = (TimeoutError, vars(asyncio)["TimeoutError"])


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
    """SQLite with a serialized writer plus a WAL read pool.

    All writes go through one connection guarded by ``_lock`` (explicit
    transactions via :meth:`atomic`). Reads use separate WAL connections so a
    slow query or long write transaction cannot freeze other requests,
    scheduled sweeps or background jobs.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._read_conns: list[aiosqlite.Connection] = []
        self._read_pool: asyncio.Queue[aiosqlite.Connection] | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        if self._conn is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await self._open_connection(self.path, write=True)
        await self._apply_migrations()
        if str(self.path) != ":memory:":
            self._read_conns = [
                await self._open_connection(self.path, write=False)
                for _ in range(READ_POOL_SIZE)
            ]
            self._read_pool = asyncio.Queue()
            for conn in self._read_conns:
                self._read_pool.put_nowait(conn)
        logger.info(
            "Database ready at %s (read pool=%d)", self.path, len(self._read_conns)
        )

    @staticmethod
    async def _open_connection(path: Path, *, write: bool) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(path, isolation_level=None)
        conn.row_factory = aiosqlite.Row
        if write:
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=NORMAL")
            await conn.execute("PRAGMA foreign_keys=ON")
        await conn.execute("PRAGMA busy_timeout=5000")
        return conn

    async def close(self) -> None:
        for conn in self._read_conns:
            try:
                await conn.close()
            except Exception:  # noqa: BLE001
                logger.debug("Error closing read connection", exc_info=True)
        self._read_conns = []
        self._read_pool = None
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
        async with self._writer_guard("migrations"):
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
        async with self._writer_guard("apply_sql_file"):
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
        started = time.monotonic()
        if self._read_pool is None:
            async with self._lock:
                rows = await _rows(self.conn, sql, params)
        else:
            conn = await self._read_pool.get()
            try:
                rows = await _rows(conn, sql, params)
            finally:
                self._read_pool.put_nowait(conn)
        self._log_slow_read(started, sql)
        return rows

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Row | None:
        started = time.monotonic()
        if self._read_pool is None:
            async with self._lock:
                row = await _one(self.conn, sql, params)
        else:
            conn = await self._read_pool.get()
            try:
                row = await _one(conn, sql, params)
            finally:
                self._read_pool.put_nowait(conn)
        self._log_slow_read(started, sql)
        return row

    async def scalar(self, sql: str, params: Sequence[Any] = ()) -> Any:
        row = await self.fetchone(sql, params)
        return row[0] if row is not None else None

    @staticmethod
    def _log_slow_read(started: float, sql: str) -> None:
        elapsed = time.monotonic() - started
        if elapsed >= SLOW_QUERY_SECONDS:
            one_line = " ".join(sql.split())
            logger.warning("Slow DB read %.1fs: %s", elapsed, one_line[:160])

    # ---------------------------------------------------------------- writes
    @asynccontextmanager
    async def _writer_guard(self, label: str) -> AsyncIterator[None]:
        started = time.monotonic()
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=LOCK_TIMEOUT_SECONDS)
        except _TIMEOUT_ERRORS:
            self._log_lock_timeout(label)
            raise TimeoutError(f"Database writer lock timed out ({label})") from None
        waited = time.monotonic() - started
        if waited >= SLOW_QUERY_SECONDS:
            logger.warning("DB writer lock waited %.1fs for %s", waited, label)
        try:
            yield
        finally:
            self._lock.release()

    def _log_lock_timeout(self, label: str) -> None:
        logger.error(
            "DB writer lock timed out after %.0fs (%s); active tasks:",
            LOCK_TIMEOUT_SECONDS,
            label,
        )
        for task in asyncio.all_tasks():
            if task.done():
                continue
            stack = task.get_stack()
            frames = " -> ".join(
                f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:"
                f"{frame.f_code.co_name}"
                for frame in stack[-4:]
            )
            logger.error("  %s: %s", task.get_name(), frames or repr(task.get_coro()))

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        async with self._writer_guard("execute"):
            await self.conn.execute(sql, params)

    @asynccontextmanager
    async def atomic(self) -> AsyncIterator[Tx]:
        """Serialize a multi-statement write inside BEGIN IMMEDIATE/COMMIT."""
        async with self._writer_guard("atomic"):
            conn = self.conn
            await conn.execute("BEGIN IMMEDIATE")
            tx = Tx(conn)
            started = time.monotonic()
            try:
                yield tx
            except BaseException:
                await conn.rollback()
                raise
            else:
                await conn.commit()
            finally:
                elapsed = time.monotonic() - started
                if elapsed >= SLOW_QUERY_SECONDS:
                    logger.warning("Slow DB transaction %.1fs", elapsed)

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
