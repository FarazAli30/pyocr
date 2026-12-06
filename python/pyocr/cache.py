"""On-disk result cache (one SQLite file).

Key = SHA-256 of the *image content* (+ the options that change recognition + engine/model/layout versions).
Same pixels -> same key, so renaming/moving a file still hits, while changing even one pixel misses.

We cache the recognised words and layout regions (the expensive part: several neural-network passes), not the
final text.  Layout, Markdown and CSV are rebuilt from them in milliseconds, so layout-code improvements also apply
to old entries, and one entry serves every output format.

Why SQLite instead of one file per image: a single file (no inode / small-file overhead, so tens of thousands of
entries are fine on phones), values are zlib-compressed (~5x smaller), writes are atomic, several processes can use
it at once (WAL), and it is pruned least-recently-used when it grows past ``PYOCR_CACHE_MAX_MB`` (default 256).
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import time
import zlib
from pathlib import Path

from .models import M

ENGINE_VERSION = "3"  # bump whenever the words / regions / rotation / scaling a page produces could change
DB_NAME = "cache.sqlite3"


def directory() -> Path:
    return Path(os.environ.get("PYOCR_HOME") or Path.home() / ".cache" / "pyocr")


def models_id() -> str:
    return "".join(h[:8] for h in M.values())


def _connect() -> sqlite3.Connection:
    d = directory()
    d.mkdir(parents=True, exist_ok=True)
    for attempt in (0, 1):
        con = sqlite3.connect(d / DB_NAME, timeout=15)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE IF NOT EXISTS results (k TEXT PRIMARY KEY, d BLOB NOT NULL, n INTEGER NOT NULL, used INTEGER NOT NULL) WITHOUT ROWID")
            return con
        except sqlite3.DatabaseError:  # not a database / corrupt: set it aside once and start fresh
            con.close()
            if attempt:
                raise
            try:
                (d / DB_NAME).replace(d / (DB_NAME + ".corrupt"))
            except OSError:
                raise sqlite3.DatabaseError("cache database unusable")
    raise sqlite3.DatabaseError("unreachable")


def load(key: str):
    """Cached pages for ``key`` or None (also None when the cache is unusable: it is only an optimisation)."""
    try:
        con = _connect()
        try:
            row = con.execute("SELECT d FROM results WHERE k=?", (key,)).fetchone()
            if row is None:
                return None
            now = int(time.time())
            con.execute("UPDATE results SET used=? WHERE k=? AND used<?", (now, key, now - 3600))  # LRU stamp, at most hourly
            con.commit()
            return json.loads(zlib.decompress(row[0]).decode("utf-8"))
        finally:
            con.close()
    except (sqlite3.Error, OSError, zlib.error, ValueError):
        return None


def save(key: str, pages: list) -> None:
    try:
        blob = zlib.compress(json.dumps(pages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 6)
        con = _connect()
        try:
            con.execute("INSERT OR REPLACE INTO results (k, d, n, used) VALUES (?,?,?,?)", (key, blob, len(blob), int(time.time())))
            con.commit()
            if random.random() < 0.02:
                _prune(con)
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        pass


def _prune(con: sqlite3.Connection) -> None:
    limit = int(float(os.environ.get("PYOCR_CACHE_MAX_MB", "256")) * 1e6)
    total = con.execute("SELECT COALESCE(SUM(n),0) FROM results").fetchone()[0]
    if total <= limit:
        return
    drop, freed = [], 0
    for k, n in con.execute("SELECT k, n FROM results ORDER BY used ASC"):
        drop.append((k,))
        freed += n
        if total - freed <= 0.8 * limit:
            break
    con.executemany("DELETE FROM results WHERE k=?", drop)
    con.commit()


def info() -> dict:
    """{'entries': n, 'bytes': compressed size, 'path': ...}"""
    try:
        con = _connect()
        try:
            n, b = con.execute("SELECT COUNT(*), COALESCE(SUM(n),0) FROM results").fetchone()
        finally:
            con.close()
        return {"entries": n, "bytes": b, "path": str(directory() / DB_NAME)}
    except (sqlite3.Error, OSError):
        return {"entries": 0, "bytes": 0, "path": str(directory() / DB_NAME)}


def clear() -> int:
    """Delete every cached result; returns how many were removed."""
    n = 0
    try:
        con = _connect()
        try:
            n = con.execute("SELECT COUNT(*) FROM results").fetchone()[0]
            con.execute("DELETE FROM results")
            con.commit()
            con.execute("VACUUM")
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        pass
    old = directory() / "results"  # leftovers of the one-file-per-image cache (v0.3.0)
    if old.is_dir():
        for p in old.glob("*.json*"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n
