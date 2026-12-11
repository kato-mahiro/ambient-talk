"""Database query subcommands (`db-recent`, `db-search`)."""

from __future__ import annotations

import sys

from ..config import Settings
from ..storage.mysql_store import MySQLStore


async def _run_db_recent(settings: Settings, *, minutes: int, limit: int) -> None:
    store = MySQLStore(settings)
    if not await store.connect():
        print("Error: MySQL 8 に接続できません。", file=sys.stderr)
        sys.exit(1)
    try:
        rows = await store.recent_utterances(minutes=minutes, limit=limit)
        if not rows:
            print(f"(直近 {minutes} 分間の記録はありません)")
            return
        for row in rows:
            ts = str(row["timestamp"])[11:19]
            spk = row.get("speaker_label") or "?"
            dec = row.get("jev_decision") or ""
            print(f"[{ts}] [{spk}] ({dec}) {row['raw_text']}")
    finally:
        await store.close()


async def _run_db_search(settings: Settings, *, query: str, limit: int) -> None:
    store = MySQLStore(settings)
    if not await store.connect():
        print("Error: MySQL 8 に接続できません。", file=sys.stderr)
        sys.exit(1)
    try:
        rows = await store.search_utterances(query, limit=limit)
        if not rows:
            print(f"(「{query}」に一致する記録はありません)")
            return
        for row in rows:
            ts = str(row["timestamp"])[:19]
            spk = row.get("speaker_label") or "?"
            loc = row.get("location") or "unknown"
            print(f"[{ts}] [{spk}] ({loc}) {row['raw_text']}")
    finally:
        await store.close()
