"""Async MySQL 8 store for utterance logs (with ngram FULLTEXT search)."""

from __future__ import annotations

import json
from typing import Any

import aiomysql

from ..config import Settings


class MySQLStore:
    """Manages connection pool and utterance persistence with graceful offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pool: aiomysql.Pool | None = None

    @property
    def connected(self) -> bool:
        return self._pool is not None

    async def connect(self) -> bool:
        try:
            self._pool = await aiomysql.create_pool(
                host=self.settings.mysql_host,
                port=self.settings.mysql_port,
                user=self.settings.mysql_user,
                password=self.settings.mysql_password,
                db=self.settings.mysql_database,
                autocommit=True,
                minsize=1,
                maxsize=4,
                connect_timeout=3,
            )
            return True
        except Exception:
            self._pool = None
            return False

    async def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None

    async def log_utterance(
        self,
        *,
        session_id: str,
        raw_text: str,
        reading_kana: str,
        speaker_label: str | None,
        faces_snapshot: list[dict[str, Any]],
        location: str,
        snr_db: float | None,
        decision: str,
        is_addressed: float = 0.0,
        is_meaningful_log: float = 1.0,
        needs_proactive_action: float = 0.0,
        proactive_triggered: bool = False,
    ) -> int | None:
        if self._pool is None:
            return None
        db_decision = {
            "DIRECT_RESPOND": "RESPONDED",
            "RESPOND": "RESPONDED",
            "DIRECT_PROACTIVE": "LOGGED_ONLY",
            "PROACTIVE": "LOGGED_ONLY",
            "DIRECT_SILENT": "LOGGED_ONLY",
            "LOG_ONLY": "LOGGED_ONLY",
            "LOCAL_NO_MOUTH": "IGNORED",
            "IGNORED": "IGNORED",
        }.get(decision, "LOGGED_ONLY")

        sql = """
            INSERT INTO utterance_logs (
                session_id, raw_text, reading_kana, speaker_label,
                faces_snapshot, location, snr_db, jev_decision,
                score_addressed, score_turn_complete, score_barge_in,
                score_meaningful_log, score_proactive, proactive_triggered
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        async with self._pool.acquire() as conn, conn.cursor() as cur:
            await cur.execute(
                sql,
                (
                    session_id,
                    raw_text,
                    reading_kana,
                    speaker_label,
                    json.dumps(faces_snapshot, ensure_ascii=False),
                    location,
                    snr_db,
                    db_decision,
                    is_addressed,
                    1.0,
                    None,
                    is_meaningful_log,
                    needs_proactive_action,
                    proactive_triggered,
                ),
            )
            return int(cur.lastrowid) if cur.lastrowid else None

    async def recent_utterances(
        self,
        *,
        minutes: int = 5,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        if self._pool is None:
            return []
        sql = """
            SELECT id, timestamp, session_id, speaker_label, raw_text, location, jev_decision
            FROM utterance_logs
            WHERE timestamp >= NOW() - INTERVAL %s MINUTE
            ORDER BY timestamp DESC
            LIMIT %s
        """
        async with self._pool.acquire() as conn, conn.cursor(aiomysql.DictCursor) as cur:
            await cur.execute(sql, (minutes, limit))
            rows = list(await cur.fetchall())
            rows.reverse()
            return rows

    async def search_utterances(self, query: str, *, limit: int = 15) -> list[dict[str, Any]]:
        if self._pool is None:
            return []
        sql = """
            SELECT id, timestamp, session_id, speaker_label, raw_text, location, jev_decision
            FROM utterance_logs
            WHERE MATCH(raw_text) AGAINST(%s IN NATURAL LANGUAGE MODE)
               OR MATCH(reading_kana) AGAINST(%s IN NATURAL LANGUAGE MODE)
            ORDER BY timestamp DESC
            LIMIT %s
        """
        async with self._pool.acquire() as conn, conn.cursor(aiomysql.DictCursor) as cur:
            await cur.execute(sql, (query, query, limit))
            return list(await cur.fetchall())
