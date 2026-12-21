"""Thread-safe SQLite store for chat conversation history and IR query telemetry."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any
import uuid


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _utcnow()).isoformat()


def auto_title_from_query(query: str, max_len: int = 56) -> str:
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return "New conversation"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rsplit(" ", 1)[0] + "…"


class APIStore:
    """SQLite persistence layer for conversations and IR query analytics."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chat_conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                method TEXT NOT NULL DEFAULT 'hybrid',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                retrieved_products_json TEXT,
                method TEXT,
                grounded INTEGER,
                verification_status TEXT,
                verification_warnings_json TEXT,
                scope_reason TEXT,
                used_fallback INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ir_query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                method TEXT NOT NULL,
                result_count INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON chat_conversations (updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                ON chat_messages (conversation_id, created_at ASC);
            CREATE INDEX IF NOT EXISTS idx_ir_logs_created
                ON ir_query_logs (created_at DESC);
            """
        )

        # Migrate pre-existing auth-enabled local SQLite DB cleanly without losing history
        conv_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(chat_conversations)").fetchall()
        }
        if "user_id" in conv_cols:
            self._conn.execute("PRAGMA foreign_keys = OFF;")
            self._conn.executescript(
                """
                CREATE TABLE chat_conversations_new (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    method TEXT NOT NULL DEFAULT 'hybrid',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO chat_conversations_new (id, title, method, created_at, updated_at)
                SELECT id, title, method, created_at, updated_at FROM chat_conversations;
                DROP TABLE chat_conversations;
                ALTER TABLE chat_conversations_new RENAME TO chat_conversations;
                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON chat_conversations (updated_at DESC);
                DROP TABLE IF EXISTS refresh_tokens;
                DROP TABLE IF EXISTS users;
                """
            )
            self._conn.execute("PRAGMA foreign_keys = ON;")

        existing_msg_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(chat_messages)").fetchall()
        }
        for col, col_type in (
            ("verification_status", "TEXT"),
            ("verification_warnings_json", "TEXT"),
            ("scope_reason", "TEXT"),
        ):
            if col not in existing_msg_cols:
                self._conn.execute(f"ALTER TABLE chat_messages ADD COLUMN {col} {col_type}")

        self._conn.commit()

    # ---------- conversations ----------

    def create_conversation(
        self,
        title: str | None = None,
        method: str = "hybrid",
    ) -> dict[str, Any]:
        conv_id = str(uuid.uuid4())
        now = _iso()
        clean_title = (title or "").strip() or "New conversation"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_conversations (id, title, method, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, clean_title, method, now, now),
            )
            self._conn.commit()
        return {
            "id": conv_id,
            "title": clean_title,
            "method": method,
            "message_count": 0,
            "last_message_preview": None,
            "created_at": now,
            "updated_at": now,
        }

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.title, c.method, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count,
                       (
                           SELECT content FROM chat_messages lm
                           WHERE lm.conversation_id = c.id
                           ORDER BY lm.created_at DESC, lm.rowid DESC
                           LIMIT 1
                       ) AS last_message
                FROM chat_conversations c
                LEFT JOIN chat_messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            preview = row["last_message"]
            if preview and len(preview) > 90:
                preview = preview[:89].rsplit(" ", 1)[0] + "…"
            items.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "method": row["method"],
                    "message_count": int(row["message_count"]),
                    "last_message_preview": preview,
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return items

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._conn.execute(
                """
                SELECT id, title, method, created_at, updated_at
                FROM chat_conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if conv is None:
                return None
            msg_rows = self._conn.execute(
                """
                SELECT id, role, content, retrieved_products_json, method,
                       grounded, verification_status, verification_warnings_json,
                       scope_reason, used_fallback, latency_ms, created_at
                FROM chat_messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in msg_rows:
            products = None
            if row["retrieved_products_json"]:
                try:
                    products = json.loads(row["retrieved_products_json"])
                except ValueError:
                    products = []
            warnings: list[str] = []
            if row["verification_warnings_json"]:
                try:
                    warnings = json.loads(row["verification_warnings_json"])
                except ValueError:
                    warnings = []
            messages.append(
                {
                    "id": row["id"],
                    "role": row["role"],
                    "content": row["content"],
                    "retrieved_products": products,
                    "method": row["method"],
                    "grounded": bool(row["grounded"]) if row["grounded"] is not None else None,
                    "verification_status": row["verification_status"],
                    "verification_warnings": warnings,
                    "scope_reason": row["scope_reason"],
                    "used_fallback": bool(row["used_fallback"]),
                    "latency_ms": row["latency_ms"],
                    "created_at": row["created_at"],
                }
            )
        return {
            "id": conv["id"],
            "title": conv["title"],
            "method": conv["method"],
            "message_count": len(messages),
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
            "messages": messages,
        }

    def conversation_exists(self, conversation_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM chat_conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return row is not None

    def update_conversation_title(
        self,
        conversation_id: str,
        title: str,
    ) -> dict[str, Any] | None:
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("Conversation title cannot be empty.")
        now = _iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE chat_conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title[:120], now, conversation_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        conv = self.get_conversation(conversation_id)
        if conv is None:
            return None
        last_msg = conv["messages"][-1]["content"] if conv["messages"] else None
        return {
            "id": conv["id"],
            "title": conv["title"],
            "method": conv["method"],
            "message_count": conv["message_count"],
            "last_message_preview": (last_msg[:89] + "…") if last_msg and len(last_msg) > 90 else last_msg,
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM chat_conversations WHERE id = ?",
                (conversation_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        retrieved_products: list[dict[str, Any]] | None = None,
        method: str | None = None,
        grounded: bool | None = None,
        verification_status: str | None = None,
        verification_warnings: list[str] | None = None,
        scope_reason: str | None = None,
        used_fallback: bool = False,
        latency_ms: float | None = None,
        update_title_if_default: str | None = None,
    ) -> str:
        msg_id = str(uuid.uuid4())
        now = _iso()
        products_json = json.dumps(retrieved_products, ensure_ascii=False) if retrieved_products is not None else None
        warnings_json = (
            json.dumps(verification_warnings, ensure_ascii=False)
            if verification_warnings
            else None
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_messages (
                    id, conversation_id, role, content, retrieved_products_json,
                    method, grounded, verification_status, verification_warnings_json,
                    scope_reason, used_fallback, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    products_json,
                    method,
                    None if grounded is None else int(bool(grounded)),
                    verification_status,
                    warnings_json,
                    scope_reason,
                    int(bool(used_fallback)),
                    latency_ms,
                    now,
                ),
            )
            if update_title_if_default:
                self._conn.execute(
                    """
                    UPDATE chat_conversations
                    SET title = CASE WHEN title = 'New conversation' THEN ? ELSE title END,
                        method = COALESCE(?, method),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (update_title_if_default, method, now, conversation_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE chat_conversations
                    SET method = COALESCE(?, method), updated_at = ?
                    WHERE id = ?
                    """,
                    (method, now, conversation_id),
                )
            self._conn.commit()
        return msg_id

    # ---------- IR query telemetry ----------

    def log_ir_query(
        self,
        *,
        query: str,
        endpoint: str,
        method: str,
        result_count: int,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ir_query_logs (query, endpoint, method, result_count, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (query, endpoint, method, int(result_count), float(latency_ms), _iso()),
            )
            self._conn.commit()

    def summarize_ir_logs(self, recent_limit: int = 12) -> dict[str, Any]:
        cutoff_24h = _iso(_utcnow() - timedelta(hours=24))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT query, endpoint, method, result_count, latency_ms, created_at
                FROM ir_query_logs
                ORDER BY id DESC
                """
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_queries": 0,
                "queries_last_24h": 0,
                "avg_latency_ms": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "avg_results": 0.0,
                "zero_result_rate": 0.0,
                "method_distribution": {},
                "endpoint_distribution": {},
                "recent_queries": [],
            }

        latencies = sorted(float(r["latency_ms"]) for r in rows)
        queries_24h = sum(1 for r in rows if r["created_at"] >= cutoff_24h)
        zero_results = sum(1 for r in rows if int(r["result_count"]) == 0)
        avg_results = sum(int(r["result_count"]) for r in rows) / total

        method_dist: dict[str, int] = {}
        endpoint_dist: dict[str, int] = {}
        for r in rows:
            method_dist[r["method"]] = method_dist.get(r["method"], 0) + 1
            endpoint_dist[r["endpoint"]] = endpoint_dist.get(r["endpoint"], 0) + 1

        def _percentile(sorted_vals: list[float], pct: float) -> float:
            if not sorted_vals:
                return 0.0
            idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
            return round(sorted_vals[idx], 2)

        recent = [
            {
                "query": r["query"],
                "endpoint": r["endpoint"],
                "method": r["method"],
                "result_count": int(r["result_count"]),
                "latency_ms": round(float(r["latency_ms"]), 2),
                "created_at": r["created_at"],
            }
            for r in rows[:recent_limit]
        ]

        return {
            "total_queries": total,
            "queries_last_24h": queries_24h,
            "avg_latency_ms": round(sum(latencies) / total, 2),
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "avg_results": round(avg_results, 2),
            "zero_result_rate": round(zero_results / total, 4),
            "method_distribution": dict(sorted(method_dist.items(), key=lambda kv: (-kv[1], kv[0]))),
            "endpoint_distribution": dict(sorted(endpoint_dist.items(), key=lambda kv: (-kv[1], kv[0]))),
            "recent_queries": recent,
        }
