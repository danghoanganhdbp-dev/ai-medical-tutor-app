"""Persistent Conversation & Message Store for Study Room V2.0."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from src.storage import HybridStorage, new_id, utc_now_iso


class ConversationStore:
    """Manages persistent multi-turn conversations, auto-saved messages, checkpoints, and history search."""

    def __init__(self, storage: HybridStorage) -> None:
        self.storage = storage

    def create_conversation(
        self,
        subject_id: str,
        topic_id: str = "",
        title: str = "Cuộc trò chuyện mới",
        active_mode: str = "chat",
        study_style: str = "coach_chat",
    ) -> Dict[str, Any]:
        cid = new_id("conv")
        now = utc_now_iso()
        clean_title = (title or "Cuộc trò chuyện mới").strip()[:120]
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, subject_id, topic_id, title, active_mode, study_style,
                    is_pinned, is_archived, checkpoint_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, '{}', ?, ?)
                """,
                (cid, subject_id, topic_id, clean_title, active_mode, study_style, now, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
            return self._hydrate_conv(dict(row))

    @staticmethod
    def _hydrate_conv(row: Dict[str, Any]) -> Dict[str, Any]:
        row["is_pinned"] = bool(row.get("is_pinned"))
        row["is_archived"] = bool(row.get("is_archived"))
        try:
            row["checkpoint"] = json.loads(row.get("checkpoint_json") or "{}")
        except json.JSONDecodeError:
            row["checkpoint"] = {}
        return row

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self.storage.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            return self._hydrate_conv(dict(row)) if row else None

    def get_latest_active_conversation(self, subject_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the most recently updated non-archived conversation (for Continue Learning)."""
        with self.storage.connect() as conn:
            if subject_id:
                row = conn.execute(
                    """
                    SELECT * FROM conversations
                    WHERE subject_id = ? AND is_archived = 0
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (subject_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM conversations
                    WHERE is_archived = 0
                    ORDER BY updated_at DESC LIMIT 1
                    """
                ).fetchone()
            return self._hydrate_conv(dict(row)) if row else None

    def list_conversations(
        self,
        subject_id: Optional[str] = None,
        search_query: str = "",
        include_archived: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        q = (search_query or "").strip().lower()
        with self.storage.connect() as conn:
            sql = """
                SELECT DISTINCT c.*
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE 1=1
            """
            params: List[Any] = []
            if subject_id:
                sql += " AND c.subject_id = ?"
                params.append(subject_id)
            if not include_archived:
                sql += " AND c.is_archived = 0"
            if q:
                like = f"%{q}%"
                sql += " AND (LOWER(c.title) LIKE ? OR LOWER(c.topic_id) LIKE ? OR LOWER(COALESCE(m.content, '')) LIKE ?)"
                params.extend([like, like, like])
            sql += " ORDER BY c.is_pinned DESC, c.updated_at DESC LIMIT ?"
            params.append(int(limit))
            rows = conn.execute(sql, params).fetchall()
            return [self._hydrate_conv(dict(r)) for r in rows]

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        mode: str = "chat",
        attachments: Optional[List[Dict[str, Any]]] = None,
        citations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Auto-save a single user or assistant message and update conversation timestamp."""
        now = utc_now_iso()
        mid = new_id("msg")
        att_json = json.dumps(attachments or [], ensure_ascii=False)
        cit_json = json.dumps(citations or [], ensure_ascii=False)

        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, mode, content, attachments_json, citations_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, conversation_id, role, mode, content, att_json, cit_json, now, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
            return self._hydrate_msg(dict(row))

    @staticmethod
    def _hydrate_msg(row: Dict[str, Any]) -> Dict[str, Any]:
        try:
            row["attachments"] = json.loads(row.get("attachments_json") or "[]")
        except json.JSONDecodeError:
            row["attachments"] = []
        try:
            row["citations"] = json.loads(row.get("citations_json") or "[]")
        except json.JSONDecodeError:
            row["citations"] = []
        return row

    def list_messages(self, conversation_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (conversation_id, int(limit)),
            ).fetchall()
            return [self._hydrate_msg(dict(r)) for r in reversed(rows)]

    def update_last_user_message(self, conversation_id: str, new_content: str) -> Optional[Dict[str, Any]]:
        """Support Edit Message: update the latest user message content cleanly."""
        now = utc_now_iso()
        with self.storage.connect() as conn:
            row = conn.execute(
                "SELECT id FROM messages WHERE conversation_id = ? AND role = 'user' ORDER BY created_at DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE messages SET content = ?, updated_at = ? WHERE id = ?",
                (new_content, now, row["id"]),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            updated = conn.execute("SELECT * FROM messages WHERE id = ?", (row["id"],)).fetchone()
            return self._hydrate_msg(dict(updated))

    def rename_conversation(self, conversation_id: str, new_title: str) -> None:
        clean = new_title.strip()[:120]
        if not clean:
            return
        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean, utc_now_iso(), conversation_id),
            )

    def toggle_pin(self, conversation_id: str) -> bool:
        conv = self.get_conversation(conversation_id)
        if not conv:
            return False
        new_val = 0 if conv["is_pinned"] else 1
        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE conversations SET is_pinned = ?, updated_at = ? WHERE id = ?",
                (new_val, utc_now_iso(), conversation_id),
            )
        return bool(new_val)

    def toggle_archive(self, conversation_id: str) -> bool:
        conv = self.get_conversation(conversation_id)
        if not conv:
            return False
        new_val = 0 if conv["is_archived"] else 1
        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE conversations SET is_archived = ?, updated_at = ? WHERE id = ?",
                (new_val, utc_now_iso(), conversation_id),
            )
        return bool(new_val)

    def delete_conversation(self, conversation_id: str, approved_by_user: bool = False) -> bool:
        """Delete conversation only when explicitly confirmed by user (RULE 9)."""
        if not approved_by_user:
            raise PermissionError("Cần xác nhận của người dùng trước khi xóa hội thoại.")
        with self.storage.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    def update_mode_and_topic(
        self,
        conversation_id: str,
        active_mode: Optional[str] = None,
        study_style: Optional[str] = None,
        topic_id: Optional[str] = None,
    ) -> None:
        conv = self.get_conversation(conversation_id)
        if not conv:
            return
        with self.storage.connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET active_mode = ?, study_style = ?, topic_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    active_mode if active_mode is not None else conv["active_mode"],
                    study_style if study_style is not None else conv["study_style"],
                    topic_id if topic_id is not None else conv["topic_id"],
                    utc_now_iso(),
                    conversation_id,
                ),
            )

    def save_study_checkpoint(self, conversation_id: str, checkpoint: Dict[str, Any]) -> None:
        """Persist rich study checkpoint for Continue Learning."""
        now = utc_now_iso()
        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE conversations SET checkpoint_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(checkpoint, ensure_ascii=False), now, conversation_id),
            )
