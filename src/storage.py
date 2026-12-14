"""Hybrid Storage Layer (ADR-001: Local-first SQLite + JSON Backup + GitHub Cloud Sync)."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


BACKUP_TABLES = [
    "user_profile",
    "app_preferences",
    "subjects",
    "topics",
    "knowledge_sources",
    "study_sessions",
    "working_memory",
    "checkpoints",
    "episodic_memory",
    "error_records",
    "semantic_memory",
    "procedural_memory",
    "quiz_results",
    "learning_schedule",
    "review_schedule",
    "conversations",
    "messages",
]

FORBIDDEN_PREFERENCE_KEYS = ("gemini_api_key", "github_token", "api_key", "token", "password", "secret")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    """Generate a stable unique ID."""
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}_{uid}" if prefix else uid


def _compute_payload_checksum(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_github_repo(repo_input: str) -> str:
    """Normalize either 'owner/repo' or 'https://github.com/owner/repo(.git)' to 'owner/repo'."""
    raw = (repo_input or "").strip().rstrip("/")
    if not raw:
        return ""
    if raw.endswith(".git"):
        raw = raw[:-4]
    if "github.com/" in raw:
        raw = raw.split("github.com/", 1)[1]
    parts = [p for p in raw.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return raw


class HybridStorage:
    """Local-first SQLite storage with integrity-checked backups and GitHub sync."""

    def __init__(self, db_path: Path, backups_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.backups_dir = Path(backups_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    @contextmanager
    def connect(self) -> Iterable[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_profile (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    daily_minutes INTEGER NOT NULL DEFAULT 90,
                    fixed_slots_json TEXT NOT NULL DEFAULT '[]',
                    score_goal TEXT NOT NULL DEFAULT '8.5+',
                    current_level TEXT NOT NULL DEFAULT 'Nền tảng Y khoa',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subjects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    exam_theory_date TEXT DEFAULT '',
                    exam_practical_date TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS topics (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'github_md',
                    source_ref TEXT NOT NULL DEFAULT '',
                    difficulty_level INTEGER NOT NULL DEFAULT 2,
                    importance INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject_id, title),
                    FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS knowledge_sources (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    synced_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject_id, file_path),
                    FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS study_sessions (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'theory_mcq',
                    started_at TEXT NOT NULL,
                    ended_at TEXT DEFAULT '',
                    summary TEXT DEFAULT '',
                    score REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS working_memory (
                    session_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    goal TEXT NOT NULL DEFAULT '',
                    current_question TEXT NOT NULL DEFAULT '',
                    last_answer TEXT NOT NULL DEFAULT '',
                    reasoning_notes TEXT NOT NULL DEFAULT '',
                    pending_issues TEXT NOT NULL DEFAULT '',
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    user_answer TEXT NOT NULL,
                    evaluation_json TEXT NOT NULL,
                    is_correct INTEGER NOT NULL DEFAULT 0,
                    error_type TEXT NOT NULL DEFAULT '',
                    error_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS error_records (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    error_signature TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject_id, topic_id, error_signature)
                );

                CREATE TABLE IF NOT EXISTS semantic_memory (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    mastery_state TEXT NOT NULL DEFAULT 'NOT_LEARNED',
                    understanding_score REAL NOT NULL DEFAULT 0.0,
                    retrieval_score REAL NOT NULL DEFAULT 0.0,
                    explanation_score REAL NOT NULL DEFAULT 0.0,
                    application_score REAL NOT NULL DEFAULT 0.0,
                    weak_points_json TEXT NOT NULL DEFAULT '[]',
                    confusions_json TEXT NOT NULL DEFAULT '[]',
                    evidence_count INTEGER NOT NULL DEFAULT 0,
                    last_verified_at TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject_id, topic_id)
                );

                CREATE TABLE IF NOT EXISTS procedural_memory (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    pattern_key TEXT NOT NULL,
                    effective_methods_json TEXT NOT NULL DEFAULT '[]',
                    ineffective_methods_json TEXT NOT NULL DEFAULT '[]',
                    thinking_error_pattern TEXT NOT NULL DEFAULT '',
                    missed_steps_json TEXT NOT NULL DEFAULT '[]',
                    recommended_hint_level INTEGER NOT NULL DEFAULT 2,
                    observation_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    UNIQUE(subject_id, pattern_key)
                );

                CREATE TABLE IF NOT EXISTS quiz_results (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    user_answer TEXT NOT NULL,
                    score REAL NOT NULL,
                    classification TEXT NOT NULL,
                    feedback TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learning_schedule (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    scheduled_date TEXT NOT NULL,
                    session_type TEXT NOT NULL DEFAULT 'theory_mcq',
                    duration_minutes INTEGER NOT NULL DEFAULT 45,
                    goal TEXT NOT NULL DEFAULT '',
                    tasks_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority INTEGER NOT NULL DEFAULT 3,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_schedule (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    next_review_date TEXT NOT NULL,
                    interval_days INTEGER NOT NULL DEFAULT 1,
                    ease_factor REAL NOT NULL DEFAULT 2.5,
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backup_metadata (
                    id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    backup_type TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    record_counts_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    active_mode TEXT NOT NULL DEFAULT 'chat',
                    study_style TEXT NOT NULL DEFAULT 'coach_chat',
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    checkpoint_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    content TEXT NOT NULL,
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS app_preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_time
                ON messages(conversation_id, created_at ASC);
                """
            )

    def _seed_defaults(self) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM subjects WHERE id = ?", ("ngoai_khoa",)).fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO subjects (id, name, description, exam_theory_date, exam_practical_date, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "ngoai_khoa",
                        "Ngoại khoa",
                        "Môn ưu tiên V1.0 — Ôn thi Lý thuyết trắc nghiệm (ngày 24) & Thực hành lâm sàng (ngày 30)",
                        "2026-12-24",
                        "2026-12-30",
                        now,
                        now,
                    ),
                )
            prof = conn.execute("SELECT id FROM user_profile WHERE id = ?", ("default_learner",)).fetchone()
            if not prof:
                conn.execute(
                    """
                    INSERT INTO user_profile (id, name, daily_minutes, fixed_slots_json, score_goal, current_level, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "default_learner",
                        "Học viên Quân y",
                        90,
                        json.dumps(["20:00 - 21:30"], ensure_ascii=False),
                        "8.5+",
                        "Có kiến thức Y khoa nền tảng",
                        now,
                    ),
                )

    def add_subject(
        self,
        subject_id: str,
        name: str,
        description: str = "",
        exam_theory_date: str = "",
        exam_practical_date: str = "",
    ) -> Dict[str, Any]:
        """Add or update a medical subject dynamically without code changes (TEST 11)."""
        clean_id = subject_id.strip().lower().replace(" ", "_")
        if not clean_id:
            raise ValueError("subject_id không được để trống.")
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute("SELECT created_at FROM subjects WHERE id = ?", (clean_id,)).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO subjects (id, name, description, exam_theory_date, exam_practical_date, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    exam_theory_date = excluded.exam_theory_date,
                    exam_practical_date = excluded.exam_practical_date,
                    updated_at = excluded.updated_at
                """,
                (clean_id, name.strip(), description.strip(), exam_theory_date, exam_practical_date, created_at, now),
            )
            row = conn.execute("SELECT * FROM subjects WHERE id = ?", (clean_id,)).fetchone()
            return dict(row)

    def list_subjects(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM subjects ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def upsert_topic(
        self,
        subject_id: str,
        title: str,
        source_type: str = "github_md",
        source_ref: str = "",
        difficulty_level: int = 2,
        importance: int = 3,
        topic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Tên chủ đề không được để trống.")
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM topics WHERE subject_id = ? AND title = ?",
                (subject_id, clean_title),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE topics
                    SET source_type = ?, source_ref = ?, difficulty_level = ?, importance = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (source_type, source_ref, difficulty_level, importance, now, existing["id"]),
                )
                row = conn.execute("SELECT * FROM topics WHERE id = ?", (existing["id"],)).fetchone()
                return dict(row)

            tid = topic_id or new_id("top")
            conn.execute(
                """
                INSERT INTO topics (id, subject_id, title, source_type, source_ref, difficulty_level, importance, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tid, subject_id, clean_title, source_type, source_ref, difficulty_level, importance, now, now),
            )
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (tid,)).fetchone()
            return dict(row)

    def list_topics(self, subject_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if subject_id:
                rows = conn.execute(
                    "SELECT * FROM topics WHERE subject_id = ? ORDER BY importance DESC, title ASC",
                    (subject_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM topics ORDER BY subject_id ASC, importance DESC, title ASC").fetchall()
            return [dict(r) for r in rows]

    def delete_topic(self, topic_id: str, approved_by_user: bool = False) -> bool:
        """Delete a topic only when explicitly approved by the user (RULE 9 / TEST 12)."""
        if not approved_by_user:
            raise PermissionError("Không được tự ý xóa dữ liệu khi chưa có phê duyệt của người dùng (RULE 9).")
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM topics WHERE id = ?", (topic_id,))
            return cur.rowcount > 0

    def get_user_profile(self) -> Dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM user_profile WHERE id = ?", ("default_learner",)).fetchone()
            return dict(row) if row else {}

    def update_user_profile(
        self,
        name: Optional[str] = None,
        daily_minutes: Optional[int] = None,
        fixed_slots: Optional[List[str]] = None,
        score_goal: Optional[str] = None,
        current_level: Optional[str] = None,
    ) -> Dict[str, Any]:
        current = self.get_user_profile()
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE user_profile
                SET name = ?, daily_minutes = ?, fixed_slots_json = ?, score_goal = ?, current_level = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    name if name is not None else current.get("name", "Học viên Quân y"),
                    daily_minutes if daily_minutes is not None else current.get("daily_minutes", 90),
                    json.dumps(fixed_slots, ensure_ascii=False)
                    if fixed_slots is not None
                    else current.get("fixed_slots_json", "[]"),
                    score_goal if score_goal is not None else current.get("score_goal", "8.5+"),
                    current_level if current_level is not None else current.get("current_level", ""),
                    now,
                    "default_learner",
                ),
            )
        return self.get_user_profile()

    def get_preference(self, key: str, default: str = "") -> str:
        """Read a non-secret synced preference from SQLite."""
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM app_preferences WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_preference(self, key: str, value: str) -> None:
        """Persist a non-secret synced preference; strictly reject secret keys."""
        clean_key = (key or "").strip()
        if not clean_key:
            raise ValueError("Tên cấu hình không được để trống.")
        low_key = clean_key.lower()
        if any(bad in low_key for bad in FORBIDDEN_PREFERENCE_KEYS):
            raise ValueError(f"Không được lưu khóa bí mật `{clean_key}` vào bảng đồng bộ (RULE 11).")
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (clean_key, (value or "").strip(), now),
            )

    def get_all_preferences(self) -> Dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM app_preferences").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}

    def _get_max_updated_at(self, conn: sqlite3.Connection) -> str:
        max_ts = ""
        for table in BACKUP_TABLES:
            row = conn.execute(f"SELECT MAX(updated_at) AS ts FROM {table}").fetchone()
            ts = row["ts"] if row and row["ts"] else ""
            if ts > max_ts:
                max_ts = ts
        return max_ts

    def get_max_updated_at(self) -> str:
        """Return latest ISO-8601 updated_at across all synced learning & preference tables."""
        with self.connect() as conn:
            return self._get_max_updated_at(conn)

    def create_local_backup(self, tag: str = "manual") -> Dict[str, Any]:
        """Create an integrity-checked JSON backup of all learning tables (never includes .env secrets)."""
        now = utc_now_iso()
        version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        tables_data: Dict[str, List[Dict[str, Any]]] = {}
        record_counts: Dict[str, int] = {}

        with self.connect() as conn:
            for table in BACKUP_TABLES:
                rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table}").fetchall()]
                tables_data[table] = rows
                record_counts[table] = len(rows)
            max_updated_at = self._get_max_updated_at(conn)

        payload = {
            "schema_version": "1.0",
            "version": version,
            "tag": tag,
            "created_at": now,
            "max_updated_at": max_updated_at,
            "tables": tables_data,
        }
        checksum = _compute_payload_checksum(payload)
        envelope = {
            "payload": payload,
            "sha256": checksum,
        }

        filename = f"backup_{version}_{tag}.json"
        file_path = self.backups_dir / filename
        file_path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")

        meta_id = new_id("bkp")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO backup_metadata (id, version, backup_type, file_path, sha256, record_counts_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta_id,
                    version,
                    "local",
                    str(file_path),
                    checksum,
                    json.dumps(record_counts, ensure_ascii=False),
                    "verified",
                    now,
                ),
            )

        return {
            "id": meta_id,
            "version": version,
            "file_path": str(file_path),
            "sha256": checksum,
            "record_counts": record_counts,
            "max_updated_at": max_updated_at,
            "created_at": now,
        }

    def restore_local_backup(
        self,
        backup_file: Path,
        allow_overwrite_newer: bool = False,
    ) -> Dict[str, Any]:
        """Restore database from a verified JSON backup without duplicating records or silently overwriting newer data."""
        backup_path = Path(backup_file)
        if not backup_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file backup: {backup_path}")

        envelope = json.loads(backup_path.read_text(encoding="utf-8"))
        payload = envelope.get("payload")
        expected_sha = envelope.get("sha256")
        if not payload or not expected_sha:
            raise ValueError("File backup không đúng định dạng.")

        actual_sha = _compute_payload_checksum(payload)
        if actual_sha != expected_sha:
            raise ValueError("Kiểm tra toàn vẹn SHA-256 thất bại: file backup có thể đã bị hỏng hoặc chỉnh sửa.")

        backup_max_ts = payload.get("max_updated_at", "")
        with self.connect() as conn:
            current_max_ts = self._get_max_updated_at(conn)

        if current_max_ts and backup_max_ts and current_max_ts > backup_max_ts and not allow_overwrite_newer:
            return {
                "status": "conflict",
                "message": "Phát hiện xung đột: dữ liệu hiện tại mới hơn bản backup. Cần xác nhận rõ ràng trước khi ghi đè.",
                "current_max_updated_at": current_max_ts,
                "backup_max_updated_at": backup_max_ts,
            }

        # Safety backup before restore
        safety = self.create_local_backup(tag="pre_restore")
        tables_data: Dict[str, List[Dict[str, Any]]] = payload.get("tables", {})
        restored_counts: Dict[str, int] = {}

        with self.connect() as conn:
            conn.execute("PRAGMA foreign_keys = OFF;")
            try:
                for table in BACKUP_TABLES:
                    if table not in tables_data:
                        continue
                    rows = tables_data.get(table, [])
                    conn.execute(f"DELETE FROM {table}")
                    if rows:
                        cols = list(rows[0].keys())
                        placeholders = ", ".join(["?"] * len(cols))
                        col_sql = ", ".join(cols)
                        sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
                        values = [tuple(r.get(c) for c in cols) for r in rows]
                        conn.executemany(sql, values)
                    restored_counts[table] = len(rows)
            finally:
                conn.execute("PRAGMA foreign_keys = ON;")

        return {
            "status": "restored",
            "version": payload.get("version"),
            "safety_backup": safety["file_path"],
            "restored_counts": restored_counts,
        }

    def list_backups(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM backup_metadata ORDER BY created_at DESC LIMIT 30").fetchall()
            return [dict(r) for r in rows]

    def push_backup_to_github(
        self,
        backup_file: Path,
        repo: str,
        token: str,
        branch: str = "main",
        remote_dir: str = "backups",
        remote_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Push an encrypted-safe local JSON backup to a private GitHub repo via REST API."""
        clean_repo = parse_github_repo(repo)
        if not clean_repo or not token:
            return {
                "status": "skipped",
                "message": "Chưa cấu hình GitHub Repo hoặc GitHub Token. Dữ liệu vẫn được lưu an toàn ở Local.",
            }

        bkp_path = Path(backup_file)
        if not bkp_path.exists():
            return {"status": "error", "message": f"Không tìm thấy file backup: {bkp_path}"}

        target_name = remote_filename or bkp_path.name
        remote_rel = f"{remote_dir.strip('/')}/{target_name}" if remote_dir.strip("/") else target_name
        url = f"https://api.github.com/repos/{clean_repo}/contents/{remote_rel}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        content_b64 = base64.b64encode(bkp_path.read_bytes()).decode("ascii")

        try:
            existing_sha = None
            get_resp = requests.get(url, headers=headers, params={"ref": branch}, timeout=12)
            if get_resp.status_code == 200:
                existing_sha = get_resp.json().get("sha")

            body: Dict[str, Any] = {
                "message": f"Backup AI Medical Tutor {bkp_path.name}",
                "content": content_b64,
                "branch": branch,
            }
            if existing_sha:
                body["sha"] = existing_sha

            put_resp = requests.put(url, headers=headers, json=body, timeout=15)
            if put_resp.status_code in (200, 201):
                now = utc_now_iso()
                with self.connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO backup_metadata (id, version, backup_type, file_path, sha256, record_counts_json, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_id("bkp"),
                            bkp_path.stem,
                            "github",
                            f"{clean_repo}/{remote_rel}",
                            hashlib.sha256(bkp_path.read_bytes()).hexdigest(),
                            "{}",
                            "synced",
                            now,
                        ),
                    )
                return {
                    "status": "synced",
                    "remote_path": f"{clean_repo}/{remote_rel}",
                    "message": "Đã đồng bộ backup lên GitHub thành công.",
                }
            return {
                "status": "error",
                "http_status": put_resp.status_code,
                "message": f"GitHub API trả về lỗi {put_resp.status_code}: {put_resp.text[:200]}",
            }
        except requests.RequestException as exc:
            return {
                "status": "offline",
                "message": f"Mất kết nối Cloud/GitHub ({exc.__class__.__name__}). Dữ liệu chính ở Local vẫn an toàn nguyên vẹn.",
            }

    def pull_latest_backup_from_github(
        self,
        repo: str,
        token: str,
        branch: str = "main",
        remote_dir: str = "backups",
    ) -> Dict[str, Any]:
        """Fetch and restore the newest JSON backup from a private GitHub repo (for mobile/cloud sync)."""
        clean_repo = parse_github_repo(repo)
        if not clean_repo or not token:
            return {"status": "skipped", "message": "Chưa cấu hình GitHub Repo hoặc Token."}

        rel_dir = remote_dir.strip("/")
        list_url = f"https://api.github.com/repos/{clean_repo}/contents/{rel_dir}" if rel_dir else f"https://api.github.com/repos/{clean_repo}/contents"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            resp = requests.get(list_url, headers=headers, params={"ref": branch}, timeout=12)
            if resp.status_code == 404:
                return {"status": "empty", "message": "Chưa có thư mục sao lưu trên GitHub."}
            if resp.status_code != 200:
                return {"status": "error", "message": f"GitHub API lỗi {resp.status_code}"}

            items = resp.json()
            if not isinstance(items, list):
                return {"status": "empty", "message": "Không có file sao lưu nào trên GitHub."}

            json_files = [it for it in items if it.get("type") == "file" and it.get("name", "").endswith(".json")]
            if not json_files:
                return {"status": "empty", "message": "Chưa có file backup JSON trên GitHub."}

            latest = sorted(json_files, key=lambda x: x["name"])[-1]
            raw_resp = requests.get(
                latest["url"],
                headers={**headers, "Accept": "application/vnd.github.raw+json"},
                timeout=15,
            )
            if raw_resp.status_code != 200:
                return {"status": "error", "message": f"Không tải được file backup ({raw_resp.status_code})."}

            target = self.backups_dir / latest["name"]
            target.write_bytes(raw_resp.content)
            restore_res = self.restore_local_backup(target, allow_overwrite_newer=self.is_pristine_seed())
            return {
                "status": restore_res.get("status", "restored"),
                "file": latest["name"],
                "message": f"Đã đồng bộ dữ liệu từ GitHub ({latest['name']}).",
            }
        except requests.RequestException as exc:
            return {
                "status": "offline",
                "message": f"Không kết nối được GitHub ({exc.__class__.__name__}). Tiếp tục dùng dữ liệu trên máy.",
            }

    def sync_with_github(
        self,
        repo: str,
        token: str,
        branch: str = "main",
        remote_dir: str = "backups",
        direction: str = "auto",
    ) -> Dict[str, Any]:
        """Two-way conflict-safe sync via canonical latest_sync.json on GitHub Private Repo."""
        clean_repo = parse_github_repo(repo)
        if not clean_repo or not token:
            return {"status": "skipped", "message": "Chưa cấu hình GitHub Repo hoặc Token."}

        if direction == "push":
            bkp = self.create_local_backup(tag="sync")
            res = self.push_backup_to_github(
                backup_file=Path(bkp["file_path"]),
                repo=clean_repo,
                token=token,
                branch=branch,
                remote_dir=remote_dir,
                remote_filename="latest_sync.json",
            )
            if res.get("status") == "synced":
                return {
                    "status": "pushed",
                    "local_max_updated_at": bkp.get("max_updated_at", ""),
                    "message": "Đã đẩy dữ liệu mới nhất lên GitHub.",
                }
            return res

        rel_dir = remote_dir.strip("/")
        sync_rel = f"{rel_dir}/latest_sync.json" if rel_dir else "latest_sync.json"
        sync_url = f"https://api.github.com/repos/{clean_repo}/contents/{sync_rel}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.raw+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

        try:
            raw_bytes: Optional[bytes] = None
            resp = requests.get(sync_url, headers=headers, params={"ref": branch}, timeout=12)
            if resp.status_code == 200:
                raw_bytes = resp.content
            elif resp.status_code == 404:
                # Backward-compatible migration: check legacy timestamped backup_*.json files
                list_url = f"https://api.github.com/repos/{clean_repo}/contents/{rel_dir}" if rel_dir else f"https://api.github.com/repos/{clean_repo}/contents"
                list_resp = requests.get(
                    list_url,
                    headers={**headers, "Accept": "application/vnd.github+json"},
                    params={"ref": branch},
                    timeout=12,
                )
                if list_resp.status_code == 200 and isinstance(list_resp.json(), list):
                    json_files = [
                        it for it in list_resp.json()
                        if it.get("type") == "file" and it.get("name", "").endswith(".json")
                    ]
                    if json_files:
                        newest = sorted(json_files, key=lambda x: x["name"])[-1]
                        dl_resp = requests.get(newest["url"], headers=headers, timeout=15)
                        if dl_resp.status_code == 200:
                            raw_bytes = dl_resp.content

                if raw_bytes is None:
                    if direction == "auto" and not self.is_pristine_seed():
                        bkp = self.create_local_backup(tag="init_sync")
                        push_res = self.push_backup_to_github(
                            backup_file=Path(bkp["file_path"]),
                            repo=clean_repo,
                            token=token,
                            branch=branch,
                            remote_dir=remote_dir,
                            remote_filename="latest_sync.json",
                        )
                        if push_res.get("status") == "synced":
                            return {
                                "status": "pushed",
                                "local_max_updated_at": bkp.get("max_updated_at", ""),
                                "message": "Đã khởi tạo bản đồng bộ đầu tiên lên GitHub.",
                            }
                        return push_res
                    return {"status": "empty", "message": "Chưa có dữ liệu đồng bộ trên GitHub."}
            else:
                return {"status": "error", "message": f"GitHub API lỗi {resp.status_code}"}

            try:
                envelope = json.loads(raw_bytes.decode("utf-8"))
                payload = envelope.get("payload") or {}
                expected_sha = envelope.get("sha256") or ""
                if not payload or _compute_payload_checksum(payload) != expected_sha:
                    return {"status": "error", "message": "Dữ liệu đồng bộ trên GitHub không hợp lệ hoặc hỏng checksum."}
            except Exception as exc:
                return {"status": "error", "message": f"Không đọc được file đồng bộ trên GitHub ({exc})."}

            remote_max_ts = str(payload.get("max_updated_at") or "")
            local_max_ts = self.get_max_updated_at()
            pristine = self.is_pristine_seed()

            if pristine or (remote_max_ts and (not local_max_ts or remote_max_ts > local_max_ts)):
                target = self.backups_dir / "latest_sync.json"
                target.write_bytes(raw_bytes)
                restore_res = self.restore_local_backup(target, allow_overwrite_newer=pristine)
                if restore_res.get("status") == "restored":
                    return {
                        "status": "pulled",
                        "remote_max_updated_at": remote_max_ts,
                        "message": "Đã tự động tải tiến độ & cài đặt mới nhất từ GitHub.",
                    }
                return restore_res

            if direction == "auto" and local_max_ts and (not remote_max_ts or local_max_ts > remote_max_ts):
                bkp = self.create_local_backup(tag="auto_push")
                push_res = self.push_backup_to_github(
                    backup_file=Path(bkp["file_path"]),
                    repo=clean_repo,
                    token=token,
                    branch=branch,
                    remote_dir=remote_dir,
                    remote_filename="latest_sync.json",
                )
                if push_res.get("status") == "synced":
                    return {
                        "status": "pushed",
                        "local_max_updated_at": local_max_ts,
                        "message": "Đã tự động đẩy tiến độ mới nhất lên GitHub.",
                    }
                return push_res

            return {"status": "up_to_date", "message": "Dữ liệu trên máy và GitHub đã đồng bộ."}
        except requests.RequestException as exc:
            return {
                "status": "offline",
                "message": f"Không có mạng / chưa nối được GitHub ({exc.__class__.__name__}). Dữ liệu vẫn lưu an toàn trên máy.",
            }

    def is_pristine_seed(self) -> bool:
        """Return True if database only contains initial seed rows and no user study/topic data."""
        user_tables = (
            "app_preferences",
            "topics",
            "study_sessions",
            "episodic_memory",
            "semantic_memory",
            "learning_schedule",
            "quiz_results",
            "conversations",
            "messages",
        )
        with self.connect() as conn:
            for tbl in user_tables:
                cnt = conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()["c"]
                if cnt > 0:
                    return False
        return True
