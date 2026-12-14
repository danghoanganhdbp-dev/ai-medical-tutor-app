"""Four-Layer Memory Engine & Memory Orchestrator (Working, Episodic, Semantic, Procedural)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.storage import HybridStorage, new_id, utc_now_iso


MASTERY_STATES = (
    "NOT_LEARNED",
    "INTRODUCED",
    "UNDERSTOOD",
    "RETRIEVABLE",
    "APPLICABLE",
    "MASTERED",
)


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


class MemoryOrchestrator:
    """Coordinates Working, Episodic, Semantic, and Procedural memory layers."""

    def __init__(self, storage: HybridStorage) -> None:
        self.storage = storage

    # ------------------------------------------------------------------
    # LAYER 1: WORKING MEMORY & CHECKPOINTS
    # ------------------------------------------------------------------
    def save_working_memory(
        self,
        session_id: str,
        subject_id: str,
        topic_id: str,
        goal: str = "",
        current_question: str = "",
        last_answer: str = "",
        reasoning_notes: str = "",
        pending_issues: str = "",
        progress_pct: float = 0.0,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO working_memory (
                    session_id, subject_id, topic_id, goal, current_question,
                    last_answer, reasoning_notes, pending_issues, progress_pct, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    subject_id = excluded.subject_id,
                    topic_id = excluded.topic_id,
                    goal = excluded.goal,
                    current_question = excluded.current_question,
                    last_answer = excluded.last_answer,
                    reasoning_notes = excluded.reasoning_notes,
                    pending_issues = excluded.pending_issues,
                    progress_pct = excluded.progress_pct,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    subject_id,
                    topic_id,
                    goal,
                    current_question,
                    last_answer,
                    reasoning_notes,
                    pending_issues,
                    float(progress_pct),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM working_memory WHERE session_id = ?", (session_id,)).fetchone()
            return dict(row)

    def get_working_memory(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.storage.connect() as conn:
            row = conn.execute("SELECT * FROM working_memory WHERE session_id = ?", (session_id,)).fetchone()
            return dict(row) if row else None

    def save_checkpoint(
        self,
        subject_id: str,
        topic_id: str,
        session_id: str,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        chk_id = new_id("chk")
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (id, subject_id, topic_id, session_id, state_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (chk_id, subject_id, topic_id, session_id, json.dumps(state, ensure_ascii=False), now, now),
            )
        return {"id": chk_id, "subject_id": subject_id, "topic_id": topic_id, "session_id": session_id, "state": state, "created_at": now}

    def get_latest_checkpoint(self, subject_id: str, topic_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.storage.connect() as conn:
            if topic_id:
                row = conn.execute(
                    "SELECT * FROM checkpoints WHERE subject_id = ? AND topic_id = ? ORDER BY created_at DESC LIMIT 1",
                    (subject_id, topic_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM checkpoints WHERE subject_id = ? ORDER BY created_at DESC LIMIT 1",
                    (subject_id,),
                ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["state"] = json.loads(data.get("state_json") or "{}")
        return data

    # ------------------------------------------------------------------
    # LAYER 2: EPISODIC MEMORY & ERROR TRACKING
    # ------------------------------------------------------------------
    def start_session(self, subject_id: str, topic_id: str, mode: str = "theory_mcq") -> str:
        sid = new_id("ses")
        now = utc_now_iso()
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO study_sessions (id, subject_id, topic_id, mode, started_at, ended_at, summary, score, updated_at)
                VALUES (?, ?, ?, ?, ?, '', '', 0.0, ?)
                """,
                (sid, subject_id, topic_id, mode, now, now),
            )
        return sid

    def end_session(self, session_id: str, summary: str, score: float) -> None:
        now = utc_now_iso()
        with self.storage.connect() as conn:
            conn.execute(
                """
                UPDATE study_sessions
                SET ended_at = ?, summary = ?, score = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, summary, float(score), now, session_id),
            )

    def list_sessions(self, subject_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            if subject_id:
                rows = conn.execute(
                    "SELECT * FROM study_sessions WHERE subject_id = ? ORDER BY started_at DESC LIMIT ?",
                    (subject_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM study_sessions ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def record_episode(
        self,
        session_id: str,
        subject_id: str,
        topic_id: str,
        question: str,
        user_answer: str,
        evaluation: Dict[str, Any],
        is_correct: bool,
        error_type: str = "",
        error_reason: str = "",
        error_signature: str = "",
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        epi_id = new_id("epi")
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_memory (
                    id, session_id, subject_id, topic_id, question, user_answer,
                    evaluation_json, is_correct, error_type, error_reason, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    epi_id,
                    session_id,
                    subject_id,
                    topic_id,
                    question,
                    user_answer,
                    json.dumps(evaluation, ensure_ascii=False),
                    1 if is_correct else 0,
                    error_type,
                    error_reason,
                    now,
                    now,
                ),
            )

            if not is_correct:
                sig = (error_signature or error_type or "general_gap").strip().lower()[:120]
                existing = conn.execute(
                    "SELECT * FROM error_records WHERE subject_id = ? AND topic_id = ? AND error_signature = ?",
                    (subject_id, topic_id, sig),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE error_records
                        SET occurrence_count = occurrence_count + 1,
                            description = ?,
                            last_seen_at = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (error_reason or existing["description"], now, now, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO error_records (
                            id, subject_id, topic_id, error_signature, error_type,
                            description, occurrence_count, first_seen_at, last_seen_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                        """,
                        (
                            new_id("err"),
                            subject_id,
                            topic_id,
                            sig,
                            error_type or "Chưa chính xác",
                            error_reason or "Cần củng cố lại kiến thức",
                            now,
                            now,
                            now,
                        ),
                    )
        return {"id": epi_id, "is_correct": is_correct, "error_signature": error_signature}

    def get_repeated_errors(
        self,
        subject_id: str,
        topic_id: Optional[str] = None,
        min_count: int = 2,
    ) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            if topic_id:
                rows = conn.execute(
                    """
                    SELECT * FROM error_records
                    WHERE subject_id = ? AND topic_id = ? AND occurrence_count >= ?
                    ORDER BY occurrence_count DESC, last_seen_at DESC
                    """,
                    (subject_id, topic_id, min_count),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM error_records
                    WHERE subject_id = ? AND occurrence_count >= ?
                    ORDER BY occurrence_count DESC, last_seen_at DESC
                    """,
                    (subject_id, min_count),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_all_errors(self, subject_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            if subject_id:
                rows = conn.execute(
                    "SELECT * FROM error_records WHERE subject_id = ? ORDER BY occurrence_count DESC, last_seen_at DESC",
                    (subject_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM error_records ORDER BY occurrence_count DESC, last_seen_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_episodes(
        self,
        subject_id: str,
        topic_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            if topic_id:
                rows = conn.execute(
                    "SELECT * FROM episodic_memory WHERE subject_id = ? AND topic_id = ? ORDER BY created_at DESC LIMIT ?",
                    (subject_id, topic_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodic_memory WHERE subject_id = ? ORDER BY created_at DESC LIMIT ?",
                    (subject_id, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # LAYER 3: SEMANTIC MEMORY (NO FALSE MASTERY)
    # ------------------------------------------------------------------
    def get_semantic_state(self, subject_id: str, topic_id: str) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.storage.connect() as conn:
            row = conn.execute(
                "SELECT * FROM semantic_memory WHERE subject_id = ? AND topic_id = ?",
                (subject_id, topic_id),
            ).fetchone()
            if row:
                data = dict(row)
                data["weak_points"] = json.loads(data.get("weak_points_json") or "[]")
                data["confusions"] = json.loads(data.get("confusions_json") or "[]")
                return data

            sem_id = new_id("sem")
            conn.execute(
                """
                INSERT INTO semantic_memory (
                    id, subject_id, topic_id, mastery_state, understanding_score,
                    retrieval_score, explanation_score, application_score,
                    weak_points_json, confusions_json, evidence_count, last_verified_at, updated_at
                )
                VALUES (?, ?, ?, 'NOT_LEARNED', 0, 0, 0, 0, '[]', '[]', 0, '', ?)
                """,
                (sem_id, subject_id, topic_id, now),
            )
            row = conn.execute("SELECT * FROM semantic_memory WHERE id = ?", (sem_id,)).fetchone()
            data = dict(row)
            data["weak_points"] = []
            data["confusions"] = []
            return data

    def record_reading(self, subject_id: str, topic_id: str) -> Dict[str, Any]:
        """Mark a topic as read/viewed: NEVER promotes beyond INTRODUCED (RULE 5 / TEST 2)."""
        current = self.get_semantic_state(subject_id, topic_id)
        if current["mastery_state"] == "NOT_LEARNED":
            now = utc_now_iso()
            with self.storage.connect() as conn:
                conn.execute(
                    "UPDATE semantic_memory SET mastery_state = 'INTRODUCED', updated_at = ? WHERE id = ?",
                    (now, current["id"]),
                )
        return self.get_semantic_state(subject_id, topic_id)

    def update_semantic_from_assessment(
        self,
        subject_id: str,
        topic_id: str,
        understanding_score: float,
        retrieval_score: float,
        explanation_score: float,
        application_score: float,
        passed_verification: bool,
        weak_points: Optional[List[str]] = None,
        confusions: Optional[List[str]] = None,
        verified_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update Semantic Memory strictly from verified assessment evidence (RULE 5)."""
        current = self.get_semantic_state(subject_id, topic_id)
        now = verified_at or utc_now_iso()

        # Blend scores smoothly if there is previous evidence
        prev_n = int(current.get("evidence_count") or 0)
        if prev_n == 0:
            u = float(understanding_score)
            r = float(retrieval_score)
            e = float(explanation_score)
            a = float(application_score)
        else:
            u = round(0.4 * float(current["understanding_score"]) + 0.6 * float(understanding_score), 2)
            r = round(0.4 * float(current["retrieval_score"]) + 0.6 * float(retrieval_score), 2)
            e = round(0.4 * float(current["explanation_score"]) + 0.6 * float(explanation_score), 2)
            a = round(0.4 * float(current["application_score"]) + 0.6 * float(application_score), 2)

        new_evidence = prev_n + (1 if passed_verification else 0)
        avg = (u + r + e + a) / 4.0

        # Strict mastery gating (RULE 5: No False Mastery)
        if not passed_verification and new_evidence == 0:
            state = "INTRODUCED"
        elif new_evidence >= 3 and r >= 7.5 and e >= 7.5 and a >= 7.5 and avg >= 8.0:
            state = "MASTERED"
        elif new_evidence >= 2 and a >= 7.0 and u >= 7.0:
            state = "APPLICABLE"
        elif new_evidence >= 2 and r >= 7.0:
            state = "RETRIEVABLE"
        elif u >= 6.5 and e >= 6.0 and passed_verification:
            state = "UNDERSTOOD"
        else:
            state = "INTRODUCED"

        merged_weak = list(dict.fromkeys((current.get("weak_points") or []) + (weak_points or [])))[:10]
        merged_conf = list(dict.fromkeys((current.get("confusions") or []) + (confusions or [])))[:10]

        with self.storage.connect() as conn:
            conn.execute(
                """
                UPDATE semantic_memory
                SET mastery_state = ?,
                    understanding_score = ?,
                    retrieval_score = ?,
                    explanation_score = ?,
                    application_score = ?,
                    weak_points_json = ?,
                    confusions_json = ?,
                    evidence_count = ?,
                    last_verified_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    state,
                    u,
                    r,
                    e,
                    a,
                    json.dumps(merged_weak, ensure_ascii=False),
                    json.dumps(merged_conf, ensure_ascii=False),
                    new_evidence,
                    now if passed_verification else current.get("last_verified_at", ""),
                    now,
                    current["id"],
                ),
            )
        return self.get_semantic_state(subject_id, topic_id)

    def list_semantic_states(self, subject_id: str) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, t.title AS topic_title, t.source_type AS source_type
                FROM semantic_memory s
                JOIN topics t ON t.id = s.topic_id
                WHERE s.subject_id = ?
                ORDER BY s.updated_at DESC
                """,
                (subject_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def detect_retrieval_decay(
        self,
        subject_id: str,
        decay_days: int = 4,
        reference_now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Detect topics whose retrieval strength has decayed over time or dropped below threshold (TEST 4)."""
        now_dt = reference_now or datetime.now(timezone.utc)
        cutoff = now_dt - timedelta(days=decay_days)
        decayed: List[Dict[str, Any]] = []

        for sem in self.list_semantic_states(subject_id):
            state = sem["mastery_state"]
            if state == "NOT_LEARNED":
                continue
            last_dt = _parse_iso(sem.get("last_verified_at") or "")
            is_stale = last_dt is not None and last_dt <= cutoff
            low_retrieval = float(sem.get("retrieval_score") or 0.0) < 6.5 and state in ("INTRODUCED", "UNDERSTOOD", "RETRIEVABLE")
            if is_stale or low_retrieval:
                reason = (
                    f"Đã quá {decay_days} ngày chưa kiểm tra lại khả năng tự nhớ"
                    if is_stale
                    else "Điểm tự truy xuất (retrieval) còn thấp (< 6.5/10)"
                )
                decayed.append(
                    {
                        "topic_id": sem["topic_id"],
                        "topic_title": sem.get("topic_title", sem["topic_id"]),
                        "mastery_state": state,
                        "retrieval_score": sem.get("retrieval_score", 0.0),
                        "last_verified_at": sem.get("last_verified_at", ""),
                        "reason": reason,
                    }
                )
        return decayed

    # ------------------------------------------------------------------
    # LAYER 4: PROCEDURAL MEMORY (TEACHING STYLE & ERROR PATTERNS)
    # ------------------------------------------------------------------
    def record_procedural_observation(
        self,
        subject_id: str,
        pattern_key: str,
        effective_method: str = "",
        ineffective_method: str = "",
        thinking_error_pattern: str = "",
        missed_step: str = "",
        hint_needed: int = 2,
    ) -> Dict[str, Any]:
        """Record pedagogical observation; only solidifies recommendations after >= 2 observations."""
        now = utc_now_iso()
        with self.storage.connect() as conn:
            row = conn.execute(
                "SELECT * FROM procedural_memory WHERE subject_id = ? AND pattern_key = ?",
                (subject_id, pattern_key),
            ).fetchone()
            if not row:
                pid = new_id("proc")
                eff = [effective_method] if effective_method else []
                ineff = [ineffective_method] if ineffective_method else []
                missed = [missed_step] if missed_step else []
                conn.execute(
                    """
                    INSERT INTO procedural_memory (
                        id, subject_id, pattern_key, effective_methods_json, ineffective_methods_json,
                        thinking_error_pattern, missed_steps_json, recommended_hint_level, observation_count, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        pid,
                        subject_id,
                        pattern_key,
                        json.dumps(eff, ensure_ascii=False),
                        json.dumps(ineff, ensure_ascii=False),
                        thinking_error_pattern,
                        json.dumps(missed, ensure_ascii=False),
                        int(hint_needed),
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM procedural_memory WHERE id = ?", (pid,)).fetchone()
                return dict(row)

            eff = json.loads(row["effective_methods_json"] or "[]")
            ineff = json.loads(row["ineffective_methods_json"] or "[]")
            missed = json.loads(row["missed_steps_json"] or "[]")
            if effective_method and effective_method not in eff:
                eff.append(effective_method)
            if ineffective_method and ineffective_method not in ineff:
                ineff.append(ineffective_method)
            if missed_step and missed_step not in missed:
                missed.append(missed_step)

            new_count = int(row["observation_count"]) + 1
            # Do not jump to permanent hint conclusions from 1 observation
            new_hint = int(row["recommended_hint_level"])
            if new_count >= 2:
                new_hint = round((new_hint + int(hint_needed)) / 2)

            conn.execute(
                """
                UPDATE procedural_memory
                SET effective_methods_json = ?,
                    ineffective_methods_json = ?,
                    thinking_error_pattern = ?,
                    missed_steps_json = ?,
                    recommended_hint_level = ?,
                    observation_count = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(eff, ensure_ascii=False),
                    json.dumps(ineff, ensure_ascii=False),
                    thinking_error_pattern or row["thinking_error_pattern"],
                    json.dumps(missed, ensure_ascii=False),
                    new_hint,
                    new_count,
                    now,
                    row["id"],
                ),
            )
            updated = conn.execute("SELECT * FROM procedural_memory WHERE id = ?", (row["id"],)).fetchone()
            return dict(updated)

    def get_procedural_profiles(self, subject_id: str) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM procedural_memory WHERE subject_id = ? ORDER BY observation_count DESC",
                (subject_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def build_memory_brief(self, subject_id: str, topic_id: str) -> str:
        """Build compact 4-layer memory context for the AI Tutor prompt."""
        sem = self.get_semantic_state(subject_id, topic_id)
        repeated = self.get_repeated_errors(subject_id, topic_id, min_count=2)
        recent = self.get_recent_episodes(subject_id, topic_id, limit=3)
        proc = self.get_procedural_profiles(subject_id)

        lines = [
            f"- Semantic State: {sem['mastery_state']} (Hiểu={sem['understanding_score']}, Tự nhớ={sem['retrieval_score']}, Giải thích={sem['explanation_score']}, Vận dụng={sem['application_score']}, Bằng chứng={sem['evidence_count']})",
        ]
        if sem["weak_points"]:
            lines.append(f"- Điểm còn yếu: {', '.join(sem['weak_points'])}")
        if repeated:
            err_txt = "; ".join(f"{e['error_type']} ({e['occurrence_count']} lần)" for e in repeated[:3])
            lines.append(f"- Lỗi sai lặp lại cần xoáy sâu: {err_txt}")
        if proc:
            p = proc[0]
            lines.append(
                f"- Procedural Pattern ({p['pattern_key']}, n={p['observation_count']}): gợi ý mức {p['recommended_hint_level']}/3, lỗi tư duy={p['thinking_error_pattern']}"
            )
        if recent:
            lines.append(f"- Số lượt tương tác gần đây ở chủ đề này: {len(recent)}")
        return "\n".join(lines)
