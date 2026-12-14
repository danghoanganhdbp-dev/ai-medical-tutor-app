"""Learning Planner — Exam-aware scheduling, flexible adjustment, and adaptive spaced repetition."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from src.memory import MemoryOrchestrator
from src.storage import HybridStorage, new_id, utc_now_iso


NON_LECTURE_KEYWORDS: tuple[str, ...] = (
    "báo cáo trực",
    "bao cao truc",
    "bài kiểm tra",
    "bai kiem tra",
    "bài thi qua khoa",
    "bai thi qua khoa",
    "lịch trực",
    "lich truc",
    "bài giảng cố định",
    "bai giang co dinh",
)


def is_lecture_topic(title: str) -> bool:
    """Return False for administrative reports, duty logs, or old exam sheets."""
    low = (title or "").strip().lower()
    return not any(kw in low for kw in NON_LECTURE_KEYWORDS)


def _to_date(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return datetime.strptime(d[:10], "%Y-%m-%d").date()


class LearningPlanner:
    """Adaptive learning schedule and spaced-repetition planner."""

    def __init__(self, storage: HybridStorage, memory: MemoryOrchestrator) -> None:
        self.storage = storage
        self.memory = memory

    def list_schedule(
        self,
        subject_id: Optional[str] = None,
        include_completed: bool = True,
    ) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            sql = """
                SELECT ls.*, t.title AS topic_title, t.source_type AS source_type
                FROM learning_schedule ls
                LEFT JOIN topics t ON t.id = ls.topic_id
                WHERE 1=1
            """
            params: List[Any] = []
            if subject_id:
                sql += " AND ls.subject_id = ?"
                params.append(subject_id)
            if not include_completed:
                sql += " AND ls.status != 'completed'"
            sql += " ORDER BY ls.scheduled_date ASC, ls.priority DESC"
            rows = conn.execute(sql, params).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["tasks"] = json.loads(d.get("tasks_json") or "[]")
                out.append(d)
            return out

    def update_schedule_status(self, schedule_id: str, status: str) -> None:
        if status not in ("pending", "completed", "deferred"):
            raise ValueError("Trạng thái lịch học không hợp lệ.")
        now = utc_now_iso()
        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE learning_schedule SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, schedule_id),
            )

    def generate_exam_plan(
        self,
        subject_id: str,
        start_date: str | date,
        theory_exam_date: str | date = "2026-12-24",
        practical_exam_date: str | date = "2026-12-30",
        daily_minutes: int = 90,
        weak_topic_ids: Optional[List[str]] = None,
        included_topic_ids: Optional[List[str]] = None,
        exclude_non_lecture: bool = True,
        replace_pending: bool = True,
    ) -> List[Dict[str, Any]]:
        """Generate a phased study plan for Theory MCQ (Day 24) and Practical Clinical (Day 30)."""
        start_d = _to_date(start_date)
        theory_d = _to_date(theory_exam_date)
        practical_d = _to_date(practical_exam_date)
        weak_set = set(weak_topic_ids or [])

        topics = self.storage.list_topics(subject_id)
        if included_topic_ids:
            inc_set = set(included_topic_ids)
            topics = [t for t in topics if t["id"] in inc_set]
        if exclude_non_lecture:
            lecture_only = [t for t in topics if is_lecture_topic(t.get("title", ""))]
            if lecture_only:
                topics = lecture_only
        if not topics:
            return []

        # Prioritize explicitly marked priority/weak topics first, then unmastered topics
        def sort_key(t: Dict[str, Any]) -> tuple:
            sem = self.memory.get_semantic_state(subject_id, t["id"])
            explicit_priority = 1 if t["id"] in weak_set else 0
            not_mastered = 1 if sem["mastery_state"] in ("NOT_LEARNED", "INTRODUCED") else 0
            return (
                -explicit_priority,
                -not_mastered,
                -int(t.get("importance", 3)),
                -int(t.get("difficulty_level", 2)),
                t["title"],
            )

        ordered_topics = sorted(topics, key=sort_key)
        now = utc_now_iso()

        with self.storage.connect() as conn:
            if replace_pending:
                conn.execute(
                    "DELETE FROM learning_schedule WHERE subject_id = ? AND status = 'pending'",
                    (subject_id,),
                )

        created_items: List[Dict[str, Any]] = []
        session_block_min = max(30, min(45, daily_minutes))
        slots_per_day = max(1, daily_minutes // session_block_min)

        # Phase 1: Theory MCQ & Active Recall before theory_exam_date
        theory_days: List[date] = []
        cur = start_d
        while cur < theory_d:
            theory_days.append(cur)
            cur += timedelta(days=1)
        if not theory_days:
            theory_days = [start_d]

        idx = 0
        for d in theory_days:
            for _ in range(slots_per_day):
                topic = ordered_topics[idx % len(ordered_topics)]
                idx += 1
                sem = self.memory.get_semantic_state(subject_id, topic["id"])
                s_type = "review" if sem["mastery_state"] in ("UNDERSTOOD", "RETRIEVABLE", "APPLICABLE") else "theory_mcq"
                source_badge = "[Đề cương ngoài]" if topic["source_type"] == "external_guide" else "[Database MD]"
                tasks = [
                    f"Active Recall không nhìn tài liệu: {topic['title']} ({source_badge})",
                    "Giải thích cơ chế bệnh sinh & dấu hiệu đặc trưng",
                    "Làm câu hỏi trắc nghiệm & phân tích phương án gây nhiễu",
                ]
                item = self._insert_schedule_item(
                    subject_id=subject_id,
                    topic_id=topic["id"],
                    scheduled_date=d.isoformat(),
                    session_type=s_type,
                    duration_minutes=session_block_min,
                    goal=f"Ôn Lý thuyết ngày 24: {topic['title']}",
                    tasks=tasks,
                    priority=int(topic.get("importance", 3)) + (1 if topic["id"] in weak_set else 0),
                    now=now,
                )
                created_items.append(item)

        # Phase 2: Practical Clinical Reasoning between theory_exam_date+1 and practical_exam_date-1
        prac_start = max(start_d, theory_d + timedelta(days=1))
        prac_days: List[date] = []
        cur = prac_start
        while cur < practical_d:
            prac_days.append(cur)
            cur += timedelta(days=1)

        for d in prac_days:
            for _ in range(slots_per_day):
                topic = ordered_topics[idx % len(ordered_topics)]
                idx += 1
                tasks = [
                    f"Phân tích ca lâm sàng Ngoại khoa: {topic['title']}",
                    "Biện luận triệu chứng cơ năng, thực thể & chẩn đoán phân biệt",
                    "Đề xuất cận lâm sàng & nguyên tắc xử trí ban đầu",
                ]
                item = self._insert_schedule_item(
                    subject_id=subject_id,
                    topic_id=topic["id"],
                    scheduled_date=d.isoformat(),
                    session_type="practical_case",
                    duration_minutes=session_block_min,
                    goal=f"Ôn Thực hành ngày 30: {topic['title']}",
                    tasks=tasks,
                    priority=int(topic.get("importance", 3)) + 1,
                    now=now,
                )
                created_items.append(item)

        return created_items

    def _insert_schedule_item(
        self,
        subject_id: str,
        topic_id: str,
        scheduled_date: str,
        session_type: str,
        duration_minutes: int,
        goal: str,
        tasks: List[str],
        priority: int,
        now: str,
    ) -> Dict[str, Any]:
        sid = new_id("sch")
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_schedule (
                    id, subject_id, topic_id, scheduled_date, session_type,
                    duration_minutes, goal, tasks_json, status, priority, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    sid,
                    subject_id,
                    topic_id,
                    scheduled_date,
                    session_type,
                    int(duration_minutes),
                    goal,
                    json.dumps(tasks, ensure_ascii=False),
                    int(priority),
                    now,
                ),
            )
        return {
            "id": sid,
            "subject_id": subject_id,
            "topic_id": topic_id,
            "scheduled_date": scheduled_date,
            "session_type": session_type,
            "duration_minutes": duration_minutes,
            "goal": goal,
            "tasks": tasks,
            "status": "pending",
            "priority": priority,
        }

    def adjust_schedule(
        self,
        subject_id: str,
        target_date: str | date,
        reason: str,
        available_minutes_today: int = 0,
        daily_cap_minutes: int = 90,
        apply_changes: bool = False,
    ) -> Dict[str, Any]:
        """Dynamically adjust schedule without cramming all missed work into next day or deleting tasks (RULE 8 / TEST 5)."""
        target_d = _to_date(target_date)
        target_str = target_d.isoformat()
        all_pending = self.list_schedule(subject_id, include_completed=False)

        old_day_items = [it for it in all_pending if it["scheduled_date"] == target_str]
        old_schedule_snapshot = [
            {
                "id": it["id"],
                "scheduled_date": it["scheduled_date"],
                "topic_title": it.get("topic_title") or it["topic_id"],
                "duration_minutes": it["duration_minutes"],
                "priority": it["priority"],
            }
            for it in all_pending
        ]

        # Sort today's tasks by priority descending
        day_sorted = sorted(old_day_items, key=lambda x: (-int(x["priority"]), x["duration_minutes"]))

        kept_today: List[Dict[str, Any]] = []
        to_reschedule: List[Dict[str, Any]] = []
        used_min = 0
        for it in day_sorted:
            dur = int(it["duration_minutes"])
            if available_minutes_today > 0 and (used_min + dur <= available_minutes_today or (not kept_today and available_minutes_today >= 20)):
                kept_item = dict(it)
                if used_min + dur > available_minutes_today:
                    kept_item["duration_minutes"] = available_minutes_today - used_min
                kept_today.append(kept_item)
                used_min += kept_item["duration_minutes"]
            else:
                to_reschedule.append(dict(it))

        # Distribute deferred tasks across future days respecting daily_cap_minutes (NO CRAMMING into 1 day)
        future_load: Dict[str, int] = {}
        for it in all_pending:
            if it["scheduled_date"] > target_str:
                future_load[it["scheduled_date"]] = future_load.get(it["scheduled_date"], 0) + int(it["duration_minutes"])

        reassigned: List[Dict[str, Any]] = []
        cursor_day = target_d + timedelta(days=1)
        for item in to_reschedule:
            dur = int(item["duration_minutes"])
            # Find earliest future day with capacity (allow slight +15 min flexibility, never dump everything into next day)
            while future_load.get(cursor_day.isoformat(), 0) + dur > daily_cap_minutes + 15:
                cursor_day += timedelta(days=1)
            new_date_str = cursor_day.isoformat()
            future_load[new_date_str] = future_load.get(new_date_str, 0) + dur
            moved = dict(item)
            moved["scheduled_date"] = new_date_str
            reassigned.append(moved)

        # Build proposed new schedule preserving every single unfinished task
        moved_ids = {m["id"]: m for m in reassigned}
        kept_ids = {k["id"]: k for k in kept_today}
        new_schedule_preview: List[Dict[str, Any]] = []
        for it in all_pending:
            if it["id"] in kept_ids:
                src = kept_ids[it["id"]]
            elif it["id"] in moved_ids:
                src = moved_ids[it["id"]]
            else:
                src = it
            new_schedule_preview.append(
                {
                    "id": src["id"],
                    "scheduled_date": src["scheduled_date"],
                    "topic_title": src.get("topic_title") or src["topic_id"],
                    "duration_minutes": src["duration_minutes"],
                    "priority": src["priority"],
                }
            )
        new_schedule_preview.sort(key=lambda x: (x["scheduled_date"], -int(x["priority"])))

        if apply_changes:
            now = utc_now_iso()
            with self.storage.connect() as conn:
                for k in kept_today:
                    conn.execute(
                        "UPDATE learning_schedule SET duration_minutes = ?, updated_at = ? WHERE id = ?",
                        (int(k["duration_minutes"]), now, k["id"]),
                    )
                for m in reassigned:
                    conn.execute(
                        "UPDATE learning_schedule SET scheduled_date = ?, updated_at = ? WHERE id = ?",
                        (m["scheduled_date"], now, m["id"]),
                    )

        return {
            "applied": apply_changes,
            "old_schedule": old_schedule_snapshot,
            "reason": reason,
            "new_schedule": new_schedule_preview,
            "priority_items": [
                {
                    "id": k["id"],
                    "topic_title": k.get("topic_title") or k["topic_id"],
                    "scheduled_date": k["scheduled_date"],
                    "duration_minutes": k["duration_minutes"],
                }
                for k in kept_today
            ],
            "deferred_items": [
                {
                    "id": m["id"],
                    "topic_title": m.get("topic_title") or m["topic_id"],
                    "new_scheduled_date": m["scheduled_date"],
                    "duration_minutes": m["duration_minutes"],
                }
                for m in reassigned
            ],
        }

    def schedule_spaced_review(
        self,
        subject_id: str,
        topic_id: str,
        score: float,
        importance: int = 3,
        reason: str = "",
        base_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Adaptive spaced repetition interval calculation (not rigid for all topics)."""
        today = base_date or date.today()
        if score >= 8.5:
            interval = 4 if importance >= 4 else 5
            ease = 2.6
        elif score >= 6.5:
            interval = 2
            ease = 2.3
        else:
            interval = 1
            ease = 1.9

        next_date = (today + timedelta(days=interval)).isoformat()
        now = utc_now_iso()
        rid = new_id("rev")

        with self.storage.connect() as conn:
            conn.execute(
                "UPDATE review_schedule SET status = 'superseded', updated_at = ? WHERE subject_id = ? AND topic_id = ? AND status = 'pending'",
                (now, subject_id, topic_id),
            )
            conn.execute(
                """
                INSERT INTO review_schedule (id, subject_id, topic_id, next_review_date, interval_days, ease_factor, reason, status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (rid, subject_id, topic_id, next_date, interval, ease, reason or f"Điểm gần nhất {score}/10", now),
            )
        return {
            "id": rid,
            "topic_id": topic_id,
            "next_review_date": next_date,
            "interval_days": interval,
            "ease_factor": ease,
            "reason": reason,
        }

    def sync_decay_reviews(
        self,
        subject_id: str,
        decay_days: int = 4,
        reference_now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Detect retrieval decay in Semantic Memory and schedule immediate review items (TEST 4)."""
        decayed = self.memory.detect_retrieval_decay(subject_id, decay_days=decay_days, reference_now=reference_now)
        scheduled: List[Dict[str, Any]] = []
        base_d = (reference_now or datetime.now()).date()
        for item in decayed:
            rev = self.schedule_spaced_review(
                subject_id=subject_id,
                topic_id=item["topic_id"],
                score=min(5.0, float(item.get("retrieval_score") or 4.0)),
                reason=item["reason"],
                base_date=base_d,
            )
            rev["topic_title"] = item["topic_title"]
            scheduled.append(rev)
        return scheduled

    def list_reviews(self, subject_id: str) -> List[Dict[str, Any]]:
        with self.storage.connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, t.title AS topic_title
                FROM review_schedule r
                LEFT JOIN topics t ON t.id = r.topic_id
                WHERE r.subject_id = ? AND r.status = 'pending'
                ORDER BY r.next_review_date ASC
                """,
                (subject_id,),
            ).fetchall()
            return [dict(r) for r in rows]
