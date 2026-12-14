"""Closed-Loop Gemini Web/App Bridge — Hand-off Prompt & STUDY_SYNC_V1 Memory Ingest."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.constitution import SAFETY_DISCLAIMER, STUDY_MODES, get_constitution_text
from src.conversation import ConversationStore
from src.knowledge import KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.planner import LearningPlanner
from src.storage import HybridStorage


STUDY_SYNC_SCHEMA = "STUDY_SYNC_V1"


def _clamp_score(value: Any, default: float = 5.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return round(max(0.0, min(10.0, num)), 2)


def _clamp_hint(value: Any, default: int = 2) -> int:
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(1, min(3, num))


def _resolve_topic(storage: HybridStorage, subject_id: str, topic_id: str) -> Dict[str, Any]:
    for topic in storage.list_topics(subject_id):
        if topic["id"] == topic_id:
            return topic
    raise ValueError(f"Không tìm thấy bài học `{topic_id}` trong môn `{subject_id}`.")


def _find_topic_conversation(
    conv_store: ConversationStore,
    subject_id: str,
    topic_id: str,
    conversation_id: str = "",
) -> Dict[str, Any] | None:
    if conversation_id:
        conv = conv_store.get_conversation(conversation_id)
        if conv and conv["subject_id"] == subject_id and (not conv.get("topic_id") or conv["topic_id"] == topic_id):
            return conv
    for conv in conv_store.list_conversations(subject_id, limit=50):
        if conv.get("topic_id") == topic_id:
            return conv
    return None


def build_gemini_handoff_prompt(
    storage: HybridStorage,
    memory: MemoryOrchestrator,
    knowledge: KnowledgeEngine,
    conv_store: ConversationStore,
    subject_id: str,
    topic_id: str,
    exam_mode: str = "theory_mcq",
    study_style: str = "coach_chat",
    schedule_id: str = "",
    conversation_id: str = "",
) -> Dict[str, Any]:
    """Package 4-layer memory, [SOURCE] chunks, method, and STUDY_SYNC_V1 contract for real Gemini."""
    topic = _resolve_topic(storage, subject_id, topic_id)
    subject = next((s for s in storage.list_subjects() if s["id"] == subject_id), {"name": subject_id})

    # Layer 1: Working Memory & Checkpoint
    conv = _find_topic_conversation(conv_store, subject_id, topic_id, conversation_id=conversation_id)
    conv_chk = (conv.get("checkpoint") or {}) if conv else {}
    mem_chk = memory.get_latest_checkpoint(subject_id, topic_id)
    mem_state = (mem_chk.get("state") or {}) if mem_chk else {}
    paused_at = str(conv_chk.get("paused_at") or mem_state.get("paused_at") or "").strip()
    current_question = str(conv_chk.get("current_question") or mem_state.get("current_question") or "").strip()
    goal = str(conv_chk.get("goal") or mem_state.get("goal") or f"Nắm vững & vận dụng: {topic['title']}").strip()
    next_step = str(conv_chk.get("next_step") or mem_state.get("next_step") or "").strip()

    # Layer 2: Episodic Memory & Repeated Errors
    errors = memory.get_repeated_errors(subject_id, topic_id, min_count=1)
    recent_eps = memory.get_recent_episodes(subject_id, topic_id, limit=3)

    # Layer 3: Semantic Memory
    sem = memory.get_semantic_state(subject_id, topic_id)

    # Layer 4: Procedural Memory
    procs = memory.get_procedural_profiles(subject_id)
    proc_line = "Chưa có dữ liệu phong cách học cố định (mặc định gợi ý mức 2/3)."
    if procs:
        p = procs[0]
        eff = json.loads(p.get("effective_methods_json") or "[]")
        eff_txt = ", ".join(eff[-3:]) if eff else "Chưa ghi nhận"
        proc_line = (
            f"Gợi ý mức {p.get('recommended_hint_level', 2)}/3; "
            f"Lỗi tư duy hay gặp: {p.get('thinking_error_pattern') or 'Chưa ghi nhận'}; "
            f"Phương pháp hiệu quả: {eff_txt}"
        )

    # Knowledge Base [SOURCE]
    chunks: List[Any] = []
    if topic.get("source_type") == "external_guide":
        kb_block = (
            "- Chủ đề này thuộc [Đề cương ngoài] của học viên (không nằm trong Database Markdown nội bộ).\n"
            "- Kiến thức y khoa bổ sung ngoài tài liệu phải gắn nhãn [SUPPLEMENT]; hãy hỏi học viên đối chiếu với đề cương của trường khi cần."
        )
    else:
        chunks = knowledge.search(subject_id, topic["title"], top_k=6)
        if not chunks:
            kb_block = "- [UNCERTAIN]: Chưa tìm thấy đoạn trích khớp trực tiếp trong Database Knowledge."
        else:
            excerpt_parts: List[str] = []
            total_chars = 0
            for ch in chunks:
                part = f"[SOURCE: {ch.file_path} | {ch.heading}]\n{ch.content.strip()}"
                if total_chars + len(part) > 6000 and excerpt_parts:
                    break
                excerpt_parts.append(part)
                total_chars += len(part)
            kb_block = "\n\n".join(excerpt_parts)

    err_lines = (
        "\n".join(
            f"  * {e['error_type']} ({e['occurrence_count']} lần): {e['description']}"
            for e in errors[:5]
        )
        if errors
        else "  * Chưa ghi nhận lỗi lặp lại ở bài này."
    )
    ep_lines = (
        "\n".join(
            f"  * [{ep['created_at'][:10]}] {ep['question'][:100]} -> {'Đúng' if ep['is_correct'] else 'Sai'}"
            for ep in recent_eps
        )
        if recent_eps
        else "  * Chưa có lượt học gần đây."
    )

    exam_label = (
        "Ôn thi Lý thuyết Trắc nghiệm trên máy (Mốc ngày 24)"
        if exam_mode == "theory_mcq"
        else "Ôn thi Thực hành Lâm sàng (Mốc ngày 30)"
    )
    style_label = STUDY_MODES.get(study_style, STUDY_MODES["coach_chat"])
    sched_bundle_line = ""
    if schedule_id:
        with storage.connect() as conn:
            srow = conn.execute(
                "SELECT goal, tasks_json FROM learning_schedule WHERE id = ?",
                (schedule_id,),
            ).fetchone()
        if srow:
            s_goal = str(srow["goal"] or "").strip()
            s_tasks = json.loads(srow["tasks_json"] or "[]")
            cluster_task = next((t for t in s_tasks if str(t).startswith("Cụm ")), "")
            if "Gộp" in s_goal or "Lõi 20%" in s_goal:
                sched_bundle_line = f"\n- Mục tiêu theo lịch 80/20: {s_goal}"
                if cluster_task:
                    sched_bundle_line += f"\n- {cluster_task} (hãy ôn chắc 20% kiến thức cốt lõi nhất cho từng bài trong cụm này)"

    resume_block = (
        f"- Đang học dở tới đoạn: {paused_at or current_question}\n"
        f"- Bước tiếp theo dự kiến: {next_step or 'Kiểm tra lại điểm đang dở rồi đi tiếp'}\n"
        if (paused_at or current_question or next_step)
        else "- Chưa có điểm tạm dừng; hãy bắt đầu bằng 1 câu Active Recall thăm dò nhanh.\n"
    )

    prompt_text = f"""Bạn là AI MEDICAL TUTOR (Gia sư Y khoa cá nhân hóa). Hãy huấn luyện học viên theo đúng triết lý HUMAN BRAIN FIRST – AI IS THE COACH và 10 quy tắc dưới đây.

=== BỘ QUY TẮC BẤT BIẾN ===
{get_constitution_text()}
- {SAFETY_DISCLAIMER}

=== BỐI CẢNH BUỔI HỌC ===
- Môn học: {subject['name']} (`{subject_id}`)
- Bài học: {topic['title']}
- Mục tiêu thi: {exam_label}
- Phương pháp ưu tiên: {style_label}
- Mã lịch học (nếu có): {schedule_id or 'Tự chọn'}{sched_bundle_line}
- Cách tương tác: Trò chuyện tự nhiên, thông minh, linh hoạt; được phép tạo bảng, sơ đồ Mermaid, hoặc ảnh minh họa bất cứ lúc nào học viên cần; nếu học viên hỏi câu phụ hãy giải thích thẳng và dễ hiểu trước rồi mới gợi mở; khi kiểm tra chỉ hỏi 1 câu rõ ràng và chờ trả lời. Luôn gắn nhãn [SOURCE], [SUPPLEMENT], [INFERENCE], hoặc [UNCERTAIN].

=== TRÍ NHỚ 4 TẦNG CỦA HỌC VIÊN ===
1. Working Memory & Điểm tạm dừng (Layer 1):
- Mục tiêu: {goal}
{resume_block.rstrip()}

2. Episodic Memory & Lỗi sai cần lưu ý (Layer 2):
- Lỗi cũ ở bài này:
{err_lines}
- Tương tác gần đây:
{ep_lines}

3. Semantic Memory (Layer 3):
- Trạng thái hiện tại: {sem['mastery_state']} (Hiểu={sem['understanding_score']}, Tự nhớ={sem['retrieval_score']}, Giải thích={sem['explanation_score']}, Vận dụng={sem['application_score']}, Bằng chứng={sem['evidence_count']})
- Điểm còn yếu: {', '.join(sem.get('weak_points') or []) or 'Chưa ghi nhận'}
- Điểm dễ nhầm: {', '.join(sem.get('confusions') or []) or 'Chưa ghi nhận'}

4. Procedural Memory (Layer 4):
- {proc_line}

=== TÀI LIỆU NGUỒN [SOURCE] ===
{kb_block}

=== GIAO THỨC KẾT THÚC ĐỂ ĐỒNG BỘ VỀ APP ({STUDY_SYNC_SCHEMA}) ===
Khi và CHỈ KHI học viên nhắn đúng câu `KẾT THÚC BUỔI HỌC` (hoặc yêu cầu xuất dữ liệu tổng kết), hãy ngừng giảng và trả về DUY NHẤT một khối ```json hợp lệ theo đúng mẫu sau (không giải thích thêm bên ngoài khối JSON để học viên copy 1 lần):
```json
{{
  "schema": "{STUDY_SYNC_SCHEMA}",
  "topic_title": "{topic['title']}",
  "completed": false,
  "paused_at": "Đang học dở tới đoạn nào hoặc đã xong phần nào",
  "next_step": "Bước cụ thể cần học ở buổi kế tiếp",
  "scores": {{
    "understanding": 7.0,
    "retrieval": 6.5,
    "explanation": 7.0,
    "application": 6.0
  }},
  "passed_verification": true,
  "errors": [
    {{
      "error_type": "Tên ngắn loại lỗi sai (nếu có)",
      "error_reason": "Giải thích cụ thể chỗ học viên nhầm/sai",
      "error_signature": "ma_loi_ngan_khong_dau"
    }}
  ],
  "weak_points": ["Điểm còn yếu cần ôn thêm"],
  "confusions": ["Cặp bệnh/kiến thức dễ nhầm"],
  "effective_method": "Phương pháp học hiệu quả nhất trong buổi này",
  "hint_needed": 2,
  "summary": "Tóm tắt ngắn gọn kết quả buổi học"
}}
```
Bây giờ hãy chào ngắn gọn, nhắc lại 1 câu chỗ đang học dở (nếu có), và bắt đầu buổi học theo đúng phương pháp đã chọn."""

    return {
        "prompt": prompt_text,
        "topic": topic,
        "chunks_count": len(chunks),
        "has_checkpoint": bool(paused_at or current_question or next_step),
        "paused_at": paused_at or current_question,
        "mastery_state": sem["mastery_state"],
        "errors_count": len(errors),
    }


def extract_sync_json(raw_paste: str) -> Dict[str, Any]:
    """Extract and validate STUDY_SYNC_V1 JSON from Gemini response text."""
    text = (raw_paste or "").strip()
    if not text:
        raise ValueError("Bạn chưa dán nội dung JSON kết thúc buổi học từ Gemini.")

    candidate = ""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1]

    if not candidate:
        raise ValueError("Không tìm thấy khối JSON `{...}` trong nội dung bạn vừa dán.")

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Khối JSON chưa đúng định dạng ({exc}). Hãy nhắc Gemini xuất đúng 1 khối JSON.") from exc

    if not isinstance(data, dict):
        raise ValueError("Dữ liệu đồng bộ phải là một đối tượng JSON `{...}`.")
    if not isinstance(data.get("scores"), dict) or not (data.get("summary") or data.get("paused_at")):
        raise ValueError("JSON thiếu trường `scores` hoặc `summary`/`paused_at` của STUDY_SYNC_V1.")
    return data


def ingest_gemini_session_result(
    storage: HybridStorage,
    memory: MemoryOrchestrator,
    planner: LearningPlanner,
    conv_store: ConversationStore,
    subject_id: str,
    topic_id: str,
    raw_paste: str,
    exam_mode: str = "theory_mcq",
    schedule_id: str = "",
    conversation_id: str = "",
) -> Dict[str, Any]:
    """Parse Gemini STUDY_SYNC_V1 payload and update all 4 memory layers, checkpoints, and schedule."""
    topic = _resolve_topic(storage, subject_id, topic_id)
    data = extract_sync_json(raw_paste)

    scores = data.get("scores") or {}
    u = _clamp_score(scores.get("understanding"))
    r = _clamp_score(scores.get("retrieval"))
    e = _clamp_score(scores.get("explanation"))
    a = _clamp_score(scores.get("application"))
    avg_score = round((u + r + e + a) / 4.0, 2)

    completed = bool(data.get("completed", False))
    passed = bool(data.get("passed_verification", avg_score >= 6.0))
    paused_at = str(data.get("paused_at") or "").strip()
    next_step = str(data.get("next_step") or "").strip()
    summary = str(data.get("summary") or paused_at or "Đồng bộ buổi học từ Gemini").strip()
    weak_points = [str(x).strip() for x in (data.get("weak_points") or []) if str(x).strip()]
    confusions = [str(x).strip() for x in (data.get("confusions") or []) if str(x).strip()]
    effective_method = str(data.get("effective_method") or "").strip()
    hint_needed = _clamp_hint(data.get("hint_needed", 2))

    session_id = memory.start_session(subject_id, topic_id, mode=exam_mode)

    # Layer 2: Episodic Memory & Error Records
    raw_errors = data.get("errors") or []
    errors_logged = 0
    first_err_type = ""
    for err in raw_errors:
        if not isinstance(err, dict):
            continue
        err_type = str(err.get("error_type") or "").strip()
        err_reason = str(err.get("error_reason") or "").strip()
        err_sig = str(err.get("error_signature") or err_type).strip()
        if not (err_type or err_reason):
            continue
        if not first_err_type:
            first_err_type = err_type or err_sig
        memory.record_episode(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            question=f"[Gemini] {topic['title']} — {err_type or 'Lỗi cần củng cố'}",
            user_answer=err_reason or err_type,
            evaluation={"source": "gemini_bridge", "scores": {"u": u, "r": r, "e": e, "a": a}},
            is_correct=False,
            error_type=err_type or "Chưa chính xác",
            error_reason=err_reason or "Cần ôn lại qua Gemini Bridge",
            error_signature=err_sig or "gemini_gap",
        )
        errors_logged += 1

    if errors_logged == 0:
        memory.record_episode(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            question=f"[Gemini] Tổng kết buổi học: {topic['title']}",
            user_answer=summary,
            evaluation={"source": "gemini_bridge", "scores": {"u": u, "r": r, "e": e, "a": a}},
            is_correct=passed,
        )

    # Layer 3: Semantic Memory (strict No False Mastery preserved)
    sem = memory.update_semantic_from_assessment(
        subject_id=subject_id,
        topic_id=topic_id,
        understanding_score=u,
        retrieval_score=r,
        explanation_score=e,
        application_score=a,
        passed_verification=passed,
        weak_points=weak_points,
        confusions=confusions,
    )

    # Layer 4: Procedural Memory
    memory.record_procedural_observation(
        subject_id=subject_id,
        pattern_key=exam_mode,
        effective_method=effective_method,
        thinking_error_pattern=first_err_type,
        hint_needed=hint_needed,
    )

    # Layer 1: Working Memory & Checkpoint
    memory.save_working_memory(
        session_id=session_id,
        subject_id=subject_id,
        topic_id=topic_id,
        goal=f"Ôn tập: {topic['title']}",
        current_question=paused_at or next_step,
        last_answer=summary[:250],
        reasoning_notes=next_step,
        pending_issues=", ".join(weak_points[:4]),
        progress_pct=100.0 if completed else 55.0,
    )
    chk_state = {
        "topic_title": topic["title"],
        "goal": f"Ôn tập: {topic['title']}",
        "paused_at": paused_at,
        "current_question": paused_at or next_step,
        "next_step": next_step,
        "completed": completed,
        "summary": summary,
        "exam_mode": exam_mode,
        "source": "gemini_bridge",
    }
    memory.save_checkpoint(subject_id, topic_id, session_id, chk_state)
    memory.end_session(session_id, summary=summary, score=avg_score)

    # Spaced Repetition & Schedule Completion
    rev = planner.schedule_spaced_review(
        subject_id=subject_id,
        topic_id=topic_id,
        score=avg_score,
        importance=int(topic.get("importance", 3)),
        reason=summary[:120],
    )

    completed_schedule_id = ""
    if completed:
        pending_items = planner.list_schedule(subject_id, include_completed=False)
        matched = next((it for it in pending_items if schedule_id and it["id"] == schedule_id), None)
        if not matched:
            matched = next((it for it in pending_items if it["topic_id"] == topic_id), None)
        if matched:
            planner.update_schedule_status(matched["id"], "completed")
            completed_schedule_id = matched["id"]

    # Sync ConversationStore so Dashboard Continue Learning reflects paused_at immediately
    conv = _find_topic_conversation(conv_store, subject_id, topic_id, conversation_id=conversation_id)
    if not conv:
        conv = conv_store.create_conversation(
            subject_id=subject_id,
            topic_id=topic_id,
            title=topic["title"],
            active_mode="gemini_bridge",
        )
    conv_store.update_mode_and_topic(conv["id"], active_mode="gemini_bridge", topic_id=topic_id)
    log_msg = (
        f"[Gemini Bridge] Đã đồng bộ buổi học **{topic['title']}**.\n"
        f"- Điểm TB: **{avg_score}/10** | Mức nắm vững: **{sem['mastery_state']}**\n"
        f"- Lỗi đã ghi: **{errors_logged}** | Ôn lại vào: **{rev['next_review_date']}**\n"
        f"- Ghi chú dừng bài: {paused_at or 'Đã hoàn tất mục tiêu buổi học'}"
    )
    conv_store.append_message(conv["id"], "assistant", log_msg, mode="gemini_bridge")
    conv_store.save_study_checkpoint(
        conv["id"],
        {
            "topic_id": topic_id,
            "topic_title": topic["title"],
            "goal": f"Ôn tập: {topic['title']}",
            "paused_at": paused_at,
            "current_question": paused_at or next_step,
            "next_step": next_step,
            "completed": completed,
            "summary": summary,
            "source": "gemini_bridge",
        },
    )

    return {
        "session_id": session_id,
        "conversation_id": conv["id"],
        "topic_title": topic["title"],
        "average_score": avg_score,
        "mastery_state": sem["mastery_state"],
        "errors_logged": errors_logged,
        "next_review_date": rev["next_review_date"],
        "paused_at": paused_at,
        "next_step": next_step,
        "completed": completed,
        "completed_schedule_id": completed_schedule_id,
    }
