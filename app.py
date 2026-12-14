"""AI MEDICAL TUTOR V1.0 — Giao diện Web tiếng Việt (7 màn hình, tối ưu laptop & điện thoại)."""

from __future__ import annotations

from datetime import date, datetime
import html
from pathlib import Path
import re
from typing import Dict, List

import streamlit as st
import streamlit.components.v1 as components

from src.config import DEFAULT_GEMINI_MODEL, SUPPORTED_GEMINI_MODELS, AppConfig
from src.constitution import AGENT_CONSTITUTION, SAFETY_DISCLAIMER, STUDY_MODES
from src.knowledge import KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.planner import LearningPlanner, is_lecture_topic
from src.storage import HybridStorage
from src.tutor import (
    AITutorOrchestrator,
    GeminiLLMClient,
    RuleBasedFallbackClient,
    TutorAIError,
)


st.set_page_config(
    page_title="AI Medical Tutor V1.0",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MASTERY_LABELS = {
    "NOT_LEARNED": "Chưa học",
    "INTRODUCED": "Mới tiếp cận",
    "UNDERSTOOD": "Đã hiểu",
    "RETRIEVABLE": "Tự nhớ được",
    "APPLICABLE": "Vận dụng được",
    "MASTERED": "Thành thạo",
}

STATUS_LABELS = {
    "pending": "⏳ Chưa xong",
    "completed": "✅ Đã xong",
    "deferred": "🔄 Đã dời",
}

SOURCE_LABELS = {
    "github_md": "Tài liệu Khoa",
    "external_guide": "Đề cương ngoài",
}


def get_topic_department(topic: Dict, subject_id: str) -> str:
    """Group topics by folder/department name or external guide."""
    if topic.get("source_type") == "external_guide":
        return "Đề cương ngoài"
    ref = (topic.get("source_ref") or "").replace("\\", "/")
    prefix = f"{subject_id}/"
    if ref.startswith(prefix):
        ref = ref[len(prefix) :]
    if "/" in ref:
        return ref.split("/", 1)[0]
    return "Chung (Thư mục gốc)"


def jump_to_study_room(topic_id: str, exam_mode: str = "theory_mcq") -> None:
    """Navigate directly to Study Room with a pre-selected topic."""
    st.session_state["pending_nav_menu"] = "2. Study Room"
    st.session_state["jump_topic_id"] = topic_id
    st.session_state["jump_exam_mode"] = exam_mode
    st.session_state["auto_start_jump"] = True
    st.rerun()


def render_message_with_diagrams(content: str) -> None:
    """Render Markdown prose and any ```mermaid ... ``` diagrams cleanly."""
    parts = re.split(r"```mermaid\s*(.*?)```", content or "", flags=re.S | re.I)
    for idx, part in enumerate(parts):
        if idx % 2 == 0:
            if part.strip():
                st.markdown(part)
        else:
            diagram_code = part.strip()
            if diagram_code:
                escaped = html.escape(diagram_code)
                line_cnt = max(6, len(diagram_code.splitlines()))
                height = min(560, max(240, line_cnt * 34 + 60))
                components.html(
                    f"""
                    <div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:10px;padding:12px;overflow-x:auto;">
                      <pre class="mermaid" style="margin:0;text-align:center;">{escaped}</pre>
                    </div>
                    <script type="module">
                      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
                      mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});
                    </script>
                    """,
                    height=height,
                    scrolling=True,
                )


def filter_topics_ui(
    topics: List[Dict],
    subject_id: str,
    key_prefix: str,
    show_search: bool = True,
) -> List[Dict]:
    """Reusable department + keyword filter bar for Study Room, Quiz, Progress, and KB."""
    departments = sorted({get_topic_department(t, subject_id) for t in topics})
    c1, c2 = st.columns([1.4, 1.6]) if show_search else (st.container(), None)
    with c1:
        dept_options = ["Tất cả các Khoa"] + departments
        sel_dept = st.selectbox(
            "Khoa / Nhóm tài liệu:",
            options=dept_options,
            key=f"{key_prefix}_dept",
        )
    search_q = ""
    if show_search and c2 is not None:
        with c2:
            search_q = st.text_input(
                "Tìm nhanh tên bài:",
                placeholder="Nhập từ khóa (VD: ruột thừa, sỏi thận, tuyến giáp...)",
                key=f"{key_prefix}_search",
            ).strip().lower()

    result = topics
    if sel_dept != "Tất cả các Khoa":
        result = [t for t in result if get_topic_department(t, subject_id) == sel_dept]
    if search_q:
        result = [
            t
            for t in result
            if search_q in t["title"].lower() or search_q in get_topic_department(t, subject_id).lower()
        ]
    return result


def auto_sync_cloud_backup(cfg: AppConfig, storage: HybridStorage) -> None:
    """Silently create local backup and push to GitHub Private Repo when configured."""
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    if not (cfg.github_token and target_repo):
        return
    try:
        bkp = storage.create_local_backup(tag="auto_sync")
        res = storage.push_backup_to_github(
            backup_file=Path(bkp["file_path"]),
            repo=target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
        )
        if res.get("status") == "synced":
            st.toast("Đã tự động đồng bộ tiến độ lên GitHub!", icon="☁️")
    except Exception:
        pass


def init_services():
    cfg = AppConfig.load()
    storage = HybridStorage(cfg.db_path, cfg.backups_dir)
    memory = MemoryOrchestrator(storage)
    knowledge = KnowledgeEngine(storage, cfg.knowledge_dir)
    knowledge.sync_local_markdown("ngoai_khoa")
    planner = LearningPlanner(storage, memory)
    llm_client = (
        GeminiLLMClient(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
        if cfg.gemini_api_key
        else RuleBasedFallbackClient()
    )
    tutor = AITutorOrchestrator(storage, memory, knowledge, planner, llm_client=llm_client)
    return cfg, storage, memory, knowledge, planner, tutor


cfg, storage, memory, knowledge, planner, tutor = init_services()

# Auto-pull latest backup & Markdown KB on fresh Cloud/Mobile session
if not st.session_state.get("cloud_bootstrapped"):
    st.session_state["cloud_bootstrapped"] = True
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    if cfg.github_token and target_repo and not memory.list_sessions(limit=1):
        pull_res = storage.pull_latest_backup_from_github(
            repo=target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
        )
        if pull_res.get("status") == "restored":
            st.toast("Đã tự động tải tiến độ học mới nhất từ GitHub!", icon="☁️")
    if cfg.github_token and cfg.github_kb_repo and not storage.list_topics("ngoai_khoa"):
        knowledge.sync_from_github(
            subject_id="ngoai_khoa",
            repo=cfg.github_kb_repo,
            token=cfg.github_token,
            branch=cfg.github_kb_branch,
            subdir=cfg.github_kb_path,
        )

# Handle cross-screen navigation safely before sidebar radio renders
pending_nav = st.session_state.pop("pending_nav_menu", None)
if pending_nav:
    st.session_state["nav_menu"] = pending_nav

# Sidebar navigation & Subject selector
st.sidebar.title("🩺 AI Medical Tutor")
st.sidebar.caption("Gia sư Y khoa — Tư duy chủ động")

subjects = storage.list_subjects()
subject_names = {s["id"]: s["name"] for s in subjects}
selected_subject_id = st.sidebar.selectbox(
    "Môn học hiện tại",
    options=[s["id"] for s in subjects],
    format_func=lambda sid: subject_names.get(sid, sid),
)
current_subject = next(s for s in subjects if s["id"] == selected_subject_id)

if cfg.gemini_api_key:
    st.sidebar.info(f"Mô hình AI: `{cfg.gemini_model}` (Có API Key)")
else:
    st.sidebar.warning("Chưa nhập Gemini API Key (Đang chạy chế độ Offline)")

menu = st.sidebar.radio(
    "Chức năng",
    [
        "1. Dashboard",
        "2. Study Room",
        "3. Study Plan",
        "4. Quiz",
        "5. Progress",
        "6. Memory",
        "7. Knowledge Base",
    ],
    key="nav_menu",
)

st.sidebar.markdown("---")
st.sidebar.caption(SAFETY_DISCLAIMER)


# ==============================================================================
# 1. DASHBOARD
# ==============================================================================
if menu == "1. Dashboard":
    st.title(f"📊 Tổng quan ôn thi — {current_subject['name']}")
    today = date.today()

    def days_left(date_str: str) -> str:
        if not date_str:
            return "Chưa đặt"
        try:
            d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
            diff = (d - today).days
            return f"{diff} ngày ({d.strftime('%d/%m')})" if diff >= 0 else f"Đã qua ({d.strftime('%d/%m')})"
        except ValueError:
            return date_str

    topics = storage.list_topics(selected_subject_id)
    sem_list = memory.list_semantic_states(selected_subject_id)
    sem_by_topic = {s["topic_id"]: s for s in sem_list}
    mastered_cnt = sum(1 for s in sem_list if s["mastery_state"] == "MASTERED")
    learned_cnt = sum(1 for s in sem_list if s["mastery_state"] != "NOT_LEARNED")
    decayed = memory.detect_retrieval_decay(selected_subject_id)
    pending_sched = planner.list_schedule(selected_subject_id, include_completed=False)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Thi Lý thuyết", days_left(current_subject.get("exam_theory_date", "")))
    c2.metric("Thi Thực hành", days_left(current_subject.get("exam_practical_date", "")))
    c3.metric("Đã học / Thành thạo", f"{learned_cnt} / {mastered_cnt} bài")
    c4.metric("Nhiệm vụ còn lại", f"{len(pending_sched)} buổi")

    st.subheader("🎯 Nhiệm vụ học hôm nay & sắp tới")
    if not pending_sched:
        st.info("Chưa có lịch học. Hãy vào **3. Study Plan** để chọn các khoa thi đợt này và tạo lịch.")
    else:
        topic_lookup = {t["id"]: t for t in topics}
        for item in pending_sched[:6]:
            t_obj = topic_lookup.get(item["topic_id"], {})
            dept = get_topic_department(t_obj, selected_subject_id) if t_obj else ""
            mode_lbl = "Lý thuyết" if item["session_type"] != "practical_case" else "Thực hành"
            col_a, col_b = st.columns([4.5, 1])
            with col_a:
                st.write(
                    f"- **{item['scheduled_date']}** | `{dept}` | **{item.get('topic_title') or item['topic_id']}** "
                    f"({item['duration_minutes']} phút — {mode_lbl})"
                )
            with col_b:
                if st.button("▶️ Học ngay", key=f"dash_go_{item['id']}", use_container_width=True):
                    target_mode = "practical_case" if item["session_type"] == "practical_case" else "theory_mcq"
                    jump_to_study_room(item["topic_id"], target_mode)

    if topics:
        st.subheader("🏥 Tiến độ phủ kiến thức theo từng Khoa")
        dept_stats: Dict[str, Dict[str, int]] = {}
        for t in topics:
            if not is_lecture_topic(t.get("title", "")):
                continue
            d = get_topic_department(t, selected_subject_id)
            st_entry = dept_stats.setdefault(d, {"total": 0, "learned": 0, "mastered": 0})
            st_entry["total"] += 1
            sm = sem_by_topic.get(t["id"], {}).get("mastery_state", "NOT_LEARNED")
            if sm != "NOT_LEARNED":
                st_entry["learned"] += 1
            if sm == "MASTERED":
                st_entry["mastered"] += 1
        if dept_stats:
            st.dataframe(
                [
                    {
                        "Khoa / Nhóm": d,
                        "Số bài giảng": v["total"],
                        "Đã tiếp cận/ôn": v["learned"],
                        "Thành thạo": v["mastered"],
                    }
                    for d, v in sorted(dept_stats.items())
                ],
                use_container_width=True,
                hide_index=True,
            )

    if decayed:
        st.warning(f"Phát hiện {len(decayed)} bài có dấu hiệu giảm trí nhớ cần ôn lại:")
        for d in decayed[:5]:
            st.write(f"- **{d['topic_title']}** ({MASTERY_LABELS.get(d['mastery_state'], d['mastery_state'])}): {d['reason']}")


# ==============================================================================
# 2. STUDY ROOM
# ==============================================================================
elif menu == "2. Study Room":
    st.title("🎓 Phòng học chủ động với AI Tutor")
    topics = storage.list_topics(selected_subject_id)
    if not topics:
        st.warning("Chưa có bài học nào. Hãy vào **7. Knowledge Base** để đồng bộ GitHub hoặc nhập mục lục Đề cương ngoài.")
    else:
        filtered_topics = filter_topics_ui(topics, selected_subject_id, "sr")
        if not filtered_topics:
            st.info("Không tìm thấy bài học phù hợp bộ lọc. Hãy xóa từ khóa hoặc chọn 'Tất cả các Khoa'.")
        else:
            jump_tid = st.session_state.pop("jump_topic_id", None)
            jump_mode = st.session_state.pop("jump_exam_mode", None)
            auto_start = st.session_state.pop("auto_start_jump", False)

            topic_ids = [t["id"] for t in filtered_topics]
            if jump_tid and jump_tid in {t["id"] for t in topics} and jump_tid not in topic_ids:
                # Ensure jumped topic stays selectable even if a previous filter was active
                filtered_topics = [next(t for t in topics if t["id"] == jump_tid)] + filtered_topics
                topic_ids = [t["id"] for t in filtered_topics]

            default_idx = topic_ids.index(jump_tid) if jump_tid in topic_ids else 0
            mode_idx = 1 if jump_mode == "practical_case" else 0

            col1, col2, col3 = st.columns([1.8, 1.1, 1.3])
            with col1:
                topic_map = {t["id"]: t for t in filtered_topics}
                sel_topic_id = st.selectbox(
                    "Chọn bài học:",
                    options=topic_ids,
                    index=default_idx,
                    format_func=lambda tid: f"[{get_topic_department(topic_map[tid], selected_subject_id)}] {topic_map[tid]['title']}",
                )
            with col2:
                exam_mode = st.selectbox(
                    "Mục tiêu ôn thi:",
                    options=["theory_mcq", "practical_case"],
                    index=mode_idx,
                    format_func=lambda m: "Lý thuyết Trắc nghiệm (Ngày 24)" if m == "theory_mcq" else "Thực hành Lâm sàng (Ngày 30)",
                )
            with col3:
                study_mode = st.selectbox(
                    "Hình thức học:",
                    options=list(STUDY_MODES.keys()),
                    format_func=lambda k: STUDY_MODES[k],
                )

            selected_topic = topic_map[sel_topic_id]
            col_btn1, col_btn2, col_btn3 = st.columns(3)
            start_clicked = col_btn1.button("▶️ Bắt đầu / Tiếp tục bài cũ", use_container_width=True)
            restart_clicked = col_btn2.button("🔄 Bắt đầu lượt mới", use_container_width=True)
            report_clicked = col_btn3.button("📋 Kết thúc & Xem báo cáo", use_container_width=True)

            if start_clicked or auto_start:
                try:
                    with st.spinner("Gia sư AI đang chuẩn bị phiên học linh hoạt..."):
                        res = tutor.start_or_continue_topic(
                            selected_subject_id,
                            sel_topic_id,
                            exam_mode=exam_mode,
                            study_mode=study_mode,
                            resume_checkpoint=True,
                        )
                    st.session_state["active_session_id"] = res["session_id"]
                    st.session_state["active_topic_id"] = sel_topic_id
                    st.session_state["chat_history"] = res.get("history", [])
                    st.session_state["citations"] = res.get("citations", [])
                    st.session_state["adaptive_profile"] = res.get("adaptive_profile", {})
                    st.session_state["pareto_pack"] = None
                    if res.get("resumed"):
                        st.toast("Đã khôi phục phiên học trước đó!", icon="✅")
                except TutorAIError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Có lỗi xảy ra khi khởi tạo buổi học: {exc}")

            if restart_clicked:
                try:
                    with st.spinner("Gia sư AI đang mở phiên mới theo hình thức bạn chọn..."):
                        res = tutor.start_or_continue_topic(
                            selected_subject_id,
                            sel_topic_id,
                            exam_mode=exam_mode,
                            study_mode=study_mode,
                            resume_checkpoint=False,
                        )
                    st.session_state["active_session_id"] = res["session_id"]
                    st.session_state["active_topic_id"] = sel_topic_id
                    st.session_state["chat_history"] = res.get("history", [])
                    st.session_state["citations"] = res.get("citations", [])
                    st.session_state["adaptive_profile"] = res.get("adaptive_profile", {})
                    st.session_state["pareto_pack"] = None
                except TutorAIError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Không thể bắt đầu lượt mới: {exc}")

            if report_clicked and st.session_state.get("active_session_id"):
                report = tutor.generate_study_report(
                    st.session_state["active_session_id"],
                    selected_subject_id,
                    sel_topic_id,
                )
                st.session_state["last_study_report"] = report
                auto_sync_cloud_backup(cfg, storage)

            if st.session_state.get("adaptive_profile"):
                prof = st.session_state["adaptive_profile"]
                m_lbl = MASTERY_LABELS.get(prof.get("mastery_state", ""), prof.get("mastery_state", ""))
                st.caption(
                    f"Độ khó: **{prof.get('difficulty_label')}** | "
                    f"Mức gợi ý: **{prof.get('hint_level')}/3** | "
                    f"Mức nắm vững: **{m_lbl}**"
                )

            if selected_topic["source_type"] == "external_guide":
                external_excerpt = st.text_area(
                    "📝 Dán một đoạn ngắn từ Đề cương ngoài (tùy chọn — chỉ khi cần AI đối chiếu):",
                    height=90,
                    placeholder="Gấp đề cương lại và tự trả lời trước; chỉ dán đoạn cần kiểm tra chi tiết...",
                )
            else:
                external_excerpt = ""

            # Quick interactive coach buttons (80/20 + Visual Diagram + Deep Expansion)
            q_col1, q_col2, q_col3 = st.columns(3)
            pareto_clicked = q_col1.button("🎯 Lõi 20% bài này (80/20)", use_container_width=True)
            diagram_clicked = q_col2.button("🖼️ Vẽ sơ đồ cơ chế / chẩn đoán", use_container_width=True)
            expand_clicked = q_col3.button("🔍 Mở rộng 80% chuyên sâu", use_container_width=True)

            if pareto_clicked:
                try:
                    with st.spinner("Đang chắt lọc 20% kiến thức cốt lõi & sơ đồ tư duy..."):
                        st.session_state["pareto_pack"] = tutor.generate_pareto_80_20(
                            selected_subject_id,
                            sel_topic_id,
                            exam_mode=exam_mode,
                        )
                except TutorAIError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Không thể tạo khung 80/20: {exc}")

            if st.session_state.get("pareto_pack") and st.session_state["pareto_pack"]["topic"]["id"] == sel_topic_id:
                pp = st.session_state["pareto_pack"]
                with st.expander("🎯 Bản đồ 80/20: Nắm chắc 20% cốt lõi -> Mở rộng 80%", expanded=True):
                    st.markdown("**1. Lõi 20% sống còn (Ưu tiên nhớ chắc để ăn 80% điểm thi):**")
                    for item in pp.get("core_20", []):
                        st.markdown(f"- {item}")
                    if pp.get("mermaid_diagram"):
                        st.markdown("**2. Sơ đồ trực quan cơ chế & xử trí:**")
                        render_message_with_diagrams(f"```mermaid\n{pp['mermaid_diagram']}\n```")
                    with st.expander("🔓 Mở rộng 80% kiến thức chuyên sâu (khi đã chắc phần lõi)"):
                        for item in pp.get("expand_80", []):
                            st.markdown(f"- {item}")

            if st.session_state.get("citations"):
                with st.expander("📚 Nguồn tài liệu đối chiếu"):
                    for cit in st.session_state["citations"]:
                        st.write(f"- {cit}")

            for msg in st.session_state.get("chat_history", []):
                with st.chat_message(msg["role"]):
                    if msg["role"] == "assistant":
                        render_message_with_diagrams(msg["content"])
                    else:
                        st.markdown(msg["content"])

            quick_prompt = ""
            if diagram_clicked:
                quick_prompt = f"Hãy vẽ sơ đồ trực quan cơ chế bệnh sinh và lưu đồ chẩn đoán bài {selected_topic['title']} giúp tôi dễ hình dung."
            elif expand_clicked:
                quick_prompt = f"Tôi đã nắm ý chính rồi, hãy mở rộng sang 80% kiến thức nâng cao, thể ít gặp và bẫy đề thi của bài {selected_topic['title']}."

            if st.session_state.get("active_session_id"):
                user_ans = st.chat_input("Hỏi bất kỳ chỗ nào chưa hiểu, yêu cầu vẽ sơ đồ, hoặc trả lời Gia sư...")
                outgoing = quick_prompt or user_ans
                if outgoing:
                    st.session_state["chat_history"].append({"role": "user", "content": outgoing})
                    try:
                        with st.spinner("Gia sư AI đang suy nghĩ & phản hồi..."):
                            turn_res = tutor.conversational_turn(
                                session_id=st.session_state["active_session_id"],
                                subject_id=selected_subject_id,
                                topic_id=sel_topic_id,
                                user_message=outgoing,
                                exam_mode=exam_mode,
                                study_mode="visual_diagram" if diagram_clicked else study_mode,
                                external_excerpt=external_excerpt,
                            )
                        st.session_state["chat_history"].append({"role": "assistant", "content": turn_res["tutor_reply"]})
                        st.session_state["adaptive_profile"] = turn_res["adaptive_profile"]
                        st.rerun()
                    except TutorAIError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý hội thoại: {exc}")
            elif quick_prompt:
                st.info("Hãy bấm **▶️ Bắt đầu / Tiếp tục bài cũ** ở trên trước khi yêu cầu sơ đồ hoặc mở rộng trong chat.")

            if st.session_state.get("last_study_report"):
                rep = st.session_state["last_study_report"]
                st.success(f"### BÁO CÁO BUỔI HỌC — {rep['topic_title']}")
                st.write(f"- **Điểm trung bình:** {rep['average_score']}/10 | **Trạng thái:** {MASTERY_LABELS.get(rep['mastery_state'], rep['mastery_state'])}")
                st.write(f"- **Số lượt đánh giá:** {rep['completed_turns']}")
                st.write(f"- **Điểm cần củng cố:** {', '.join(rep['weak_points']) if rep['weak_points'] else 'Không có'}")
                st.write(f"- **Lịch ôn tiếp theo:** {rep['next_review_date']}")
                st.write(f"- **Mục tiêu buổi sau:** {rep['next_session_goal']}")


# ==============================================================================
# 3. STUDY PLAN
# ==============================================================================
elif menu == "3. Study Plan":
    st.title("📅 Kế hoạch & Lịch ôn thi")
    profile = storage.get_user_profile()
    topics = storage.list_topics(selected_subject_id)

    with st.expander("⚙️ Tạo lịch ôn thi cá nhân hóa (Mốc ngày 24 & 30)", expanded=not bool(planner.list_schedule(selected_subject_id))):
        departments = sorted({get_topic_department(t, selected_subject_id) for t in topics})
        with st.form("plan_gen_form"):
            c1, c2, c3 = st.columns(3)
            theory_d = c1.text_input("Ngày thi Lý thuyết (YYYY-MM-DD)", value=current_subject.get("exam_theory_date") or "2026-12-24")
            practical_d = c2.text_input("Ngày thi Thực hành (YYYY-MM-DD)", value=current_subject.get("exam_practical_date") or "2026-12-30")
            daily_min = c3.number_input("Thời gian học mỗi ngày (phút)", min_value=30, max_value=360, value=int(profile.get("daily_minutes", 90)))
            scope_depts = st.multiselect(
                "🎯 Chọn các Khoa / Nhóm tài liệu thi đợt này:",
                options=departments,
                default=departments,
            )
            specific_topics = st.multiselect(
                "Hoặc chỉ định từng bài cụ thể (để trống = lấy hết các bài trong khoa đã chọn):",
                options=[t["id"] for t in topics],
                format_func=lambda tid: next((f"[{get_topic_department(t, selected_subject_id)}] {t['title']}" for t in topics if t["id"] == tid), tid),
            )
            weak_depts = st.multiselect(
                "⚡ Đánh dấu các Khoa ưu tiên / còn yếu (xếp học sớm nhất):",
                options=departments,
            )
            weak_choices = st.multiselect(
                "Hoặc đánh dấu thêm từng bài cụ thể còn yếu (tùy chọn):",
                options=[t["id"] for t in topics],
                format_func=lambda tid: next((f"[{get_topic_department(t, selected_subject_id)}] {t['title']}" for t in topics if t["id"] == tid), tid),
            )
            exclude_admin = st.checkbox(
                "Tự động bỏ qua file hành chính / đề thi cũ (Báo cáo trực, Bài kiểm tra...)",
                value=True,
            )
            gen_submit = st.form_submit_button("✨ Tạo kế hoạch học tập cá nhân hóa")
            if gen_submit:
                if specific_topics:
                    included_ids = specific_topics
                elif scope_depts:
                    included_ids = [t["id"] for t in topics if get_topic_department(t, selected_subject_id) in scope_depts]
                else:
                    included_ids = [t["id"] for t in topics]
                weak_dept_ids = [t["id"] for t in topics if get_topic_department(t, selected_subject_id) in weak_depts]
                combined_weak_ids = list(dict.fromkeys(weak_dept_ids + weak_choices))
                storage.add_subject(
                    selected_subject_id,
                    current_subject["name"],
                    current_subject.get("description", ""),
                    exam_theory_date=theory_d,
                    exam_practical_date=practical_d,
                )
                storage.update_user_profile(daily_minutes=int(daily_min))
                created = planner.generate_exam_plan(
                    subject_id=selected_subject_id,
                    start_date=date.today(),
                    theory_exam_date=theory_d,
                    practical_exam_date=practical_d,
                    daily_minutes=int(daily_min),
                    weak_topic_ids=combined_weak_ids,
                    included_topic_ids=included_ids,
                    exclude_non_lecture=exclude_admin,
                )
                st.success(f"Đã tạo {len(created)} buổi học theo đúng phạm vi bạn chọn!")
                st.rerun()

    st.subheader("🔄 Báo bận / Điều chỉnh lịch đột xuất")
    with st.form("adjust_form"):
        ac1, ac2, ac3 = st.columns(3)
        adj_date = ac1.date_input("Ngày bị ảnh hưởng", value=date.today())
        adj_min = ac2.number_input("Số phút học được hôm đó (0 = nghỉ)", min_value=0, max_value=240, value=30)
        adj_reason = ac3.text_input("Nguyên nhân", value="Bận trực / công việc đột xuất, chỉ có 30 phút")
        preview_btn = st.form_submit_button("Xem đề xuất điều chỉnh lịch")
        if preview_btn:
            proposal = planner.adjust_schedule(
                subject_id=selected_subject_id,
                target_date=adj_date,
                reason=adj_reason,
                available_minutes_today=int(adj_min),
                daily_cap_minutes=int(profile.get("daily_minutes", 90)),
                apply_changes=False,
            )
            st.session_state["schedule_proposal"] = {
                "proposal": proposal,
                "target_date": adj_date.isoformat(),
                "reason": adj_reason,
                "avail_min": int(adj_min),
            }

    if st.session_state.get("schedule_proposal"):
        sp = st.session_state["schedule_proposal"]
        prop = sp["proposal"]
        st.info(f"**Đề xuất điều chỉnh (Chờ bạn xác nhận trước khi áp dụng)**\n- **Nguyên nhân:** {prop['reason']}")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.write("**1. Nội dung giữ lại hôm nay:**")
            if prop["priority_items"]:
                for p in prop["priority_items"]:
                    st.write(f"- {p['scheduled_date']}: {p['topic_title']} ({p['duration_minutes']}p)")
            else:
                st.caption("Không có buổi học nào trong ngày này hoặc đã chọn nghỉ trọn buổi.")
        with col_p2:
            st.write("**2. Nội dung dời sang buổi khác (không nhồi 1 ngày, không xóa):**")
            if prop["deferred_items"]:
                for d in prop["deferred_items"]:
                    st.write(f"- Chuyển sang {d['new_scheduled_date']}: {d['topic_title']} ({d['duration_minutes']}p)")
            else:
                st.caption("Không có bài nào phải dời sang ngày khác.")
        if st.button("✅ Xác nhận áp dụng lịch mới"):
            planner.adjust_schedule(
                subject_id=selected_subject_id,
                target_date=sp["target_date"],
                reason=sp["reason"],
                available_minutes_today=sp["avail_min"],
                daily_cap_minutes=int(profile.get("daily_minutes", 90)),
                apply_changes=True,
            )
            del st.session_state["schedule_proposal"]
            st.success("Đã cập nhật lịch mới!")
            st.rerun()

    st.subheader("✅ Checklist lịch học")
    sched_items = planner.list_schedule(selected_subject_id, include_completed=True)
    if not sched_items:
        st.info("Chưa có nhiệm vụ nào trong lịch.")
    else:
        topic_lookup = {t["id"]: t for t in topics}
        fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.6])
        depts_in_sched = sorted({get_topic_department(topic_lookup[it["topic_id"]], selected_subject_id) for it in sched_items if it["topic_id"] in topic_lookup})
        chk_dept = fc1.selectbox("Lọc Khoa:", ["Tất cả"] + depts_in_sched, key="chk_dept")
        chk_status = fc2.selectbox("Trạng thái:", ["Tất cả", "Chưa xong", "Đã xong"], key="chk_status")
        chk_query = fc3.text_input("Tìm bài trong lịch:", placeholder="Gõ tên bài...", key="chk_q").strip().lower()

        for it in sched_items:
            t_obj = topic_lookup.get(it["topic_id"], {})
            dept = get_topic_department(t_obj, selected_subject_id) if t_obj else "Khác"
            if chk_dept != "Tất cả" and dept != chk_dept:
                continue
            if chk_status == "Chưa xong" and it["status"] != "pending":
                continue
            if chk_status == "Đã xong" and it["status"] != "completed":
                continue
            title_txt = it.get("topic_title") or it["topic_id"]
            if chk_query and chk_query not in title_txt.lower():
                continue

            cols = st.columns([1.1, 2.8, 1.1, 1.0, 1.0])
            cols[0].write(f"**{it['scheduled_date']}**")
            cols[1].write(f"`{dept}` {title_txt} ({it['duration_minutes']}p)")
            cols[2].write(STATUS_LABELS.get(it["status"], it["status"]))
            if cols[3].button("▶️ Học", key=f"go_{it['id']}", use_container_width=True):
                target_mode = "practical_case" if it["session_type"] == "practical_case" else "theory_mcq"
                jump_to_study_room(it["topic_id"], target_mode)
            if it["status"] != "completed":
                if cols[4].button("Xong", key=f"done_{it['id']}", use_container_width=True):
                    planner.update_schedule_status(it["id"], "completed")
                    st.rerun()


# ==============================================================================
# 4. QUIZ (TRẮC NGHIỆM A/B/C/D & CA LÂM SÀNG)
# ==============================================================================
elif menu == "4. Quiz":
    st.title("📝 Luyện đề Trắc nghiệm & Ca lâm sàng")
    topics = storage.list_topics(selected_subject_id)
    if not topics:
        st.warning("Chưa có bài học để tạo đề kiểm tra.")
    else:
        filtered_q_topics = filter_topics_ui(topics, selected_subject_id, "qz")
        if not filtered_q_topics:
            st.info("Không tìm thấy bài học phù hợp bộ lọc.")
        else:
            topic_map = {t["id"]: t for t in filtered_q_topics}
            c1, c2, c3 = st.columns([2, 1.3, 0.8])
            q_topic_id = c1.selectbox(
                "Chọn chủ đề kiểm tra:",
                options=[t["id"] for t in filtered_q_topics],
                format_func=lambda tid: f"[{get_topic_department(topic_map[tid], selected_subject_id)}] {topic_map[tid]['title']}",
            )
            q_mode = c2.selectbox(
                "Hình thức đề:",
                options=["theory_mcq", "practical_case"],
                format_func=lambda m: "Trắc nghiệm A/B/C/D (Ngày 24)" if m == "theory_mcq" else "Ca lâm sàng thực hành (Ngày 30)",
            )
            num_qs = c3.selectbox("Số câu:", options=[3, 5, 10], index=1)

            if st.button("🎯 Tạo bộ câu hỏi trắc nghiệm mới"):
                try:
                    with st.spinner(f"Đang tạo {num_qs} câu hỏi từ tài liệu Ngoại khoa..."):
                        quiz_pack = tutor.generate_mcq_quiz(
                            subject_id=selected_subject_id,
                            topic_id=q_topic_id,
                            num_questions=int(num_qs),
                            mode=q_mode,
                        )
                    st.session_state["mcq_pack"] = quiz_pack
                    st.session_state["mcq_result"] = None
                except TutorAIError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Không thể tạo đề trắc nghiệm: {exc}")

            pack = st.session_state.get("mcq_pack")
            if pack and pack.get("questions"):
                st.markdown(f"#### Chủ đề: {pack['topic']['title']} ({len(pack['questions'])} câu)")
                if pack.get("citations"):
                    with st.expander("📚 Tài liệu đối chiếu"):
                        for cit in pack["citations"]:
                            st.write(f"- {cit}")

                with st.form("mcq_answer_form"):
                    user_choices: Dict[int, str] = {}
                    for q in pack["questions"]:
                        st.markdown(f"**Câu {q['index']}. {q['question']}**")
                        opts = q["options"]
                        choice = st.radio(
                            f"Chọn đáp án câu {q['index']}:",
                            options=["A", "B", "C", "D"],
                            format_func=lambda k, o=opts: f"{k}. {o[k]}",
                            key=f"mcq_radio_{q['index']}",
                            label_visibility="collapsed",
                        )
                        user_choices[q["index"]] = choice
                        st.markdown("---")
                    submitted_mcq = st.form_submit_button("✅ Nộp bài & Chấm điểm ngay")
                    if submitted_mcq:
                        res = tutor.submit_mcq_answers(
                            subject_id=selected_subject_id,
                            topic_id=pack["topic"]["id"],
                            questions=pack["questions"],
                            user_choices=user_choices,
                            mode=pack["mode"],
                        )
                        st.session_state["mcq_result"] = res
                        auto_sync_cloud_backup(cfg, storage)

            mcq_res = st.session_state.get("mcq_result")
            if mcq_res:
                st.success(f"### Kết quả: Đúng {mcq_res['correct_count']}/{mcq_res['total']} câu — Điểm: {mcq_res['score_10']}/10")
                for d in mcq_res["details"]:
                    if d["is_correct"]:
                        st.success(f"✅ **Câu {d['index']} (Đúng — {d['chosen']})**: {d['explanation']}")
                    else:
                        st.error(f"❌ **Câu {d['index']} (Bạn chọn {d['chosen']} | Đáp án đúng: {d['correct_option']})**")
                        st.write(f"- **Giải thích:** {d['explanation']}")
                        if d.get("distractor_notes"):
                            st.caption(f"- **Phân tích đáp án nhiễu:** {d['distractor_notes']}")


# ==============================================================================
# 5. PROGRESS
# ==============================================================================
elif menu == "5. Progress":
    st.title("📈 Tiến độ nắm vững & Lỗ hổng kiến thức")
    topics = storage.list_topics(selected_subject_id)
    topic_lookup = {t["id"]: t for t in topics}
    sem_rows = memory.list_semantic_states(selected_subject_id)

    fc1, fc2, fc3 = st.columns([1.4, 1.6, 1.0])
    depts = sorted({get_topic_department(t, selected_subject_id) for t in topics})
    p_dept = fc1.selectbox("Lọc theo Khoa:", ["Tất cả các Khoa"] + depts, key="prog_dept")
    p_query = fc2.text_input("Tìm bài học:", placeholder="Nhập tên bài...", key="prog_q").strip().lower()
    only_started = fc3.checkbox("Chỉ hiện bài đã học", value=False)

    filtered_rows = []
    for r in sem_rows:
        t_obj = topic_lookup.get(r["topic_id"], {})
        dept = get_topic_department(t_obj, selected_subject_id) if t_obj else "Khác"
        if p_dept != "Tất cả các Khoa" and dept != p_dept:
            continue
        if p_query and p_query not in r["topic_title"].lower():
            continue
        if only_started and r["mastery_state"] == "NOT_LEARNED":
            continue
        filtered_rows.append(
            {
                "Khoa": dept,
                "Chủ đề": r["topic_title"],
                "Nguồn": SOURCE_LABELS.get(r["source_type"], r["source_type"]),
                "Mức nắm vững": MASTERY_LABELS.get(r["mastery_state"], r["mastery_state"]),
                "Hiểu": r["understanding_score"],
                "Tự nhớ": r["retrieval_score"],
                "Giải thích": r["explanation_score"],
                "Vận dụng": r["application_score"],
                "Lượt kiểm chứng": r["evidence_count"],
            }
        )

    st.subheader(f"Bảng đánh giá năng lực ({len(filtered_rows)} bài)")
    if filtered_rows:
        st.dataframe(filtered_rows, use_container_width=True, hide_index=True)
    else:
        st.info("Chưa có dữ liệu khớp bộ lọc. Hãy bắt đầu học trong **2. Study Room** hoặc làm đề trong **4. Quiz**.")

    st.subheader("⚠️ Các lỗi sai lặp lại cần lưu ý")
    errs = memory.get_all_errors(selected_subject_id)
    if errs:
        for e in errs:
            st.write(f"- **{e['error_type']}** (Lặp {e['occurrence_count']} lần): {e['description']}")
    else:
        st.write("Chưa ghi nhận lỗi sai nào.")

    if st.button("🔍 Quét bài có nguy cơ quên & Xếp lịch ôn"):
        scheduled = planner.sync_decay_reviews(selected_subject_id)
        if scheduled:
            st.warning(f"Đã xếp lịch ôn cho {len(scheduled)} bài có dấu hiệu giảm trí nhớ.")
        else:
            st.success("Chưa phát hiện bài nào bị suy giảm trí nhớ quá ngưỡng.")


# ==============================================================================
# 6. MEMORY
# ==============================================================================
elif menu == "6. Memory":
    st.title("🧠 Trí nhớ học tập & Sao lưu dữ liệu")
    t1, t2, t3, t4 = st.tabs(
        [
            "1. Nhật ký học tập",
            "2. Thói quen & Phong cách học",
            "3. Sao lưu & Đồng bộ GitHub",
            "4. Nguyên tắc gia sư",
        ]
    )

    with t1:
        episodes = memory.get_recent_episodes(selected_subject_id, limit=20)
        if episodes:
            for ep in episodes:
                status_icon = "✅" if ep["is_correct"] else "❌"
                st.write(f"{status_icon} **{ep['created_at'][:16]}** — {ep['question'][:140]}")
                st.caption(f"Trả lời: {ep['user_answer'][:150]} | Lỗi: {ep['error_type'] or 'Không'}")
        else:
            st.info("Chưa có nhật ký trả lời câu hỏi nào.")

    with t2:
        procs = memory.get_procedural_profiles(selected_subject_id)
        if procs:
            for p in procs:
                mode_vn = "Lý thuyết Trắc nghiệm" if p["pattern_key"] == "theory_mcq" else "Thực hành Lâm sàng"
                st.write(
                    f"- Chế độ **{mode_vn}** (Quan sát: {p['observation_count']} lần) | "
                    f"Mức gợi ý phù hợp: {p['recommended_hint_level']}/3 | "
                    f"Lỗi hay gặp: {p['thinking_error_pattern'] or 'Chưa ghi nhận'}"
                )
        else:
            st.info("Hệ thống sẽ tự tổng hợp thói quen học tập sau ít nhất 2 lượt đánh giá.")

    with t3:
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("💾 Tạo bản sao lưu trên máy ngay"):
                res = storage.create_local_backup(tag="manual")
                st.success(f"Đã tạo bản sao lưu: `{Path(res['file_path']).name}`")
        with col_b2:
            if st.button("☁️ Sao lưu & Đẩy lên GitHub riêng tư"):
                res = storage.create_local_backup(tag="cloud_sync")
                push_res = storage.push_backup_to_github(
                    backup_file=Path(res["file_path"]),
                    repo=cfg.github_backup_repo or cfg.github_kb_repo,
                    token=cfg.github_token,
                    branch=cfg.github_backup_branch,
                    remote_dir=cfg.github_backup_path,
                )
                if push_res["status"] == "synced":
                    st.success(push_res["message"])
                else:
                    st.warning(push_res["message"])

        st.subheader("Khôi phục dữ liệu từ bản sao lưu")
        backup_files = sorted(cfg.backups_dir.glob("*.json"), reverse=True)
        if backup_files:
            sel_bkp = st.selectbox("Chọn file sao lưu:", options=[str(p) for p in backup_files], format_func=lambda p: Path(p).name)
            force_overwrite = st.checkbox("Cho phép ghi đè nếu dữ liệu hiện tại mới hơn bản sao lưu")
            if st.button("♻️ Khôi phục dữ liệu"):
                r = storage.restore_local_backup(Path(sel_bkp), allow_overwrite_newer=force_overwrite)
                if r["status"] == "conflict":
                    st.error(r["message"])
                else:
                    st.success(f"Đã khôi phục thành công (đã lưu sẵn bản dự phòng an toàn `{Path(r['safety_backup']).name}`).")

    with t4:
        st.subheader("10 Nguyên tắc bất biến của Gia sư AI")
        for rule in AGENT_CONSTITUTION:
            st.markdown(f"- {rule}")


# ==============================================================================
# 7. KNOWLEDGE BASE
# ==============================================================================
elif menu == "7. Knowledge Base":
    st.title("📚 Kho tài liệu & Cấu hình kết nối")

    with st.expander("🔑 Cấu hình Gemini AI & GitHub Private Repo", expanded=not bool(cfg.gemini_api_key)):
        model_options = list(SUPPORTED_GEMINI_MODELS)
        if cfg.gemini_model and cfg.gemini_model not in model_options:
            model_options.insert(0, cfg.gemini_model)
        default_model_idx = model_options.index(cfg.gemini_model) if cfg.gemini_model in model_options else 0

        with st.form("env_form"):
            g_key = st.text_input("Gemini API Key (miễn phí từ Google AI Studio)", value=cfg.gemini_api_key, type="password")
            g_model = st.selectbox("Mô hình AI Gemini:", options=model_options, index=default_model_idx)
            gh_repo = st.text_input("Link hoặc tên Repo GitHub Ngoại khoa (VD: username/ngoai-khoa-db)", value=cfg.github_kb_repo)
            gh_branch = st.text_input("Nhánh (Branch, thường là main)", value=cfg.github_kb_branch)
            gh_path = st.text_input("Thư mục con trong repo (để trống nếu lấy toàn bộ repo)", value=cfg.github_kb_path)
            gh_bkp_repo = st.text_input("Repo GitHub Sao lưu riêng tư (để trống sẽ dùng chung repo trên)", value=cfg.github_backup_repo)
            gh_tok = st.text_input("GitHub Fine-Grained Token (dùng cho repo Private)", value=cfg.github_token, type="password")
            if st.form_submit_button("💾 Lưu cấu hình (.env)"):
                cfg.save_env_updates(
                    {
                        "GEMINI_API_KEY": g_key,
                        "GEMINI_MODEL": g_model or DEFAULT_GEMINI_MODEL,
                        "GITHUB_KB_REPO": gh_repo,
                        "GITHUB_KB_BRANCH": gh_branch,
                        "GITHUB_KB_PATH": gh_path,
                        "GITHUB_BACKUP_REPO": gh_bkp_repo,
                        "GITHUB_TOKEN": gh_tok,
                    }
                )
                st.success("Đã lưu cấu hình an toàn vào file .env trên máy!")
                st.rerun()

        if st.button("🔌 Kiểm tra kết nối AI thực tế ngay"):
            if not cfg.gemini_api_key:
                st.warning("Bạn chưa nhập Gemini API Key.")
            else:
                with st.spinner(f"Đang kiểm tra kết nối tới `{cfg.gemini_model}`..."):
                    ok, msg = GeminiLLMClient(cfg.gemini_api_key, cfg.gemini_model).test_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.subheader("🔄 Đồng bộ bài học từ GitHub")
        if st.button("⬇️ Tải & Cập nhật bài học Markdown từ GitHub"):
            sync_res = knowledge.sync_from_github(
                subject_id=selected_subject_id,
                repo=cfg.github_kb_repo,
                token=cfg.github_token,
                branch=cfg.github_kb_branch,
                subdir=cfg.github_kb_path,
            )
            if sync_res["status"] == "synced":
                st.success(sync_res["message"])
            else:
                st.warning(sync_res["message"])

        if st.button("📂 Quét lại thư mục tài liệu trên máy"):
            loc = knowledge.sync_local_markdown(selected_subject_id)
            st.info(f"Đã lập chỉ mục {loc['files_indexed']} file ({loc['chunks_indexed']} đoạn kiến thức).")

    with col_k2:
        st.subheader("📝 Nhập mục lục Đề cương ngoài")
        ext_text = st.text_area(
            "Nhập tên các bài trong đề cương giấy/PDF bên ngoài (mỗi bài 1 dòng):",
            height=130,
            placeholder="Ví dụ:\nViêm ruột thừa cấp\nTắc ruột cơ học\nThủng ổ loét dạ dày - tá tràng",
        )
        if st.button("➕ Thêm vào danh sách Đề cương ngoài"):
            lines = [ln.strip() for ln in ext_text.splitlines() if ln.strip()]
            added = knowledge.register_external_guide_topics(selected_subject_id, lines)
            st.success(f"Đã thêm {len(added)} bài vào mục Đề cương ngoài!")
            st.rerun()

    st.subheader("➕ Thêm môn học mới (cho các kỳ thi sau)")
    with st.form("new_subject_form"):
        ns1, ns2, ns3 = st.columns(3)
        new_sid = ns1.text_input("Mã môn (không dấu, VD: noi_khoa)")
        new_sname = ns2.text_input("Tên môn (VD: Nội khoa)")
        new_sdesc = ns3.text_input("Mô tả ngắn", value="Môn Y khoa bổ sung")
        if st.form_submit_button("Thêm môn học"):
            if new_sid.strip() and new_sname.strip():
                storage.add_subject(new_sid, new_sname, new_sdesc)
                knowledge.get_subject_dir(new_sid.strip().lower().replace(" ", "_"))
                st.success(f"Đã thêm môn {new_sname}!")
                st.rerun()

    st.subheader("📑 Danh sách tài liệu theo từng Khoa")
    all_kb_topics = storage.list_topics(selected_subject_id)
    filtered_kb = filter_topics_ui(all_kb_topics, selected_subject_id, "kb")
    grouped_kb: Dict[str, List[Dict]] = {}
    for t in filtered_kb:
        grouped_kb.setdefault(get_topic_department(t, selected_subject_id), []).append(t)

    for dept, items in sorted(grouped_kb.items()):
        with st.expander(f"📁 {dept} ({len(items)} bài)", expanded=(len(grouped_kb) <= 2)):
            for t in items:
                badge = "Đề cương ngoài" if t["source_type"] == "external_guide" else "Tài liệu Khoa"
                st.write(f"- **{t['title']}** ({badge})")
