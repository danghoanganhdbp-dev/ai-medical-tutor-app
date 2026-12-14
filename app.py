"""AI MEDICAL TUTOR V2.0 — Study Room đa phương thức, Streaming & Persistent Chat History."""

from __future__ import annotations

import base64
from datetime import date, datetime
import html
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import streamlit as st
import streamlit.components.v1 as components

from src.chat_engine import ChatEngine
from src.config import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_URL, SUPPORTED_GEMINI_MODELS, AppConfig
from src.constitution import AGENT_CONSTITUTION, SAFETY_DISCLAIMER, STUDY_MODES
from src.conversation import ConversationStore
from src.gemini_bridge import build_gemini_handoff_prompt, ingest_gemini_session_result
from src.knowledge import KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.multimodal import (
    extract_document_attachment,
    prepare_image_attachment,
    sanitize_svg,
)
from src.planner import LearningPlanner, is_lecture_topic
from src.storage import HybridStorage
from src.theme import inject_pro_theme, render_brand_header
from src.tutor import (
    AITutorOrchestrator,
    GeminiLLMClient,
    RuleBasedFallbackClient,
    TutorAIError,
)


st.set_page_config(
    page_title="AI Medical Tutor V2.0",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_pro_theme()

MASTERY_LABELS = {
    "NOT_LEARNED": "Chưa học",
    "INTRODUCED": "Mới tiếp cận",
    "UNDERSTOOD": "Đã hiểu",
    "RETRIEVABLE": "Tự nhớ được",
    "APPLICABLE": "Vận dụng được",
    "MASTERED": "Thành thạo",
}

STATUS_LABELS = {
    "pending": "Chưa xong",
    "completed": "Đã xong",
    "deferred": "Đã dời",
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


def jump_to_study_room(
    topic_id: str = "",
    exam_mode: str = "theory_mcq",
    conversation_id: str = "",
    active_mode: str = "chat",
    schedule_id: str = "",
) -> None:
    """Navigate directly to Study Room with optional topic, schedule item, or saved conversation."""
    st.session_state["pending_nav_menu"] = "Phòng học"
    if conversation_id:
        st.session_state["active_conv_id"] = conversation_id
    if schedule_id:
        st.session_state["jump_schedule_id"] = schedule_id
    if topic_id:
        st.session_state["jump_topic_id"] = topic_id
        st.session_state["jump_exam_mode"] = exam_mode
        st.session_state["jump_active_mode"] = active_mode
        st.session_state["auto_start_jump"] = active_mode == "tutor"
    st.rerun()


def render_copy_button(text: str, label: str, key: str, primary: bool = True) -> None:
    """Render a prominent 1-click clipboard copy button compatible with Windows Chrome and iPhone Safari."""
    safe_key = re.sub(r"[^a-zA-Z0-9_-]", "_", key)
    safe_label = html.escape(label)
    js_payload = json.dumps(text).replace("</", "<\\/")
    bg = "#E4E4E7" if primary else "#181B22"
    fg = "#0D0E11" if primary else "#ECEEF2"
    border = "#E4E4E7" if primary else "rgba(255,255,255,0.16)"
    weight = "600" if primary else "500"
    components.html(
        f"""
        <style>
          html, body {{ margin: 0; padding: 0; background: transparent; font-family: 'Inter', 'Be Vietnam Pro', system-ui, sans-serif; }}
          .cp-btn {{
            width: 100%; height: 42px; border-radius: 8px; border: 1px solid {border};
            background: {bg}; color: {fg}; font-size: 14px; font-weight: {weight};
            cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px;
            transition: border-color 0.15s ease, opacity 0.15s ease; box-sizing: border-box;
          }}
          .cp-btn:hover {{ opacity: 0.92; }}
          .cp-btn.ok {{ border-color: #22C55E !important; background: #14281D !important; color: #86EFAC !important; }}
        </style>
        <button id="btn_{safe_key}" class="cp-btn" type="button">{safe_label}</button>
        <script>
          const btn = document.getElementById("btn_{safe_key}");
          const payload = {js_payload};
          const defaultLabel = {json.dumps(label).replace("</", "<\\/")};
          function fallbackCopy(str) {{
            const ta = document.createElement("textarea");
            ta.value = str;
            ta.setAttribute("readonly", "");
            ta.style.position = "fixed";
            ta.style.top = "-9999px";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            ta.setSelectionRange(0, str.length);
            let ok = false;
            try {{ ok = document.execCommand("copy"); }} catch (e) {{ ok = false; }}
            document.body.removeChild(ta);
            return ok;
          }}
          btn.addEventListener("click", async () => {{
            let copied = false;
            try {{
              if (navigator.clipboard && window.isSecureContext) {{
                await navigator.clipboard.writeText(payload);
                copied = true;
              }}
            }} catch (e) {{ copied = false; }}
            if (!copied) {{
              copied = fallbackCopy(payload);
            }}
            if (copied) {{
              btn.classList.add("ok");
              btn.textContent = "✓ Đã sao chép!";
              setTimeout(() => {{
                btn.classList.remove("ok");
                btn.textContent = defaultLabel;
              }}, 2500);
            }} else {{
              btn.textContent = "Hãy bấm Copy ở khung xem trước bên dưới";
            }}
          }});
        </script>
        """,
        height=48,
    )


def render_message_with_diagrams(content: str) -> None:
    """Render Markdown prose, tables, LaTeX, Mermaid diagrams, and sanitized SVG blocks."""
    pattern = r"```(mermaid|svg)\s*(.*?)```"
    parts = re.split(pattern, content or "", flags=re.S | re.I)
    i = 0
    while i < len(parts):
        text_chunk = parts[i]
        if text_chunk.strip():
            st.markdown(text_chunk)
        if i + 2 < len(parts):
            kind = parts[i + 1].lower()
            code = parts[i + 2].strip()
            if kind == "mermaid" and code:
                escaped = html.escape(code)
                line_cnt = max(6, len(code.splitlines()))
                height = min(560, max(240, line_cnt * 34 + 60))
                components.html(
                    f"""
                    <div style="background:#14161B;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:14px;overflow-x:auto;">
                      <pre class="mermaid" style="margin:0;text-align:center;">{escaped}</pre>
                    </div>
                    <script type="module">
                      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
                      mermaid.initialize({{ startOnLoad: true, theme: 'dark', securityLevel: 'loose' }});
                    </script>
                    """,
                    height=height,
                    scrolling=True,
                )
            elif kind == "svg" and code:
                safe_svg = sanitize_svg(code)
                components.html(
                    f"""
                    <div style="background:#14161B;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:14px;text-align:center;overflow-x:auto;">
                      {safe_svg}
                    </div>
                    """,
                    height=380,
                    scrolling=True,
                )
        i += 3


def filter_topics_ui(
    topics: List[Dict],
    subject_id: str,
    key_prefix: str,
    show_search: bool = True,
) -> List[Dict]:
    """Reusable department + keyword filter bar."""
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


def auto_sync_cloud_backup(cfg: AppConfig, storage: HybridStorage, force: bool = False) -> None:
    """Debounced cloud backup to GitHub Private Repo (runs every 3 messages or when forced)."""
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    if not (cfg.github_token and target_repo):
        return
    pending_cnt = int(st.session_state.get("unsynced_msg_count", 0))
    if not force and pending_cnt < 3:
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
            st.session_state["unsynced_msg_count"] = 0
            st.toast("Đã đồng bộ tiến độ & hội thoại lên GitHub!", icon="☁️")
    except Exception:
        pass


@st.cache_resource
def get_core_services():
    """Cached initialization so Streamlit reruns take milliseconds instead of ~17 seconds."""
    cfg = AppConfig.load()
    storage = HybridStorage(cfg.db_path, cfg.backups_dir)
    memory = MemoryOrchestrator(storage)
    knowledge = KnowledgeEngine(storage, cfg.knowledge_dir)
    if storage.list_topics("ngoai_khoa"):
        knowledge.load_ram_index_only("ngoai_khoa")
    else:
        knowledge.sync_local_markdown("ngoai_khoa")
    planner = LearningPlanner(storage, memory)
    conv_store = ConversationStore(storage)
    llm_client = (
        GeminiLLMClient(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
        if cfg.gemini_api_key
        else RuleBasedFallbackClient()
    )
    tutor = AITutorOrchestrator(storage, memory, knowledge, planner, llm_client=llm_client)
    chat_engine = ChatEngine(knowledge, memory, conv_store, llm_client=llm_client)
    return cfg, storage, memory, knowledge, planner, conv_store, tutor, chat_engine


cfg, storage, memory, knowledge, planner, conv_store, tutor, chat_engine = get_core_services()

# Auto-pull latest backup & Markdown KB on fresh Cloud/Mobile session
if not st.session_state.get("cloud_bootstrapped"):
    st.session_state["cloud_bootstrapped"] = True
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    if cfg.github_token and target_repo and storage.is_pristine_seed():
        pull_res = storage.pull_latest_backup_from_github(
            repo=target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
        )
        if pull_res.get("status") == "restored":
            st.toast("Đã tự động khôi phục lịch sử học từ GitHub!", icon="☁️")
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
st.sidebar.markdown("### AI Medical Tutor")
st.sidebar.caption(f"{current_subject['name'] if False else 'V2.0'} · Minimalist")

subjects = storage.list_subjects()
subject_names = {s["id"]: s["name"] for s in subjects}
selected_subject_id = st.sidebar.selectbox(
    "Môn học hiện tại",
    options=[s["id"] for s in subjects],
    format_func=lambda sid: subject_names.get(sid, sid),
)
current_subject = next(s for s in subjects if s["id"] == selected_subject_id)

if cfg.gemini_api_key:
    st.sidebar.caption(f"Mô hình AI: `{cfg.gemini_model}`")
else:
    st.sidebar.warning("Chưa nhập Gemini API Key (Chế độ Offline)")

menu = st.sidebar.radio(
    "Điều hướng",
    [
        "Tổng quan",
        "Phòng học",
        "Kế hoạch ôn thi",
        "Luyện trắc nghiệm",
        "Tiến độ",
        "Trí nhớ & Sao lưu",
        "Kho tài liệu",
    ],
    key="nav_menu",
)

# Sidebar Conversation History when in Study Room
if menu == "Phòng học":
    st.sidebar.markdown("---")
    st.sidebar.caption("HỘI THOẠI GẦN ĐÂY")
    if st.sidebar.button("+ Cuộc trò chuyện mới", use_container_width=True):
        new_conv = conv_store.create_conversation(
            subject_id=selected_subject_id,
            title="Cuộc trò chuyện mới",
            active_mode="chat",
        )
        st.session_state["active_conv_id"] = new_conv["id"]
        st.session_state["active_tutor_session_id"] = None
        st.rerun()

    conv_search = st.sidebar.text_input("Tìm hội thoại", placeholder="Tên bài hoặc nội dung...", key="sb_conv_q", label_visibility="collapsed")
    convs = conv_store.list_conversations(selected_subject_id, search_query=conv_search, limit=25)
    for c in convs:
        pin_tag = "[Ghim] " if c["is_pinned"] else ""
        is_active = c["id"] == st.session_state.get("active_conv_id")
        btn_label = f"{pin_tag}{c['title'][:26]}"
        if st.sidebar.button(
            btn_label,
            key=f"sel_conv_{c['id']}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_conv_id"] = c["id"]
            st.session_state["active_tutor_session_id"] = None
            st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(SAFETY_DISCLAIMER)


# ==============================================================================
# 1. DASHBOARD
# ==============================================================================
if menu == "Tổng quan":
    render_brand_header(
        f"Tổng quan ôn thi — {current_subject['name']}",
        "Theo dõi tiến độ từng chuyên khoa, mốc thi và tiếp tục mạch học gần nhất",
        "V2.0",
    )
    today = date.today()
    topics = storage.list_topics(selected_subject_id)
    topic_lookup = {t["id"]: t for t in topics}
    sem_list = memory.list_semantic_states(selected_subject_id)
    sem_by_topic = {s["topic_id"]: s for s in sem_list}
    mastered_cnt = sum(1 for s in sem_list if s["mastery_state"] == "MASTERED")
    learned_cnt = sum(1 for s in sem_list if s["mastery_state"] != "NOT_LEARNED")
    decayed = memory.detect_retrieval_decay(selected_subject_id)
    pending_sched = planner.list_schedule(selected_subject_id, include_completed=False)

    # 2-Card Quick Action Row: Continue Paused Lesson vs Next Topic in Study Plan (Section 3 -> 1 -> 2)
    latest_conv = conv_store.get_latest_active_conversation(selected_subject_id)
    next_plan_item = None
    if pending_sched:
        cur_topic_id = latest_conv.get("topic_id", "") if latest_conv else ""
        next_plan_item = next(
            (it for it in pending_sched if cur_topic_id and it["topic_id"] != cur_topic_id),
            pending_sched[0],
        )

    col_cont, col_next = st.columns(2)
    with col_cont:
        with st.container(border=True):
            st.caption("TIẾP TỤC BÀI ĐANG DỞ")
            if latest_conv:
                msgs = conv_store.list_messages(latest_conv["id"], limit=50)
                last_msg = msgs[-1] if msgs else None
                chk = latest_conv.get("checkpoint") or {}
                mode_labels = {
                    "chat": "Chat tự do",
                    "tutor": "Gia sư (Tutor)",
                    "gemini_bridge": "Gemini thật",
                }
                mode_badge = mode_labels.get(latest_conv["active_mode"], latest_conv["active_mode"])
                st.subheader(latest_conv["title"])
                st.caption(f"{mode_badge} · {len(msgs)} ghi nhận · Cập nhật {latest_conv['updated_at'][:16].replace('T', ' ')}")
                paused_txt = chk.get("paused_at") or chk.get("current_question") or ""
                if paused_txt:
                    st.write(f"Đang dở tại: {str(paused_txt)[:160]}")
                elif chk.get("goal"):
                    st.write(f"Mục tiêu: {chk['goal']}")
                elif last_msg:
                    preview = last_msg["content"].replace("\n", " ")[:150]
                    st.write(f"_{preview}..._")
                if chk.get("next_step"):
                    st.caption(f"Bước tiếp theo: {str(chk['next_step'])[:120]}")
                if st.button("Tiếp tục bài này", key="dash_cont_btn", type="primary", use_container_width=True):
                    jump_to_study_room(conversation_id=latest_conv["id"])
            else:
                st.subheader("Chưa có buổi học nào")
                st.caption("Chọn bài kế tiếp bên phải hoặc mở Phòng học để bắt đầu.")

    with col_next:
        with st.container(border=True):
            st.caption("BÀI KẾ TIẾP THEO PLAN (MỤC 3)")
            if next_plan_item:
                np_topic = topic_lookup.get(next_plan_item["topic_id"], {})
                np_dept = get_topic_department(np_topic, selected_subject_id) if np_topic else "Ngoại khoa"
                np_title = next_plan_item.get("topic_title") or np_topic.get("title") or next_plan_item["topic_id"]
                np_mode_lbl = "Thực hành (Ngày 30)" if next_plan_item["session_type"] == "practical_case" else "Lý thuyết (Ngày 24)"
                st.subheader(np_title)
                st.caption(f"{next_plan_item['scheduled_date']} · {np_dept} · {np_mode_lbl} · {next_plan_item['duration_minutes']} phút")
                st.write(f"Mục tiêu: {next_plan_item.get('goal') or np_title}")
                if st.button("Qua bài này theo Plan", key="dash_next_plan_btn", type="primary", use_container_width=True):
                    target_mode = "practical_case" if next_plan_item["session_type"] == "practical_case" else "theory_mcq"
                    jump_to_study_room(
                        topic_id=next_plan_item["topic_id"],
                        exam_mode=target_mode,
                        active_mode="gemini_bridge",
                        schedule_id=next_plan_item["id"],
                    )
            else:
                st.subheader("Chưa có lịch ôn thi")
                st.caption("Hãy vào mục Kế hoạch ôn thi (Mục 3) để chọn các khoa thi đợt này.")

    def days_left(date_str: str) -> str:
        if not date_str:
            return "Chưa đặt"
        try:
            d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
            diff = (d - today).days
            return f"{diff} ngày ({d.strftime('%d/%m')})" if diff >= 0 else f"Đã qua ({d.strftime('%d/%m')})"
        except ValueError:
            return date_str

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Thi Lý thuyết", days_left(current_subject.get("exam_theory_date", "")))
    c2.metric("Thi Thực hành", days_left(current_subject.get("exam_practical_date", "")))
    c3.metric("Đã học / Thành thạo", f"{learned_cnt} / {mastered_cnt} bài")
    c4.metric("Nhiệm vụ còn lại", f"{len(pending_sched)} buổi")

    st.subheader("Nhiệm vụ hôm nay & sắp tới")
    if not pending_sched:
        st.info("Chưa có lịch học. Hãy vào mục Kế hoạch ôn thi để chọn các khoa thi đợt này.")
    else:
        for item in pending_sched[:6]:
            t_obj = topic_lookup.get(item["topic_id"], {})
            dept = get_topic_department(t_obj, selected_subject_id) if t_obj else ""
            mode_lbl = "Lý thuyết" if item["session_type"] != "practical_case" else "Thực hành"
            col_a, col_b = st.columns([4.5, 1])
            with col_a:
                st.write(
                    f"- **{item['scheduled_date']}** · `{dept}` · **{item.get('topic_title') or item['topic_id']}** "
                    f"({item['duration_minutes']} phút · {mode_lbl})"
                )
            with col_b:
                if st.button("Học ngay", key=f"dash_go_{item['id']}", use_container_width=True):
                    target_mode = "practical_case" if item["session_type"] == "practical_case" else "theory_mcq"
                    jump_to_study_room(
                        topic_id=item["topic_id"],
                        exam_mode=target_mode,
                        active_mode="gemini_bridge",
                        schedule_id=item["id"],
                    )

    if topics:
        st.subheader("Tiến độ theo từng Khoa")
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
# 2. STUDY ROOM V2.0 (NATURAL CHAT + TUTOR + STREAMING + MULTIMODAL)
# ==============================================================================
elif menu == "Phòng học":
    topics = storage.list_topics(selected_subject_id)
    topic_by_id = {t["id"]: t for t in topics}

    # Handle jump from Dashboard / Study Plan or auto-restore latest conversation
    jump_tid = st.session_state.pop("jump_topic_id", None)
    jump_exam_mode = st.session_state.pop("jump_exam_mode", "theory_mcq")
    jump_active_mode = st.session_state.pop("jump_active_mode", None)
    jump_schedule_id = st.session_state.pop("jump_schedule_id", None)
    auto_start_jump = st.session_state.pop("auto_start_jump", False)
    if jump_schedule_id is not None:
        st.session_state["active_schedule_id"] = jump_schedule_id

    if jump_tid and jump_tid in topic_by_id:
        t_obj = topic_by_id[jump_tid]
        existing_convs = [c for c in conv_store.list_conversations(selected_subject_id) if c.get("topic_id") == jump_tid]
        if existing_convs:
            active_conv = existing_convs[0]
            conv_store.update_mode_and_topic(active_conv["id"], active_mode=jump_active_mode or active_conv["active_mode"])
        else:
            active_conv = conv_store.create_conversation(
                subject_id=selected_subject_id,
                topic_id=jump_tid,
                title=t_obj["title"],
                active_mode=jump_active_mode or "chat",
            )
        st.session_state["active_conv_id"] = active_conv["id"]
        if jump_active_mode:
            st.session_state[f"mode_radio_{active_conv['id']}"] = jump_active_mode
    else:
        active_conv_id = st.session_state.get("active_conv_id")
        active_conv = conv_store.get_conversation(active_conv_id) if active_conv_id else None
        if not active_conv or active_conv["subject_id"] != selected_subject_id:
            active_conv = conv_store.get_latest_active_conversation(selected_subject_id)
            if not active_conv:
                active_conv = conv_store.create_conversation(
                    subject_id=selected_subject_id,
                    title="Học Ngoại khoa tự do",
                    active_mode="chat",
                )
            st.session_state["active_conv_id"] = active_conv["id"]

    active_conv = conv_store.get_conversation(st.session_state["active_conv_id"])
    conv_id = active_conv["id"]

    # Header + Manage Popover
    save_badge = st.session_state.get("save_status", "Đã lưu tự động")
    mode_tag_map = {"chat": "Chat Mode", "tutor": "Tutor Mode", "gemini_bridge": "Gemini Bridge"}
    mode_tag = mode_tag_map.get(active_conv["active_mode"], "Chat Mode")
    h1, h3 = st.columns([4.6, 1.1])
    with h1:
        render_brand_header(
            active_conv["title"],
            f"Môn {current_subject['name']} · {save_badge}",
            mode_tag,
        )
    with h3:
        st.write("")
        with st.popover("Quản lý", use_container_width=True):
            new_title = st.text_input("Đổi tên hội thoại:", value=active_conv["title"], key=f"ren_{conv_id}")
            if st.button("Lưu tên", key=f"btn_ren_{conv_id}"):
                conv_store.rename_conversation(conv_id, new_title)
                st.rerun()
            pc1, pc2 = st.columns(2)
            pin_txt = "Bỏ ghim" if active_conv["is_pinned"] else "Ghim"
            if pc1.button(pin_txt, key=f"pin_{conv_id}", use_container_width=True):
                conv_store.toggle_pin(conv_id)
                st.rerun()
            if pc2.button("Lưu trữ", key=f"arch_{conv_id}", use_container_width=True):
                conv_store.toggle_archive(conv_id)
                st.session_state["active_conv_id"] = None
                st.rerun()
            confirm_del = st.checkbox("Xác nhận xóa hội thoại này", key=f"cdel_{conv_id}")
            if st.button("Xóa hội thoại", key=f"del_{conv_id}", disabled=not confirm_del, use_container_width=True):
                conv_store.delete_conversation(conv_id, approved_by_user=True)
                st.session_state["active_conv_id"] = None
                st.rerun()

    # Mode switcher + Topic context + Deep Thinking toggle
    c_mode, c_topic, c_opts = st.columns([2.1, 2.0, 0.9])
    with c_mode:
        mode_options = ["chat", "tutor", "gemini_bridge"]
        mode_labels = {
            "chat": "Chat tự do",
            "tutor": "Gia sư (Tutor)",
            "gemini_bridge": "Học trên Gemini thật",
        }
        mode_idx = mode_options.index(active_conv["active_mode"]) if active_conv["active_mode"] in mode_options else 0
        mode_choice = st.radio(
            "Chế độ:",
            options=mode_options,
            index=mode_idx,
            format_func=lambda m: mode_labels[m],
            horizontal=True,
            key=f"mode_radio_{conv_id}",
        )
        if mode_choice != active_conv["active_mode"]:
            conv_store.update_mode_and_topic(conv_id, active_mode=mode_choice)
            active_conv["active_mode"] = mode_choice
            toast_map = {
                "chat": "Đã chuyển sang Chat Mode (hỏi đáp tự do)",
                "tutor": "Đã chuyển sang Tutor Mode (luyện trí nhớ & chấm điểm)",
                "gemini_bridge": "Đã chuyển sang Học trên Gemini thật (đẩy ngữ cảnh & đồng bộ về app)",
            }
            st.toast(toast_map[mode_choice])

    with c_topic:
        topic_options = [""] + [t["id"] for t in topics]
        cur_tid = active_conv.get("topic_id", "") if active_conv.get("topic_id", "") in topic_by_id else ""
        sel_topic_id = st.selectbox(
            "Bài học trọng tâm (tùy chọn):",
            options=topic_options,
            index=topic_options.index(cur_tid),
            format_func=lambda tid: "Hỏi tự do mọi chủ đề Ngoại khoa" if not tid else f"[{get_topic_department(topic_by_id[tid], selected_subject_id)}] {topic_by_id[tid]['title']}",
            key=f"topic_sel_{conv_id}",
        )
        if sel_topic_id != active_conv.get("topic_id", ""):
            new_t_title = topic_by_id[sel_topic_id]["title"] if sel_topic_id else active_conv["title"]
            conv_store.update_mode_and_topic(conv_id, topic_id=sel_topic_id)
            if sel_topic_id and active_conv["title"] in ("Cuộc trò chuyện mới", "Học Ngoại khoa tự do"):
                conv_store.rename_conversation(conv_id, new_t_title)
            st.rerun()

    with c_opts:
        deep_thinking = st.checkbox("Suy luận sâu", value=False, help="Bật khi cần phân tích ca khó. Tắt để trả lời nhanh ~1 giây.")

    selected_topic = topic_by_id.get(sel_topic_id) if sel_topic_id else None
    selected_topic_title = selected_topic["title"] if selected_topic else ""

    # Tutor Mode Controls (only shown when Tutor Mode is active)
    exam_mode = jump_exam_mode
    study_style = active_conv.get("study_style") or "coach_chat"
    if mode_choice == "tutor":
        with st.container(border=True):
            tc1, tc2, tc3, tc4 = st.columns([1.4, 1.5, 1.1, 1.1])
            exam_mode = tc1.selectbox(
                "Mục tiêu thi:",
                options=["theory_mcq", "practical_case"],
                format_func=lambda m: "Lý thuyết (Ngày 24)" if m == "theory_mcq" else "Thực hành (Ngày 30)",
                key=f"ex_mode_{conv_id}",
            )
            study_style = tc2.selectbox(
                "Phương pháp:",
                options=list(STUDY_MODES.keys()),
                index=list(STUDY_MODES.keys()).index(study_style) if study_style in STUDY_MODES else 0,
                format_func=lambda k: STUDY_MODES[k],
                key=f"st_style_{conv_id}",
            )
            start_tutor_btn = tc3.button("Bắt đầu / Kiểm tra", type="primary", use_container_width=True)
            pareto_btn = tc4.button("Lõi 20% (80/20)", use_container_width=True)

            if start_tutor_btn or auto_start_jump:
                if not selected_topic:
                    st.info("Hãy chọn 1 bài học Ngoại khoa ở ô **Bài học trọng tâm** bên trên để bắt đầu kiểm tra Tutor Mode.")
                else:
                    try:
                        with st.spinner("Gia sư đang chuẩn bị câu hỏi gợi nhớ..."):
                            res = tutor.start_or_continue_topic(
                                selected_subject_id,
                                sel_topic_id,
                                exam_mode=exam_mode,
                                study_mode=study_style,
                                resume_checkpoint=True,
                            )
                        st.session_state["active_tutor_session_id"] = res["session_id"]
                        conv_store.append_message(conv_id, "assistant", res["question"], mode="tutor", citations=res.get("citations"))
                        conv_store.save_study_checkpoint(
                            conv_id,
                            {
                                "topic_id": sel_topic_id,
                                "topic_title": selected_topic_title,
                                "goal": f"Nắm vững & vận dụng: {selected_topic_title}",
                                "current_question": res["question"],
                                "study_style": study_style,
                            },
                        )
                        st.rerun()
                    except TutorAIError as exc:
                        st.error(str(exc))

            if pareto_btn:
                if not selected_topic:
                    st.info("Hãy chọn 1 bài học để xuất bản đồ 80/20.")
                else:
                    try:
                        with st.spinner("Đang chắt lọc 20% kiến thức cốt lõi..."):
                            pp = tutor.generate_pareto_80_20(selected_subject_id, sel_topic_id, exam_mode=exam_mode)
                        pareto_md = (
                            f"### 🎯 Bản đồ 80/20: {pp['topic']['title']}\n\n"
                            f"**1. Lõi 20% sống còn (ưu tiên thuộc lòng để ăn 80% điểm thi):**\n"
                            + "\n".join(f"- {x}" for x in pp.get("core_20", []))
                            + (f"\n\n```mermaid\n{pp['mermaid_diagram']}\n```" if pp.get("mermaid_diagram") else "")
                            + "\n\n**2. Mở rộng 80% chuyên sâu:**\n"
                            + "\n".join(f"- {x}" for x in pp.get("expand_80", []))
                        )
                        conv_store.append_message(conv_id, "assistant", pareto_md, mode="tutor", citations=pp.get("citations"))
                        st.rerun()
                    except TutorAIError as exc:
                        st.error(str(exc))

            if st.session_state.get("active_tutor_session_id") and selected_topic:
                if st.button("📋 Kết thúc buổi & Lưu báo cáo tiến độ", key=f"rep_{conv_id}"):
                    rep = tutor.generate_study_report(
                        st.session_state["active_tutor_session_id"],
                        selected_subject_id,
                        sel_topic_id,
                    )
                    rep_md = (
                        f"### 📋 BÁO CÁO BUỔI HỌC — {rep['topic_title']}\n"
                        f"- **Điểm trung bình:** {rep['average_score']}/10 | **Mức nắm vững:** {MASTERY_LABELS.get(rep['mastery_state'], rep['mastery_state'])}\n"
                        f"- **Điểm cần ôn:** {', '.join(rep['weak_points']) if rep['weak_points'] else 'Không có'}\n"
                        f"- **Lịch ôn tiếp theo:** {rep['next_review_date']}\n"
                        f"- **Mục tiêu buổi sau:** {rep['next_session_goal']}"
                    )
                    conv_store.append_message(conv_id, "assistant", rep_md, mode="tutor")
                    auto_sync_cloud_backup(cfg, storage, force=True)
                    st.rerun()

    elif mode_choice == "gemini_bridge":
        with st.container(border=True):
            gc1, gc2 = st.columns([1.4, 1.6])
            gem_exam_default = 0 if jump_exam_mode == "theory_mcq" else 1
            exam_mode = gc1.selectbox(
                "Mục tiêu thi:",
                options=["theory_mcq", "practical_case"],
                index=gem_exam_default,
                format_func=lambda m: "Lý thuyết (Ngày 24)" if m == "theory_mcq" else "Thực hành (Ngày 30)",
                key=f"gem_ex_mode_{conv_id}",
            )
            study_style = gc2.selectbox(
                "Phương pháp:",
                options=list(STUDY_MODES.keys()),
                index=list(STUDY_MODES.keys()).index(study_style) if study_style in STUDY_MODES else 0,
                format_func=lambda k: STUDY_MODES[k],
                key=f"gem_st_style_{conv_id}",
            )

        if not selected_topic:
            st.info("Hãy chọn 1 bài học ở ô **Bài học trọng tâm** bên trên (hoặc bấm từ Tổng quan / Kế hoạch ôn thi) để đóng gói dữ liệu đẩy sang Gemini thật.")
        else:
            packet = build_gemini_handoff_prompt(
                storage=storage,
                memory=memory,
                knowledge=knowledge,
                conv_store=conv_store,
                subject_id=selected_subject_id,
                topic_id=sel_topic_id,
                exam_mode=exam_mode,
                study_style=study_style,
                schedule_id=st.session_state.get("active_schedule_id", ""),
                conversation_id=conv_id,
            )
            with st.container(border=True):
                st.subheader("Bước 1 — Đẩy ngữ cảnh & 4 tầng trí nhớ sang Gemini thật")
                paused_note = f" · Đang dở tại: {packet['paused_at']}" if packet.get("paused_at") else ""
                st.caption(
                    f"4 tầng trí nhớ · {packet['chunks_count']} đoạn [SOURCE] · "
                    f"Trạng thái: {MASTERY_LABELS.get(packet['mastery_state'], packet['mastery_state'])} · "
                    f"{packet['errors_count']} lỗi cũ{paused_note}"
                )
                bc1, bc2 = st.columns([1.6, 1.4])
                with bc1:
                    render_copy_button(
                        packet["prompt"],
                        "Sao chép toàn bộ ngữ cảnh bài học",
                        key=f"copy_pkt_{conv_id}",
                        primary=True,
                    )
                with bc2:
                    st.link_button("Mở Gemini ngay", cfg.gemini_gem_url, type="secondary", use_container_width=True)
                with st.expander("Xem trước nội dung gói ngữ cảnh (hoặc copy dự phòng)", expanded=False):
                    st.code(packet["prompt"], language="markdown")

            with st.container(border=True):
                st.subheader("Bước 2 — Đồng bộ kết quả về Trí nhớ & Plan")
                st.caption("Khi học xong hoặc muốn dừng giữa chừng, nhắn đúng câu `KẾT THÚC BUỔI HỌC` cho Gemini, rồi dán khối JSON trả về vào đây:")
                render_copy_button(
                    "KẾT THÚC BUỔI HỌC",
                    "Sao chép lệnh: KẾT THÚC BUỔI HỌC",
                    key=f"copy_end_{conv_id}",
                    primary=False,
                )
                raw_sync = st.text_area(
                    "Dán khối STUDY_SYNC_V1 từ Gemini:",
                    height=160,
                    placeholder='{"schema": "STUDY_SYNC_V1", ...}',
                    key=f"gem_sync_in_{conv_id}",
                )
                if st.button("Lưu vào 4 tầng trí nhớ & Cập nhật Plan", key=f"gem_sync_btn_{conv_id}", type="primary", use_container_width=True):
                    try:
                        sync_res = ingest_gemini_session_result(
                            storage=storage,
                            memory=memory,
                            planner=planner,
                            conv_store=conv_store,
                            subject_id=selected_subject_id,
                            topic_id=sel_topic_id,
                            raw_paste=raw_sync,
                            exam_mode=exam_mode,
                            schedule_id=st.session_state.get("active_schedule_id", ""),
                            conversation_id=conv_id,
                        )
                        auto_sync_cloud_backup(cfg, storage, force=True)
                        st.session_state[f"gem_sync_ok_{conv_id}"] = sync_res
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

                sync_done = st.session_state.get(f"gem_sync_ok_{conv_id}")
                if sync_done:
                    plan_note = " · Đã đánh dấu Hoàn thành trong Kế hoạch!" if sync_done.get("completed_schedule_id") else ""
                    st.success(
                        f"Đã cập nhật 4 tầng trí nhớ cho **{sync_done['topic_title']}** — "
                        f"Điểm TB: {sync_done['average_score']}/10 · "
                        f"Mức mới: {MASTERY_LABELS.get(sync_done['mastery_state'], sync_done['mastery_state'])} · "
                        f"Lỗi mới ghi: {sync_done['errors_logged']} · "
                        f"Ôn lại: {sync_done['next_review_date']}{plan_note}"
                    )
                    if sync_done.get("paused_at"):
                        st.caption(f"Điểm tạm dừng đã lưu: {sync_done['paused_at']}")

            bridge_msgs = conv_store.list_messages(conv_id, limit=20)
            if bridge_msgs:
                with st.expander("Lịch sử ghi nhận gần đây của bài này", expanded=False):
                    for m in bridge_msgs:
                        st.markdown(f"- **{m['created_at'][:16].replace('T', ' ')}**: {m['content']}")

    else:
        # Display persistent conversation messages
        messages = conv_store.list_messages(conv_id, limit=200)
        if not messages:
            st.info(
                "Hỏi bất kỳ điều gì về Ngoại khoa (cơ chế, chẩn đoán phân biệt, so sánh bệnh lý, vẽ sơ đồ), hoặc đính kèm ảnh / PDF / Word / PPT bên dưới."
            )

        for m in messages:
            with st.chat_message(m["role"]):
                for att in m.get("attachments", []):
                    if att.get("kind") == "image":
                        if att.get("b64"):
                            st.image(base64.b64decode(att["b64"]), caption=att.get("source_label", "Ảnh đính kèm"), width=360)
                        else:
                            st.caption(f"{att.get('source_label', att.get('filename', 'Ảnh đính kèm'))}")
                    elif att.get("kind") == "generated_image" and att.get("b64"):
                        st.image(base64.b64decode(att["b64"]), caption="Hình minh họa AI tạo mới", width=420)
                    elif att.get("kind") == "document":
                        st.caption(f"{att.get('source_label', att.get('filename', 'Tài liệu'))}")
                if m["role"] == "assistant":
                    render_message_with_diagrams(m["content"])
                    if m.get("citations"):
                        with st.expander("Nguồn đối chiếu"):
                            for cit in m["citations"]:
                                st.write(f"- {cit}")
                else:
                    st.markdown(m["content"])

        # Minimal Action Bar below last assistant message
        last_ai = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
        last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
        triggered_action = None
        if last_ai:
            ab1, ab2, ab3, ab4, ab5, ab6, ab7 = st.columns([1, 1.2, 1.2, 1, 1, 1, 1.1])
            if ab1.button("Tạo lại", key=f"act_regen_{conv_id}", use_container_width=True):
                triggered_action = "regenerate"
            if ab2.button("Dễ hiểu hơn", key=f"act_simp_{conv_id}", use_container_width=True):
                triggered_action = "simpler"
            if ab3.button("Sâu hơn", key=f"act_deep_{conv_id}", use_container_width=True):
                triggered_action = "deeper"
            if ab4.button("Tiếp tục", key=f"act_cont_{conv_id}", use_container_width=True):
                triggered_action = "continue"
            if ab5.button("Tóm tắt", key=f"act_sum_{conv_id}", use_container_width=True):
                triggered_action = "summarize"
            if ab6.button("Sơ đồ", key=f"act_vis_{conv_id}", use_container_width=True):
                triggered_action = "draw_visual"
            with ab7.popover("Copy / Sửa"):
                st.caption("Sao chép câu trả lời gần nhất:")
                st.code(last_ai["content"], language="markdown")
                if last_user:
                    edited_q = st.text_area("Sửa câu hỏi gần nhất của bạn:", value=last_user["content"], key=f"edit_q_{conv_id}")
                    if st.button("Gửi lại câu đã sửa", key=f"resend_{conv_id}"):
                        conv_store.update_last_user_message(conv_id, edited_q)
                        triggered_action = "regenerate"

        # Compact Multimodal & Image Generation Bar (clean for Surface Pro & iPhone)
        mc1, mc2 = st.columns([1.5, 1.5])
        staged_images: List[Dict[str, Any]] = []
        staged_docs: List[Dict[str, Any]] = []
        with mc1:
            with st.popover("+ Đính kèm Ảnh / PDF / Word / PPT", use_container_width=True):
                uploads = st.file_uploader(
                    "Chọn ảnh hoặc tài liệu (PNG, JPG, PDF, DOCX, PPTX):",
                    type=["png", "jpg", "jpeg", "webp", "pdf", "docx", "pptx", "txt", "md"],
                    accept_multiple_files=True,
                    key=f"uploader_{conv_id}",
                )
                if uploads:
                    for uf in uploads:
                        raw_b = uf.read()
                        ext = Path(uf.name).suffix.lower()
                        try:
                            if ext in (".png", ".jpg", ".jpeg", ".webp"):
                                img_info = prepare_image_attachment(raw_b, uf.name)
                                staged_images.append(img_info)
                                st.success(f"{uf.name} ({img_info['size_label']})")
                            else:
                                doc_info = extract_document_attachment(raw_b, uf.name)
                                staged_docs.append(doc_info)
                                st.success(f"{uf.name} ({doc_info['pages']} trang/slide)")
                        except Exception as exc:
                            st.error(f"Không đọc được `{uf.name}`: {exc}")

        img_gen_prompt = ""
        with mc2:
            with st.popover("Vẽ minh họa / Sơ đồ", use_container_width=True):
                ig_in = st.text_input(
                    "Mô tả hình giải phẫu / cơ chế muốn vẽ:",
                    placeholder="VD: Cơ chế viêm ruột thừa cấp, lưu đồ xử trí tắc ruột...",
                    key=f"ig_in_{conv_id}",
                )
                if st.button("Vẽ hình ngay", key=f"ig_btn_{conv_id}", type="primary", use_container_width=True) and ig_in.strip():
                    img_gen_prompt = ig_in.strip()

        # Handle Image Generation (Nano Banana -> automatic free SVG/Mermaid fallback)
        if img_gen_prompt:
            conv_store.append_message(conv_id, "user", f"🎨 Yêu cầu tạo hình minh họa: {img_gen_prompt}", mode=mode_choice)
            if hasattr(tutor.llm_client, "generate_image_nano_banana"):
                with st.spinner("Đang thử tạo ảnh bằng Gemini Nano Banana..."):
                    img_res = tutor.llm_client.generate_image_nano_banana(
                        f"Clean medical educational diagram for Vietnamese medical student: {img_gen_prompt}. White background, clear anatomical layout."
                    )
            else:
                img_res = {"status": "unavailable", "message": "Chế độ offline."}

            if img_res.get("status") == "ok":
                b64_img = base64.b64encode(img_res["bytes"]).decode("ascii")
                conv_store.append_message(
                    conv_id,
                    "assistant",
                    f"Đã tạo hình minh họa bằng **{img_res.get('model')}** cho chủ đề: *{img_gen_prompt}*",
                    mode=mode_choice,
                    attachments=[{"kind": "generated_image", "b64": b64_img}],
                )
                st.rerun()
            else:
                # Automatic 0 VND visual fallback (SVG/Mermaid + copyable Gemini prompt)
                notice = img_res.get("message", "")
                with st.chat_message("assistant"):
                    st.info(f"ℹ️ {notice}")
                    stream, citations = chat_engine.stream_chat_reply(
                        conversation_id=conv_id,
                        subject_id=selected_subject_id,
                        user_text=(
                            f"Hãy vẽ một sơ đồ minh họa giáo dục cực kỳ trực quan (dùng khối ```svg hoặc ```mermaid) cho: {img_gen_prompt}. "
                            "Cuối bài tặng thêm 1 khung Prompt tiếng Anh ngắn để học viên có thể copy dán sang ứng dụng Gemini nếu muốn ảnh 3D."
                        ),
                        topic_title=selected_topic_title,
                        deep_thinking=deep_thinking,
                    )
                    full_text = st.write_stream(stream)
                conv_store.append_message(conv_id, "assistant", str(full_text), mode=mode_choice, citations=citations)
                st.session_state["unsynced_msg_count"] = int(st.session_state.get("unsynced_msg_count", 0)) + 2
                auto_sync_cloud_backup(cfg, storage)
                st.rerun()

        # Handle Quick Action Trigger
        if triggered_action:
            with st.chat_message("assistant"):
                try:
                    stream, citations = chat_engine.stream_quick_action(
                        conversation_id=conv_id,
                        subject_id=selected_subject_id,
                        action=triggered_action,
                        topic_title=selected_topic_title,
                        deep_thinking=deep_thinking,
                    )
                    full_text = st.write_stream(stream)
                    conv_store.append_message(conv_id, "assistant", str(full_text), mode=mode_choice, citations=citations)
                    st.session_state["save_status"] = "💾 Đã lưu"
                    st.session_state["unsynced_msg_count"] = int(st.session_state.get("unsynced_msg_count", 0)) + 1
                    auto_sync_cloud_backup(cfg, storage)
                    st.rerun()
                except TutorAIError as exc:
                    st.error(str(exc))

        # Chat Input (handles both Chat Mode streaming & Tutor Mode coaching)
        placeholder_txt = (
            "Hỏi bất kỳ điều gì, đính kèm ảnh/PDF rồi hỏi, hoặc yêu cầu vẽ bảng/sơ đồ..."
            if mode_choice == "chat"
            else "Trả lời câu hỏi Gia sư, giảng lại theo Feynman, hoặc hỏi chỗ chưa hiểu..."
        )
        user_input = st.chat_input(placeholder_txt)
        if user_input:
            att_meta: List[Dict[str, Any]] = []
            for img in staged_images:
                att_meta.append(
                    {
                        "kind": "image",
                        "filename": img["filename"],
                        "source_label": img["source_label"],
                        "size_label": img["size_label"],
                    }
                )
            for doc in staged_docs:
                att_meta.append(
                    {
                        "kind": "document",
                        "filename": doc["filename"],
                        "source_label": doc["source_label"],
                    }
                )

            st.session_state["save_status"] = "⏳ Đang lưu..."
            conv_store.append_message(
                conv_id,
                "user",
                user_input,
                mode=mode_choice,
                attachments=att_meta,
            )
            # Auto-title new conversations from the first user prompt
            if active_conv["title"] in ("Cuộc trò chuyện mới", "Học Ngoại khoa tự do"):
                conv_store.rename_conversation(conv_id, user_input[:50])

            with st.chat_message("user"):
                for img in staged_images:
                    st.image(img["bytes"], caption=img["source_label"], width=360)
                for doc in staged_docs:
                    st.caption(f"📄 {doc['source_label']}")
                st.markdown(user_input)

            with st.chat_message("assistant"):
                try:
                    if mode_choice == "chat" or not selected_topic:
                        stream, citations = chat_engine.stream_chat_reply(
                            conversation_id=conv_id,
                            subject_id=selected_subject_id,
                            user_text=user_input,
                            topic_title=selected_topic_title,
                            image_attachments=staged_images,
                            doc_attachments=staged_docs,
                            deep_thinking=deep_thinking,
                        )
                        full_reply = str(st.write_stream(stream))
                    else:
                        # Tutor Mode: evaluates/adapts and updates 4-layer memory
                        tutor_sid = st.session_state.get("active_tutor_session_id")
                        if not tutor_sid:
                            tutor_sid = memory.start_session(selected_subject_id, sel_topic_id, mode=exam_mode)
                            st.session_state["active_tutor_session_id"] = tutor_sid
                        doc_excerpt = "\n\n".join(d.get("text", "")[:2000] for d in staged_docs)
                        with st.spinner("Gia sư AI đang phân tích & cập nhật trí nhớ..."):
                            turn_res = tutor.conversational_turn(
                                session_id=tutor_sid,
                                subject_id=selected_subject_id,
                                topic_id=sel_topic_id,
                                user_message=user_input,
                                exam_mode=exam_mode,
                                study_mode=study_style,
                                external_excerpt=doc_excerpt,
                            )
                        full_reply = turn_res["tutor_reply"]
                        citations = turn_res.get("citations", [])
                        render_message_with_diagrams(full_reply)

                    conv_store.append_message(conv_id, "assistant", full_reply, mode=mode_choice, citations=citations)
                    conv_store.save_study_checkpoint(
                        conv_id,
                        {
                            "topic_id": sel_topic_id,
                            "topic_title": selected_topic_title or active_conv["title"],
                            "goal": selected_topic_title or active_conv["title"],
                            "last_user_message": user_input[:160],
                            "current_question": full_reply[-200:],
                        },
                    )
                    st.session_state["save_status"] = "💾 Đã lưu"
                    st.session_state["unsynced_msg_count"] = int(st.session_state.get("unsynced_msg_count", 0)) + 2
                    auto_sync_cloud_backup(cfg, storage)
                    st.rerun()
                except TutorAIError as exc:
                    st.session_state["save_status"] = "⚠️ Lỗi AI"
                    st.error(str(exc))
                except Exception as exc:
                    st.session_state["save_status"] = "⚠️ Lỗi hệ thống"
                    st.error(f"Có lỗi xảy ra khi xử lý: {exc}")


# ==============================================================================
# 3. STUDY PLAN
# ==============================================================================
elif menu == "Kế hoạch ôn thi":
    render_brand_header("Kế hoạch & Lịch ôn thi", "Phân bổ lộ trình Lý thuyết ngày 24 & Thực hành ngày 30", "Planner")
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
                jump_to_study_room(
                    topic_id=it["topic_id"],
                    exam_mode=target_mode,
                    active_mode="gemini_bridge",
                    schedule_id=it["id"],
                )
            if it["status"] != "completed":
                if cols[4].button("Xong", key=f"done_{it['id']}", use_container_width=True):
                    planner.update_schedule_status(it["id"], "completed")
                    st.rerun()


# ==============================================================================
# 4. QUIZ (TRẮC NGHIỆM A/B/C/D & CA LÂM SÀNG)
# ==============================================================================
elif menu == "Luyện trắc nghiệm":
    render_brand_header("Luyện đề Trắc nghiệm & Ca lâm sàng", "Chấm điểm 5 tiêu chí và phân tích đáp án nhiễu", "Quiz")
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
                        auto_sync_cloud_backup(cfg, storage, force=True)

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
elif menu == "Tiến độ":
    render_brand_header("Tiến độ nắm vững & Lỗ hổng kiến thức", "Theo dõi mức thành thạo từng bài và lỗi sai lặp lại", "Progress")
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
elif menu == "Trí nhớ & Sao lưu":
    render_brand_header("Trí nhớ học tập & Sao lưu dữ liệu", "Nhật ký học tập, phong cách học và đồng bộ GitHub", "Memory")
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
elif menu == "Kho tài liệu":
    render_brand_header("Kho tài liệu & Cấu hình kết nối", "Quản lý Gemini AI, GitHub Ngoại khoa và Đề cương ngoài", "Knowledge Base")

    with st.expander("🔑 Cấu hình Gemini AI & GitHub Private Repo", expanded=not bool(cfg.gemini_api_key)):
        model_options = list(SUPPORTED_GEMINI_MODELS)
        if cfg.gemini_model and cfg.gemini_model not in model_options:
            model_options.insert(0, cfg.gemini_model)
        default_model_idx = model_options.index(cfg.gemini_model) if cfg.gemini_model in model_options else 0

        with st.form("env_form"):
            g_key = st.text_input("Gemini API Key (miễn phí từ Google AI Studio)", value=cfg.gemini_api_key, type="password")
            g_model = st.selectbox("Mô hình AI Gemini:", options=model_options, index=default_model_idx)
            g_gem_url = st.text_input("Link Gemini / Gem học Y khoa (tùy chọn)", value=cfg.gemini_gem_url)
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
                        "GEMINI_GEM_URL": g_gem_url or DEFAULT_GEMINI_URL,
                        "GITHUB_KB_REPO": gh_repo,
                        "GITHUB_KB_BRANCH": gh_branch,
                        "GITHUB_KB_PATH": gh_path,
                        "GITHUB_BACKUP_REPO": gh_bkp_repo,
                        "GITHUB_TOKEN": gh_tok,
                    }
                )
                get_core_services.clear()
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
                get_core_services.clear()
                st.success(sync_res["message"])
            else:
                st.warning(sync_res["message"])

        if st.button("📂 Quét lại thư mục tài liệu trên máy"):
            loc = knowledge.sync_local_markdown(selected_subject_id)
            get_core_services.clear()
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
