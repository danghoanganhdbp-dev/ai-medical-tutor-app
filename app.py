"""AI MEDICAL TUTOR — Giao diện tối giản kiểu Claude / Linear (5 màn hình tập trung)."""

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
from src.practical_event import (
    EVENT_DAYS,
    EVENT_EXAM_DATE,
    build_quest_gemini_prompt,
    complete_quest,
    get_event_stats,
    ingest_event_sync_result,
    load_event_progress,
    reset_quest,
)
from src.storage import HybridStorage
from src.theme import inject_pro_theme, render_brand_header
from src.tutor import (
    AITutorOrchestrator,
    GeminiLLMClient,
    RuleBasedFallbackClient,
    TutorAIError,
)


st.set_page_config(
    page_title="AI Medical Tutor",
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

CLEAN_STUDY_MODE_LABELS = {
    "coach_chat": "Hội thoại Gia sư tự nhiên",
    "pareto_80_20": "Học theo 80/20 (Lõi cốt lõi trước)",
    "visual_diagram": "Sơ đồ tư duy & Lưu đồ cơ chế",
    "feynman_reverse": "Đảo vai Feynman (Tự giảng lại)",
    "clinical_roleplay": "Nhập vai Ca lâm sàng",
    "rapid_traps": "Bẫy đề thi & Chẩn đoán phân biệt",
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
    active_mode: str = "gemini_bridge",
    schedule_id: str = "",
) -> None:
    """Navigate directly to Học bài screen with topic, schedule item, or saved conversation."""
    st.session_state["pending_nav_menu"] = "Học bài"
    if conversation_id:
        st.session_state["active_conv_id"] = conversation_id
    if schedule_id:
        st.session_state["jump_schedule_id"] = schedule_id
    if topic_id:
        st.session_state["jump_topic_id"] = topic_id
        st.session_state["jump_exam_mode"] = exam_mode
        st.session_state["jump_active_mode"] = active_mode
    st.rerun()


def render_copy_button(text: str, label: str, key: str, primary: bool = True) -> None:
    """Render a prominent 1-click clipboard copy button matching Claude/Linear dark UI."""
    safe_key = re.sub(r"[^a-zA-Z0-9_-]", "_", key)
    safe_label = html.escape(label)
    js_payload = json.dumps(text).replace("</", "<\\/")
    bg = "#F4F4F5" if primary else "#181A20"
    fg = "#09090B" if primary else "#F1F3F5"
    border = "#F4F4F5" if primary else "rgba(255,255,255,0.16)"
    weight = "600" if primary else "500"
    components.html(
        f"""
        <style>
          html, body {{
            margin: 0; padding: 0; background: transparent;
            font-family: 'Be Vietnam Pro', 'Noto Sans', system-ui, sans-serif;
          }}
          .cp-btn {{
            width: 100%; height: 42px; border-radius: 8px; border: 1px solid {border};
            background: {bg}; color: {fg}; font-size: 14px; font-weight: {weight};
            cursor: pointer; display: flex; align-items: center; justify-content: center;
            transition: border-color 0.14s ease, opacity 0.14s ease; box-sizing: border-box;
          }}
          .cp-btn:hover {{ opacity: 0.9; }}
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
              btn.textContent = "Đã sao chép xong";
              setTimeout(() => {{
                btn.classList.remove("ok");
                btn.textContent = defaultLabel;
              }}, 2400);
            }} else {{
              btn.textContent = "Hãy bấm Copy ở khung xem trước bên dưới";
            }}
          }});
        </script>
        """,
        height=44,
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
                    <div style="background:#17181D;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:14px;overflow-x:auto;">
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
                    <div style="background:#17181D;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:14px;text-align:center;overflow-x:auto;">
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
    """Push latest progress, schedule, and preferences to GitHub latest_sync.json."""
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    if not (cfg.github_token and target_repo):
        return
    pending_cnt = int(st.session_state.get("unsynced_msg_count", 0))
    if not force and pending_cnt < 3:
        return
    try:
        res = storage.sync_with_github(
            repo=target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
            direction="push",
        )
        if res.get("status") in ("pushed", "synced"):
            st.session_state["unsynced_msg_count"] = 0
            st.session_state["last_sync_status"] = f"Đã đồng bộ {datetime.now().strftime('%H:%M')}"
            st.toast("Đã đồng bộ dữ liệu lên GitHub.")
    except Exception:
        pass


@st.cache_resource
def get_core_services():
    """Cached initialization so Streamlit reruns stay instant."""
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

# Auto 2-way sync & Markdown KB bootstrap when opening a session on PC or iPhone
if not st.session_state.get("cloud_bootstrapped"):
    st.session_state["cloud_bootstrapped"] = True
    target_repo = cfg.github_backup_repo or cfg.github_kb_repo
    pulled_cloud = False
    if cfg.github_token and target_repo:
        sync_res = storage.sync_with_github(
            repo=target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
            direction="auto",
        )
        st_status = sync_res.get("status", "")
        if st_status == "pulled":
            pulled_cloud = True
            st.session_state["last_sync_status"] = f"Đã tải bản mới ({datetime.now().strftime('%H:%M')})"
            st.toast("Đã tự động tải tiến độ & cài đặt mới nhất từ GitHub.")
        elif st_status == "pushed":
            st.session_state["last_sync_status"] = f"Đã đồng bộ ({datetime.now().strftime('%H:%M')})"
        elif st_status == "up_to_date":
            st.session_state["last_sync_status"] = "Đã đồng bộ 2 chiều"
    if cfg.github_token and cfg.github_kb_repo and not storage.list_topics("ngoai_khoa"):
        knowledge.sync_from_github(
            subject_id="ngoai_khoa",
            repo=cfg.github_kb_repo,
            token=cfg.github_token,
            branch=cfg.github_kb_branch,
            subdir=cfg.github_kb_path,
        )
    elif pulled_cloud:
        knowledge.load_ram_index_only("ngoai_khoa")
    if pulled_cloud:
        st.rerun()

# Resolve synced non-secret preferences (shared between PC & iPhone)
effective_gem_url = storage.get_preference("gemini_gem_url", cfg.gemini_gem_url) or cfg.gemini_gem_url
effective_model = storage.get_preference("gemini_model", cfg.gemini_model) or cfg.gemini_model
if effective_model and hasattr(tutor.llm_client, "model") and tutor.llm_client.model != effective_model:
    tutor.llm_client.model = effective_model
if effective_model and hasattr(chat_engine.llm_client, "model") and chat_engine.llm_client.model != effective_model:
    chat_engine.llm_client.model = effective_model

# Cross-screen navigation before sidebar radio renders
pending_nav = st.session_state.pop("pending_nav_menu", None)
if pending_nav:
    st.session_state["nav_menu"] = pending_nav

# Clean Minimal Sidebar (5 sections, zero chat history spam, zero emojis)
st.sidebar.markdown("### AI Medical Tutor")
st.sidebar.caption("Trợ lý ôn thi Y khoa cá nhân")

subjects = storage.list_subjects()
subject_names = {s["id"]: s["name"] for s in subjects}
selected_subject_id = st.sidebar.selectbox(
    "Môn học:",
    options=[s["id"] for s in subjects],
    format_func=lambda sid: subject_names.get(sid, sid),
)
current_subject = next(s for s in subjects if s["id"] == selected_subject_id)

menu = st.sidebar.radio(
    "Điều hướng",
    [
        "Hôm nay",
        "Chiến dịch 30/12",
        "Học bài",
        "Lịch ôn thi",
        "Trắc nghiệm",
        "Cài đặt",
    ],
    key="nav_menu",
    label_visibility="collapsed",
)

if not cfg.gemini_api_key:
    st.sidebar.caption("Đang ở chế độ Offline (cấu hình API Key trong mục Cài đặt).")

sync_target_repo = cfg.github_backup_repo or cfg.github_kb_repo
if cfg.github_token and sync_target_repo:
    st.sidebar.caption(f"Đồng bộ: {st.session_state.get('last_sync_status', 'Sẵn sàng 2 chiều')}")
    if st.sidebar.button("Đồng bộ ngay", key="sb_sync_now", use_container_width=True):
        s_res = storage.sync_with_github(
            repo=sync_target_repo,
            token=cfg.github_token,
            branch=cfg.github_backup_branch,
            remote_dir=cfg.github_backup_path,
            direction="auto",
        )
        st_code = s_res.get("status", "")
        if st_code == "pulled":
            knowledge.load_ram_index_only("ngoai_khoa")
            st.session_state["last_sync_status"] = f"Đã tải bản mới ({datetime.now().strftime('%H:%M')})"
            st.toast(s_res.get("message", "Đã đồng bộ từ GitHub."))
            st.rerun()
        elif st_code == "pushed":
            st.session_state["last_sync_status"] = f"Đã đẩy lên ({datetime.now().strftime('%H:%M')})"
            st.toast(s_res.get("message", "Đã đẩy dữ liệu lên GitHub."))
        elif st_code == "up_to_date":
            st.session_state["last_sync_status"] = f"Đã khớp ({datetime.now().strftime('%H:%M')})"
            st.toast(s_res.get("message", "Hai thiết bị đã đồng bộ."))
        else:
            st.toast(s_res.get("message", "Không thể đồng bộ lúc này."))

st.sidebar.markdown("---")
st.sidebar.caption(SAFETY_DISCLAIMER)


# ==============================================================================
# 1. HÔM NAY (DASHBOARD TỐI GIẢN)
# ==============================================================================
if menu == "Hôm nay":
    render_brand_header(
        f"Hôm nay — {current_subject['name']}",
        "Tiến độ ôn thi và mạch học gần nhất",
        current_subject["name"],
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

    def days_left(date_str: str) -> str:
        if not date_str:
            return "Chưa đặt"
        try:
            d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
            diff = (d - today).days
            return f"{diff} ngày ({d.strftime('%d/%m')})" if diff >= 0 else f"Đã qua ({d.strftime('%d/%m')})"
        except ValueError:
            return date_str

    # Row 1: 4 clean KPI metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Thi Lý thuyết", days_left(current_subject.get("exam_theory_date", "")))
    c2.metric("Thi Thực hành", days_left(current_subject.get("exam_practical_date", "")))
    c3.metric("Đã ôn / Thành thạo", f"{learned_cnt} / {mastered_cnt}")
    c4.metric("Còn lại trong lịch", f"{len(pending_sched)} buổi")

    # Live Limited-Time Event Banner (Chiến dịch Thực hành Ngoại V1: 25/12 – 30/12)
    ev_prog_dash = load_event_progress(storage)
    ev_stats_dash = get_event_stats(ev_prog_dash)
    with st.container(border=True):
        eb1, eb2 = st.columns([3.4, 1.3])
        with eb1:
            st.caption("SỰ KIỆN GIỚI HẠN · 25/12 – 30/12 · 80/20 HIGH-FRICTION")
            st.markdown(
                f"**Chiến dịch Thực hành Ngoại V1** — {ev_stats_dash['rank']['title']} · "
                f"**{ev_stats_dash['xp']} XP** · {ev_stats_dash['done_quests']}/{ev_stats_dash['total_quests']} Ải · "
                f"Chuỗi {ev_stats_dash['streak_days']} ngày"
            )
            st.progress(ev_stats_dash["completion_pct"])
        with eb2:
            st.write("")
            if st.button("Vào Chiến dịch 30/12", key="dash_open_event_btn", type="primary", use_container_width=True):
                st.session_state["pending_nav_menu"] = "Chiến dịch 30/12"
                st.rerun()

    # Row 2: 2 prominent action cards (Continue Paused vs Next in Plan)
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
                chk = latest_conv.get("checkpoint") or {}
                msgs = conv_store.list_messages(latest_conv["id"], limit=20)
                st.subheader(latest_conv["title"])
                st.caption(f"Cập nhật {latest_conv['updated_at'][:16].replace('T', ' ')}")
                paused_txt = chk.get("paused_at") or chk.get("current_question") or ""
                if paused_txt:
                    st.write(f"Đang dở tại: {str(paused_txt)[:140]}")
                elif chk.get("goal"):
                    st.write(f"Mục tiêu: {chk['goal']}")
                elif msgs:
                    preview = msgs[-1]["content"].replace("\n", " ")[:140]
                    st.write(f"_{preview}..._")
                if chk.get("next_step"):
                    st.caption(f"Bước tiếp theo: {str(chk['next_step'])[:110]}")
                if st.button("Tiếp tục bài này", key="dash_cont_btn", type="primary", use_container_width=True):
                    jump_to_study_room(conversation_id=latest_conv["id"])
            else:
                st.subheader("Chưa có bài đang dở")
                st.caption("Chọn bài kế tiếp bên phải hoặc mở mục Học bài.")

    with col_next:
        with st.container(border=True):
            st.caption("BÀI KẾ TIẾP THEO LỊCH")
            if next_plan_item:
                np_topic = topic_lookup.get(next_plan_item["topic_id"], {})
                np_dept = get_topic_department(np_topic, selected_subject_id) if np_topic else "Ngoại khoa"
                np_title = next_plan_item.get("topic_title") or np_topic.get("title") or next_plan_item["topic_id"]
                np_mode_lbl = "Thực hành (Ngày 30)" if next_plan_item["session_type"] == "practical_case" else "Lý thuyết (Ngày 24)"
                st.subheader(np_title)
                st.caption(f"{next_plan_item['scheduled_date']} · {np_dept} · {np_mode_lbl} · {next_plan_item['duration_minutes']} phút")
                st.write(f"Mục tiêu: {next_plan_item.get('goal') or np_title}")
                if st.button("Học bài này", key="dash_next_plan_btn", type="primary", use_container_width=True):
                    target_mode = "practical_case" if next_plan_item["session_type"] == "practical_case" else "theory_mcq"
                    jump_to_study_room(
                        topic_id=next_plan_item["topic_id"],
                        exam_mode=target_mode,
                        active_mode="gemini_bridge",
                        schedule_id=next_plan_item["id"],
                    )
            else:
                st.subheader("Chưa có lịch ôn thi")
                st.caption("Vào mục Lịch ôn thi để chọn các Khoa thi đợt này.")

    # Row 3: Next 5 upcoming tasks
    st.subheader("Nhiệm vụ sắp tới")
    if not pending_sched:
        st.info("Chưa có lịch học. Hãy mở mục Lịch ôn thi để tạo lộ trình.")
    else:
        for item in pending_sched[:5]:
            t_obj = topic_lookup.get(item["topic_id"], {})
            dept = get_topic_department(t_obj, selected_subject_id) if t_obj else ""
            mode_lbl = "Lý thuyết" if item["session_type"] != "practical_case" else "Thực hành"
            display_name = item.get("goal") if ("Gộp" in (item.get("goal") or "") or "Lõi 20%" in (item.get("goal") or "")) else (item.get("topic_title") or item["topic_id"])
            col_a, col_b = st.columns([4.6, 1.0])
            with col_a:
                st.write(
                    f"**{item['scheduled_date']}** · `{dept}` · {display_name} "
                    f"({item['duration_minutes']} phút · {mode_lbl})"
                )
            with col_b:
                if st.button("Học", key=f"dash_go_{item['id']}", use_container_width=True):
                    target_mode = "practical_case" if item["session_type"] == "practical_case" else "theory_mcq"
                    jump_to_study_room(
                        topic_id=item["topic_id"],
                        exam_mode=target_mode,
                        active_mode="gemini_bridge",
                        schedule_id=item["id"],
                    )

    # Row 4: Collapsed Progress & Error Details (merged cleanly from old Progress screen)
    with st.expander("Tiến độ theo từng Khoa & Chi tiết năng lực", expanded=False):
        if topics:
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
                            "Đã tiếp cận": v["learned"],
                            "Thành thạo": v["mastered"],
                        }
                        for d, v in sorted(dept_stats.items())
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        started_rows = [
            {
                "Khoa": get_topic_department(topic_lookup.get(r["topic_id"], {}), selected_subject_id) if r["topic_id"] in topic_lookup else "Khác",
                "Chủ đề": r["topic_title"],
                "Mức nắm vững": MASTERY_LABELS.get(r["mastery_state"], r["mastery_state"]),
                "Hiểu": r["understanding_score"],
                "Tự nhớ": r["retrieval_score"],
                "Giải thích": r["explanation_score"],
                "Vận dụng": r["application_score"],
            }
            for r in sem_list
            if r["mastery_state"] != "NOT_LEARNED"
        ]
        if started_rows:
            st.caption(f"Chi tiết các bài đã học ({len(started_rows)} bài):")
            st.dataframe(started_rows, use_container_width=True, hide_index=True)

    errs = memory.get_all_errors(selected_subject_id)
    with st.expander(f"Lỗi sai cần lưu ý ({len(errs)}) & Nguy cơ quên ({len(decayed)})", expanded=False):
        if errs:
            st.write("**Lỗi sai đã ghi nhận:**")
            for e in errs[:10]:
                st.write(f"- **{e['error_type']}** ({e['occurrence_count']} lần): {e['description']}")
        else:
            st.caption("Chưa ghi nhận lỗi sai nào.")

        if decayed:
            st.write("**Bài có dấu hiệu suy giảm trí nhớ:**")
            for d in decayed[:8]:
                st.write(f"- **{d['topic_title']}** ({MASTERY_LABELS.get(d['mastery_state'], d['mastery_state'])}): {d['reason']}")

        if st.button("Quét bài có nguy cơ quên & Xếp lịch ôn", key="scan_decay_btn"):
            scheduled = planner.sync_decay_reviews(selected_subject_id)
            if scheduled:
                st.warning(f"Đã xếp lịch ôn cho {len(scheduled)} bài cần củng cố.")
            else:
                st.success("Chưa phát hiện bài nào suy giảm trí nhớ quá ngưỡng.")


# ==============================================================================
# 1B. CHIẾN DỊCH 30/12 (SỰ KIỆN GAME HÓA ÔN THI THỰC HÀNH NGOẠI V1)
# ==============================================================================
elif menu == "Chiến dịch 30/12":
    ev_progress = load_event_progress(storage)
    ev_stats = get_event_stats(ev_progress)
    rank_info = ev_stats["rank"]
    completed_map = ev_progress.get("completed_quests") or {}

    try:
        exam_d_obj = datetime.strptime(EVENT_EXAM_DATE, "%Y-%m-%d").date()
        d_left = (exam_d_obj - date.today()).days
        countdown_txt = f"Còn {d_left} ngày tới 30/12" if d_left > 0 else ("Hôm nay thi 30/12" if d_left == 0 else "Đã qua 30/12")
    except ValueError:
        countdown_txt = "Mốc 30/12"

    render_brand_header(
        "Chiến dịch Thực hành Ngoại V1",
        f"25/12 – 30/12 · 6 Khoa · Mỗi buổi chia 3 Ải ngắn dán Gemini tối ưu ma sát não ({countdown_txt})",
        rank_info["title"],
    )

    # Event HUD KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng XP", f"{ev_stats['xp']} / {ev_stats['total_xp_possible']}")
    m2.metric("Tiến độ Ải", f"{ev_stats['done_quests']} / {ev_stats['total_quests']}")
    m3.metric("Chuỗi / Max Combo", f"{ev_stats['streak_days']} ngày · x{ev_stats['best_combo']}")
    m4.metric("Huy hiệu Khoa", f"{len(ev_stats['unlocked_badges'])} / {len(EVENT_DAYS)}")

    with st.container(border=True):
        st.caption(f"THANH THĂNG HẠNG · {rank_info['title']} -> {rank_info['next_title']} ({rank_info['xp']}/{rank_info['next_xp']} XP)")
        st.progress(rank_info["progress_pct"])
        if ev_stats["unlocked_badges"]:
            st.caption("Huy hiệu đã mở khóa: " + " · ".join(f"[{b}]" for b in ev_stats["unlocked_badges"]))
        else:
            st.caption("Hoàn thành đủ 3 Ải trong 1 ngày để mở khóa Huy hiệu Khoa và đánh bại BOSS.")

    # Auto-select today's campaign day (default Day 1 before 25/12)
    today_iso = date.today().isoformat()
    default_day_idx = 0
    for idx_d, d_obj in enumerate(EVENT_DAYS):
        if d_obj["date"] == today_iso:
            default_day_idx = idx_d
            break
        if today_iso > d_obj["date"]:
            default_day_idx = idx_d

    day_labels = []
    for d_obj in EVENT_DAYS:
        ds = ev_stats["day_status"][d_obj["day_index"]]
        tag = "XONG" if ds["done"] == ds["total"] else f"{ds['done']}/{ds['total']}"
        day_labels.append(f"{d_obj['day_label']} · {d_obj['dept_code']} [{tag}]")

    sel_day_i = st.selectbox(
        "Chọn chặng (Ngày / Khoa) trong Chiến dịch:",
        options=list(range(len(EVENT_DAYS))),
        index=default_day_idx,
        format_func=lambda i: day_labels[i],
        key="event_sel_day_idx",
    )
    active_day = EVENT_DAYS[sel_day_i]
    active_ds = ev_stats["day_status"][active_day["day_index"]]

    with st.container(border=True):
        st.subheader(f"{active_day['day_label']} — {active_day['dept_name']}")
        st.caption(active_day["summary"])
        boss_state = "ĐÃ HẠ GỤC BOSS" if active_ds["boss_cleared"] else "BOSS ĐANG CHỜ VẤN ĐÁP"
        st.write(f"**{active_day['boss_name']}** · `{boss_state}` · Tiến độ ngày: **{active_ds['done']}/{active_ds['total']} Ải**")
        st.progress(active_ds["pct"])

    # Quest Tabs (split 1 study day into 3 crisp Gemini prompt parts so each prompt hits maximum quality)
    quest_tabs = st.tabs(
        [
            f"{'[XONG] ' if q['id'] in completed_map else ''}Phần {q['part']}: {'BOSS' if q['kind'] == 'boss' else ('Khám' if q['kind'] == 'exam' else 'Cơ chế 20%')} (+{q['xp']} XP)"
            for q in active_day["quests"]
        ]
    )

    for q_tab, q_obj in zip(quest_tabs, active_day["quests"]):
        qid = q_obj["id"]
        done_info = completed_map.get(qid)
        with q_tab:
            st.markdown(f"### {q_obj['title']}")
            st.caption(
                f"Thời lượng: ~{q_obj['duration_min']} phút · Phần thưởng: +{q_obj['xp']} XP (thưởng thêm +15/+30 XP nếu điểm >= 7.0/8.5)"
            )
            if done_info:
                st.success(
                    f"Đã vượt ải · Điểm: **{done_info['score']}/10** · Max Combo: **x{done_info.get('max_combo', 1)}** · "
                    f"Nhận: **+{done_info.get('xp_earned', q_obj['xp'])} XP** — {done_info.get('summary', '')}"
                )

            with st.expander("Xem nhanh 20% Lõi & Bẫy câu hỏi phụ của Ải này", expanded=not bool(done_info)):
                st.markdown("**20% Kiến thức lõi bắt buộc thuộc:**")
                for line in q_obj["core_20"]:
                    st.markdown(f"- {line}")
                st.markdown("**Bẫy câu hỏi phụ 'Tại sao?' sẽ bị gài trong trận:**")
                for trap in q_obj["friction_traps"]:
                    st.markdown(f"- {trap}")

            pkt = build_quest_gemini_prompt(
                storage=storage,
                knowledge=knowledge,
                quest_id=qid,
                subject_id=selected_subject_id,
            )

            with st.container(border=True):
                st.markdown("**Bước 1 — Sao chép Prompt của Phần này và dán vào Gemini**")
                st.caption(
                    f"Tích hợp {pkt['chunks_count']} đoạn tài liệu [SOURCE] từ kho D:\\ngoại · "
                    f"Độ dài tối ưu {pkt['char_count']:,} ký tự · Chế độ ma sát não cao."
                )
                bc1, bc2 = st.columns(2)
                with bc1:
                    render_copy_button(
                        pkt["prompt"],
                        f"Sao chép Prompt Phần {q_obj['part']}",
                        key=f"ev_copy_prompt_{qid}",
                        primary=True,
                    )
                with bc2:
                    st.link_button("Mở Gemini để chiến", effective_gem_url, type="secondary", use_container_width=True)

                with st.expander("Xem trước Prompt (hoặc copy dự phòng)", expanded=False):
                    st.code(pkt["prompt"], language="markdown")

            with st.container(border=True):
                st.markdown("**Bước 2 — Chốt Ải & Nhận XP về App**")
                st.caption("Học xong (hoặc muốn chốt ải), nhắn lệnh dưới cho Gemini rồi dán khối JSON trả về vào ô bên dưới:")
                render_copy_button(
                    "HOÀN THÀNH ẢI",
                    "Sao chép lệnh: HOÀN THÀNH ẢI",
                    key=f"ev_copy_end_{qid}",
                    primary=False,
                )
                raw_ev_sync = st.text_area(
                    "Dán khối EVENT_SYNC_V1 từ Gemini:",
                    height=130,
                    placeholder='{"schema": "EVENT_SYNC_V1", "quest_id": "...", "score": 8.5, "max_combo": 4, ...}',
                    key=f"ev_sync_in_{qid}",
                )
                sc1, sc2 = st.columns([2.0, 1.4])
                with sc1:
                    if st.button("Nhận XP từ JSON Gemini", key=f"ev_sync_btn_{qid}", type="primary", use_container_width=True):
                        try:
                            res = ingest_event_sync_result(storage, qid, raw_ev_sync)
                            auto_sync_cloud_backup(cfg, storage, force=True)
                            st.session_state["ev_last_reward"] = res
                            if q_obj["kind"] == "boss":
                                st.balloons()
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                with sc2:
                    if not done_info:
                        if st.button("Đánh dấu Đã vượt ải (nhanh)", key=f"ev_quick_done_{qid}", use_container_width=True):
                            res = complete_quest(storage, qid, score=8.0, max_combo=3, summary="Hoàn thành nhanh trên App")
                            auto_sync_cloud_backup(cfg, storage, force=True)
                            st.session_state["ev_last_reward"] = res
                            if q_obj["kind"] == "boss":
                                st.balloons()
                            st.rerun()
                    else:
                        if st.button("Chơi lại Ải này (Reset)", key=f"ev_reset_{qid}", use_container_width=True):
                            reset_quest(storage, qid)
                            auto_sync_cloud_backup(cfg, storage, force=True)
                            st.rerun()

    last_rw = st.session_state.pop("ev_last_reward", None)
    if last_rw:
        st.toast(
            f"Vượt {last_rw['quest_title']}! +{last_rw['earned_xp']} XP · Tổng {last_rw['total_xp']} XP ({last_rw['rank']['title']})"
        )

    weak_traps = ev_progress.get("weak_traps") or []
    with st.expander(f"Sổ Bẫy Câu Hỏi Phụ Cần Nhớ ({len(weak_traps)} bẫy đã ghi nhận)", expanded=False):
        if not weak_traps:
            st.caption("Chưa có bẫy nào bị ghi nhận. Khi bạn dán JSON từ Gemini về, các bẫy bạn còn ngập ngừng sẽ tự động gom vào đây để rà lại sáng 30/12.")
        else:
            for trap in reversed(weak_traps):
                st.markdown(f"- {trap}")


# ==============================================================================
# 2. HỌC BÀI (GEMINI THẬT MẶC ĐỊNH + HỎI NHANH AI GỌN NHẸ)
# ==============================================================================
elif menu == "Học bài":
    topics = storage.list_topics(selected_subject_id)
    topic_by_id = {t["id"]: t for t in topics}

    # Resolve jump from Hôm nay / Lịch ôn thi or restore latest active conversation
    jump_tid = st.session_state.pop("jump_topic_id", None)
    jump_exam_mode = st.session_state.pop("jump_exam_mode", "theory_mcq")
    jump_active_mode = st.session_state.pop("jump_active_mode", None)
    jump_schedule_id = st.session_state.pop("jump_schedule_id", None)
    if jump_schedule_id is not None:
        st.session_state["active_schedule_id"] = jump_schedule_id

    if jump_tid and jump_tid in topic_by_id:
        t_obj = topic_by_id[jump_tid]
        existing_convs = [c for c in conv_store.list_conversations(selected_subject_id) if c.get("topic_id") == jump_tid]
        target_view = "quick_chat" if jump_active_mode == "chat" else "gemini_bridge"
        if existing_convs:
            active_conv = existing_convs[0]
            conv_store.update_mode_and_topic(active_conv["id"], active_mode=target_view)
        else:
            active_conv = conv_store.create_conversation(
                subject_id=selected_subject_id,
                topic_id=jump_tid,
                title=t_obj["title"],
                active_mode=target_view,
            )
        st.session_state["active_conv_id"] = active_conv["id"]
        st.session_state[f"study_view_{active_conv['id']}"] = target_view
    else:
        active_conv_id = st.session_state.get("active_conv_id")
        active_conv = conv_store.get_conversation(active_conv_id) if active_conv_id else None
        if not active_conv or active_conv["subject_id"] != selected_subject_id:
            active_conv = conv_store.get_latest_active_conversation(selected_subject_id)
            if not active_conv:
                active_conv = conv_store.create_conversation(
                    subject_id=selected_subject_id,
                    title="Học Ngoại khoa",
                    active_mode="gemini_bridge",
                )
            st.session_state["active_conv_id"] = active_conv["id"]

    active_conv = conv_store.get_conversation(st.session_state["active_conv_id"])
    conv_id = active_conv["id"]

    # Map legacy stored modes cleanly to default gemini_bridge vs quick_chat
    stored_mode = "quick_chat" if active_conv.get("active_mode") == "chat" else "gemini_bridge"
    cur_tid = active_conv.get("topic_id", "") if active_conv.get("topic_id", "") in topic_by_id else ""
    cur_topic_title = topic_by_id[cur_tid]["title"] if cur_tid else "Chọn bài học để bắt đầu"

    render_brand_header(
        cur_topic_title,
        f"Môn {current_subject['name']} · Đồng bộ 4 tầng trí nhớ",
        "Gemini Bridge" if st.session_state.get(f"study_view_{conv_id}", stored_mode) == "gemini_bridge" else "Hỏi nhanh AI",
    )

    # Single clean top row: Topic selector + Gemini Bridge / Quick Chat switch
    c_top1, c_top2 = st.columns([2.2, 1.2])
    with c_top1:
        topic_options = [""] + [t["id"] for t in topics]
        sel_topic_id = st.selectbox(
            "Bài học đang ôn:",
            options=topic_options,
            index=topic_options.index(cur_tid),
            format_func=lambda tid: "Chọn bài học..." if not tid else f"[{get_topic_department(topic_by_id[tid], selected_subject_id)}] {topic_by_id[tid]['title']}",
            key=f"topic_sel_{conv_id}",
        )
        if sel_topic_id != active_conv.get("topic_id", ""):
            new_t_title = topic_by_id[sel_topic_id]["title"] if sel_topic_id else active_conv["title"]
            conv_store.update_mode_and_topic(conv_id, topic_id=sel_topic_id)
            if sel_topic_id:
                conv_store.rename_conversation(conv_id, new_t_title)
            st.rerun()

    with c_top2:
        view_options = ["gemini_bridge", "quick_chat"]
        view_labels = {
            "gemini_bridge": "Học trên Gemini thật",
            "quick_chat": "Hỏi nhanh AI",
        }
        study_view = st.radio(
            "Hình thức học:",
            options=view_options,
            index=view_options.index(stored_mode),
            format_func=lambda m: view_labels[m],
            horizontal=True,
            key=f"study_view_{conv_id}",
        )
        mapped_db_mode = "chat" if study_view == "quick_chat" else "gemini_bridge"
        if mapped_db_mode != active_conv.get("active_mode"):
            conv_store.update_mode_and_topic(conv_id, active_mode=mapped_db_mode)

    selected_topic = topic_by_id.get(sel_topic_id) if sel_topic_id else None
    selected_topic_title = selected_topic["title"] if selected_topic else ""

    if study_view == "gemini_bridge":
        gc1, gc2 = st.columns([1.2, 1.8])
        gem_exam_default = 0 if jump_exam_mode == "theory_mcq" else 1
        exam_mode = gc1.selectbox(
            "Mục tiêu thi:",
            options=["theory_mcq", "practical_case"],
            index=gem_exam_default,
            format_func=lambda m: "Lý thuyết (Ngày 24)" if m == "theory_mcq" else "Thực hành (Ngày 30)",
            key=f"gem_ex_mode_{conv_id}",
        )
        saved_style = active_conv.get("study_style") or "coach_chat"
        study_style = gc2.selectbox(
            "Phương pháp:",
            options=list(STUDY_MODES.keys()),
            index=list(STUDY_MODES.keys()).index(saved_style) if saved_style in STUDY_MODES else 0,
            format_func=lambda k: CLEAN_STUDY_MODE_LABELS.get(k, STUDY_MODES[k]),
            key=f"gem_st_style_{conv_id}",
        )

        if not selected_topic:
            st.info("Chọn 1 bài học ở ô bên trên (hoặc bấm từ trang Hôm nay / Lịch ôn thi) để tạo gói ngữ cảnh đẩy sang Gemini.")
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
                st.subheader("Bước 1 — Đẩy ngữ cảnh sang Gemini")
                paused_note = f" · Đang dở: {packet['paused_at']}" if packet.get("paused_at") else ""
                st.caption(
                    f"4 tầng trí nhớ · {packet['chunks_count']} đoạn tài liệu · "
                    f"Trạng thái: {MASTERY_LABELS.get(packet['mastery_state'], packet['mastery_state'])} · "
                    f"{packet['errors_count']} lỗi cũ{paused_note}"
                )
                bc1, bc2 = st.columns(2)
                with bc1:
                    render_copy_button(
                        packet["prompt"],
                        "Sao chép ngữ cảnh bài học",
                        key=f"copy_pkt_{conv_id}",
                        primary=True,
                    )
                with bc2:
                    st.link_button("Mở Gemini", effective_gem_url, type="secondary", use_container_width=True)

                with st.expander("Xem trước nội dung gói ngữ cảnh (hoặc copy dự phòng)", expanded=False):
                    st.code(packet["prompt"], language="markdown")

            with st.container(border=True):
                st.subheader("Bước 2 — Lưu kết quả về Trí nhớ & Lịch")
                st.caption("Khi muốn dừng hoặc học xong, nhắn lệnh sau cho Gemini rồi dán khối JSON trả về vào ô dưới:")
                render_copy_button(
                    "KẾT THÚC BUỔI HỌC",
                    "Sao chép lệnh: KẾT THÚC BUỔI HỌC",
                    key=f"copy_end_{conv_id}",
                    primary=False,
                )
                raw_sync = st.text_area(
                    "Dán khối STUDY_SYNC_V1 từ Gemini:",
                    height=150,
                    placeholder='{"schema": "STUDY_SYNC_V1", ...}',
                    key=f"gem_sync_in_{conv_id}",
                )
                if st.button("Lưu trí nhớ & Cập nhật lịch", key=f"gem_sync_btn_{conv_id}", type="primary", use_container_width=True):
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
                    plan_note = " · Đã đánh dấu Hoàn thành trong Lịch." if sync_done.get("completed_schedule_id") else ""
                    st.success(
                        f"Đã lưu 4 tầng trí nhớ cho **{sync_done['topic_title']}** — "
                        f"Điểm TB: {sync_done['average_score']}/10 · "
                        f"Mức mới: {MASTERY_LABELS.get(sync_done['mastery_state'], sync_done['mastery_state'])} · "
                        f"Lỗi mới: {sync_done['errors_logged']} · "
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
        # Tucked Quick Chat AI inside app (clean streaming, zero bloat)
        qc1, qc2, qc3 = st.columns([1.4, 1.4, 1.2])
        staged_images: List[Dict[str, Any]] = []
        staged_docs: List[Dict[str, Any]] = []
        with qc1:
            with st.popover("Đính kèm Ảnh / PDF / Word", use_container_width=True):
                uploads = st.file_uploader(
                    "Chọn ảnh hoặc tài liệu:",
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
        with qc2:
            deep_thinking = st.checkbox("Suy luận sâu", value=False, key=f"deep_q_{conv_id}")
        with qc3:
            if st.button("Cuộc trò chuyện mới", key=f"new_q_{conv_id}", use_container_width=True):
                new_conv = conv_store.create_conversation(
                    subject_id=selected_subject_id,
                    topic_id=sel_topic_id,
                    title=selected_topic_title or "Hỏi nhanh Ngoại khoa",
                    active_mode="chat",
                )
                st.session_state["active_conv_id"] = new_conv["id"]
                st.session_state[f"study_view_{new_conv['id']}"] = "quick_chat"
                st.rerun()

        messages = conv_store.list_messages(conv_id, limit=120)
        if not messages:
            st.info("Hỏi nhanh bất kỳ thắc mắc Ngoại khoa nào hoặc đính kèm ảnh / PDF để AI giải thích ngay.")

        for m in messages:
            with st.chat_message(m["role"]):
                for att in m.get("attachments", []):
                    if att.get("kind") == "image" and att.get("b64"):
                        st.image(base64.b64decode(att["b64"]), caption=att.get("source_label", "Ảnh đính kèm"), width=360)
                    elif att.get("kind") in ("image", "document"):
                        st.caption(att.get("source_label", att.get("filename", "Tệp đính kèm")))
                if m["role"] == "assistant":
                    render_message_with_diagrams(m["content"])
                else:
                    st.markdown(m["content"])

        user_input = st.chat_input("Hỏi nhanh về bài học, cơ chế hoặc đính kèm tài liệu...")
        if user_input:
            att_meta = [
                {
                    "kind": "image",
                    "filename": img["filename"],
                    "source_label": img["source_label"],
                    "size_label": img["size_label"],
                }
                for img in staged_images
            ] + [
                {
                    "kind": "document",
                    "filename": doc["filename"],
                    "source_label": doc["source_label"],
                }
                for doc in staged_docs
            ]
            conv_store.append_message(conv_id, "user", user_input, mode="chat", attachments=att_meta)
            with st.chat_message("user"):
                for img in staged_images:
                    st.image(img["bytes"], caption=img["source_label"], width=360)
                st.markdown(user_input)

            with st.chat_message("assistant"):
                try:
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
                    conv_store.append_message(conv_id, "assistant", full_reply, mode="chat", citations=citations)
                    conv_store.save_study_checkpoint(
                        conv_id,
                        {
                            "topic_id": sel_topic_id,
                            "topic_title": selected_topic_title or active_conv["title"],
                            "goal": selected_topic_title or active_conv["title"],
                            "paused_at": user_input[:140],
                            "current_question": full_reply[-180:],
                        },
                    )
                    st.session_state["unsynced_msg_count"] = int(st.session_state.get("unsynced_msg_count", 0)) + 2
                    auto_sync_cloud_backup(cfg, storage)
                    st.rerun()
                except TutorAIError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Có lỗi xảy ra: {exc}")


# ==============================================================================
# 3. LỊCH ÔN THI (CHECKLIST ĐƯA LÊN ĐẦU, DỜI LỊCH & TẠO LỊCH GỌN TRONG EXPANDER)
# ==============================================================================
elif menu == "Lịch ôn thi":
    render_brand_header("Lịch ôn thi", "Lộ trình Lý thuyết ngày 24 & Thực hành ngày 30", "Kế hoạch")
    profile = storage.get_user_profile()
    topics = storage.list_topics(selected_subject_id)
    sched_items = planner.list_schedule(selected_subject_id, include_completed=True)

    st.subheader("Checklist lịch học")
    if not sched_items:
        st.info("Chưa có lịch ôn thi. Hãy mở mục Tạo kế hoạch ôn thi mới bên dưới.")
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
            goal_txt = it.get("goal") or ""
            is_bundled = "Gộp" in goal_txt or "Lõi 20%" in goal_txt
            if chk_query and chk_query not in title_txt.lower() and chk_query not in goal_txt.lower():
                continue

            cols = st.columns([1.1, 2.9, 1.0, 0.9, 0.9])
            cols[0].write(f"**{it['scheduled_date']}**")
            with cols[1]:
                cols[1].write(f"`{dept}` {goal_txt if is_bundled else title_txt} ({it['duration_minutes']}p)")
                first_task = (it.get("tasks") or [""])[0]
                if first_task.startswith("Cụm "):
                    st.caption(first_task)
            cols[2].write(STATUS_LABELS.get(it["status"], it["status"]))
            if cols[3].button("Học", key=f"go_{it['id']}", use_container_width=True):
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
                    auto_sync_cloud_backup(cfg, storage, force=True)
                    st.rerun()

    with st.expander("Báo bận / Dời lịch đột xuất", expanded=False):
        with st.form("adjust_form"):
            ac1, ac2, ac3 = st.columns(3)
            adj_date = ac1.date_input("Ngày bị ảnh hưởng", value=date.today())
            adj_min = ac2.number_input("Số phút học được hôm đó (0 = nghỉ)", min_value=0, max_value=240, value=30)
            adj_reason = ac3.text_input("Nguyên nhân", value="Bận trực / công việc đột xuất, chỉ có 30 phút")
            if st.form_submit_button("Xem đề xuất điều chỉnh lịch"):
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
            st.info(f"Đề xuất điều chỉnh (chờ xác nhận) — Nguyên nhân: {prop['reason']}")
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write("**1. Nội dung giữ lại hôm nay:**")
                if prop["priority_items"]:
                    for p in prop["priority_items"]:
                        st.write(f"- {p['scheduled_date']}: {p['topic_title']} ({p['duration_minutes']}p)")
                else:
                    st.caption("Không có buổi học nào trong ngày này hoặc đã chọn nghỉ trọn buổi.")
            with col_p2:
                st.write("**2. Nội dung dời sang buổi khác (không nhồi, không xóa):**")
                if prop["deferred_items"]:
                    for d in prop["deferred_items"]:
                        st.write(f"- Sang {d['new_scheduled_date']}: {d['topic_title']} ({d['duration_minutes']}p)")
                else:
                    st.caption("Không có bài nào phải dời.")
            if st.button("Xác nhận áp dụng lịch mới", type="primary"):
                planner.adjust_schedule(
                    subject_id=selected_subject_id,
                    target_date=sp["target_date"],
                    reason=sp["reason"],
                    available_minutes_today=sp["avail_min"],
                    daily_cap_minutes=int(profile.get("daily_minutes", 90)),
                    apply_changes=True,
                )
                del st.session_state["schedule_proposal"]
                auto_sync_cloud_backup(cfg, storage, force=True)
                st.success("Đã cập nhật lịch mới.")
                st.rerun()

    with st.expander("Tạo kế hoạch ôn thi mới (Mốc ngày 24 & 30)", expanded=not bool(sched_items)):
        departments = sorted({get_topic_department(t, selected_subject_id) for t in topics})
        with st.form("plan_gen_form"):
            c1, c2, c3 = st.columns(3)
            theory_d = c1.text_input("Ngày thi Lý thuyết (YYYY-MM-DD)", value=current_subject.get("exam_theory_date") or "2026-12-24")
            practical_d = c2.text_input("Ngày thi Thực hành (YYYY-MM-DD)", value=current_subject.get("exam_practical_date") or "2026-12-30")
            daily_min = c3.number_input("Thời gian học mỗi ngày (phút)", min_value=30, max_value=360, value=int(profile.get("daily_minutes", 90)))
            scope_depts = st.multiselect(
                "Chọn các Khoa / Nhóm tài liệu thi đợt này:",
                options=departments,
                default=departments,
            )
            specific_topics = st.multiselect(
                "Hoặc chỉ định từng bài cụ thể (để trống = lấy hết các bài trong Khoa đã chọn):",
                options=[t["id"] for t in topics],
                format_func=lambda tid: next((f"[{get_topic_department(t, selected_subject_id)}] {t['title']}" for t in topics if t["id"] == tid), tid),
            )
            weak_depts = st.multiselect(
                "Đánh dấu các Khoa ưu tiên / còn yếu (xếp học sớm nhất):",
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
            pareto_mode = st.checkbox(
                "Chế độ thi gấp 80/20 (chia đều các Khoa đã chọn, ưu tiên chắc 20% bài lõi & tự gộp bài khi ít ngày)",
                value=True,
            )
            if st.form_submit_button("Tạo kế hoạch học tập", type="primary"):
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
                    pareto_80_20=pareto_mode,
                )
                auto_sync_cloud_backup(cfg, storage, force=True)
                st.success(f"Đã tạo {len(created)} buổi học theo đúng phạm vi bạn chọn.")
                st.rerun()


# ==============================================================================
# 4. TRẮC NGHIỆM (LUYỆN ĐỀ A/B/C/D & CA LÂM SÀNG)
# ==============================================================================
elif menu == "Trắc nghiệm":
    render_brand_header("Luyện trắc nghiệm & Ca lâm sàng", "Chấm điểm 5 tiêu chí và phân tích đáp án nhiễu", "Kiểm tra")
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

            if st.button("Tạo bộ câu hỏi mới", type="primary"):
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
                    with st.expander("Tài liệu đối chiếu"):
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
                    if st.form_submit_button("Nộp bài & Chấm điểm", type="primary"):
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
                st.success(f"Kết quả: Đúng {mcq_res['correct_count']}/{mcq_res['total']} câu — Điểm: {mcq_res['score_10']}/10")
                for d in mcq_res["details"]:
                    if d["is_correct"]:
                        st.success(f"Câu {d['index']} (Đúng — {d['chosen']}): {d['explanation']}")
                    else:
                        st.error(f"Câu {d['index']} (Bạn chọn {d['chosen']} | Đúng: {d['correct_option']})")
                        st.write(f"- Giải thích: {d['explanation']}")
                        if d.get("distractor_notes"):
                            st.caption(f"- Phân tích đáp án nhiễu: {d['distractor_notes']}")


# ==============================================================================
# 5. CÀI ĐẶT (GỘP KHO TÀI LIỆU + TRÍ NHỚ & SAO LƯU + KẾT NỐI AI)
# ==============================================================================
elif menu == "Cài đặt":
    render_brand_header("Cài đặt & Kho tài liệu", "Quản lý tài liệu Ngoại khoa, trí nhớ học tập và kết nối AI", "Hệ thống")

    tab_kb, tab_mem, tab_conn = st.tabs(
        [
            "Kho tài liệu",
            "Trí nhớ & Sao lưu",
            "Kết nối AI & GitHub",
        ]
    )

    with tab_kb:
        col_k1, col_k2 = st.columns(2)
        with col_k1:
            st.subheader("Đồng bộ bài học từ GitHub")
            if st.button("Tải & Cập nhật bài học Markdown", use_container_width=True):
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

            if st.button("Quét lại thư mục tài liệu trên máy", use_container_width=True):
                loc = knowledge.sync_local_markdown(selected_subject_id)
                get_core_services.clear()
                st.info(f"Đã lập chỉ mục {loc['files_indexed']} file ({loc['chunks_indexed']} đoạn kiến thức).")

        with col_k2:
            st.subheader("Nhập mục lục Đề cương ngoài")
            ext_text = st.text_area(
                "Tên các bài trong đề cương giấy/PDF bên ngoài (mỗi bài 1 dòng):",
                height=120,
                placeholder="Ví dụ:\nViêm ruột thừa cấp\nTắc ruột cơ học",
            )
            if st.button("Thêm vào Đề cương ngoài", use_container_width=True):
                lines = [ln.strip() for ln in ext_text.splitlines() if ln.strip()]
                added = knowledge.register_external_guide_topics(selected_subject_id, lines)
                auto_sync_cloud_backup(cfg, storage, force=True)
                st.success(f"Đã thêm {len(added)} bài vào mục Đề cương ngoài.")
                st.rerun()

        with st.expander("Thêm môn học mới & Xem danh sách tài liệu theo Khoa", expanded=False):
            with st.form("new_subject_form"):
                ns1, ns2, ns3 = st.columns(3)
                new_sid = ns1.text_input("Mã môn (không dấu, VD: noi_khoa)")
                new_sname = ns2.text_input("Tên môn (VD: Nội khoa)")
                new_sdesc = ns3.text_input("Mô tả ngắn", value="Môn Y khoa bổ sung")
                if st.form_submit_button("Thêm môn học"):
                    if new_sid.strip() and new_sname.strip():
                        storage.add_subject(new_sid, new_sname, new_sdesc)
                        knowledge.get_subject_dir(new_sid.strip().lower().replace(" ", "_"))
                        auto_sync_cloud_backup(cfg, storage, force=True)
                        st.success(f"Đã thêm môn {new_sname}.")
                        st.rerun()

            all_kb_topics = storage.list_topics(selected_subject_id)
            filtered_kb = filter_topics_ui(all_kb_topics, selected_subject_id, "kb")
            grouped_kb: Dict[str, List[Dict]] = {}
            for t in filtered_kb:
                grouped_kb.setdefault(get_topic_department(t, selected_subject_id), []).append(t)

            for dept, items in sorted(grouped_kb.items()):
                with st.expander(f"{dept} ({len(items)} bài)", expanded=False):
                    for t in items:
                        badge = "Đề cương ngoài" if t["source_type"] == "external_guide" else "Tài liệu Khoa"
                        st.write(f"- **{t['title']}** ({badge})")

    with tab_mem:
        st.subheader("Sao lưu & Đồng bộ GitHub")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("Tạo bản sao lưu trên máy ngay", use_container_width=True):
                res = storage.create_local_backup(tag="manual")
                st.success(f"Đã tạo bản sao lưu: `{Path(res['file_path']).name}`")
        with col_b2:
            if st.button("Sao lưu & Đẩy lên GitHub riêng tư", use_container_width=True):
                push_res = storage.sync_with_github(
                    repo=cfg.github_backup_repo or cfg.github_kb_repo,
                    token=cfg.github_token,
                    branch=cfg.github_backup_branch,
                    remote_dir=cfg.github_backup_path,
                    direction="push",
                )
                if push_res.get("status") in ("pushed", "synced"):
                    st.session_state["last_sync_status"] = f"Đã đồng bộ {datetime.now().strftime('%H:%M')}"
                    st.success(push_res["message"])
                else:
                    st.warning(push_res["message"])

        with st.expander("Khôi phục dữ liệu từ bản sao lưu", expanded=False):
            backup_files = sorted(cfg.backups_dir.glob("*.json"), reverse=True)
            if backup_files:
                sel_bkp = st.selectbox("Chọn file sao lưu:", options=[str(p) for p in backup_files], format_func=lambda p: Path(p).name)
                force_overwrite = st.checkbox("Cho phép ghi đè nếu dữ liệu hiện tại mới hơn bản sao lưu")
                if st.button("Khôi phục dữ liệu"):
                    r = storage.restore_local_backup(Path(sel_bkp), allow_overwrite_newer=force_overwrite)
                    if r["status"] == "conflict":
                        st.error(r["message"])
                    else:
                        st.success(f"Đã khôi phục thành công (đã lưu sẵn bản dự phòng `{Path(r['safety_backup']).name}`).")
            else:
                st.caption("Chưa có file sao lưu cục bộ nào.")

        with st.expander("Nhật ký học tập & Phong cách học", expanded=False):
            episodes = memory.get_recent_episodes(selected_subject_id, limit=15)
            if episodes:
                for ep in episodes:
                    tag = "Đúng" if ep["is_correct"] else "Sai"
                    st.write(f"- [{tag}] **{ep['created_at'][:16]}** — {ep['question'][:130]}")
            else:
                st.caption("Chưa có nhật ký trả lời nào.")

            procs = memory.get_procedural_profiles(selected_subject_id)
            if procs:
                st.write("**Thói quen học đã tổng hợp:**")
                for p in procs:
                    mode_vn = "Lý thuyết Trắc nghiệm" if p["pattern_key"] == "theory_mcq" else "Thực hành Lâm sàng"
                    st.write(
                        f"- {mode_vn} (n={p['observation_count']}) | "
                        f"Gợi ý mức {p['recommended_hint_level']}/3 | "
                        f"Lỗi hay gặp: {p['thinking_error_pattern'] or 'Chưa ghi nhận'}"
                    )

        with st.expander("10 Nguyên tắc bất biến của Gia sư AI", expanded=False):
            for rule in AGENT_CONSTITUTION:
                st.markdown(f"- {rule}")

    with tab_conn:
        model_options = list(SUPPORTED_GEMINI_MODELS)
        if effective_model and effective_model not in model_options:
            model_options.insert(0, effective_model)
        default_model_idx = model_options.index(effective_model) if effective_model in model_options else 0

        with st.form("env_form"):
            g_key = st.text_input("Gemini API Key (miễn phí từ Google AI Studio)", value=cfg.gemini_api_key, type="password")
            g_model = st.selectbox("Mô hình AI Gemini:", options=model_options, index=default_model_idx)
            g_gem_url = st.text_input("Link Gemini / Gem học Y khoa (tùy chọn, tự đồng bộ giữa máy tính & điện thoại)", value=effective_gem_url)
            gh_repo = st.text_input("Repo GitHub Ngoại khoa (VD: username/ngoai-khoa-db)", value=cfg.github_kb_repo)
            gh_branch = st.text_input("Nhánh (Branch, thường là main)", value=cfg.github_kb_branch)
            gh_path = st.text_input("Thư mục con trong repo (để trống nếu lấy toàn bộ repo)", value=cfg.github_kb_path)
            gh_bkp_repo = st.text_input("Repo GitHub Sao lưu riêng tư (để trống sẽ dùng chung repo trên)", value=cfg.github_backup_repo)
            gh_tok = st.text_input("GitHub Fine-Grained Token (dùng cho repo Private)", value=cfg.github_token, type="password")
            if st.form_submit_button("Lưu cấu hình & Đồng bộ", type="primary"):
                clean_model = g_model or DEFAULT_GEMINI_MODEL
                clean_gem_url = (g_gem_url or DEFAULT_GEMINI_URL).strip() or DEFAULT_GEMINI_URL
                try:
                    cfg.save_env_updates(
                        {
                            "GEMINI_API_KEY": g_key,
                            "GEMINI_MODEL": clean_model,
                            "GEMINI_GEM_URL": clean_gem_url,
                            "GITHUB_KB_REPO": gh_repo,
                            "GITHUB_KB_BRANCH": gh_branch,
                            "GITHUB_KB_PATH": gh_path,
                            "GITHUB_BACKUP_REPO": gh_bkp_repo,
                            "GITHUB_TOKEN": gh_tok,
                        }
                    )
                except Exception:
                    pass
                storage.set_preference("gemini_model", clean_model)
                storage.set_preference("gemini_gem_url", clean_gem_url)
                auto_sync_cloud_backup(cfg, storage, force=True)
                get_core_services.clear()
                st.success("Đã lưu cấu hình và đồng bộ cài đặt lên GitHub.")
                st.rerun()

        if st.button("Kiểm tra kết nối AI thực tế ngay"):
            if not cfg.gemini_api_key:
                st.warning("Bạn chưa nhập Gemini API Key.")
            else:
                with st.spinner(f"Đang kiểm tra kết nối tới `{cfg.gemini_model}`..."):
                    ok, msg = GeminiLLMClient(cfg.gemini_api_key, cfg.gemini_model).test_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
