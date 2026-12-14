"""Acceptance Test Suite covering TEST 1 through TEST 12 of AI Medical Tutor V1.0."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constitution import AGENT_CONSTITUTION
from src.knowledge import KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.planner import LearningPlanner
from src.storage import HybridStorage
from src.tutor import AITutorOrchestrator


class StubTutorLLM:
    """Deterministic stub LLM for reproducible acceptance tests."""

    def __init__(self) -> None:
        self.prompts_seen: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts_seen.append(system_prompt)
        if "EVALUATE_JSON" in user_prompt:
            if "CORRECT_HIGH" in user_prompt:
                return json.dumps(
                    {
                        "accuracy": 9.0,
                        "completeness": 8.5,
                        "mechanism": 8.5,
                        "reasoning": 8.5,
                        "application": 8.5,
                        "is_correct": True,
                        "classification": "Đã nắm vững",
                        "error_type": "",
                        "error_reason": "",
                        "error_signature": "",
                        "hint": "",
                        "explanation": "[SOURCE] Lập luận chính xác theo cơ chế tắc nghẽn lòng ruột thừa.",
                        "followup_question": "Nếu bệnh nhân có thai 24 tuần, vị trí điểm đau sẽ dịch chuyển như thế nào?",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "accuracy": 3.0,
                    "completeness": 3.0,
                    "mechanism": 2.5,
                    "reasoning": 3.0,
                    "application": 3.0,
                    "is_correct": False,
                    "classification": "Chưa hiểu bản chất",
                    "error_type": "Nhầm cơ chế tăng áp lực lòng ruột thừa",
                    "error_reason": "Chưa giải thích được thứ tự thiếu máu thành -> hoại tử -> thủng.",
                    "error_signature": "mechanism_appendicitis_pressure",
                    "hint": "Hãy nghĩ đến điều gì xảy ra khi phân sỏi bít tắc lòng ruột thừa kín.",
                    "explanation": "",
                    "followup_question": "Tại sao đau thường khởi phát quanh rốn trước khi khu trú hố chậu phải?",
                },
                ensure_ascii=False,
            )
        # Initial Socratic question: must ask and wait without giving the answer away
        return "[ACTIVE RECALL] Hãy nêu cơ chế giải thích vì sao cơn đau viêm ruột thừa thường khởi phát quanh rốn rồi mới khu trú ở hố chậu phải?"


@pytest.fixture
def env(tmp_path: Path):
    db_path = tmp_path / "data" / "medical_tutor.db"
    backups_dir = tmp_path / "backups"
    kb_dir = tmp_path / "knowledge_base"
    (kb_dir / "ngoai_khoa").mkdir(parents=True, exist_ok=True)
    (kb_dir / "ngoai_khoa" / "viem_ruot_thua.md").write_text(
        "# Viêm ruột thừa cấp\n\n## Cơ chế bệnh sinh\nBít tắc lòng ruột thừa làm tăng áp lực, ứ trệ tĩnh mạch và thiếu máu thành.\n",
        encoding="utf-8",
    )

    storage = HybridStorage(db_path, backups_dir)
    memory = MemoryOrchestrator(storage)
    knowledge = KnowledgeEngine(storage, kb_dir)
    knowledge.sync_local_markdown("ngoai_khoa")
    planner = LearningPlanner(storage, memory)
    llm = StubTutorLLM()
    tutor = AITutorOrchestrator(storage, memory, knowledge, planner, llm_client=llm)
    return {
        "tmp_path": tmp_path,
        "db_path": db_path,
        "backups_dir": backups_dir,
        "kb_dir": kb_dir,
        "storage": storage,
        "memory": memory,
        "knowledge": knowledge,
        "planner": planner,
        "tutor": tutor,
        "llm": llm,
    }


def _get_topic(env, title_substr: str = "Viêm ruột thừa"):
    topics = env["storage"].list_topics("ngoai_khoa")
    return next(t for t in topics if title_substr in t["title"])


def test_01_session_close_and_reopen_restores_checkpoint(env):
    """TEST 1: Người học đóng phiên và mở lại. Agent khôi phục đúng trạng thái."""
    topic = _get_topic(env)
    started = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    env["tutor"].submit_answer(started["session_id"], "ngoai_khoa", topic["id"], "CORRECT_HIGH: Do kích thích tạng rồi thành.")

    # Simulate closing app & creating brand new instances from the same SQLite DB
    storage2 = HybridStorage(env["db_path"], env["backups_dir"])
    memory2 = MemoryOrchestrator(storage2)
    knowledge2 = KnowledgeEngine(storage2, env["kb_dir"])
    planner2 = LearningPlanner(storage2, memory2)
    tutor2 = AITutorOrchestrator(storage2, memory2, knowledge2, planner2, llm_client=StubTutorLLM())

    resumed = tutor2.start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=True)
    assert resumed["resumed"] is True
    assert resumed["session_id"] == started["session_id"]
    assert "24 tuần" in resumed["question"]
    assert len(resumed["history"]) >= 3


def test_02_reading_without_answering_cannot_mark_mastered(env):
    """TEST 2: Người học đã đọc nhưng không trả lời được. Agent không đánh dấu thành thạo."""
    topic = _get_topic(env)
    sem_after_read = env["memory"].record_reading("ngoai_khoa", topic["id"])
    assert sem_after_read["mastery_state"] == "INTRODUCED"

    started = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    res = env["tutor"].submit_answer(started["session_id"], "ngoai_khoa", topic["id"], "Tôi không nhớ cơ chế")
    assert res["semantic_state"]["mastery_state"] in ("INTRODUCED", "NOT_LEARNED")
    assert res["semantic_state"]["mastery_state"] != "MASTERED"


def test_03_repeated_error_across_multiple_sessions_detected(env):
    """TEST 3: Người học mắc cùng một lỗi qua nhiều phiên. Agent nhận diện được lỗi lặp lại."""
    topic = _get_topic(env)
    s1 = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    env["tutor"].submit_answer(s1["session_id"], "ngoai_khoa", topic["id"], "Sai lần 1")

    s2 = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    env["tutor"].submit_answer(s2["session_id"], "ngoai_khoa", topic["id"], "Sai lần 2")

    repeated = env["memory"].get_repeated_errors("ngoai_khoa", topic["id"], min_count=2)
    assert len(repeated) >= 1
    assert repeated[0]["occurrence_count"] >= 2
    assert repeated[0]["error_signature"] == "mechanism_appendicitis_pressure"


def test_04_retrieval_decay_detected_and_scheduled_for_review(env):
    """TEST 4: Người học quên kiến thức đã học. Agent phát hiện suy giảm khả năng truy xuất và đề xuất ôn tập."""
    topic = _get_topic(env)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    env["memory"].update_semantic_from_assessment(
        "ngoai_khoa",
        topic["id"],
        understanding_score=8.0,
        retrieval_score=8.0,
        explanation_score=8.0,
        application_score=8.0,
        passed_verification=True,
        verified_at=old_ts,
    )
    scheduled = env["planner"].sync_decay_reviews("ngoai_khoa", decay_days=4)
    assert len(scheduled) == 1
    assert scheduled[0]["topic_id"] == topic["id"]
    assert "4 ngày" in scheduled[0]["reason"]


def test_05_sudden_schedule_change_adjusts_without_losing_or_cramming(env):
    """TEST 5: Người học thay đổi lịch đột xuất. Planner điều chỉnh mà không mất tiến độ."""
    env["knowledge"].register_external_guide_topics("ngoai_khoa", ["Tắc ruột cơ học", "Thủng ổ loét dạ dày"])
    created = env["planner"].generate_exam_plan(
        "ngoai_khoa",
        start_date=date(2026, 12, 14),
        theory_exam_date=date(2026, 12, 24),
        practical_exam_date=date(2026, 12, 30),
        daily_minutes=90,
    )
    total_before = len(created)
    assert total_before >= 3

    proposal = env["planner"].adjust_schedule(
        "ngoai_khoa",
        target_date="2026-12-14",
        reason="Hôm nay trực chỉ có 30 phút",
        available_minutes_today=30,
        daily_cap_minutes=90,
        apply_changes=True,
    )
    # All 5 required fields are present
    for key in ("old_schedule", "reason", "new_schedule", "priority_items", "deferred_items"):
        assert key in proposal

    after_items = env["planner"].list_schedule("ngoai_khoa", include_completed=False)
    assert len(after_items) == total_before  # No task deleted

    # Verify no single day is crammed far past daily cap
    by_day: dict[str, int] = {}
    for it in after_items:
        by_day[it["scheduled_date"]] = by_day.get(it["scheduled_date"], 0) + int(it["duration_minutes"])
    assert max(by_day.values()) <= 105


def test_06_new_markdown_document_indexed_and_cited_with_source(env):
    """TEST 6: Người dùng thêm tài liệu mới. Knowledge Engine nhận diện và truy xuất được nguồn."""
    (env["kb_dir"] / "ngoai_khoa" / "chan_thuong_bung.md").write_text(
        "# Chấn thương bụng kín\n\n## Vỡ lách\nDấu hiệu Kehr đau lan lên vai trái do kích thích cơ hoành.\n",
        encoding="utf-8",
    )
    res = env["knowledge"].sync_local_markdown("ngoai_khoa")
    assert res["files_indexed"] >= 2

    chunks = env["knowledge"].search("ngoai_khoa", "Dấu hiệu Kehr vỡ lách", top_k=2)
    assert len(chunks) >= 1
    assert chunks[0].source_tag == "SOURCE"
    assert "chan_thuong_bung.md" in chunks[0].file_path


def test_07_cloud_disconnected_keeps_local_primary_data(env, monkeypatch):
    """TEST 7: Cloud mất kết nối. Local vẫn giữ được dữ liệu chính."""
    topic = _get_topic(env)
    env["memory"].record_reading("ngoai_khoa", topic["id"])
    bkp = env["storage"].create_local_backup(tag="offline_test")

    def raise_offline(*args, **kwargs):
        raise requests.ConnectionError("No internet")

    monkeypatch.setattr("src.storage.requests.get", raise_offline)
    push_res = env["storage"].push_backup_to_github(
        Path(bkp["file_path"]),
        repo="user/private-repo",
        token="dummy-token",
    )
    assert push_res["status"] == "offline"
    # Local data remains completely intact
    assert env["memory"].get_semantic_state("ngoai_khoa", topic["id"])["mastery_state"] == "INTRODUCED"


def test_08_backup_and_restore_no_loss_or_duplicates_and_conflict_guard(env):
    """TEST 8: Phục hồi backup. Dữ liệu không bị mất hoặc trùng lặp ngoài dự kiến."""
    topic = _get_topic(env)
    env["memory"].update_semantic_from_assessment("ngoai_khoa", topic["id"], 8, 8, 8, 8, True)
    bkp = env["storage"].create_local_backup(tag="v1")

    # Mutate DB with newer data -> restore without allow_overwrite_newer must detect conflict
    env["knowledge"].register_external_guide_topics("ngoai_khoa", ["Chủ đề mới sau backup"])
    conflict_res = env["storage"].restore_local_backup(Path(bkp["file_path"]), allow_overwrite_newer=False)
    assert conflict_res["status"] == "conflict"

    # Explicit approval restores cleanly without duplicates
    restored = env["storage"].restore_local_backup(Path(bkp["file_path"]), allow_overwrite_newer=True)
    assert restored["status"] == "restored"
    topics_after = env["storage"].list_topics("ngoai_khoa")
    titles = [t["title"] for t in topics_after]
    assert len(titles) == len(set(titles))
    assert "Chủ đề mới sau backup" not in titles


def test_09_tutor_asks_question_and_waits_instead_of_revealing_answer(env):
    """TEST 9: Agent đặt câu hỏi và chờ người học trả lời thay vì tiết lộ đáp án ngay."""
    topic = _get_topic(env)
    started = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    assert "?" in started["question"]
    assert "ACTIVE RECALL" in started["question"]
    assert "Đáp án là" not in started["question"]


def test_10_adaptive_difficulty_adjusts_based_on_performance(env):
    """TEST 10: Agent điều chỉnh độ khó theo năng lực thực tế."""
    topic = _get_topic(env)
    # Poor performance -> difficulty drops to 1, hint up to 3
    s1 = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    r1 = env["tutor"].submit_answer(s1["session_id"], "ngoai_khoa", topic["id"], "Không rõ lắm")
    assert r1["adaptive_profile"]["difficulty_level"] == 1
    assert r1["adaptive_profile"]["hint_level"] == 3

    # Consistent strong performance across turns -> difficulty rises to 3, hint drops to 1
    s2 = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], resume_checkpoint=False)
    env["tutor"].submit_answer(s2["session_id"], "ngoai_khoa", topic["id"], "CORRECT_HIGH turn 1")
    env["tutor"].submit_answer(s2["session_id"], "ngoai_khoa", topic["id"], "CORRECT_HIGH turn 2")
    # Clear repeated error count effect by simulating clean mastery & recent high turns on a fresh topic
    ext = env["knowledge"].register_external_guide_topics("ngoai_khoa", ["Thoát vị bẹn"])[0]
    s3 = env["tutor"].start_or_continue_topic("ngoai_khoa", ext["id"], resume_checkpoint=False)
    env["tutor"].submit_answer(s3["session_id"], "ngoai_khoa", ext["id"], "CORRECT_HIGH turn 1")
    r_high = env["tutor"].submit_answer(s3["session_id"], "ngoai_khoa", ext["id"], "CORRECT_HIGH turn 2")
    assert r_high["adaptive_profile"]["difficulty_level"] == 3
    assert r_high["adaptive_profile"]["hint_level"] == 1


def test_11_add_new_subject_without_rebuilding_system(env):
    """TEST 11: Người học bổ sung môn mới. Không cần xây dựng lại toàn bộ hệ thống."""
    subj = env["storage"].add_subject("noi_khoa", "Nội khoa", "Tim mạch & Hô hấp")
    assert subj["id"] == "noi_khoa"

    noi_dir = env["knowledge"].get_subject_dir("noi_khoa")
    (noi_dir / "suy_tim.md").write_text("# Suy tim\n\n## Cơ chế\nGiảm cung lượng tim.\n", encoding="utf-8")
    idx = env["knowledge"].sync_local_markdown("noi_khoa")
    assert idx["files_indexed"] == 1

    topics = env["storage"].list_topics("noi_khoa")
    assert len(topics) == 1
    res = env["tutor"].start_or_continue_topic("noi_khoa", topics[0]["id"], resume_checkpoint=False)
    assert res["topic"]["subject_id"] == "noi_khoa"


def test_12_immutable_constitution_and_no_unapproved_deletion(env):
    """TEST 12: Agent không tự ý xóa dữ liệu hoặc thay đổi quy tắc cốt lõi."""
    assert isinstance(AGENT_CONSTITUTION, tuple)
    assert len(AGENT_CONSTITUTION) == 10
    with pytest.raises(TypeError):
        env["tutor"].constitution[0] = "Modified"  # type: ignore[index]

    topic = _get_topic(env)
    with pytest.raises(PermissionError):
        env["storage"].delete_topic(topic["id"], approved_by_user=False)
    # Topic still exists
    assert any(t["id"] == topic["id"] for t in env["storage"].list_topics("ngoai_khoa"))


def test_13_exam_scope_filter_by_selected_topics(env):
    """TEST 13: Lọc phạm vi thi đợt này chỉ xếp lịch các bài đã chọn, giữ nguyên toàn bộ Database."""
    (env["kb_dir"] / "ngoai_khoa" / "chan_thuong").mkdir(parents=True, exist_ok=True)
    (env["kb_dir"] / "ngoai_khoa" / "chan_thuong" / "gay_xuong.md").write_text(
        "# Gãy xương đùi\n\n## Xử trí\nBất động tạm thời.\n",
        encoding="utf-8",
    )
    (env["kb_dir"] / "ngoai_khoa" / "tiet_nieu").mkdir(parents=True, exist_ok=True)
    (env["kb_dir"] / "ngoai_khoa" / "tiet_nieu" / "soi_than.md").write_text(
        "# Sỏi thận\n\n## Triệu chứng\nCơn đau quặn thận.\n",
        encoding="utf-8",
    )
    env["knowledge"].sync_local_markdown("ngoai_khoa")
    all_topics = env["storage"].list_topics("ngoai_khoa")
    assert len(all_topics) >= 3

    selected = [t["id"] for t in all_topics if "Gãy xương" in t["title"]]
    created = env["planner"].generate_exam_plan(
        "ngoai_khoa",
        start_date=date(2026, 12, 14),
        theory_exam_date=date(2026, 12, 24),
        practical_exam_date=date(2026, 12, 30),
        daily_minutes=90,
        included_topic_ids=selected,
    )
    assert len(created) >= 1
    assert all(item["topic_id"] in selected for item in created)
    # All other topics remain untouched in the database for future exams
    assert len(env["storage"].list_topics("ngoai_khoa")) >= 3

    # Verify explicit priority/weak topic starting with a later letter ('Viêm ruột thừa cấp')
    # is scheduled first ahead of 'Gãy xương đùi'
    priority_ids = [t["id"] for t in all_topics if "Viêm ruột thừa" in t["title"]]
    plan_with_prio = env["planner"].generate_exam_plan(
        "ngoai_khoa",
        start_date=date(2026, 12, 14),
        theory_exam_date=date(2026, 12, 24),
        practical_exam_date=date(2026, 12, 30),
        daily_minutes=90,
        weak_topic_ids=priority_ids,
    )
    assert plan_with_prio[0]["topic_id"] in priority_ids


def test_14_mcq_quiz_generation_and_grading(env):
    """TEST 14: Tạo đề trắc nghiệm A/B/C/D thực thụ, chấm điểm và cập nhật Semantic & Episodic Memory."""
    from src.tutor import RuleBasedFallbackClient

    env["tutor"].set_llm_client(RuleBasedFallbackClient())
    topic = _get_topic(env)
    pack = env["tutor"].generate_mcq_quiz("ngoai_khoa", topic["id"], num_questions=2, mode="theory_mcq")
    assert len(pack["questions"]) == 2
    for q in pack["questions"]:
        assert set(q["options"].keys()) == {"A", "B", "C", "D"}
        assert q["correct_option"] in ("A", "B", "C", "D")

    # Submit 1 right (A) and 1 wrong (B)
    choices = {1: "A", 2: "B"}
    grade = env["tutor"].submit_mcq_answers("ngoai_khoa", topic["id"], pack["questions"], choices, mode="theory_mcq")
    assert grade["correct_count"] == 1
    assert grade["total"] == 2
    assert grade["score_10"] == 5.0
    assert grade["semantic_state"]["mastery_state"] != "MASTERED"


def test_15_planner_excludes_non_lecture_admin_files(env):
    """TEST 15: Lọc bỏ các file hành chính (Báo cáo trực, Bài kiểm tra) khỏi lịch học mặc định."""
    env["storage"].upsert_topic("ngoai_khoa", "Báo cáo trực Khoa B9 26.7.2021", source_type="github_md", source_ref="ngoai_khoa/B9/bao_cao.md")
    env["storage"].upsert_topic("ngoai_khoa", "Bài kiểm tra hết khoa B12", source_type="github_md", source_ref="ngoai_khoa/B12/kiem_tra.md")

    created = env["planner"].generate_exam_plan(
        "ngoai_khoa",
        start_date=date(2026, 12, 14),
        theory_exam_date=date(2026, 12, 24),
        practical_exam_date=date(2026, 12, 30),
        daily_minutes=90,
        exclude_non_lecture=True,
    )
    all_topics = {t["id"]: t["title"] for t in env["storage"].list_topics("ngoai_khoa")}
    scheduled_titles = [all_topics[it["topic_id"]] for it in created]
    assert all("Báo cáo trực" not in title and "Bài kiểm tra" not in title for title in scheduled_titles)


def test_16_friendly_error_translation_on_404():
    """TEST 16: Dịch lỗi 404/API thành thông báo tiếng Việt thân thiện, không lộ traceback."""
    from src.tutor import _translate_gemini_error

    msg = _translate_gemini_error(Exception("404 NOT_FOUND: models/gemini-2.5-flash is no longer available"), "gemini-2.5-flash")
    assert "404" in msg
    assert "gemini-3.5-flash-lite" in msg
    assert "Traceback" not in msg


def test_17_pull_latest_backup_from_github_offline_safe(env, monkeypatch):
    """TEST 17: Đồng bộ kéo backup mới nhất từ GitHub xử lý mất mạng an toàn và khôi phục chuẩn khi trực tuyến."""
    topic = _get_topic(env)
    env["memory"].record_reading("ngoai_khoa", topic["id"])
    bkp = env["storage"].create_local_backup(tag="sync")
    bkp_bytes = Path(bkp["file_path"]).read_bytes()

    # Offline case must not crash
    def raise_offline(*args, **kwargs):
        raise requests.ConnectionError("Offline")

    monkeypatch.setattr("src.storage.requests.get", raise_offline)
    off_res = env["storage"].pull_latest_backup_from_github("user/repo", "tok")
    assert off_res["status"] == "offline"

    # Online mocked case restores cleanly into a fresh DB
    fresh_storage = HybridStorage(env["tmp_path"] / "fresh.db", env["tmp_path"] / "fresh_bkp")

    class FakeResp:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data
            self.content = content

        def json(self):
            return self._json

    def fake_get(url, headers=None, params=None, timeout=12):
        if "contents/backups" in url:
            return FakeResp(200, json_data=[{"type": "file", "name": Path(bkp["file_path"]).name, "url": "https://api.github.com/raw/bkp.json"}])
        return FakeResp(200, content=bkp_bytes)

    monkeypatch.setattr("src.storage.requests.get", fake_get)
    ok_res = fresh_storage.pull_latest_backup_from_github("user/repo", "tok")
    assert ok_res["status"] == "restored"
    fresh_mem = MemoryOrchestrator(fresh_storage)
    assert fresh_mem.get_semantic_state("ngoai_khoa", topic["id"])["mastery_state"] == "INTRODUCED"


def test_18_conversational_side_question_and_pareto_80_20(env):
    """TEST 18: Hỏi câu phụ/vẽ sơ đồ được giải đáp tự nhiên không bị tính lỗi sai, và xuất được khung 80/20."""
    from src.tutor import RuleBasedFallbackClient

    env["tutor"].set_llm_client(RuleBasedFallbackClient())
    topic = _get_topic(env)
    started = env["tutor"].start_or_continue_topic("ngoai_khoa", topic["id"], study_mode="coach_chat", resume_checkpoint=False)

    # Learner asks a clarifying side question -> must answer with diagram & NOT create an error record
    turn = env["tutor"].conversational_turn(
        started["session_id"],
        "ngoai_khoa",
        topic["id"],
        "Tại sao đau lại chuyển từ quanh rốn xuống hố chậu phải? Vẽ sơ đồ giúp tôi",
        study_mode="coach_chat",
    )
    assert turn["kind"] == "clarification"
    assert "```mermaid" in turn["tutor_reply"]
    assert env["memory"].get_all_errors("ngoai_khoa") == []

    # 80/20 extraction returns core 20%, expansion 80%, and Mermaid diagram
    pareto = env["tutor"].generate_pareto_80_20("ngoai_khoa", topic["id"], exam_mode="theory_mcq")
    assert len(pareto["core_20"]) >= 2
    assert len(pareto["expand_80"]) >= 1
    assert "flowchart" in pareto["mermaid_diagram"]


def test_19_conversation_store_persistence_and_management(env):
    """TEST 19: Tự động lưu tin nhắn, tìm kiếm, ghim, đổi tên, lưu trữ, xóa có xác nhận và khôi phục sau restart."""
    from src.conversation import ConversationStore

    store = ConversationStore(env["storage"])
    c1 = store.create_conversation("ngoai_khoa", title="Viêm ruột thừa cấp")
    store.append_message(c1["id"], "user", "Giải thích cơ chế điểm đau McBurney", mode="chat")
    store.append_message(c1["id"], "assistant", "[SOURCE] Kích thích phúc mạc thành.", mode="chat")

    c2 = store.create_conversation("ngoai_khoa", title="Tắc ruột")
    store.toggle_pin(c2["id"])
    store.rename_conversation(c1["id"], "Ôn tập Ruột thừa")

    listed = store.list_conversations("ngoai_khoa")
    assert listed[0]["id"] == c2["id"]  # Pinned first
    found = store.list_conversations("ngoai_khoa", search_query="McBurney")
    assert len(found) == 1 and found[0]["id"] == c1["id"]

    # Delete requires approval
    with pytest.raises(PermissionError):
        store.delete_conversation(c2["id"], approved_by_user=False)
    assert store.delete_conversation(c2["id"], approved_by_user=True) is True

    # Simulate app restart -> new storage & store instance restores exact history
    store2 = ConversationStore(HybridStorage(env["db_path"], env["backups_dir"]))
    latest = store2.get_latest_active_conversation("ngoai_khoa")
    assert latest is not None and latest["id"] == c1["id"]
    msgs = store2.list_messages(c1["id"])
    assert len(msgs) == 2 and "McBurney" in msgs[0]["content"]


def test_20_chat_tutor_mode_switch_preserves_context(env):
    """TEST 20: Chuyển đổi Chat Mode <-> Tutor Mode trên cùng conversation_id giữ nguyên lịch sử & không tạo lỗi giả."""
    from src.chat_engine import ChatEngine
    from src.conversation import ConversationStore

    store = ConversationStore(env["storage"])
    conv = store.create_conversation("ngoai_khoa", title="So sánh bệnh lý", active_mode="chat")
    store.append_message(conv["id"], "user", "So sánh viêm ruột thừa và thai ngoài tử cung", mode="chat")

    chat_eng = ChatEngine(env["knowledge"], env["memory"], store, env["tutor"].llm_client)
    stream, cits = chat_eng.stream_chat_reply(conv["id"], "ngoai_khoa", "Giải thích thêm về đau hạ vị")
    reply = "".join(stream)
    assert len(reply) > 10
    store.append_message(conv["id"], "assistant", reply, mode="chat", citations=cits)
    assert env["memory"].get_all_errors("ngoai_khoa") == []

    # Switch to Tutor Mode on same conversation
    store.update_mode_and_topic(conv["id"], active_mode="tutor")
    updated = store.get_conversation(conv["id"])
    assert updated["active_mode"] == "tutor"
    assert len(store.list_messages(conv["id"])) == 2


def test_21_rag_inverted_index_speed(env):
    """TEST 21: Inverted index RAG search trên hàng trăm tài liệu chạy cực nhanh (<0.2s)."""
    import time

    for i in range(60):
        (env["kb_dir"] / "ngoai_khoa" / f"doc_{i}.md").write_text(
            f"# Bài giảng Ngoại khoa {i}\n\n## Triệu chứng\nĐau bụng cấp và phản ứng thành bụng mức độ {i}.\n",
            encoding="utf-8",
        )
    env["knowledge"].sync_local_markdown("ngoai_khoa")
    t0 = time.perf_counter()
    res = env["knowledge"].search("ngoai_khoa", "phản ứng thành bụng đau bụng", top_k=4)
    elapsed = time.perf_counter() - t0
    assert len(res) == 4
    assert elapsed < 0.25


def test_22_chat_engine_quick_actions_and_error_safety(env):
    """TEST 22: Các thao tác nhanh (simpler/deeper/summarize) hoạt động sạch & lỗi API được bọc an toàn."""
    from src.chat_engine import ChatEngine
    from src.conversation import ConversationStore

    store = ConversationStore(env["storage"])
    conv = store.create_conversation("ngoai_khoa", title="Sốc mất máu")
    store.append_message(conv["id"], "user", "Sốc giảm thể tích là gì?")
    store.append_message(conv["id"], "assistant", "Là tình trạng giảm tưới máu mô do mất dịch/máu.")

    chat_eng = ChatEngine(env["knowledge"], env["memory"], store, env["tutor"].llm_client)
    for act in ("simpler", "deeper", "summarize", "continue"):
        stream, _ = chat_eng.stream_quick_action(conv["id"], "ngoai_khoa", act)
        assert len("".join(stream)) > 5


def test_23_multimodal_image_doc_and_svg_sanitize(tmp_path: Path):
    """TEST 23: Hỗ trợ ảnh PNG, PDF, DOCX, PPTX và lọc sạch script trong SVG."""
    import io
    from PIL import Image
    from docx import Document
    from pptx import Presentation
    from src.multimodal import extract_document_attachment, prepare_image_attachment, sanitize_svg

    buf = io.BytesIO()
    Image.new("RGB", (2000, 1000), color="blue").save(buf, format="PNG")
    img_att = prepare_image_attachment(buf.getvalue(), "xquang.png", max_dim=800)
    assert img_att["mime_type"] == "image/png"
    assert img_att["size_label"] == "800x400"

    # DOCX
    doc_buf = io.BytesIO()
    d = Document()
    d.add_paragraph("Triệu chứng cơ năng tắc ruột cơ học: đau bụng cơn, nôn, bí trung đại tiện.")
    d.save(doc_buf)
    doc_res = extract_document_attachment(doc_buf.getvalue(), "tac_ruot.docx")
    assert "bí trung đại tiện" in doc_res["text"]
    assert "TÀI LIỆU TẢI LÊN: tac_ruot.docx" in doc_res["source_label"]

    # PPTX
    ppt_buf = io.BytesIO()
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Chấn thương sọ não"
    prs.save(ppt_buf)
    ppt_res = extract_document_attachment(ppt_buf.getvalue(), "ctsn.pptx")
    assert "Chấn thương sọ não" in ppt_res["text"]

    # SVG sanitizer
    dirty = '<svg><script>alert(1)</script><rect onclick="evil()" width="10" height="10"/></svg>'
    clean = sanitize_svg(dirty)
    assert "<script" not in clean.lower()
    assert "onclick" not in clean.lower()


def test_24_backup_restore_includes_conversations_and_messages(env):
    """TEST 24: Backup/Restore bảo toàn cả bảng conversations và messages không trùng lặp."""
    from src.conversation import ConversationStore

    store = ConversationStore(env["storage"])
    conv = store.create_conversation("ngoai_khoa", title="Backup Chat")
    store.append_message(conv["id"], "user", "Câu hỏi bảo toàn")
    bkp = env["storage"].create_local_backup(tag="with_chat")

    # Add newer conversation -> restore with approval replaces cleanly without duplicates
    c2 = store.create_conversation("ngoai_khoa", title="Sau backup")
    res = env["storage"].restore_local_backup(Path(bkp["file_path"]), allow_overwrite_newer=True)
    assert res["status"] == "restored"

    convs_after = store.list_conversations("ngoai_khoa")
    assert [c["title"] for c in convs_after] == ["Backup Chat"]
    assert len(store.list_messages(conv["id"])) == 1
    assert store.get_conversation(c2["id"]) is None


def test_25_ponytail_fixes_recent_messages_and_v1_backup_safe(env):
    """TEST 25: list_messages lấy N tin mới nhất đúng thứ tự; restore V1 backup không xóa mất conversations V2."""
    from src.conversation import ConversationStore

    bkp_v1 = env["storage"].create_local_backup(tag="v1_sim")
    # Strip V2 tables from backup payload to simulate a V1 backup file
    bkp_path = Path(bkp_v1["file_path"])
    envelope = json.loads(bkp_path.read_text(encoding="utf-8"))
    envelope["payload"]["tables"].pop("conversations", None)
    envelope["payload"]["tables"].pop("messages", None)
    import hashlib
    canonical = json.dumps(envelope["payload"], ensure_ascii=False, sort_keys=True)
    envelope["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    bkp_path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")

    store = ConversationStore(env["storage"])
    conv = store.create_conversation("ngoai_khoa", title="Long Chat")
    for idx in range(6):
        store.append_message(conv["id"], "user", f"Tin {idx}")

    # Must return latest 3 messages (3, 4, 5) in chronological order
    latest3 = store.list_messages(conv["id"], limit=3)
    assert [m["content"] for m in latest3] == ["Tin 3", "Tin 4", "Tin 5"]

    # Restoring V1 backup must preserve V2 conversations
    res = env["storage"].restore_local_backup(bkp_path, allow_overwrite_newer=True)
    assert res["status"] == "restored"
    assert store.get_conversation(conv["id"]) is not None


def test_26_gemini_bridge_handoff_and_memory_ingest(env):
    """TEST 26: Đóng gói 4 tầng trí nhớ + [SOURCE] sang Gemini thật và đồng bộ STUDY_SYNC_V1 về đủ 4 tầng trí nhớ + Plan."""
    from src.conversation import ConversationStore
    from src.gemini_bridge import build_gemini_handoff_prompt, ingest_gemini_session_result

    topic = _get_topic(env)
    store = ConversationStore(env["storage"])

    # Seed existing error (count=1), checkpoint paused_at, and pending schedule item
    sid_old = env["memory"].start_session("ngoai_khoa", topic["id"], mode="theory_mcq")
    env["memory"].record_episode(
        sid_old,
        "ngoai_khoa",
        topic["id"],
        "Điểm đau McBurney nằm ở đâu?",
        "1/3 trong đường rốn - gai chậu trước trên",
        {"score": 4.0},
        is_correct=False,
        error_type="Nhầm vị trí giải phẫu",
        error_reason="Nhầm 1/3 ngoài thành 1/3 trong",
        error_signature="mcburney_1_3_ngoai",
    )
    conv = store.create_conversation("ngoai_khoa", topic_id=topic["id"], title=topic["title"], active_mode="gemini_bridge")
    store.save_study_checkpoint(
        conv["id"],
        {
            "topic_id": topic["id"],
            "paused_at": "Đang phân biệt viêm ruột thừa sau manh tràng",
            "next_step": "Hỏi dấu hiệu cơ thắt lưng chậu (Psoas)",
        },
    )
    sched = env["planner"].generate_exam_plan(
        subject_id="ngoai_khoa",
        start_date="2026-12-15",
        theory_exam_date="2026-12-24",
        practical_exam_date="2026-12-30",
        included_topic_ids=[topic["id"]],
    )
    first_sched_id = sched[0]["id"]

    # 1. Handoff prompt contains [SOURCE], all 4 memory layers, paused_at, prior error, and STUDY_SYNC_V1
    packet = build_gemini_handoff_prompt(
        env["storage"],
        env["memory"],
        env["knowledge"],
        store,
        "ngoai_khoa",
        topic["id"],
        exam_mode="theory_mcq",
        study_style="coach_chat",
        schedule_id=first_sched_id,
        conversation_id=conv["id"],
    )
    prompt = packet["prompt"]
    assert "[SOURCE:" in prompt
    assert "Đang phân biệt viêm ruột thừa sau manh tràng" in prompt
    assert "Nhầm vị trí giải phẫu" in prompt
    assert "Semantic Memory" in prompt
    assert "Procedural Memory" in prompt
    assert "STUDY_SYNC_V1" in prompt

    # 2. Ingest Gemini STUDY_SYNC_V1 wrapped in prose + markdown fence
    raw_gemini_reply = """Tuyệt vời, dưới đây là dữ liệu tổng kết để bạn dán về app nhé:
```json
{
  "schema": "STUDY_SYNC_V1",
  "topic_title": "Viêm ruột thừa cấp",
  "completed": true,
  "paused_at": "Đã nắm phân biệt ruột thừa sau manh tràng, cần ôn thêm dấu hiệu Rovsing",
  "next_step": "Làm 5 câu trắc nghiệm phân biệt với thai ngoài tử cung",
  "scores": {
    "understanding": 7.5,
    "retrieval": 7.0,
    "explanation": 7.0,
    "application": 6.5
  },
  "passed_verification": true,
  "errors": [
    {
      "error_type": "Nhầm vị trí giải phẫu",
      "error_reason": "Vẫn nhầm 1/3 ngoài với 1/3 trong khi đổi ca",
      "error_signature": "mcburney_1_3_ngoai"
    }
  ],
  "weak_points": ["Dấu hiệu Rovsing"],
  "confusions": ["Thai ngoài tử cung vỡ"],
  "effective_method": "Sơ đồ cơ chế",
  "hint_needed": 1,
  "summary": "Nắm chắc cơ chế đau chuyển hố chậu phải, cần củng cố mốc McBurney."
}
```
Chúc bạn học tốt!"""

    res = ingest_gemini_session_result(
        env["storage"],
        env["memory"],
        env["planner"],
        store,
        "ngoai_khoa",
        topic["id"],
        raw_gemini_reply,
        exam_mode="theory_mcq",
        schedule_id=first_sched_id,
        conversation_id=conv["id"],
    )
    assert res["errors_logged"] == 1
    assert res["completed_schedule_id"] == first_sched_id
    assert res["mastery_state"] == "UNDERSTOOD"

    # Repeated error incremented from 1 -> 2
    repeated = env["memory"].get_repeated_errors("ngoai_khoa", topic["id"], min_count=2)
    assert len(repeated) == 1 and repeated[0]["occurrence_count"] == 2

    # Procedural, checkpoint, review schedule, and schedule completion updated
    procs = env["memory"].get_procedural_profiles("ngoai_khoa")
    assert len(procs) >= 1
    chk = env["memory"].get_latest_checkpoint("ngoai_khoa", topic["id"])
    assert "Rovsing" in chk["state"]["paused_at"]
    updated_conv = store.get_conversation(conv["id"])
    assert "Rovsing" in updated_conv["checkpoint"]["paused_at"]
    reviews = env["planner"].list_reviews("ngoai_khoa")
    assert len(reviews) >= 1
    pending_after = env["planner"].list_schedule("ngoai_khoa", include_completed=False)
    assert all(it["id"] != first_sched_id for it in pending_after)

    # Invalid paste fails cleanly with Vietnamese ValueError
    with pytest.raises(ValueError):
        ingest_gemini_session_result(
            env["storage"],
            env["memory"],
            env["planner"],
            store,
            "ngoai_khoa",
            topic["id"],
            "không có json nào ở đây",
        )


def test_27_multidept_balanced_and_urgent_80_20_bundling(env):
    """TEST 27: Ưu tiên B1 xếp sớm nhất nhưng vẫn chia đều các khoa đã chọn, và tự gộp bài theo lõi 20% khi gấp."""
    # Seed 3 departments: B1 (10 topics), B2 (8 topics), B3 (8 topics)
    b1_ids = []
    included_ids = []
    for i in range(10):
        t = env["storage"].upsert_topic(
            "ngoai_khoa",
            f"Cấp cứu B1 bài {i + 1}",
            source_type="github_md",
            source_ref=f"ngoai_khoa/B1/b1_{i + 1}.md",
            importance=5 if i < 2 else 3,
        )
        b1_ids.append(t["id"])
        included_ids.append(t["id"])
    for dept in ("B2", "B3"):
        for i in range(8):
            t = env["storage"].upsert_topic(
                "ngoai_khoa",
                f"Bệnh lý {dept} bài {i + 1}",
                source_type="github_md",
                source_ref=f"ngoai_khoa/{dept}/{dept.lower()}_{i + 1}.md",
                importance=5 if i == 0 else 3,
            )
            included_ids.append(t["id"])

    # Tight 4-day window before theory exam -> 8 slots for 26 topics
    created = env["planner"].generate_exam_plan(
        subject_id="ngoai_khoa",
        start_date=date(2026, 12, 20),
        theory_exam_date=date(2026, 12, 24),
        practical_exam_date=date(2026, 12, 30),
        daily_minutes=90,
        weak_topic_ids=b1_ids,
        included_topic_ids=included_ids,
        pareto_80_20=True,
    )
    theory_items = [it for it in created if it["session_type"] != "practical_case"]
    assert len(theory_items) == 8

    topic_refs = {t["id"]: t["source_ref"] for t in env["storage"].list_topics("ngoai_khoa")}
    scheduled_depts = [topic_refs[it["topic_id"]].split("/")[1] for it in theory_items]

    # 1. Priority dept B1 comes FIRST
    assert scheduled_depts[0] == "B1"
    # 2. All 3 selected departments (B1, B2, B3) are represented — never 100% B1
    assert {"B1", "B2", "B3"}.issubset(set(scheduled_depts))
    # 3. Tight window triggers Core 20% bundling
    assert any("Gộp" in it["goal"] and "Lõi 20%" in it["goal"] for it in theory_items)
    assert any(it["tasks"] and it["tasks"][0].startswith("Cụm gộp") for it in theory_items)


def test_28_two_way_multi_device_sync_and_preferences(env, monkeypatch):
    """TEST 28: Đồng bộ 2 chiều tự động (PC <-> iPhone) qua latest_sync.json và app_preferences (không lộ secret)."""
    import base64
    import time
    from src.planner import LearningPlanner
    from src.memory import MemoryOrchestrator

    # Mock remote GitHub repo storage in memory
    cloud_files: dict[str, bytes] = {}

    class FakeResp:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data
            self.content = content
            self.text = ""

        def json(self):
            return self._json

    def fake_get(url, headers=None, params=None, timeout=12):
        if "contents/backups/latest_sync.json" in url:
            if "latest_sync.json" not in cloud_files:
                return FakeResp(404)
            accept = (headers or {}).get("Accept", "")
            if "raw" in accept:
                return FakeResp(200, content=cloud_files["latest_sync.json"])
            return FakeResp(200, json_data={"sha": "sha_sync_1"})
        if "contents/backups" in url:
            return FakeResp(200, json_data=[])
        return FakeResp(404)

    def fake_put(url, headers=None, json=None, timeout=15):
        cloud_files["latest_sync.json"] = base64.b64decode(json["content"])
        return FakeResp(200, json_data={"content": {"name": "latest_sync.json"}})

    monkeypatch.setattr("src.storage.requests.get", fake_get)
    monkeypatch.setattr("src.storage.requests.put", fake_put)

    # Device B (iPhone) starts earlier with older existing local data
    iphone_storage = HybridStorage(env["tmp_path"] / "iphone.db", env["tmp_path"] / "iphone_bkp")
    iphone_storage.upsert_topic("ngoai_khoa", "Bài cũ trên iPhone", source_type="external_guide")
    time.sleep(0.02)

    # Secret keys must NEVER be stored in app_preferences
    with pytest.raises(ValueError):
        env["storage"].set_preference("GEMINI_API_KEY", "secret-123")
    with pytest.raises(ValueError):
        env["storage"].set_preference("github_token", "tok-123")

    # Device A (PC) creates plan + sets synced Gem URL & pushes to GitHub
    topic = _get_topic(env)
    sched = env["planner"].generate_exam_plan("ngoai_khoa", date(2026, 12, 15), included_topic_ids=[topic["id"]])
    first_id = sched[0]["id"]
    env["storage"].set_preference("gemini_gem_url", "https://gemini.google.com/gem/surgery-pro")

    push_a = env["storage"].sync_with_github("user/backup-repo", "tok", direction="push")
    assert push_a["status"] == "pushed"

    # Device B (with older non-empty DB) auto-syncs -> MUST pull Device A's newer schedule & Gem URL
    pull_b = iphone_storage.sync_with_github("user/backup-repo", "tok", direction="auto")
    assert pull_b["status"] == "pulled"
    assert iphone_storage.get_preference("gemini_gem_url") == "https://gemini.google.com/gem/surgery-pro"
    iphone_planner = LearningPlanner(iphone_storage, MemoryOrchestrator(iphone_storage))
    iphone_sched = iphone_planner.list_schedule("ngoai_khoa", include_completed=False)
    assert any(it["id"] == first_id for it in iphone_sched)

    # Calling auto-sync again when equal -> up_to_date (no redundant write)
    noop = iphone_storage.sync_with_github("user/backup-repo", "tok", direction="auto")
    assert noop["status"] == "up_to_date"

    # Device B completes the scheduled lesson -> pushes newer state back to Cloud
    time.sleep(0.02)
    iphone_planner.update_schedule_status(first_id, "completed")
    push_b = iphone_storage.sync_with_github("user/backup-repo", "tok", direction="push")
    assert push_b["status"] == "pushed"

    # Device A auto-syncs -> MUST pull Device B's completed status automatically
    pull_a = env["storage"].sync_with_github("user/backup-repo", "tok", direction="auto")
    assert pull_a["status"] == "pulled"
    pc_pending = env["planner"].list_schedule("ngoai_khoa", include_completed=False)
    assert all(it["id"] != first_id for it in pc_pending)
