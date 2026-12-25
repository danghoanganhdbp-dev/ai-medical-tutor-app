"""Tests for the gamified Practical Surgery V1 Event (25/12 – 30/12)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.knowledge import KnowledgeEngine
from src.practical_event import (
    EVENT_DAYS,
    build_quest_gemini_prompt,
    complete_quest,
    get_event_stats,
    ingest_event_sync_result,
    load_event_progress,
    reset_quest,
)
from src.storage import HybridStorage


@pytest.fixture
def event_env(tmp_path: Path):
    db_path = tmp_path / "data" / "medical_tutor.db"
    backups_dir = tmp_path / "backups"
    kb_dir = tmp_path / "knowledge_base"
    (kb_dir / "ngoai_khoa").mkdir(parents=True, exist_ok=True)
    (kb_dir / "ngoai_khoa" / "dai_cuong_gay_xuong.md").write_text(
        "# Đại cương gãy xương\n\n## Dấu hiệu chắc chắn\nBiến dạng, cử động bất thường, lạo xạo xương.\n",
        encoding="utf-8",
    )
    storage = HybridStorage(db_path, backups_dir)
    knowledge = KnowledgeEngine(storage, kb_dir)
    knowledge.sync_local_markdown("ngoai_khoa")
    return storage, knowledge


def test_event_structure_covers_all_6_days_and_departments():
    assert len(EVENT_DAYS) == 6
    codes = [d["dept_code"] for d in EVENT_DAYS]
    assert codes == ["BM1", "BM2", "BM7", "BM9", "BM12+BM5", "FINAL"]
    for d in EVENT_DAYS[:5]:
        assert len(d["quests"]) == 3
        assert [q["kind"] for q in d["quests"]] == ["exam", "mechanism", "boss"]


def test_build_quest_prompt_is_focused_and_grounded(event_env):
    storage, knowledge = event_env
    pkt = build_quest_gemini_prompt(storage, knowledge, "d1_q1", subject_id="ngoai_khoa")
    assert "BM1" in pkt["prompt"]
    assert "EVENT_SYNC_V1" in pkt["prompt"]
    assert "HOÀN THÀNH ẢI" in pkt["prompt"]
    assert pkt["chunks_count"] >= 1
    assert pkt["char_count"] < 9000


def test_complete_ingest_and_reset_quest_persists_xp_and_badges(event_env):
    storage, _ = event_env

    # Complete all 3 quests of Day 1 via JSON sync + direct complete
    res1 = complete_quest(storage, "d1_q1", score=8.5, max_combo=4, today_iso="2026-12-25")
    assert res1["earned_xp"] == 150  # 120 base + 30 bonus
    assert res1["already_done"] is False

    raw_json = (
        "```json\n"
        + json.dumps(
            {
                "schema": "EVENT_SYNC_V1",
                "quest_id": "d1_q2",
                "score": 9.0,
                "max_combo": 5,
                "weak_traps": ["Nhầm dấu hiệu CEK và tắc mạch"],
                "summary": "Nắm chắc vòng xoắn bệnh sinh CEK",
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    res2 = ingest_event_sync_result(storage, "d1_q2", raw_json)
    assert res2["earned_xp"] == 180  # 150 base + 30 bonus

    complete_quest(storage, "d1_q3", score=8.0, max_combo=3, today_iso="2026-12-25")

    prog = load_event_progress(storage)
    stats = get_event_stats(prog)
    assert stats["done_quests"] == 3
    assert "Huy hiệu Xương Khớp" in stats["unlocked_badges"]
    assert stats["day_status"][1]["boss_cleared"] is True
    assert "Nhầm dấu hiệu CEK và tắc mạch" in prog["weak_traps"]

    # Resetting one quest deducts its XP and revokes the day badge
    reset_quest(storage, "d1_q3")
    stats_after = get_event_stats(load_event_progress(storage))
    assert stats_after["done_quests"] == 2
    assert "Huy hiệu Xương Khớp" not in stats_after["unlocked_badges"]
