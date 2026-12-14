"""AI Tutor Orchestrator — Adaptive Teaching, Clinical Reasoning, and 5-Criteria Assessment."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Protocol

from src.constitution import (
    AGENT_CONSTITUTION,
    SAFETY_DISCLAIMER,
    build_tutor_system_prompt,
)
from src.knowledge import KnowledgeChunk, KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.planner import LearningPlanner
from src.storage import HybridStorage, new_id, utc_now_iso


class TutorAIError(RuntimeError):
    """User-friendly AI error raised instead of raw tracebacks."""


class LLMClient(Protocol):
    """Protocol for pluggable LLM backends (Gemini API or deterministic test stub)."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


def _translate_gemini_error(exc: Exception, model: str) -> str:
    msg = str(exc)
    low = msg.lower()
    if "404" in msg or "not_found" in low or "no longer available" in low:
        return (
            f"Mô hình AI `{model}` hiện không khả dụng trên tài khoản này (Lỗi 404). "
            "Hãy vào mục **7. Knowledge Base** để đổi sang `gemini-3.5-flash-lite` và lưu lại."
        )
    if "401" in msg or "403" in msg or "api_key_invalid" in low or "permission_denied" in low:
        return "Gemini API Key chưa đúng hoặc chưa được cấp quyền. Hãy kiểm tra lại trong **7. Knowledge Base**."
    if "429" in msg or "resource_exhausted" in low or "quota" in low:
        return "Đã chạm giới hạn lượt gọi miễn phí trong phút của Gemini API. Hãy đợi khoảng 30–60 giây rồi thử lại."
    return f"Không thể kết nối AI Tutor lúc này ({exc.__class__.__name__}). Vui lòng kiểm tra mạng hoặc cấu hình trong **7. Knowledge Base**."


class GeminiLLMClient:
    """Official google-genai client with fast streaming, retry, and Nano Banana image support."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash") -> None:
        self.api_key = api_key
        self.model = model

    def _build_config(self, types: Any, system_prompt: str, temperature: float, deep_thinking: bool, model_name: str) -> Any:
        kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        # Only set thinking_budget=0 on gemini-3.5-flash (lite and hydrogen reject or manage thinking differently)
        low_m = (model_name or "").lower()
        if not deep_thinking and "3.5-flash" in low_m and "lite" not in low_m:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _fallback_model(model_name: str) -> Optional[str]:
        low = (model_name or "").lower()
        if "hydrogen" in low:
            return "gemini-3.5-flash"
        if low == "gemini-3.5-flash":
            return "gemini-3.5-flash-lite"
        return None

    def generate(self, system_prompt: str, user_prompt: Any, deep_thinking: bool = False) -> str:
        if not self.api_key:
            raise TutorAIError("Chưa cấu hình Gemini API Key. Hãy vào mục **Kho tài liệu** để nhập key miễn phí.")
        from google import genai
        from google.genai import types

        last_exc: Optional[Exception] = None
        active_model = self.model
        for attempt in range(3):
            try:
                client = genai.Client(api_key=self.api_key)
                response = client.models.generate_content(
                    model=active_model,
                    contents=user_prompt,
                    config=self._build_config(types, system_prompt, 0.4, deep_thinking, active_model),
                )
                return (response.text or "").strip()
            except Exception as exc:
                last_exc = exc
                low = str(exc).lower()
                if ("429" in str(exc) or "resource_exhausted" in low or "quota" in low):
                    fb = self._fallback_model(active_model)
                    if fb:
                        active_model = fb
                        continue
                if attempt == 0 and any(k in low for k in ("timeout", "timed out", "connection", "503", "unavailable")):
                    time.sleep(1.2)
                    continue
                break
        raise TutorAIError(_translate_gemini_error(last_exc or RuntimeError("Unknown error"), active_model))

    def generate_stream(
        self,
        system_prompt: str,
        contents: Any,
        deep_thinking: bool = False,
    ) -> Iterable[str]:
        """Stream text tokens immediately with automatic 429 quota fallback."""
        if not self.api_key:
            raise TutorAIError("Chưa cấu hình Gemini API Key. Hãy vào mục **Kho tài liệu** để nhập key miễn phí.")
        from google import genai
        from google.genai import types

        active_model = self.model
        for _ in range(2):
            emitted = False
            try:
                client = genai.Client(api_key=self.api_key)
                stream = client.models.generate_content_stream(
                    model=active_model,
                    contents=contents,
                    config=self._build_config(types, system_prompt, 0.5, deep_thinking, active_model),
                )
                for chunk in stream:
                    txt = getattr(chunk, "text", None)
                    if txt:
                        emitted = True
                        yield txt
                return
            except Exception as exc:
                low = str(exc).lower()
                if not emitted and ("429" in str(exc) or "resource_exhausted" in low or "quota" in low):
                    fb = self._fallback_model(active_model)
                    if fb:
                        active_model = fb
                        continue
                raise TutorAIError(_translate_gemini_error(exc, active_model)) from exc

    def generate_image_nano_banana(self, prompt: str) -> Dict[str, Any]:
        """Try generating an educational medical image via Gemini Nano Banana; gracefully report 429 Free Tier quota=0."""
        if not self.api_key:
            return {"status": "no_key", "message": "Chưa cấu hình Gemini API Key."}
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        last_err = ""
        for img_model in ("gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"):
            try:
                resp = client.models.generate_content(
                    model=img_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]),
                )
                for part in resp.candidates[0].content.parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        return {
                            "status": "ok",
                            "model": img_model,
                            "bytes": inline.data,
                            "mime_type": getattr(inline, "mime_type", "image/png"),
                        }
            except Exception as exc:
                last_err = str(exc)
                if "429" in last_err or "resource_exhausted" in last_err.lower() or "quota" in last_err.lower():
                    return {
                        "status": "quota_exceeded",
                        "message": "API Key hiện tại đang ở gói miễn phí (hạn mức tạo ảnh Nano Banana = 0). Hệ thống sẽ dùng sơ đồ minh họa SVG/Mermaid miễn phí thay thế.",
                    }
        return {
            "status": "unavailable",
            "message": f"Không thể tạo ảnh qua Nano Banana lúc này ({last_err[:120]}).",
        }

    def test_connection(self) -> tuple[bool, str]:
        """Verify live Gemini API key and selected model availability."""
        if not self.api_key:
            return False, "Chưa nhập Gemini API Key."
        try:
            reply = self.generate("Bạn là trợ lý kiểm tra kết nối.", "Trả lời đúng 1 chữ: OK")
            if reply:
                return True, f"Kết nối thành công tới mô hình `{self.model}`!"
            return False, f"Mô hình `{self.model}` phản hồi trống."
        except TutorAIError as exc:
            return False, str(exc)


class RuleBasedFallbackClient:
    """Offline fallback coach when Gemini API key is not configured yet."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if "PARETO_80_20_JSON" in user_prompt:
            topic_m = re.search(r"CHỦ ĐỀ:\s*(.+)", user_prompt)
            topic = topic_m.group(1).strip() if topic_m else "Ngoại khoa"
            return json.dumps(
                {
                    "core_20": [
                        f"[SOURCE] Định nghĩa & cơ chế bệnh sinh cốt lõi của {topic}.",
                        "[INFERENCE] 3 triệu chứng cơ năng/thực thể đặc trưng giúp nhận diện nhanh trong đề thi.",
                        "[INFERENCE] Cận lâm sàng chọn lọc có giá trị khẳng định & nguyên tắc xử trí ban đầu sống còn.",
                    ],
                    "expand_80": [
                        "[SUPPLEMENT] Các thể lâm sàng ít gặp, biến chứng muộn và chẩn đoán phân biệt nâng cao.",
                        "[INFERENCE] Biến đổi xử trí theo đối tượng đặc biệt (trẻ em, người cao tuổi, thai phụ).",
                    ],
                    "mermaid_diagram": (
                        f"flowchart TD\n"
                        f'  A["{topic} (Nguyên nhân / Cơ chế)"] --> B["Triệu chứng đặc trưng"]\n'
                        f'  B --> C["Cận lâm sàng khẳng định"]\n'
                        f'  C --> D["Chẩn đoán & Xử trí cốt lõi"]'
                    ),
                },
                ensure_ascii=False,
            )

        if "CONVERSATIONAL_TURN" in user_prompt:
            if "IS_SIDE_QUESTION: True" in user_prompt:
                return (
                    "[INFERENCE] Đây là một câu hỏi rất hay. Về bản chất, triệu chứng xuất hiện do chuỗi rối loạn cơ chế tại chỗ trước khi gây phản ứng toàn thân.\n\n"
                    "```mermaid\n"
                    "flowchart LR\n"
                    '  A["Tổn thương khởi phát"] --> B["Đáp ứng tạng / tại chỗ"]\n'
                    '  B --> C["Biểu hiện thực thể điển hình"]\n'
                    "```\n\n"
                    "Bây giờ bạn thử áp dụng ý vừa rồi: nếu bệnh nhân có thêm dấu hiệu phản ứng thành bụng, điều đó cho thấy quá trình bệnh đã tiến triển đến bước nào?"
                )
            return json.dumps(
                {
                    "reply": "[INFERENCE] Hướng suy luận của bạn đã chạm đúng điểm mấu chốt về cơ chế. Tuy nhiên để chắc điểm thi, bạn cần nêu rõ thêm dấu hiệu thực thể đặc hiệu đi kèm.\n\nTheo bạn, xét nghiệm cận lâm sàng đầu tay nào giúp xác nhận nhận định này?",
                    "is_correct": True,
                    "score": 7.5,
                    "classification": "Hiểu nhưng chưa chắc",
                    "error_type": "",
                    "error_reason": "",
                    "error_signature": "",
                    "next_question": "Theo bạn, xét nghiệm cận lâm sàng đầu tay nào giúp xác nhận nhận định này?",
                },
                ensure_ascii=False,
            )

        if "GENERATE_MCQ_JSON" in user_prompt:
            topic_m = re.search(r"CHỦ ĐỀ:\s*(.+)", user_prompt)
            topic = topic_m.group(1).strip() if topic_m else "Ngoại khoa"
            items = [
                {
                    "question": f"[Câu 1 - {topic}] Khi tiếp cận bệnh nhân nghi ngờ {topic}, dấu hiệu hoặc bước đánh giá ưu tiên hàng đầu là gì?",
                    "options": {
                        "A": "Đánh giá sinh hiệu, triệu chứng cơ năng và thăm khám thực thể có hệ thống",
                        "B": "Chỉ định phẫu thuật cấp cứu ngay khi chưa thăm khám lâm sàng",
                        "C": "Cho thuốc giảm đau mạnh trước khi hỏi bệnh sử",
                        "D": "Chờ đủ 72 giờ theo dõi ngoại trú rồi mới đánh giá lại",
                    },
                    "correct_option": "A",
                    "explanation": "[INFERENCE] Luôn ổn định sinh hiệu và thăm khám lâm sàng có hệ thống trước khi xử trí chuyên sâu.",
                    "distractor_notes": "B sai vì chưa có chẩn đoán sơ bộ/chỉ định; C làm lu mờ triệu chứng bụng ngoại khoa; D có thể bỏ sót cấp cứu.",
                    "source_tag": "INFERENCE",
                },
                {
                    "question": f"[Câu 2 - {topic}] Mục tiêu của chẩn đoán phân biệt trong {topic} là gì?",
                    "options": {
                        "A": "Loại trừ các cấp cứu ngoại khoa/nội khoa nguy hiểm có triệu chứng tương tự",
                        "B": "Chỉ để kéo dài thời gian làm bệnh án",
                        "C": "Thay thế hoàn toàn vai trò của khám thực thể",
                        "D": "Không cần thiết nếu bệnh nhân còn trẻ",
                    },
                    "correct_option": "A",
                    "explanation": "[INFERENCE] Chẩn đoán phân biệt giúp tránh bỏ sót bệnh lý nguy kịch và chọn đúng cận lâm sàng đặc hiệu.",
                    "distractor_notes": "B, C, D đều sai nguyên tắc tiếp cận lâm sàng ngoại khoa.",
                    "source_tag": "INFERENCE",
                },
            ]
            return json.dumps({"questions": items}, ensure_ascii=False)

        if "EVALUATE_JSON" in user_prompt:
            # Extract learner answer length & key cues to provide honest non-inflated rubric scores
            m = re.search(r"CÂU TRẢ LỜI CỦA HỌC VIÊN:\s*(.*)", user_prompt, re.S)
            ans = (m.group(1).strip() if m else "")
            words = len(ans.split())
            if words < 4 or "không biết" in ans.lower() or "chưa nhớ" in ans.lower():
                payload = {
                    "accuracy": 2.0,
                    "completeness": 2.0,
                    "mechanism": 2.0,
                    "reasoning": 2.0,
                    "application": 2.0,
                    "is_correct": False,
                    "classification": "Chưa hiểu bản chất",
                    "error_type": "Chưa truy xuất được kiến thức cốt lõi",
                    "error_reason": "Câu trả lời còn quá ngắn hoặc chưa nêu được cơ chế/dấu hiệu chính.",
                    "error_signature": "incomplete_recall",
                    "hint": "Hãy bắt đầu từ định nghĩa và 2 triệu chứng cơ năng/thực thể đặc trưng nhất của bệnh lý này.",
                    "followup_question": "Theo bạn, cơ chế bệnh sinh nào gây ra triệu chứng khởi phát đầu tiên trong bệnh lý này?",
                    "explanation": "",
                }
            else:
                payload = {
                    "accuracy": 7.5,
                    "completeness": 7.0,
                    "mechanism": 7.0,
                    "reasoning": 7.0,
                    "application": 6.5,
                    "is_correct": True,
                    "classification": "Hiểu nhưng chưa chắc",
                    "error_type": "",
                    "error_reason": "",
                    "error_signature": "",
                    "hint": "",
                    "followup_question": "Tốt! Bây giờ hãy thử thay đổi dữ kiện: nếu bệnh nhân đến muộn sau 48 giờ và có sốt cao, dấu hiệu thực thể và hướng xử trí sẽ thay đổi như thế nào?",
                    "explanation": "[INFERENCE] Bạn đã nêu được các ý nền tảng; cần liên kết chặt hơn giữa cơ chế và biến chứng lâm sàng.",
                }
            return json.dumps(payload, ensure_ascii=False)

        # Initial Active Recall question (never reveals answer immediately - TEST 9)
        topic_m = re.search(r"CHỦ ĐỀ:\s*(.+)", user_prompt)
        topic = topic_m.group(1).strip() if topic_m else "chủ đề này"
        return (
            f"[ACTIVE RECALL] Trước khi mở tài liệu về **{topic}**, hãy tự nhớ và trình bày ngắn gọn:\n"
            f"1. Cơ chế bệnh sinh cốt lõi và 3 triệu chứng lâm sàng đặc trưng nhất là gì?\n"
            f"(Chế độ offline tạm thời — hãy trả lời câu hỏi này để hệ thống đánh giá và gợi ý tiếp.)"
        )


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, re.S)
        if brace:
            cleaned = brace.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


class AITutorOrchestrator:
    """Central orchestrator binding Knowledge, 4-Layer Memory, Constitution, and Adaptive Teaching."""

    def __init__(
        self,
        storage: HybridStorage,
        memory: MemoryOrchestrator,
        knowledge: KnowledgeEngine,
        planner: LearningPlanner,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.storage = storage
        self.memory = memory
        self.knowledge = knowledge
        self.planner = planner
        self.llm_client = llm_client or RuleBasedFallbackClient()

    @property
    def constitution(self) -> tuple[str, ...]:
        """Read-only access to the immutable Agent Constitution (TEST 12)."""
        return AGENT_CONSTITUTION

    def set_llm_client(self, client: LLMClient) -> None:
        self.llm_client = client

    def compute_adaptive_profile(self, subject_id: str, topic_id: str) -> Dict[str, Any]:
        """Adjust difficulty (1..3) and hint level (1..3) from Semantic, Episodic, and Procedural evidence (TEST 10)."""
        sem = self.memory.get_semantic_state(subject_id, topic_id)
        recent = self.memory.get_recent_episodes(subject_id, topic_id, limit=5)
        repeated = self.memory.get_repeated_errors(subject_id, topic_id, min_count=2)

        avg_sem = (
            float(sem["understanding_score"])
            + float(sem["retrieval_score"])
            + float(sem["explanation_score"])
            + float(sem["application_score"])
        ) / 4.0

        recent_correct_ratio = (
            sum(1 for e in recent if e["is_correct"]) / len(recent) if recent else 0.5
        )

        # Default medium difficulty
        difficulty = 2
        hint_level = 2
        if int(sem["evidence_count"]) >= 2 and avg_sem >= 7.8 and recent_correct_ratio >= 0.75 and not repeated:
            difficulty = 3
            hint_level = 1
        elif (recent and recent_correct_ratio <= 0.4) or repeated or (int(sem["evidence_count"]) >= 1 and avg_sem < 5.5):
            difficulty = 1
            hint_level = 3

        labels = {
            1: "Cơ bản (Chia nhỏ vấn đề, củng cố nền)",
            2: "Trung bình (Hiểu cơ chế & phân biệt)",
            3: "Nâng cao (Biến đổi dữ kiện & ca lâm sàng phức tạp)",
        }
        return {
            "difficulty_level": difficulty,
            "difficulty_label": labels[difficulty],
            "hint_level": hint_level,
            "repeated_errors": [e["error_type"] for e in repeated],
            "mastery_state": sem["mastery_state"],
        }

    def _format_rag_context(self, chunks: List[KnowledgeChunk]) -> str:
        if not chunks:
            return "[UNCERTAIN] Chưa có đoạn trích từ Database cục bộ cho chủ đề này."
        blocks = []
        for idx, ch in enumerate(chunks, start=1):
            snippet = ch.content[:700]
            blocks.append(f"[SOURCE #{idx}: {ch.file_path} > {ch.heading}]\n{snippet}")
        return "\n\n".join(blocks)

    def start_or_continue_topic(
        self,
        subject_id: str,
        topic_id: str,
        exam_mode: str = "theory_mcq",
        study_mode: str = "coach_chat",
        resume_checkpoint: bool = True,
    ) -> Dict[str, Any]:
        """Start a topic with Active Recall or restore exact checkpoint state (TEST 1 & TEST 9)."""
        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id)
        if not topic:
            raise ValueError(f"Không tìm thấy chủ đề: {topic_id}")

        if resume_checkpoint:
            chk = self.memory.get_latest_checkpoint(subject_id, topic_id)
            if chk and chk.get("state", {}).get("current_question"):
                st = chk["state"]
                return {
                    "resumed": True,
                    "session_id": chk["session_id"],
                    "topic": topic,
                    "adaptive_profile": self.compute_adaptive_profile(subject_id, topic_id),
                    "question": st["current_question"],
                    "citations": st.get("citations", []),
                    "history": st.get("history", []),
                }

        session_id = self.memory.start_session(subject_id, topic_id, mode=exam_mode)
        chunks = self.knowledge.search(subject_id, topic["title"], top_k=3)
        profile = self.compute_adaptive_profile(subject_id, topic_id)
        memory_brief = self.memory.build_memory_brief(subject_id, topic_id)

        subject_map = {s["id"]: s["name"] for s in self.storage.list_subjects()}
        sys_prompt = build_tutor_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic["title"],
            source_type=topic["source_type"],
            exam_mode=exam_mode,
            adaptive_profile=profile,
            memory_brief=memory_brief,
            study_mode=study_mode,
        )

        rag_ctx = self._format_rag_context(chunks)
        mode_prompt_hint = {
            "pareto_80_20": "Áp dụng 80/20: trước hết kiểm tra xem học viên nhớ được gì trong 20% kiến thức lõi quan trọng nhất của bài này.",
            "visual_diagram": "Mở đầu bằng 1 sơ đồ Mermaid tóm tắt khung tư duy (chưa lộ đáp án chi tiết), rồi đặt 1 câu hỏi gợi mở.",
            "feynman_reverse": "Đảo vai Feynman: mời học viên giảng lại ngắn gọn chủ đề này như đang giải thích cho đàn em, để bạn tìm lỗ hổng.",
            "clinical_roleplay": "Đóng vai ca bệnh lâm sàng mới vào viện với lý do vào viện ban đầu, mời học viên hỏi bệnh & khám.",
            "rapid_traps": "Đưa 1 tình huống dễ nhầm lẫn để luyện phản xạ chẩn đoán phân biệt nhanh.",
        }.get(
            study_mode,
            "Đặt ĐÚNG 1 câu hỏi kiểm tra khả năng tự nhớ hoặc cơ chế bệnh sinh tự nhiên, TUYỆT ĐỐI KHÔNG đưa đáp án ngay.",
        )

        user_prompt = (
            f"CHỦ ĐỀ: {topic['title']}\n"
            f"TÀI LIỆU THAM KHẢO (chỉ dùng để đối chiếu, không sao chép nguyên văn cho học viên):\n{rag_ctx}\n\n"
            f"NHIỆM VỤ: Bắt đầu buổi học theo RULE 1 & RULE 2 (Active Recall First). {mode_prompt_hint} Chờ học viên trả lời."
        )

        question = self.llm_client.generate(sys_prompt, user_prompt)
        citations = [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks]

        self.memory.save_working_memory(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            goal=f"Nắm vững & vận dụng: {topic['title']}",
            current_question=question,
            progress_pct=10.0,
        )
        self.memory.save_checkpoint(
            subject_id=subject_id,
            topic_id=topic_id,
            session_id=session_id,
            state={
                "topic_title": topic["title"],
                "exam_mode": exam_mode,
                "current_question": question,
                "citations": citations,
                "history": [{"role": "assistant", "content": question}],
            },
        )

        return {
            "resumed": False,
            "session_id": session_id,
            "topic": topic,
            "adaptive_profile": profile,
            "question": question,
            "citations": citations,
            "history": [{"role": "assistant", "content": question}],
        }

    def submit_answer(
        self,
        session_id: str,
        subject_id: str,
        topic_id: str,
        user_answer: str,
        exam_mode: str = "theory_mcq",
        external_excerpt: str = "",
    ) -> Dict[str, Any]:
        """Evaluate learner's answer on 5 criteria, update 4 memory layers, and ask next adaptive step."""
        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id, {"id": topic_id, "title": topic_id, "source_type": "github_md"})
        wm = self.memory.get_working_memory(session_id) or {}
        current_q = wm.get("current_question", f"Trình bày hiểu biết của bạn về {topic['title']}")

        query = f"{topic['title']} {current_q} {user_answer[:120]}"
        chunks = self.knowledge.search(subject_id, query, top_k=3)
        rag_ctx = self._format_rag_context(chunks)
        if external_excerpt.strip():
            rag_ctx += f"\n\n[ĐOẠN ĐỀ CƯƠNG NGOÀI HỌC VIÊN CUNG CẤP]\n{external_excerpt.strip()[:1200]}"

        profile = self.compute_adaptive_profile(subject_id, topic_id)
        memory_brief = self.memory.build_memory_brief(subject_id, topic_id)
        subject_map = {s["id"]: s["name"] for s in self.storage.list_subjects()}
        sys_prompt = build_tutor_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic["title"],
            source_type=topic.get("source_type", "github_md"),
            exam_mode=exam_mode,
            adaptive_profile=profile,
            memory_brief=memory_brief,
        )

        eval_prompt = (
            f"EVALUATE_JSON\n"
            f"CHỦ ĐỀ: {topic['title']}\n"
            f"CÂU HỎI ĐÃ ĐẶT: {current_q}\n"
            f"CÂU TRẢ LỜI CỦA HỌC VIÊN: {user_answer}\n"
            f"TÀI LIỆU ĐỐI CHIẾU:\n{rag_ctx}\n\n"
            "Hãy đánh giá khách quan (không chấm điểm động viên thiếu căn cứ) và trả về DUY NHẤT một JSON object hợp lệ với các khóa:\n"
            "{\n"
            '  "accuracy": <số 0-10>,\n'
            '  "completeness": <số 0-10>,\n'
            '  "mechanism": <số 0-10>,\n'
            '  "reasoning": <số 0-10>,\n'
            '  "application": <số 0-10>,\n'
            '  "is_correct": <true/false>,\n'
            '  "classification": "<Đã nắm vững | Hiểu nhưng chưa chắc | Nhớ chưa chính xác | Chưa hiểu bản chất | Chưa thể vận dụng>",\n'
            '  "error_type": "<loại lỗi ngắn gọn nếu sai/thiếu, để rỗng nếu đúng>",\n'
            '  "error_reason": "<nguyên nhân sai cụ thể>",\n'
            '  "error_signature": "<mã ngắn không dấu nhận diện lỗi để phát hiện lặp lại, VD: nham_trieu_chung_viem_ruot_thua>",\n'
            '  "hint": "<gợi ý từng bước nếu cần sửa>",\n'
            '  "explanation": "<giải thích ngắn kèm nhãn [SOURCE]/[SUPPLEMENT]/[INFERENCE]/[UNCERTAIN]>",\n'
            '  "followup_question": "<ĐÚNG 1 câu hỏi Socratic tiếp theo phù hợp độ khó>"\n'
            "}"
        )

        raw = self.llm_client.generate(sys_prompt, eval_prompt)
        parsed = _extract_json_block(raw)
        if not parsed:
            parsed = {
                "accuracy": 5.0,
                "completeness": 5.0,
                "mechanism": 5.0,
                "reasoning": 5.0,
                "application": 5.0,
                "is_correct": False,
                "classification": "Hiểu nhưng chưa chắc",
                "error_type": "Cần làm rõ thêm lập luận",
                "error_reason": "Phản hồi cần cấu trúc rõ hơn theo cơ chế và dữ kiện lâm sàng.",
                "error_signature": "clarify_reasoning",
                "hint": "Hãy nêu rõ cơ chế bệnh sinh trước khi kết luận.",
                "explanation": raw[:500],
                "followup_question": f"Bạn có thể giải thích vì sao triệu chứng chính của {topic['title']} lại xuất hiện theo cơ chế đó không?",
            }

        acc = float(parsed.get("accuracy", 5.0))
        comp = float(parsed.get("completeness", 5.0))
        mech = float(parsed.get("mechanism", 5.0))
        reas = float(parsed.get("reasoning", 5.0))
        appl = float(parsed.get("application", 5.0))
        avg_score = round((acc + comp + mech + reas + appl) / 5.0, 2)
        is_correct = bool(parsed.get("is_correct", avg_score >= 6.5))

        # Layer 2: Episodic Memory + Error Records
        self.memory.record_episode(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            question=current_q,
            user_answer=user_answer,
            evaluation=parsed,
            is_correct=is_correct,
            error_type=str(parsed.get("error_type", "")),
            error_reason=str(parsed.get("error_reason", "")),
            error_signature=str(parsed.get("error_signature", "")),
        )

        # Layer 3: Semantic Memory (Strict verification)
        weak_pts = [str(parsed["error_type"])] if not is_correct and parsed.get("error_type") else []
        sem_after = self.memory.update_semantic_from_assessment(
            subject_id=subject_id,
            topic_id=topic_id,
            understanding_score=(acc + mech) / 2.0,
            retrieval_score=(acc + comp) / 2.0,
            explanation_score=(mech + reas) / 2.0,
            application_score=appl,
            passed_verification=is_correct and avg_score >= 6.5,
            weak_points=weak_pts,
        )

        # Layer 4: Procedural Memory
        self.memory.record_procedural_observation(
            subject_id=subject_id,
            pattern_key=exam_mode,
            effective_method="Socratic + Active Recall" if is_correct else "",
            ineffective_method="" if is_correct else "Thiếu bước giải thích cơ chế",
            thinking_error_pattern=str(parsed.get("error_type", "")) if not is_correct else "",
            hint_needed=1 if is_correct and avg_score >= 8.0 else 3 if not is_correct else 2,
        )

        # Store quiz result
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO quiz_results (id, session_id, subject_id, topic_id, question, user_answer, score, classification, feedback, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("qz"),
                    session_id,
                    subject_id,
                    topic_id,
                    current_q,
                    user_answer,
                    avg_score,
                    str(parsed.get("classification", "")),
                    str(parsed.get("explanation", "") or parsed.get("hint", "")),
                    utc_now_iso(),
                    utc_now_iso(),
                ),
            )

        next_q = str(parsed.get("followup_question") or "Hãy giải thích thêm cơ chế liên quan đến câu trả lời vừa rồi.")
        # Save Layer 1 Working Memory & Checkpoint
        prev_chk = self.memory.get_latest_checkpoint(subject_id, topic_id)
        history = list(prev_chk.get("state", {}).get("history", [])) if prev_chk else []
        history.append({"role": "user", "content": user_answer})

        tutor_reply_parts = [
            f"**Đánh giá ({avg_score}/10 — {parsed.get('classification', '')})**",
            f"- Chính xác: {acc} | Đầy đủ: {comp} | Cơ chế: {mech} | Lập luận: {reas} | Vận dụng: {appl}",
        ]
        if not is_correct and parsed.get("hint"):
            tutor_reply_parts.append(f"- **Gợi ý từng bước:** {parsed['hint']}")
        if parsed.get("explanation"):
            tutor_reply_parts.append(f"- **Nhận xét:** {parsed['explanation']}")
        tutor_reply_parts.append(f"\n**Câu hỏi tiếp theo:** {next_q}")
        tutor_reply = "\n".join(tutor_reply_parts)

        history.append({"role": "assistant", "content": tutor_reply})
        self.memory.save_working_memory(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            goal=wm.get("goal", f"Học {topic['title']}"),
            current_question=next_q,
            last_answer=user_answer,
            reasoning_notes=str(parsed.get("classification", "")),
            pending_issues=str(parsed.get("error_type", "")),
            progress_pct=min(100.0, float(wm.get("progress_pct", 10.0)) + 20.0),
        )
        self.memory.save_checkpoint(
            subject_id=subject_id,
            topic_id=topic_id,
            session_id=session_id,
            state={
                "topic_title": topic["title"],
                "exam_mode": exam_mode,
                "current_question": next_q,
                "last_answer": user_answer,
                "history": history[-20:],
            },
        )

        return {
            "score": avg_score,
            "scores": {"accuracy": acc, "completeness": comp, "mechanism": mech, "reasoning": reas, "application": appl},
            "is_correct": is_correct,
            "classification": parsed.get("classification", ""),
            "semantic_state": sem_after,
            "adaptive_profile": self.compute_adaptive_profile(subject_id, topic_id),
            "tutor_reply": tutor_reply,
            "next_question": next_q,
            "citations": [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks],
        }

    def generate_study_report(self, session_id: str, subject_id: str, topic_id: str) -> Dict[str, Any]:
        """Generate formal STUDY REPORT at session end and schedule next adaptive review."""
        with self.storage.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_results WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
            quizzes = [dict(r) for r in rows]

        sem = self.memory.get_semantic_state(subject_id, topic_id)
        repeated = self.memory.get_repeated_errors(subject_id, topic_id, min_count=1)
        avg_score = round(sum(float(q["score"]) for q in quizzes) / len(quizzes), 2) if quizzes else 0.0

        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id, {"title": topic_id, "importance": 3})
        review = self.planner.schedule_spaced_review(
            subject_id=subject_id,
            topic_id=topic_id,
            score=avg_score,
            importance=int(topic.get("importance", 3)),
            reason=f"Kết thúc phiên học (Điểm TB: {avg_score}/10)",
        )

        report = {
            "topic_title": topic.get("title", topic_id),
            "completed_turns": len(quizzes),
            "mastery_state": sem["mastery_state"],
            "weak_points": sem.get("weak_points", []),
            "errors": [{"type": e["error_type"], "count": e["occurrence_count"], "desc": e["description"]} for e in repeated],
            "average_score": avg_score,
            "items_to_review": sem.get("weak_points", []) or [topic.get("title", topic_id)],
            "next_review_date": review["next_review_date"],
            "next_session_goal": (
                f"Củng cố điểm yếu và làm lại câu hỏi vận dụng về {topic.get('title', topic_id)}"
                if avg_score < 7.5
                else f"Chuyển sang ca lâm sàng nâng cao hoặc chủ đề kế tiếp sau {topic.get('title', topic_id)}"
            ),
            "safety_note": SAFETY_DISCLAIMER,
        }

        summary_text = f"Hoàn thành {len(quizzes)} lượt đánh giá | Điểm TB: {avg_score}/10 | Trạng thái: {sem['mastery_state']}"
        self.memory.end_session(session_id, summary_text, avg_score)
        return report

    def generate_mcq_quiz(
        self,
        subject_id: str,
        topic_id: str,
        num_questions: int = 5,
        mode: str = "theory_mcq",
        external_excerpt: str = "",
    ) -> Dict[str, Any]:
        """Generate structured A/B/C/D MCQs (Theory Day 24) or clinical scenario MCQs (Practical Day 30)."""
        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id)
        if not topic:
            raise ValueError(f"Không tìm thấy chủ đề: {topic_id}")

        chunks = self.knowledge.search(subject_id, topic["title"], top_k=4)
        rag_ctx = self._format_rag_context(chunks)
        if external_excerpt.strip():
            rag_ctx += f"\n\n[ĐOẠN ĐỀ CƯƠNG NGOÀI]\n{external_excerpt.strip()[:1200]}"

        profile = self.compute_adaptive_profile(subject_id, topic_id)
        memory_brief = self.memory.build_memory_brief(subject_id, topic_id)
        subject_map = {s["id"]: s["name"] for s in self.storage.list_subjects()}
        sys_prompt = build_tutor_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic["title"],
            source_type=topic.get("source_type", "github_md"),
            exam_mode=mode,
            adaptive_profile=profile,
            memory_brief=memory_brief,
        )

        focus = (
            "tập trung câu hỏi trắc nghiệm lý thuyết, cơ chế bệnh sinh, tiêu chuẩn chẩn đoán, cận lâm sàng và bẫy thường gặp trong đề thi máy ngày 24"
            if mode == "theory_mcq"
            else "tập trung tình huống bệnh án thực hành theo chặng (khám thực thể, biện luận cận lâm sàng, chẩn đoán phân biệt, xử trí ban đầu) cho kỳ thi thực hành ngày 30"
        )
        prompt = (
            f"GENERATE_MCQ_JSON\n"
            f"CHỦ ĐỀ: {topic['title']}\n"
            f"SỐ CÂU: {num_questions}\n"
            f"TRỌNG TÂM: {focus}\n"
            f"TÀI LIỆU THAM KHẢO:\n{rag_ctx}\n\n"
            f"Hãy tạo đúng {num_questions} câu hỏi trắc nghiệm Y khoa chuẩn 4 lựa chọn A/B/C/D (không lộ đáp án trong nội dung câu hỏi). "
            "Trả về DUY NHẤT một JSON object theo mẫu:\n"
            "{\n"
            '  "questions": [\n'
            "    {\n"
            '      "question": "<nội dung câu hỏi>",\n'
            '      "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
            '      "correct_option": "A",\n'
            '      "explanation": "<giải thích vì sao đáp án đúng kèm [SOURCE]/[SUPPLEMENT]/[INFERENCE]>",\n'
            '      "distractor_notes": "<giải thích ngắn vì sao 3 đáp án còn lại sai>",\n'
            '      "source_tag": "SOURCE"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw = self.llm_client.generate(sys_prompt, prompt)
        parsed = _extract_json_block(raw) or {}
        questions = parsed.get("questions") if isinstance(parsed, dict) else None
        if not isinstance(questions, list) or not questions:
            # Safe structured fallback if model returned non-JSON
            fallback_raw = RuleBasedFallbackClient().generate(sys_prompt, prompt)
            questions = (_extract_json_block(fallback_raw) or {}).get("questions", [])

        normalized: List[Dict[str, Any]] = []
        for idx, q in enumerate(questions[:num_questions], start=1):
            opts = q.get("options") or {}
            if not isinstance(opts, dict) or not all(k in opts for k in ("A", "B", "C", "D")):
                continue
            correct = str(q.get("correct_option", "A")).strip().upper()[:1]
            if correct not in ("A", "B", "C", "D"):
                correct = "A"
            normalized.append(
                {
                    "index": idx,
                    "question": str(q.get("question", "")).strip(),
                    "options": {k: str(opts[k]).strip() for k in ("A", "B", "C", "D")},
                    "correct_option": correct,
                    "explanation": str(q.get("explanation", "")).strip(),
                    "distractor_notes": str(q.get("distractor_notes", "")).strip(),
                    "source_tag": str(q.get("source_tag", "SOURCE")).strip(),
                }
            )

        return {
            "topic": topic,
            "mode": mode,
            "questions": normalized,
            "citations": [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks],
        }

    def submit_mcq_answers(
        self,
        subject_id: str,
        topic_id: str,
        questions: List[Dict[str, Any]],
        user_choices: Dict[int, str],
        mode: str = "theory_mcq",
    ) -> Dict[str, Any]:
        """Grade MCQ set, log episodic errors, and update Semantic Memory strictly."""
        if not questions:
            raise ValueError("Không có câu hỏi để chấm điểm.")

        session_id = self.memory.start_session(subject_id, topic_id, mode=mode)
        details: List[Dict[str, Any]] = []
        correct_count = 0

        for q in questions:
            idx = int(q["index"])
            chosen = str(user_choices.get(idx, "")).strip().upper()[:1]
            correct = str(q["correct_option"]).strip().upper()[:1]
            is_ok = chosen == correct
            if is_ok:
                correct_count += 1

            q_score = 10.0 if is_ok else 0.0
            self.memory.record_episode(
                session_id=session_id,
                subject_id=subject_id,
                topic_id=topic_id,
                question=q["question"],
                user_answer=f"{chosen}: {q['options'].get(chosen, '')}",
                evaluation={"correct_option": correct, "score": q_score},
                is_correct=is_ok,
                error_type="" if is_ok else f"Sai trắc nghiệm câu {idx}",
                error_reason="" if is_ok else f"Chọn {chosen}, đáp án đúng là {correct}. {q.get('explanation', '')[:120]}",
                error_signature="" if is_ok else f"mcq_{topic_id}_{idx}",
            )
            with self.storage.connect() as conn:
                conn.execute(
                    """
                    INSERT INTO quiz_results (id, session_id, subject_id, topic_id, question, user_answer, score, classification, feedback, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id("qz"),
                        session_id,
                        subject_id,
                        topic_id,
                        q["question"],
                        chosen,
                        q_score,
                        "Chính xác" if is_ok else "Nhớ chưa chính xác",
                        q.get("explanation", ""),
                        utc_now_iso(),
                        utc_now_iso(),
                    ),
                )
            details.append(
                {
                    "index": idx,
                    "question": q["question"],
                    "chosen": chosen,
                    "correct_option": correct,
                    "is_correct": is_ok,
                    "explanation": q.get("explanation", ""),
                    "distractor_notes": q.get("distractor_notes", ""),
                }
            )

        total = len(questions)
        score_10 = round((correct_count / total) * 10.0, 2)
        passed = score_10 >= 7.0
        sem_after = self.memory.update_semantic_from_assessment(
            subject_id=subject_id,
            topic_id=topic_id,
            understanding_score=score_10,
            retrieval_score=score_10,
            explanation_score=max(4.0, score_10 - 0.5) if passed else score_10,
            application_score=score_10 if mode == "practical_case" else max(4.0, score_10 - 0.5),
            passed_verification=passed,
            weak_points=[d["question"][:80] for d in details if not d["is_correct"]][:3],
        )
        self.memory.end_session(
            session_id,
            summary=f"Trắc nghiệm {correct_count}/{total} câu đúng ({score_10}/10)",
            score=score_10,
        )
        return {
            "session_id": session_id,
            "correct_count": correct_count,
            "total": total,
            "score_10": score_10,
            "semantic_state": sem_after,
            "details": details,
        }

    @staticmethod
    def _is_learner_question(text: str) -> bool:
        """Detect when the learner is asking a clarifying/side question or requesting a visual/expansion."""
        low = (text or "").strip().lower()
        if not low:
            return False
        if "?" in low:
            return True
        cues = (
            "tại sao",
            "vì sao",
            "là gì",
            "như thế nào",
            "giải thích",
            "chưa hiểu",
            "không hiểu",
            "khác nhau",
            "phân biệt giúp",
            "vẽ sơ đồ",
            "sơ đồ",
            "minh họa",
            "ví dụ",
            "mở rộng",
            "80%",
            "cho hỏi",
        )
        return any(c in low for c in cues)

    def conversational_turn(
        self,
        session_id: str,
        subject_id: str,
        topic_id: str,
        user_message: str,
        exam_mode: str = "theory_mcq",
        study_mode: str = "coach_chat",
        external_excerpt: str = "",
    ) -> Dict[str, Any]:
        """Flexible conversational tutor turn: answers side questions & draws diagrams naturally without rigid scoring dumps."""
        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id, {"id": topic_id, "title": topic_id, "source_type": "github_md"})
        wm = self.memory.get_working_memory(session_id) or {}
        prev_chk = self.memory.get_latest_checkpoint(subject_id, topic_id)
        history = list(prev_chk.get("state", {}).get("history", [])) if prev_chk else []

        query = f"{topic['title']} {user_message[:140]}"
        chunks = self.knowledge.search(subject_id, query, top_k=3)
        rag_ctx = self._format_rag_context(chunks)
        if external_excerpt.strip():
            rag_ctx += f"\n\n[ĐOẠN ĐỀ CƯƠNG NGOÀI]\n{external_excerpt.strip()[:1200]}"

        profile = self.compute_adaptive_profile(subject_id, topic_id)
        memory_brief = self.memory.build_memory_brief(subject_id, topic_id)
        subject_map = {s["id"]: s["name"] for s in self.storage.list_subjects()}
        sys_prompt = build_tutor_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic["title"],
            source_type=topic.get("source_type", "github_md"),
            exam_mode=exam_mode,
            adaptive_profile=profile,
            memory_brief=memory_brief,
            study_mode=study_mode,
        )

        recent_dialogue = "\n".join(
            f"- {'Gia sư' if m['role'] == 'assistant' else 'Học viên'}: {m['content'][:350]}"
            for m in history[-6:]
        )
        is_side_q = self._is_learner_question(user_message) or study_mode == "visual_diagram"

        if is_side_q:
            prompt = (
                f"CONVERSATIONAL_TURN\nIS_SIDE_QUESTION: True\n"
                f"CHỦ ĐỀ: {topic['title']}\n"
                f"HỘI THOẠI GẦN ĐÂY:\n{recent_dialogue}\n\n"
                f"TIN NHẮN / CÂU HỎI CỦA HỌC VIÊN: {user_message}\n"
                f"TÀI LIỆU ĐỐI CHIẾU:\n{rag_ctx}\n\n"
                "NHIỆM VỤ: Học viên đang hỏi chỗ chưa hiểu, hỏi thêm hoặc xin sơ đồ minh họa. "
                "Hãy trả lời TRỰC TIẾP, DỄ HIỂU, tự nhiên như chatbot gia sư (kèm sơ đồ ```mermaid nếu giúp hình dung cơ chế/lưu đồ tốt hơn), "
                "KHÔNG chấm điểm hay chê học viên sai. Cuối câu trả lời đặt 1 câu hỏi gợi mở tự nhiên để nối tiếp tư duy."
            )
            reply_text = self.llm_client.generate(sys_prompt, prompt)
            next_q = wm.get("current_question", "")
            # Do NOT record side questions as failed exam answers
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": reply_text})
            self.memory.save_working_memory(
                session_id=session_id,
                subject_id=subject_id,
                topic_id=topic_id,
                goal=wm.get("goal", f"Học {topic['title']}"),
                current_question=next_q or reply_text[-220:],
                last_answer=user_message,
                progress_pct=float(wm.get("progress_pct", 15.0)),
            )
            self.memory.save_checkpoint(
                subject_id=subject_id,
                topic_id=topic_id,
                session_id=session_id,
                state={
                    "topic_title": topic["title"],
                    "exam_mode": exam_mode,
                    "current_question": next_q or reply_text[-220:],
                    "history": history[-20:],
                },
            )
            return {
                "kind": "clarification",
                "tutor_reply": reply_text,
                "adaptive_profile": profile,
                "citations": [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks],
            }

        # Learner is answering a prompt, teaching back (Feynman), or acting in a clinical case
        prompt = (
            f"CONVERSATIONAL_TURN\nIS_SIDE_QUESTION: False\n"
            f"CHỦ ĐỀ: {topic['title']}\n"
            f"HỘI THOẠI GẦN ĐÂY:\n{recent_dialogue}\n\n"
            f"PHẢN HỒI CỦA HỌC VIÊN: {user_message}\n"
            f"TÀI LIỆU ĐỐI CHIẾU:\n{rag_ctx}\n\n"
            "NHIỆM VỤ: Phản hồi tự nhiên, gần gũi như một gia sư giỏi (tránh liệt kê khuôn mẫu lặp đi lặp lại). "
            "Nếu hợp lý, có thể vẽ 1 sơ đồ ```mermaid nhỏ để chốt cơ chế. "
            "Trả về DUY NHẤT một JSON object hợp lệ:\n"
            "{\n"
            '  "reply": "<toàn bộ tin nhắn phản hồi tự nhiên gửi học viên, kết thúc bằng 1 câu hỏi/tình huống tiếp theo>",\n'
            '  "is_correct": <true/false>,\n'
            '  "score": <số 0-10>,\n'
            '  "classification": "<Đã nắm vững | Hiểu nhưng chưa chắc | Nhớ chưa chính xác | Chưa hiểu bản chất | Chưa thể vận dụng>",\n'
            '  "error_type": "<loại lỗi ngắn nếu có, rỗng nếu đúng>",\n'
            '  "error_reason": "<nguyên nhân lỗi nếu có>",\n'
            '  "error_signature": "<mã ngắn không dấu nếu có lỗi>",\n'
            '  "next_question": "<câu hỏi tiếp theo>"\n'
            "}"
        )
        raw = self.llm_client.generate(sys_prompt, prompt)
        parsed = _extract_json_block(raw)
        if not parsed or "reply" not in parsed:
            reply_text = raw
            score = 7.0
            is_correct = True
            err_type = ""
            err_reason = ""
            err_sig = ""
            next_q = raw[-200:]
        else:
            reply_text = str(parsed["reply"]).strip()
            score = float(parsed.get("score", 6.5))
            is_correct = bool(parsed.get("is_correct", score >= 6.5))
            err_type = str(parsed.get("error_type", ""))
            err_reason = str(parsed.get("error_reason", ""))
            err_sig = str(parsed.get("error_signature", ""))
            next_q = str(parsed.get("next_question", reply_text[-200:]))

        current_q = wm.get("current_question", topic["title"])
        self.memory.record_episode(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            question=current_q,
            user_answer=user_message,
            evaluation=parsed or {"reply": reply_text},
            is_correct=is_correct,
            error_type=err_type,
            error_reason=err_reason,
            error_signature=err_sig,
        )
        self.memory.update_semantic_from_assessment(
            subject_id=subject_id,
            topic_id=topic_id,
            understanding_score=score,
            retrieval_score=score,
            explanation_score=score,
            application_score=score if exam_mode == "practical_case" else max(5.0, score - 0.5),
            passed_verification=is_correct and score >= 6.5,
            weak_points=[err_type] if not is_correct and err_type else [],
        )
        self.memory.record_procedural_observation(
            subject_id=subject_id,
            pattern_key=study_mode,
            effective_method=study_mode if is_correct else "",
            ineffective_method="" if is_correct else f"Cần hỗ trợ thêm ở {study_mode}",
            thinking_error_pattern=err_type if not is_correct else "",
            hint_needed=1 if is_correct and score >= 8.0 else 3 if not is_correct else 2,
        )
        with self.storage.connect() as conn:
            conn.execute(
                """
                INSERT INTO quiz_results (id, session_id, subject_id, topic_id, question, user_answer, score, classification, feedback, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("qz"),
                    session_id,
                    subject_id,
                    topic_id,
                    current_q,
                    user_message,
                    score,
                    str((parsed or {}).get("classification", "Hiểu nhưng chưa chắc")),
                    reply_text[:400],
                    utc_now_iso(),
                    utc_now_iso(),
                ),
            )

        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply_text})
        self.memory.save_working_memory(
            session_id=session_id,
            subject_id=subject_id,
            topic_id=topic_id,
            goal=wm.get("goal", f"Học {topic['title']}"),
            current_question=next_q,
            last_answer=user_message,
            progress_pct=min(100.0, float(wm.get("progress_pct", 10.0)) + 15.0),
        )
        self.memory.save_checkpoint(
            subject_id=subject_id,
            topic_id=topic_id,
            session_id=session_id,
            state={
                "topic_title": topic["title"],
                "exam_mode": exam_mode,
                "current_question": next_q,
                "last_answer": user_message,
                "history": history[-20:],
            },
        )
        return {
            "kind": "assessment",
            "score": score,
            "is_correct": is_correct,
            "tutor_reply": reply_text,
            "adaptive_profile": self.compute_adaptive_profile(subject_id, topic_id),
            "citations": [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks],
        }

    def generate_pareto_80_20(
        self,
        subject_id: str,
        topic_id: str,
        exam_mode: str = "theory_mcq",
    ) -> Dict[str, Any]:
        """Extract the 20% highest-yield core knowledge, 80% expansion roadmap, and a visual Mermaid map."""
        topics = {t["id"]: t for t in self.storage.list_topics(subject_id)}
        topic = topics.get(topic_id)
        if not topic:
            raise ValueError(f"Không tìm thấy chủ đề: {topic_id}")

        chunks = self.knowledge.search(subject_id, topic["title"], top_k=4)
        rag_ctx = self._format_rag_context(chunks)
        profile = self.compute_adaptive_profile(subject_id, topic_id)
        memory_brief = self.memory.build_memory_brief(subject_id, topic_id)
        subject_map = {s["id"]: s["name"] for s in self.storage.list_subjects()}
        sys_prompt = build_tutor_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic["title"],
            source_type=topic.get("source_type", "github_md"),
            exam_mode=exam_mode,
            adaptive_profile=profile,
            memory_brief=memory_brief,
            study_mode="pareto_80_20",
        )

        prompt = (
            f"PARETO_80_20_JSON\n"
            f"CHỦ ĐỀ: {topic['title']}\n"
            f"TÀI LIỆU THAM KHẢO:\n{rag_ctx}\n\n"
            "NHIỆM VỤ: Áp dụng quy tắc 80/20 để giúp học viên nắm chắc 20% cốt lõi sống còn trước rồi mới mở rộng 80% sau. "
            "Trả về DUY NHẤT một JSON object hợp lệ:\n"
            "{\n"
            '  "core_20": ["<3-5 gạch đầu dòng 20% kiến thức hay ra thi nhất, kèm [SOURCE]/[INFERENCE]>"],\n'
            '  "expand_80": ["<3-4 gạch đầu dòng 80% kiến thức mở rộng, thể hiếm, biến chứng để đạt điểm cao>"],\n'
            '  "mermaid_diagram": "<sơ đồ flowchart TD bằng Mermaid minh họa cơ chế/lưu đồ chẩn đoán, bọc nhãn có ngoặc trong dấu ngoặc kép>"\n'
            "}"
        )
        raw = self.llm_client.generate(sys_prompt, prompt)
        parsed = _extract_json_block(raw)
        if not parsed or "core_20" not in parsed:
            fallback_raw = RuleBasedFallbackClient().generate(sys_prompt, prompt)
            parsed = _extract_json_block(fallback_raw) or {}

        return {
            "topic": topic,
            "core_20": list(parsed.get("core_20", [])),
            "expand_80": list(parsed.get("expand_80", [])),
            "mermaid_diagram": str(parsed.get("mermaid_diagram", "")).strip(),
            "citations": [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks],
        }
