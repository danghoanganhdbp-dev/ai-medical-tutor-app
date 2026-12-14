"""Natural Chat Mode Engine — ChatGPT/Gemini-like medical study assistant with streaming & multimodal context."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from src.constitution import SAFETY_DISCLAIMER
from src.conversation import ConversationStore
from src.knowledge import KnowledgeEngine
from src.memory import MemoryOrchestrator
from src.multimodal import MEDICAL_IMAGE_SAFETY_NOTE


QUICK_ACTION_PROMPTS: Dict[str, str] = {
    "regenerate": "Hãy trả lời lại câu hỏi gần nhất của học viên theo một cách diễn đạt mới mạch lạc, rõ ràng và dễ nhớ hơn.",
    "simpler": "Hãy giải thích lại nội dung câu trả lời vừa rồi thật đơn giản, dùng ngôn ngữ đời thường và 1 ví dụ so sánh trực quan cho dễ hình dung.",
    "deeper": "Hãy đào sâu chuyên môn hơn vào câu trả lời vừa rồi: phân tích kỹ cơ chế bệnh sinh, phân độ/tiêu chuẩn, chẩn đoán phân biệt và các bẫy hay gặp trong đề thi Ngoại khoa.",
    "continue": "Hãy viết tiếp phần nội dung còn dang dở hoặc mở rộng thêm các ý lâm sàng tiếp theo của câu trả lời vừa rồi.",
    "summarize": "Hãy tóm tắt lại toàn bộ nội dung vừa trao đổi theo quy tắc 80/20 (bảng so sánh hoặc gạch đầu dòng ngắn gọn dễ thuộc).",
    "draw_visual": (
        "Hãy vẽ một sơ đồ minh họa trực quan (dùng khối ```mermaid flowchart TD hoặc khối ```svg gọn đẹp, nền sáng, chữ tiếng Việt rõ ràng) "
        "để giúp học viên hình dung ngay cơ chế hoặc lưu đồ chẩn đoán vừa thảo luận."
    ),
}


class ChatEngine:
    """Conversational Chat Mode separated cleanly from UI and Tutor testing loops."""

    def __init__(
        self,
        knowledge: KnowledgeEngine,
        memory: MemoryOrchestrator,
        conversations: ConversationStore,
        llm_client: Any,
    ) -> None:
        self.knowledge = knowledge
        self.memory = memory
        self.conversations = conversations
        self.llm_client = llm_client

    def build_chat_system_prompt(
        self,
        subject_name: str,
        topic_title: str = "",
        has_image: bool = False,
    ) -> str:
        topic_line = f"- Chủ đề đang mở: {topic_title}" if topic_title else "- Chủ đề: Hỏi đáp tổng hợp"
        img_line = f"\n- {MEDICAL_IMAGE_SAFETY_NOTE}" if has_image else ""
        return f"""Bạn là trợ lý học tập Y khoa thông minh trong phòng học của học viên quân y Việt Nam.

=== VAI TRÒ Ở CHẾ ĐỘ CHAT MODE ===
- Trò chuyện tự nhiên, thông minh, linh hoạt tương đương ChatGPT/Gemini.
- Trả lời thẳng vào điều học viên hỏi. KHÔNG tự động ép kiểm tra hay chấm điểm học viên sau mỗi câu trả lời (trừ khi học viên tự yêu cầu kiểm tra).
- Tự nhận biết khi nào nên dùng **bảng Markdown**, **công thức**, **sơ đồ Mermaid** (` ```mermaid ` với nhãn bọc trong `["..."]`) hoặc **sơ đồ SVG** (` ```svg `) để giải thích cho dễ hiểu.
- Duy trì mạch ngữ cảnh liên tục qua nhiều câu hỏi nối tiếp; không lặp lại thông tin thừa.

=== TÍNH CHÂN THỰC Y KHOA & NGUỒN ===
- Môn học: {subject_name}
{topic_line}
- Ưu tiên tài liệu trong Knowledge Base Ngoại khoa của học viên và tài liệu học viên tải lên.
- Gắn nhãn nguồn rõ ràng khi nêu kiến thức y khoa: `[SOURCE]` (từ kho tài liệu), `[TÀI LIỆU TẢI LÊN]` (từ file gửi kèm), `[SUPPLEMENT]` (kiến thức Y khoa chuẩn bổ sung), `[INFERENCE]` (suy luận), `[UNCERTAIN]` (chưa đủ căn cứ). Không bịa số liệu hay trích dẫn.
- {SAFETY_DISCLAIMER}{img_line}
"""

    def _build_context_contents(
        self,
        conversation_id: str,
        subject_id: str,
        user_text: str,
        topic_title: str = "",
        image_attachments: Optional[List[Dict[str, Any]]] = None,
        doc_attachments: Optional[List[Dict[str, Any]]] = None,
        max_history_turns: int = 12,
    ) -> tuple[str, Any, List[str]]:
        history = self.conversations.list_messages(conversation_id, limit=max_history_turns)
        rag_query = f"{topic_title} {user_text[:200]}".strip()
        chunks = self.knowledge.search(subject_id, rag_query, top_k=4)
        citations = [f"[SOURCE] {c.file_path} ({c.heading})" for c in chunks]

        rag_ctx = (
            "\n\n".join(f"[SOURCE #{i}: {c.file_path} > {c.heading}]\n{c.content[:750]}" for i, c in enumerate(chunks, 1))
            if chunks
            else "[UNCERTAIN] Không có đoạn khớp trực tiếp trong kho tài liệu cục bộ."
        )

        doc_ctx_parts: List[str] = []
        raw_pdf_parts: List[bytes] = []
        for doc in doc_attachments or []:
            if doc.get("text"):
                doc_ctx_parts.append(f"[TÀI LIỆU TẢI LÊN: {doc['filename']}]\n{doc['text']}")
            if doc.get("raw_pdf_bytes"):
                raw_pdf_parts.append(doc["raw_pdf_bytes"])

        # Avoid duplicating the current user message if it was just auto-saved before streaming
        if history and history[-1].get("role") == "user" and history[-1].get("content", "").strip() == user_text.strip():
            history = history[:-1]

        history_text = "\n".join(
            f"{'Học viên' if m['role'] == 'user' else 'Trợ lý AI'}: {m['content'][:900]}"
            for m in history[-max_history_turns:]
        )

        # Relevant semantic weak points if a specific topic is selected
        mem_hint = ""
        if topic_title:
            topics = self.knowledge.storage.list_topics(subject_id)
            match = next((t for t in topics if t["title"] == topic_title), None)
            if match:
                sem = self.memory.get_semantic_state(subject_id, match["id"])
                if sem.get("weak_points"):
                    mem_hint = f"\n[Ghi chú trí nhớ: học viên từng yếu ở: {', '.join(sem['weak_points'])}]"

        text_prompt = (
            f"=== TÀI LIỆU THAM KHẢO TỪ KNOWLEDGE BASE ===\n{rag_ctx}\n"
            + (f"\n=== TÀI LIỆU HỌC VIÊN TẢI LÊN ===\n" + "\n\n".join(doc_ctx_parts) + "\n" if doc_ctx_parts else "")
            + mem_hint
            + (f"\n=== LỊCH SỬ HỘI THOẠI GẦN ĐÂY ===\n{history_text}\n" if history_text else "")
            + f"\n=== TIN NHẮN HIỆN TẠI CỦA HỌC VIÊN ===\n{user_text}"
        )

        subject_map = {s["id"]: s["name"] for s in self.knowledge.storage.list_subjects()}
        sys_prompt = self.build_chat_system_prompt(
            subject_name=subject_map.get(subject_id, subject_id),
            topic_title=topic_title,
            has_image=bool(image_attachments),
        )

        if image_attachments or raw_pdf_parts:
            from google.genai import types

            parts: List[Any] = []
            for img in image_attachments or []:
                parts.append(types.Part.from_bytes(data=img["bytes"], mime_type=img["mime_type"]))
            for pdf_b in raw_pdf_parts:
                parts.append(types.Part.from_bytes(data=pdf_b, mime_type="application/pdf"))
            parts.append(text_prompt)
            return sys_prompt, parts, citations

        return sys_prompt, text_prompt, citations

    def stream_chat_reply(
        self,
        conversation_id: str,
        subject_id: str,
        user_text: str,
        topic_title: str = "",
        image_attachments: Optional[List[Dict[str, Any]]] = None,
        doc_attachments: Optional[List[Dict[str, Any]]] = None,
        deep_thinking: bool = False,
    ) -> tuple[Iterable[str], List[str]]:
        """Return a token generator for real-time streaming plus source citations."""
        sys_prompt, contents, citations = self._build_context_contents(
            conversation_id=conversation_id,
            subject_id=subject_id,
            user_text=user_text,
            topic_title=topic_title,
            image_attachments=image_attachments,
            doc_attachments=doc_attachments,
        )
        if hasattr(self.llm_client, "generate_stream"):
            stream = self.llm_client.generate_stream(sys_prompt, contents, deep_thinking=deep_thinking)
        else:
            # Deterministic fallback for stub/offline LLMs
            text = self.llm_client.generate(sys_prompt, contents if isinstance(contents, str) else user_text)
            stream = iter([text])
        return stream, citations

    def stream_quick_action(
        self,
        conversation_id: str,
        subject_id: str,
        action: str,
        topic_title: str = "",
        deep_thinking: bool = False,
    ) -> tuple[Iterable[str], List[str]]:
        """Run a quick action (regenerate, simpler, deeper, continue, summarize, draw_visual) over current context."""
        instruction = QUICK_ACTION_PROMPTS.get(action, QUICK_ACTION_PROMPTS["simpler"])
        return self.stream_chat_reply(
            conversation_id=conversation_id,
            subject_id=subject_id,
            user_text=instruction,
            topic_title=topic_title,
            deep_thinking=deep_thinking,
        )
