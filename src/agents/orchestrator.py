"""
Tác tử Điều phối Trung tâm (Orchestrator)
Mỗi lượt chat: phân loại ý định → lập kế hoạch → điều phối các tác tử qua MessageBus.
Kế hoạch là động: câu hỏi kiến thức chỉ đi nhánh RAG; thiếu dữ liệu hoặc hồ sơ có thể nằm ngoài phạm vi sàng lọc
thì hỏi lại; đủ dữ liệu thì chạy song song nhánh Prediction và Knowledge rồi đưa vào hội đồng tranh biện.

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Được gọi từ: src/api/routes_chat.py _run_turn() → get_orchestrator().run_turn(...)   (UI → /api/chat/stream)
  Khởi tạo 8 tác tử còn lại trong __init__ và đăng ký vào chung một MessageBus.
  run_turn() — một lượt hội chẩn:
    1. Song song: _classify (LLM phân loại ý định) ‖ ConversationAgent EXTRACT_FROM_TEXT ‖ ClarificationAgent
       SCOPE_CHECK ‖ DocumentAgent PARSE_DOCUMENT (mỗi file)  → gộp vào PatientProfile
    2. _decide_intent: SMALL_TALK | FOLLOW_UP (trả lời từ bộ nhớ) | KNOWLEDGE_QUESTION (chỉ RAG) | RISK_ASSESSMENT
    3. ClarificationAgent PLAN_QUESTIONS → câu hỏi chặn luồng thì hỏi lại ngay; thiếu tuổi/BMI thì hỏi bổ sung
    4. Song song (asyncio.gather): PredictionAgent PREDICT_RISK ‖ KnowledgeAgent RETRIEVE_EVIDENCE
    5. ConsensusCriticAgent DELIBERATE (tranh biện +/−)  → 6. TreatmentRLAgent RECOMMEND_TREATMENT
    7. ResponseAgent COMPOSE_* viết câu trả lời; _finish() trả kèm plan và transcript (toàn bộ thông điệp của lượt)
  Tác tử loại: hướng mục tiêu (goal-based) — kế hoạch thay đổi theo ý định và dữ liệu đang có.
  Đi tiếp: self.ask(...) → src/communication/message_bus.py → handle() trong file của tác tử được gọi;
           xong lượt thì _finish() trả kết quả về src/api/routes_chat.py _run_turn().
"""

import asyncio
import re
import uuid
from typing import Any, Dict, List, Optional

from src.agents.clarification_agent import ClarificationAgent
from src.agents.consensus_critic_agent import ConsensusCriticAgent
from src.agents.conversation_agent import ConversationAgent
from src.agents.document_agent import DocumentAgent
from src.agents.knowledge_agent import KnowledgeAgent
from src.agents.prediction_agent import PredictionAgent
from src.agents.response_agent import ResponseAgent
from src.agents.treatment_rl_agent import TreatmentRLAgent
from src.communication.message_bus import AgentMessage, BaseAgent, MessageBus
from src.knowledge.scope import apply_yes_no
from src.llm.client import llm
from src.llm.prompts import INTENT_SYSTEM, IntentDecision, format_history
from src.schemas.patient_profile import PatientProfile

GREETING = re.compile(r"^\s*(xin chào|chào|hello|hi|alo|cảm ơn|cám ơn|thanks|ok|oke|bạn là ai)\b", re.I)
QUESTION = re.compile(r"\?|là gì|thế nào|như thế nào|bao nhiêu|có nên|tại sao|vì sao|cách nào|làm sao|nên ăn|có phải", re.I)
ASSESS = re.compile(r"nguy cơ|dự đoán|đánh giá|kiểm tra giúp|phân tích"
                    r"|có (bị|mắc|dấu hiệu|triệu chứng)( của)?( bệnh)? (tiểu đường|đái tháo đường|ĐTĐ)"
                    r"|(dấu hiệu|triệu chứng)( của)?( bệnh)? (tiểu đường|đái tháo đường|ĐTĐ)", re.I)
# Câu hỏi về chính hồ sơ / kết quả trước đó của người dùng
SELF_REFERENCE = re.compile(r"\b(tôi|của tôi|mình|em|con)\b.*(bao nhiêu|là gì|thế nào|không|chưa|ra sao|nào)"
                            r"|kết quả|vừa rồi|lúc nãy|ở trên|tại sao|vì sao|giải thích|nghĩa là|vậy thì|thế thì", re.I)


class OrchestratorAgent(BaseAgent):
    """Người điều phối: chỉ gửi thư đi, không nhận việc từ ai (handles rỗng)."""
    name = "Orchestrator"
    handles: set = set()

    def __init__(self):
        """Tạo tổng đài rồi tạo 8 tác tử; mỗi tác tử tự đăng ký vào tổng đài và tự nạp mô hình của mình.

        Gọi bởi: get_orchestrator() trong src/api/deps.py (một lần lúc khởi động).
        """
        super().__init__(MessageBus())
        for agent_cls in (ConversationAgent, DocumentAgent, ClarificationAgent, PredictionAgent, KnowledgeAgent,
                          ConsensusCriticAgent, TreatmentRLAgent, ResponseAgent):
            agent_cls(self.bus)

    async def run_turn(self, profile: PatientProfile, text: str, documents: List[Dict[str, Any]],
                       history: Optional[List[Dict[str, str]]] = None,
                       last_assessment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Điều phối trọn một lượt chat, theo các bước 1–7 ghi trong thân hàm.

        history: các lượt chat gần nhất [{sender, text}] (bộ nhớ hội thoại ngắn hạn)
        last_assessment: kết quả hội chẩn gần nhất của phiên (để trả lời câu hỏi tiếp theo mà không chạy lại hội đồng)
        Trả: {conversation_id, text, generated_by, plan, data, transcript}. `profile` được sửa tại chỗ.
        Gọi bởi: _run_turn() (chat), consultation() (nhập form).
        Gọi tới: _classify(), ask(), _decide_intent(), apply_yes_no(), _finish().
        """
        conv = uuid.uuid4().hex
        plan: List[str] = []
        text = (text or "").strip()
        history = history or []
        profile.conflicts = []  # mâu thuẫn chỉ báo ở lượt phát sinh
        last_bot = next((h["text"] for h in reversed(history) if h["sender"] == "bot"), "")

        # 1. Tiếp nhận song song: phân loại ý định + trích xuất từ text + kiểm tra phạm vi + đọc từng file
        intent_task = self._classify(text, history, profile) if text else _none()
        text_task = self.ask("ConversationAgent", "EXTRACT_FROM_TEXT",
                             {"text": text, "previous_bot_message": last_bot[-600:],
                              "asked_fields": profile.asked_questions}, conv) if text else _none()
        scope_task = self.ask("ClarificationAgent", "SCOPE_CHECK", {"text": text, "history": history}, conv) \
            if text else _none()
        doc_tasks = [self.ask("DocumentAgent", "PARSE_DOCUMENT", d, conv) for d in documents]
        # Bốn việc trên chạy cùng lúc, thời gian chờ bằng việc lâu nhất. File đi tới document_agent.py, chữ đi tới
        # conversation_agent.py và clarification_agent.py.
        llm_intent, text_reply, scope_reply, *doc_replies = await asyncio.gather(intent_task, text_task, scope_task,
                                                                                  *doc_tasks)
        plan.append("intake: " + ", ".join(filter(None, ["text" if text else None, f"{len(documents)} file" if documents else None])))

        # Gộp file trước, tin nhắn sau: lời người dùng nói trực tiếp (ví dụ đính chính tuổi) được ưu tiên hơn file
        updated: List[str] = []
        doc_results = []
        for d, reply in zip(documents, doc_replies):
            # Giữ lại phần mô tả file để hiển thị; profile_delta bỏ ra vì đã gộp vào hồ sơ.
            result = {"document_id": d["document_id"], "filename": d["filename"], **reply.payload}
            result.pop("profile_delta", None)
            if reply.performative == "INFORM":
                updated += profile.merge(PatientProfile.model_validate(reply.payload["profile_delta"]))
            doc_results.append(result)
        if text_reply is not None and text_reply.performative == "INFORM":
            updated += profile.merge(PatientProfile.model_validate(text_reply.payload["profile_delta"]))
        if text:
            updated += apply_yes_no(profile, text)  # "có"/"không" cho câu hỏi làm rõ vừa rồi
        updated = list(dict.fromkeys(updated))
        profile.pending_questions = []

        intent = self._decide_intent(text, llm_intent, updated, documents, profile, last_assessment)
        plan.append(f"intent: {intent}" + (" (LLM)" if llm_intent else " (luật)"))
        base = {"intent": intent, "updated_fields": updated, "documents": doc_results}

        # 2. Rẽ nhánh theo ý định
        if intent == "SMALL_TALK":
            reply = await self.ask("ResponseAgent", "COMPOSE_SMALL_TALK", {"text": text, "history": history}, conv)
            return self._finish(conv, plan + ["respond: small talk"], reply, base)

        if intent == "FOLLOW_UP":
            # Không có dữ liệu mới → trả lời từ bộ nhớ (hồ sơ + kết quả lần trước + lịch sử), không chạy lại hội đồng
            reply = await self.ask("ResponseAgent", "COMPOSE_CONTEXTUAL_ANSWER", {
                "question": text, "history": history, "profile_summary": profile.summary_vi(),
                "missing_required": profile.missing_required(), "missing_recommended": profile.missing_recommended(),
                "last_assessment": last_assessment,
            }, conv)
            return self._finish(conv, plan + ["memory: hồ sơ + lịch sử + kết quả trước", "respond: follow-up"], reply,
                                {**base, "profile_summary": profile.summary_vi()})

        if intent == "KNOWLEDGE_QUESTION":
            kb = await self.ask("KnowledgeAgent", "ANSWER_QUESTION", {"question": text}, conv)
            reply = await self.ask("ResponseAgent", "COMPOSE_KNOWLEDGE_ANSWER",
                                   {"question": text, "history": history, **kb.payload}, conv)
            return self._finish(conv, plan + ["RAG: KnowledgeAgent", "respond: knowledge"], reply,
                                {**base, "knowledge": kb.payload})

        # 3. Câu hỏi làm rõ: luật (thiếu/mâu thuẫn/ngoài phạm vi) + LLM (tình huống luật chưa lường trước)
        scope_issues = scope_reply.payload.get("issues", []) if scope_reply is not None else []
        clar = await self.ask("ClarificationAgent", "PLAN_QUESTIONS",
                              {"profile": profile.model_dump(), "scope_issues": scope_issues}, conv)
        questions = clar.payload["questions"] if clar.performative == "INFORM" else []
        profile.asked_questions += [q["key"] for q in questions]
        profile.pending_questions = [q["key"] for q in questions]
        base["clarification"] = clar.payload if clar.performative == "INFORM" else None

        # Có câu hỏi chặn luồng (ví dụ "bạn có đang mang thai không?") → hỏi rồi dừng lượt, chưa dự đoán.
        if any(q["blocking"] for q in questions):
            reply = await self.ask("ResponseAgent", "COMPOSE_CLARIFICATION", {
                "questions": questions, "understood": profile.summary_vi() if updated else [],
            }, conv)
            return self._finish(conv, plan + [f"clarify: {', '.join(q['key'] for q in questions)}"], reply, base)

        # Thiếu tuổi hoặc BMI thì mô hình không chạy được → hỏi bổ sung rồi dừng lượt.
        if not profile.is_ready():
            reply = await self.ask("ResponseAgent", "COMPOSE_FOLLOW_UP", {
                "missing_required": profile.missing_required(),
                "understood": profile.summary_vi() if updated else [],
                "documents": doc_results, "questions": questions,
            }, conv)
            return self._finish(conv, plan + [f"slot filling: thiếu {', '.join(profile.missing_required())}"], reply,
                                {**base, "missing_required": profile.missing_required()})

        # 4. Hai nhánh song song: DB → ML/DL và KB → RAG
        # Đi tiếp: prediction_agent.py _predict() và knowledge_agent.py _evidence(). Cả hai nhận cùng một bản chụp hồ
        # sơ.
        snapshot = profile.model_dump()
        pred, know = await asyncio.gather(
            self.ask("PredictionAgent", "PREDICT_RISK", {"profile": snapshot}, conv),
            self.ask("KnowledgeAgent", "RETRIEVE_EVIDENCE", {"profile": snapshot}, conv),
        )
        failed = [r for r in (pred, know) if r.performative == "FAILURE"]
        if failed:
            raise RuntimeError(f"{failed[0].sender}: {failed[0].payload.get('error')}")
        plan.append("parallel: PredictionAgent ‖ KnowledgeAgent")

        # 5. Hội đồng tranh biện (+/-), Critic tự chất vấn các tác tử khác qua bus
        # Đi tiếp: consensus_critic_agent.py handle(). Trong bước này Critic gửi thư ngược lại hai tác tử vừa rồi.
        consensus = await self.ask("ConsensusCriticAgent", "DELIBERATE",
                                   {"profile": snapshot, "prediction": pred.payload, "knowledge": know.payload}, conv)
        plan.append(f"debate: {consensus.payload['debate_rounds']} vòng")

        # 6. Gợi ý can thiệp (RL) → 7. Viết câu trả lời
        # Đi tiếp: treatment_rl_agent.py handle(), rồi response_agent.py _assessment_sections().
        treatment = await self.ask("TreatmentRLAgent", "RECOMMEND_TREATMENT",
                                   {"profile": snapshot, "consensus": consensus.payload, "knowledge": know.payload}, conv)
        assessment = {"prediction": pred.payload, "knowledge": know.payload, "consensus": consensus.payload,
                      "treatment": treatment.payload}
        reply = await self.ask("ResponseAgent", "COMPOSE_ASSESSMENT", {
            **assessment, "missing_recommended": profile.missing_recommended(), "updated_fields": updated,
            "question": text, "history": history, "questions": questions,
        }, conv)
        plan += [f"clarify (kèm kết quả): {', '.join(q['key'] for q in questions)}"] if questions else []
        return self._finish(conv, plan + ["RL: TreatmentRLAgent", "respond: assessment"], reply,
                            {**base, **assessment, "profile_summary": profile.summary_vi()})

    # ------------------------------------------------------------------
    async def _classify(self, text: str, history: List[Dict[str, str]], profile: PatientProfile) -> Optional[str]:
        """Nhờ LLM phân loại ý định. Trả None khi LLM tắt hoặc lỗi; khi đó _decide_intent() tự xét bằng luật.

        Gọi bởi: run_turn() bước 1. Gọi tới: format_history(), llm.parse() với khuôn IntentDecision.
        """
        context = format_history(history)
        prompt = (f"Lịch sử hội thoại gần đây:\n{context or '(chưa có)'}\n\n"
                  f"Hồ sơ đã ghi nhận: {'; '.join(profile.summary_vi()) or '(trống)'}\n\n"
                  f"Tin nhắn mới cần phân loại: {text}")
        decision = await llm.parse(INTENT_SYSTEM, [prompt], IntentDecision)
        return decision.intent if decision else None

    @staticmethod
    def _decide_intent(text: str, llm_intent: Optional[str], updated: List[str], documents: List[Dict[str, Any]],
                       profile: PatientProfile, last_assessment: Optional[Dict[str, Any]]) -> str:
        """Chốt ý định của lượt. LLM chỉ được góp ý, luật quyết định trước.

        Thứ tự xét, gặp điều đúng đầu tiên thì dừng:
          1. có file hoặc có chỉ số mới                               → RISK_ASSESSMENT
          2. hỏi "tôi có bị không" mà chưa từng hội chẩn              → RISK_ASSESSMENT
          3. LLM có ý kiến                                            → theo LLM (đã có kết quả cũ thì FOLLOW_UP)
          4. LLM không có: chào ngắn → SMALL_TALK; hỏi về mình → FOLLOW_UP; "nguy cơ/đánh giá" → RISK_ASSESSMENT;
             có dấu hiệu câu hỏi → KNOWLEDGE_QUESTION; còn lại tùy đã có hồ sơ hay chưa
        Gọi bởi: run_turn(). Đi tiếp: chọn nhánh ở bước 2 trong run_turn().
        """
        # Có dữ liệu mới của bệnh nhân (từ text hoặc file) thì luôn chạy lại hội đồng
        if documents or updated:
            return "RISK_ASSESSMENT"
        # Hỏi "tôi có bị / có dấu hiệu tiểu đường không" khi chưa có kết quả hội chẩn → phải đánh giá, không chỉ đọc lại hồ sơ
        if ASSESS.search(text) and not last_assessment and (profile.fields or SELF_REFERENCE.search(text)):
            return "RISK_ASSESSMENT"
        if llm_intent:
            # Không có dữ liệu mới mà hội đồng đã kết luận rồi → chạy lại cũng ra cùng kết quả, trả lời từ bộ nhớ
            if llm_intent == "RISK_ASSESSMENT" and last_assessment and profile.is_ready():
                return "FOLLOW_UP"
            return llm_intent
        if GREETING.search(text) and len(text) < 40:
            return "SMALL_TALK"
        if profile.fields and (SELF_REFERENCE.search(text) or last_assessment and ASSESS.search(text)):
            return "FOLLOW_UP"
        if ASSESS.search(text):
            return "RISK_ASSESSMENT"
        if QUESTION.search(text):
            return "KNOWLEDGE_QUESTION"
        return "FOLLOW_UP" if profile.fields else "KNOWLEDGE_QUESTION"

    def _finish(self, conv: str, plan: List[str], reply: AgentMessage, data: Dict[str, Any]) -> Dict[str, Any]:
        """Đóng gói kết quả của lượt, kèm nhật ký thư lấy từ tổng đài.

        Gọi bởi: mọi nhánh kết thúc của run_turn(). Đi tiếp: trả về _run_turn() trong routes_chat.py.
        """
        return {
            "conversation_id": conv,
            "text": reply.payload["text"],
            "generated_by": reply.payload.get("generated_by"),
            "plan": plan,
            "data": data,
            "transcript": self.bus.pop_transcript(conv),
        }


async def _none():
    """Việc rỗng: giữ chỗ trong asyncio.gather khi lượt không có chữ (chỉ tải file). Gọi bởi: run_turn()."""
    return None
