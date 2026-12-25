"""
Tác tử Làm rõ (Clarification Agent)
Quyết định có cần hỏi lại người dùng trước/kèm kết luận hay không, theo hai tầng:
  - Tầng luật (src/knowledge/scope.py): mâu thuẫn nguồn, đơn vị phải đoán, glucose chưa rõ lúc đói,
    thai phụ, đã chẩn đoán, HbA1c lệch glucose... — xác định, kiểm thử được.
  - Tầng LLM (SCOPE_CHECK): tìm tình huống mơ hồ / ngoài phạm vi mà luật chưa lường trước. Mỗi vấn đề phải kèm
    đoạn trích nguyên văn từ tin nhắn (không có thì loại), và LLM chỉ được chặn luồng với thai phụ / trẻ em.
Các vấn đề nhóm OTHER được trả về trong `uncovered` (lưu ở audit trail) để bổ sung luật sau này.

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Nhận: SCOPE_CHECK (bước tiếp nhận, song song) và PLAN_QUESTIONS (sau khi đã gộp hồ sơ) từ Orchestrator
  Trả:  SCOPE_ISSUES / CLARIFICATION_PLAN {questions (tối đa 2/lượt, có cờ blocking), uncovered}
  Câu hỏi blocking (thai phụ, trẻ em…) làm Orchestrator dừng trước khi chạy hội đồng.
  Tác tử loại: hướng mục tiêu (goal-based) — hỏi đúng thứ còn thiếu để đi tới kết luận an toàn.
  Đi tiếp: SCOPE_CHECK → _scope_check() → src/llm; PLAN_QUESTIONS → src/knowledge/scope.py; câu hỏi được chọn
           quay về Orchestrator rồi sang ResponseAgent để viết ra.
"""

import re
from typing import Any, Dict, List

from src.communication.message_bus import AgentMessage, BaseAgent
from src.knowledge.scope import rule_questions, select_questions
from src.llm.client import llm
from src.llm.prompts import SCOPE_SYSTEM, ScopeCheck, format_history
from src.schemas.patient_profile import FIELD_SPECS, PatientProfile

# Lý do LLM nêu → trường hồ sơ tương ứng; trường đã có giá trị thì khỏi hỏi lại.
REASON_FIELD = {
    "PREGNANCY": "pregnant", "ALREADY_DIAGNOSED": "diagnosed_diabetes", "ON_DIABETES_MEDS": "glucose_lowering_meds",
    "HBA1C_UNRELIABLE": "hba1c_interference", "ACUTE_ILLNESS_OR_DRUG": "acute_illness",
}
# LLM chỉ được quyền dừng cả lượt với hai lý do này; các lý do khác chỉ được hỏi kèm.
LLM_MAY_BLOCK = {"PREGNANCY", "PEDIATRIC"}


class ClarificationAgent(BaseAgent):
    """Tác tử quyết định có cần hỏi lại người dùng không, và hỏi câu nào trước."""
    name = "ClarificationAgent"
    handles = {"SCOPE_CHECK", "PLAN_QUESTIONS"}

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Nhận hai loại thư ở hai thời điểm khác nhau của cùng một lượt.

        SCOPE_CHECK (bước 1): nhờ LLM tìm điểm bất thường trong tin nhắn → SCOPE_ISSUES.
        PLAN_QUESTIONS (bước 3, hồ sơ đã gộp): gom câu hỏi theo luật + câu hỏi từ LLM, chọn tối đa 2 →
        CLARIFICATION_PLAN.
        Gọi bởi: MessageBus.send(). Gọi tới: _scope_check(), rule_questions(), _repeats_rule_question(),
        select_questions().
        """
        # ĐIỂM VÀO: SCOPE_CHECK (tầng LLM) hoặc PLAN_QUESTIONS (tầng luật + gộp câu hỏi LLM)
        if msg.msg_type == "SCOPE_CHECK":
            return self.reply(msg, "SCOPE_ISSUES", await _scope_check(msg.payload["text"], msg.payload.get("history")))

        profile = PatientProfile.model_validate(msg.payload["profile"])
        candidates = rule_questions(profile)
        uncovered = []
        for issue in msg.payload.get("scope_issues", []):
            field = REASON_FIELD.get(issue["reason"])
            if field and profile.has(field):
                continue  # người dùng đã nói rõ trong chính tin nhắn → không hỏi lại
            if issue["reason"] == "PEDIATRIC" and profile.has("age_years"):
                continue
            if issue["reason"] == "OTHER":
                uncovered.append(issue)
                if _repeats_rule_question(issue["question"], candidates + [{"field": f} for f in profile.missing_required()]):
                    continue
            candidates.append({
                "key": field or f"{issue['reason'].lower()}:{_norm(issue['evidence'])[:40]}",
                "field": field, "question": issue["question"], "reason": f"\"{issue['evidence']}\"",
                # câu "khác" do LLM tự nghĩ ra xếp sau mọi câu hỏi theo luật (đường huyết, ăn uống...)
                "priority": 5 if issue["reason"] == "OTHER" else 2,
                "blocking": issue["blocking"] and issue["reason"] in LLM_MAY_BLOCK, "source": "llm",
            })
        return self.reply(msg, "CLARIFICATION_PLAN", {
            "questions": select_questions(profile, candidates),
            "candidates": len(candidates),
            "uncovered": uncovered,
        })


def _repeats_rule_question(question: str, candidates) -> bool:
    """Câu LLM hỏi lại đúng chỉ số mà luật đã định hỏi (ví dụ lại hỏi đường huyết lúc đói). Gọi bởi: handle()."""
    q = _norm(question)
    return any(c.get("field") and _norm(FIELD_SPECS[c["field"]].label_vi) in q for c in candidates)


async def _scope_check(text: str, history) -> Dict[str, Any]:
    """Nhờ LLM đọc tin nhắn, chỉ ra điều khiến kết quả sàng lọc có thể sai.

    Trả: {issues (tối đa 2), rejected, method}. Vấn đề không trích được nguyên văn tin nhắn thì bị loại.
    Gọi bởi: handle() với SCOPE_CHECK. Gọi tới: format_history(), llm.parse().
    Đi tiếp: run_turn() giữ issues lại và gửi kèm trong thư PLAN_QUESTIONS.
    """
    if not llm.enabled or not text:
        return {"issues": [], "method": "disabled"}
    context = format_history(history or [])
    prompt = (f"Lịch sử hội thoại gần đây:\n{context}\n\n" if context else "") + f"Tin nhắn mới của người dùng:\n{text}"
    result = await llm.parse(SCOPE_SYSTEM, [prompt], ScopeCheck)
    if result is None:
        return {"issues": [], "method": "failed"}
    # Chống bịa: bằng chứng phải xuất hiện nguyên văn trong tin nhắn
    # "OTHER" mà trích nguyên cả tin nhắn = LLM không chỉ ra được điểm mơ hồ cụ thể nào → bỏ
    grounded = [i.model_dump() for i in result.issues if _norm(i.evidence) and _norm(i.evidence) in _norm(text)
                and not (i.reason == "OTHER" and len(_norm(i.evidence)) >= 0.8 * len(_norm(text)))]
    return {"issues": grounded[:2], "rejected": len(result.issues) - len(grounded), "method": "llm"}


def _norm(s: str) -> str:
    """Chữ thường, gộp khoảng trắng, bỏ dấu ngoặc/dấu câu hai đầu, để so hai đoạn chữ có "giống nhau" không."""
    return re.sub(r"\s+", " ", (s or "").strip(" \"'“”….").lower())
