"""
Phụ thuộc dùng chung của tầng API.

VỊ TRÍ TRONG LUỒNG:
  Gọi bởi: app.py (lúc khởi động) và cả ba file routes_*.py.
  Đi tiếp: get_orchestrator() → src/agents/orchestrator.py; hai hàm còn lại → JSON trả cho giao diện.
"""

from functools import lru_cache
from typing import Any, Dict

from src.agents.orchestrator import OrchestratorAgent
from src.storage.models import ChatMessage, ChatSession


@lru_cache(maxsize=1)
def get_orchestrator() -> OrchestratorAgent:
    """Trả về Orchestrator DUY NHẤT của cả chương trình (lru_cache giữ lại sau lần tạo đầu).

    Tạo Orchestrator là nạp hết mô hình ML/DL, embedding và huấn luyện bảng Q nên chỉ làm một lần.
    Gọi bởi: lifespan(), _run_turn(), consultation(), system_info(), _model_registry(), kb_search(), qtable().
    Đi tiếp: OrchestratorAgent.run_turn() trong src/agents/orchestrator.py.
    """
    return OrchestratorAgent()


def message_dict(m: ChatMessage) -> Dict[str, Any]:
    """Một hàng chat_messages → dict đúng tên trường mà giao diện đọc (isHelpful, attachments, is_error...).

    Gọi bởi: _run_turn() (trả tin nhắn vừa tạo) và session_dict() (trả cả lịch sử).
    """
    return {
        "id": m.id,
        "sender": m.sender,
        "text": m.text,
        "data": m.data,
        "attachments": m.attachments or [],
        "is_error": bool(m.data and m.data.get("error")),
        "isHelpful": m.is_helpful,
        "isUseless": m.is_useless,
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def session_dict(s: ChatSession, with_messages: bool = False) -> Dict[str, Any]:
    """Một hàng chat_sessions → dict. with_messages=True thì kèm toàn bộ tin nhắn và tóm tắt hồ sơ.

    Gọi bởi: _run_turn(), list_sessions(), create_session(), get_session().
    """
    out = {"id": s.id, "title": s.title, "updated_at": s.updated_at.isoformat() if s.updated_at else None}
    if with_messages:
        from src.schemas.patient_profile import PatientProfile
        out["messages"] = [message_dict(m) for m in s.messages]
        out["profile_summary"] = PatientProfile.model_validate(s.profile or {}).summary_vi()
    return out
