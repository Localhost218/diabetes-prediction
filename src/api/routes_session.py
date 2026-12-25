"""
Quản lý phiên chat (không cần đăng nhập).

VỊ TRÍ TRONG LUỒNG:
  Gọi bởi: giao diện (App.jsx, MainChat.jsx, llmService.js).
  Đi tiếp: chỉ đọc/ghi DB (src/storage) và object storage; KHÔNG chạy hội đồng tác tử.
  Hồ sơ lưu ở đây được _run_turn() trong routes_chat.py đọc lại ở lượt chat kế tiếp.
"""

import asyncio
from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException
from sqlalchemy import select

from src.api.deps import session_dict
from src.schemas.patient_profile import PatientProfile
from src.storage.db import session_scope
from src.storage.models import ChatMessage, ChatSession, Document
from src.storage.object_storage import get_storage

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


# GET /api/sessions: 100 phiên mới dùng gần nhất. Giao diện hiện không gọi (mỗi lần mở trang chỉ có một phiên).
@router.get("")
def list_sessions():
    with session_scope() as s:
        rows = s.scalars(select(ChatSession).order_by(ChatSession.updated_at.desc()).limit(100)).all()
        return [session_dict(r) for r in rows]


# POST /api/sessions: tạo phiên trống (App.jsx gọi khi mở trang).
@router.post("")
def create_session(payload: Dict[str, Any] = Body(default={})):
    with session_scope() as s:
        session = ChatSession(title=(payload.get("title") or "Cuộc trò chuyện mới")[:200], profile={})
        s.add(session)
        s.flush()
        s.refresh(session)
        return {**session_dict(session), "messages": [], "profile_summary": []}


# GET /api/sessions/{id}: một phiên kèm toàn bộ tin nhắn và tóm tắt hồ sơ. Giao diện hiện không gọi.
@router.get("/{session_id}")
def get_session(session_id: str):
    with session_scope() as s:
        session = s.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(404, "Không tìm thấy phiên chat")
        return session_dict(session, with_messages=True)


# DELETE /api/sessions/{id}: App.jsx gọi khi đóng trang hoặc bấm "Bắt đầu lại". Xóa phiên;
# tin nhắn, nhật ký thư, kết quả hội chẩn tự xóa theo (ON DELETE CASCADE).
@router.delete("/{session_id}")
async def delete_session(session_id: str):
    with session_scope() as s:
        session = s.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(404, "Không tìm thấy phiên chat")
        # Lấy địa chỉ file TRƯỚC khi xóa phiên, vì xóa xong thì các hàng documents cũng mất.
        objects = [(d.bucket, d.object_key) for d in s.scalars(select(Document).where(Document.session_id == session_id))]
        s.delete(session)
    # Xóa luôn bệnh án gốc trên object storage — dữ liệu y tế không giữ lại khi người dùng xóa phiên
    storage = get_storage()
    await asyncio.gather(*(asyncio.to_thread(storage.delete, b, k) for b, k in objects), return_exceptions=True)
    return {"status": "deleted", "documents_removed": len(objects)}


# DELETE /api/sessions/{id}/profile: xóa hồ sơ sức khỏe, giữ lại tin nhắn. Giao diện chưa có nút gọi.
@router.delete("/{session_id}/profile")
def reset_profile(session_id: str):
    with session_scope() as s:
        session = s.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(404, "Không tìm thấy phiên chat")
        session.profile = {}
    return {"status": "reset"}


# PUT /api/sessions/{id}/profile: MainChat.jsx gọi khi bấm lưu form. Gọi tới: PatientProfile.apply_form().
# `rejected` = tên các ô có giá trị ngoài miền hợp lệ (ví dụ tuổi 300), giao diện báo lại cho người dùng.
@router.put("/{session_id}/profile")
def save_profile(session_id: str, payload: Dict[str, Any] = Body(...)):
    """Lưu hồ sơ nhập từ form mà không chạy hội chẩn (chưa có xét nghiệm vẫn trò chuyện tiếp được với hồ sơ này)."""
    with session_scope() as s:
        session = s.get(ChatSession, session_id)
        if session is None:
            raise HTTPException(404, "Không tìm thấy phiên chat")
        profile = PatientProfile.model_validate(session.profile or {})
        rejected = profile.apply_form(payload)
        session.profile = profile.model_dump()
        return {"profile_summary": profile.summary_vi(), "rejected": rejected}


# PATCH .../messages/{id}/feedback: lưu nút "hữu ích / không hữu ích". Chỉ lưu, chưa dùng để huấn luyện.
@router.patch("/{session_id}/messages/{message_id}/feedback")
def feedback(session_id: str, message_id: str, payload: Dict[str, Any] = Body(...)):
    with session_scope() as s:
        message = s.get(ChatMessage, message_id)
        if message is None or message.session_id != session_id:
            raise HTTPException(404, "Không tìm thấy tin nhắn")
        message.is_helpful = bool(payload.get("isHelpful"))
        message.is_useless = bool(payload.get("isUseless"))
    return {"status": "ok"}
