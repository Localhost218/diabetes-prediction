"""
Endpoint chat: nhận text và/hoặc file bệnh án, chạy một lượt hội chẩn đa tác tử, lưu kết quả.

VỊ TRÍ TRONG LUỒNG (cửa vào chính của hệ thống):
  Gọi bởi: giao diện, web/src/services/llmService.js sendChatStream() → fetch('/api/chat/stream').
  Trong file này:
    chat_stream / chat_upload_stream → _stream() ┐
    chat / chat_upload (không stream) ───────────┴→ _run_turn()
    _run_turn(): _memory() → _store_uploads() → Orchestrator.run_turn() → _compact() + _persist_result()
  Đi tiếp: get_orchestrator().run_turn(...) trong src/agents/orchestrator.py, rồi quay lại đây để lưu và trả lời.
"""

import asyncio
import hashlib
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select

from src.api.deps import get_orchestrator, message_dict, session_dict
from src.communication.message_bus import AgentMessage, stream_sink
from src.communication.summary import summarize
from src.config import settings
from src.document_processing.loaders import detect_kind
from src.schemas.patient_profile import PatientProfile
from src.storage.db import session_scope
from src.storage.models import AgentMessageLog, ChatMessage, ChatSession, Consultation, Document
from src.storage.object_storage import get_storage

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])
MAX_FILES = 5


# Khuôn JSON của tin nhắn chỉ có chữ. session_id trống = mở phiên mới.
class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    text: str


# POST /api/chat: một lượt chat, chờ xong hết mới trả một cục JSON. Giao diện hiện dùng bản stream bên dưới;
# bản này tiện cho kiểm thử bằng curl hoặc Swagger. Đi tiếp: _run_turn().
@router.post("/chat")
async def chat(req: ChatRequest):
    if not req.text.strip():
        raise HTTPException(400, "Tin nhắn trống")
    return await _run_turn(req.session_id, req.text, [])


# POST /api/chat/upload: như chat() nhưng kèm file (multipart). Gọi tới: _read_uploads() → _run_turn().
@router.post("/chat/upload")
async def chat_upload(files: List[UploadFile] = File(...), text: str = Form(""), session_id: Optional[str] = Form(None)):
    return await _run_turn(session_id, text, await _read_uploads(files))


# POST /api/chat/stream: đường giao diện dùng khi gửi tin nhắn không có file. Đi tiếp: _stream() → _run_turn().
@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Như /chat nhưng trả NDJSON: từng thông điệp giữa các tác tử ngay khi xảy ra, rồi kết quả cuối."""
    if not req.text.strip():
        raise HTTPException(400, "Tin nhắn trống")
    return _stream(req.session_id, req.text, [])


# POST /api/chat/upload/stream: đường giao diện dùng khi có file. Gọi tới: _read_uploads() rồi _stream().
@router.post("/chat/upload/stream")
async def chat_upload_stream(files: List[UploadFile] = File(...), text: str = Form(""),
                             session_id: Optional[str] = Form(None)):
    return _stream(session_id, text, await _read_uploads(files))


def _stream(session_id: Optional[str], text: str, uploads: List[tuple]) -> StreamingResponse:
    """Chạy _run_turn() ở một task riêng và đẩy từng sự kiện về trình duyệt ngay khi xảy ra.

    Vì một lượt mất nhiều giây, người dùng thấy các tác tử đang nói gì thay vì màn hình chờ.
    Trả: NDJSON, mỗi dòng một sự kiện: message | graph | profile | final | error.
    Gọi bởi: chat_stream(), chat_upload_stream().
    Cơ chế: turn() bỏ sự kiện vào hàng đợi `queue`, body() lấy ra gửi đi; None trong hàng đợi = hết.
    """
    queue: asyncio.Queue = asyncio.Queue()
    counter = {"i": 0}

    def on_message(msg: AgentMessage) -> None:
        """Được gọi mỗi khi MessageBus ghi một thư: đổi thư thành sự kiện "message" (kèm câu tóm tắt).

        Thư trả lời của KnowledgeAgent có cạnh đồ thị thì đẩy thêm sự kiện "graph" để giao diện vẽ.
        Gọi tới: summarize() trong src/communication/summary.py, _graph_view().
        """
        m = msg.to_dict()
        counter["i"] += 1
        queue.put_nowait({"type": "message", "i": counter["i"], "summary": summarize(m),
                          **{k: m[k] for k in ("sender", "receiver", "performative", "msg_type", "elapsed_ms")}})
        graph = (m["payload"] or {}).get("graph_rag") if m["sender"] == "KnowledgeAgent" else None
        if graph and graph.get("edges"):
            queue.put_nowait({"type": "graph", **_graph_view(graph)})

    async def turn():
        """Chạy trọn một lượt rồi bỏ "final" (hoặc "error") vào hàng đợi; luôn kết thúc bằng None."""
        try:
            result = await _run_turn(session_id, text, uploads, sink=on_message,
                                     on_profile=lambda summary: queue.put_nowait({"type": "profile", "summary": summary}))
            queue.put_nowait({"type": "final", **result})
        except HTTPException as exc:
            queue.put_nowait({"type": "error", "detail": exc.detail})
        except Exception as exc:  # noqa: BLE001
            log.exception("Lượt hội chẩn (stream) thất bại")
            queue.put_nowait({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})
        finally:
            queue.put_nowait(None)

    async def body():
        """Bộ phát: lấy sự kiện khỏi hàng đợi, đổi thành một dòng JSON và gửi cho trình duyệt."""
        task = asyncio.create_task(turn())
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        finally:
            # Người dùng đóng trang giữa chừng → hủy luôn lượt đang chạy, khỏi tốn máy.
            if not task.done():
                task.cancel()

    return StreamingResponse(body(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _graph_view(graph: Dict[str, Any], limit: int = 30) -> Dict[str, Any]:
    """Phần đồ thị tri thức mà KnowledgeAgent vừa duyệt (nút xuất phát + các cạnh 1–2 bước) để vẽ trên giao diện.

    Gọi bởi: on_message() (đẩy trực tiếp) và _compact() (lưu kèm tin nhắn).
    """
    edges = [{k: e.get(k) for k in ("head", "head_label", "relation", "tail", "tail_label", "hops")}
             for e in graph.get("edges", [])[:limit]]
    return {"entities": graph.get("start_entities", []), "edges": edges}


async def _read_uploads(files: List[UploadFile]) -> List[tuple]:
    """Đọc file vào bộ nhớ và chặn sớm file sai: quá 5 file, quá dung lượng (413), sai định dạng (415).

    Trả: danh sách (tên, loại, dữ liệu thô).
    Gọi bởi: chat_upload(), chat_upload_stream(). Gọi tới: detect_kind() trong document_processing/loaders.py.
    """
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Tối đa {MAX_FILES} file mỗi tin nhắn")
    uploads = []
    for f in files:
        data = await f.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{f.filename} vượt quá {settings.max_upload_mb} MB")
        if not detect_kind(f.filename or "", f.content_type or ""):
            raise HTTPException(415, f"Định dạng không hỗ trợ: {f.filename}. Hỗ trợ PDF, DOCX, ảnh JPG/PNG/WEBP, CSV, TXT.")
        uploads.append((f.filename or "file", f.content_type or "application/octet-stream", data))
    return uploads


# GET /api/documents/{id}/content: trả lại file gốc để xem trong khung chat (MainChat.jsx gọi).
# Tra bảng documents lấy vị trí file, rồi đọc file từ object storage.
@router.get("/documents/{document_id}/content")
async def document_content(document_id: str):
    with session_scope() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            raise HTTPException(404, "Không tìm thấy tài liệu")
        bucket, key, mime, name = doc.bucket, doc.object_key, doc.mime_type, doc.filename
    data = await asyncio.to_thread(get_storage().get, bucket, key)
    return Response(data, media_type=mime, headers={"Content-Disposition": f'inline; filename="{_ascii(name)}"'})


# ---------------------------------------------------------------------------
# Các loại thư của bước tiếp nhận. Orchestrator gửi thư KHÁC các loại này = đã sang bước sau (xem sink() bên dưới).
INTAKE_TYPES = {"EXTRACT_FROM_TEXT", "SCOPE_CHECK", "PARSE_DOCUMENT"}


async def _run_turn(session_id: Optional[str], text: str, uploads: List[tuple], sink=None,
                    on_profile=None) -> Dict[str, Any]:
    """TRÁI TIM CỦA FILE: xử lý trọn một lượt chat từ lúc nhận tới lúc lưu xong.

    Nhận: phiên, chữ, file đã đọc; sink/on_profile là hai hàm đẩy sự kiện (chỉ có khi stream).
    Trả: {session, user_message, bot_message}.
    Gọi bởi: chat(), chat_upload(), turn().
    Gọi tới: _memory(), _store_uploads(), get_orchestrator(), _compact(), _persist_result().
    Đi tiếp: giữa hàm này luồng nhảy sang OrchestratorAgent.run_turn(), xong thì quay về đây để lưu.
    """
    # B1. Mở phiên (hoặc tạo mới), lấy hồ sơ đã tích lũy và bộ nhớ hội thoại.
    with session_scope() as s:
        session = s.get(ChatSession, session_id) if session_id else None
        if session is None:
            session = ChatSession(title="Cuộc trò chuyện mới", profile={})
            s.add(session)
            s.flush()
        session_id = session.id
        profile = PatientProfile.model_validate(session.profile or {})
        history, last_assessment = _memory(s, session_id)

    # B2. Lưu file lên object storage TRƯỚC: thư gửi DocumentAgent chỉ mang địa chỉ file, không mang nội dung.
    documents = await _store_uploads(session_id, uploads)
    attachments = [{"document_id": d["document_id"], "filename": d["filename"], "mime_type": d["mime_type"]}
                   for d in documents]
    # B3. Ghi tin nhắn người dùng ngay, để hội đồng có lỗi thì tin nhắn vẫn còn.
    with session_scope() as s:
        user_msg = ChatMessage(session_id=session_id, sender="user", text=text, attachments=attachments)
        s.add(user_msg)
        s.flush()
        user_msg_id = user_msg.id

    if sink is not None and on_profile is not None:
        stream_msg, sent = sink, []

        def sink(msg: AgentMessage) -> None:
            """Bọc hàm đẩy sự kiện: thêm việc đẩy hồ sơ lên cột trái đúng lúc bước tiếp nhận vừa xong."""
            stream_msg(msg)
            # Orchestrator rời bước tiếp nhận = hồ sơ đã gộp xong → đẩy hồ sơ lên giao diện trước khi hội đồng chạy
            if not sent and msg.sender == "Orchestrator" and msg.performative == "REQUEST" \
                    and msg.msg_type not in INTAKE_TYPES:
                sent.append(True)
                on_profile(profile.summary_vi())

    # B4. Gắn sink vào lượt này rồi chạy hội đồng. Từ đây luồng sang src/agents/orchestrator.py run_turn().
    # run_turn() sửa trực tiếp đối tượng `profile`, nên sau lời gọi này profile đã có dữ liệu mới.
    token = stream_sink.set(sink)
    try:
        result = await get_orchestrator().run_turn(profile, text, documents, history, last_assessment)
        bot_text, data, error = result["text"], _compact(result), None
        data["profile_summary"] = profile.summary_vi()  # mọi lượt, để giao diện cập nhật hồ sơ ngay cả khi còn thiếu dữ liệu
    except Exception as exc:  # noqa: BLE001
        log.exception("Lượt hội chẩn thất bại")
        result, error = None, f"{type(exc).__name__}: {exc}"
        bot_text = "Xin lỗi, hệ thống gặp lỗi khi xử lý yêu cầu. Vui lòng thử lại."
        data = {"error": error}
    finally:
        stream_sink.reset(token)

    # B5. Lưu: hồ sơ mới, tiêu đề phiên, tin nhắn bot, nhật ký thư và kết quả hội chẩn. Lượt lỗi thì hồ sơ giữ như cũ.
    with session_scope() as s:
        session = s.get(ChatSession, session_id)
        if result is not None:
            session.profile = profile.model_dump()
        if session.title == "Cuộc trò chuyện mới":
            session.title = _title(text, documents)
        session.updated_at = datetime.now().astimezone()
        bot_msg = ChatMessage(session_id=session_id, sender="bot", text=bot_text, data=data)
        s.add(bot_msg)
        s.flush()
        if result is not None:
            _persist_result(s, session_id, bot_msg.id, profile, result)
        s.refresh(bot_msg)
        return {"session": session_dict(session), "user_message": message_dict(s.get(ChatMessage, user_msg_id)),
                "bot_message": message_dict(bot_msg)}


HISTORY_TURNS = 10


def _memory(s, session_id: str):
    """Bộ nhớ của phiên: các tin nhắn gần nhất + kết quả hội chẩn gần nhất (đọc từ DB quan hệ).

    Trả: (10 tin nhắn gần nhất theo thứ tự thời gian, kết quả hội chẩn gần nhất hoặc None).
    Gọi bởi: _run_turn(). Đi tiếp: hai tham số history, last_assessment của run_turn(); nhờ last_assessment mà câu
    "vì sao nguy cơ cao?" được trả lời từ bộ nhớ, không phải chạy lại hội đồng.
    """
    rows = s.scalars(select(ChatMessage).where(ChatMessage.session_id == session_id)
                     .order_by(ChatMessage.created_at.desc()).limit(HISTORY_TURNS)).all()[::-1]
    history = []
    for m in rows:
        text = m.text
        if m.attachments:
            text = f"[Đính kèm: {', '.join(a['filename'] for a in m.attachments)}] {text}"
        history.append({"sender": m.sender, "text": text})
    # Lọc trong Python: so sánh JSON `data["consensus"].isnot(None)` vẫn khớp tin nhắn thiếu khóa này
    # (JSON null ≠ SQL NULL), làm lượt chat sau một câu trả lời không có hội chẩn bị KeyError.
    bot_rows = s.scalars(select(ChatMessage).where(ChatMessage.session_id == session_id, ChatMessage.sender == "bot")
                         .order_by(ChatMessage.created_at.desc())).all()
    d = next((m.data for m in bot_rows if isinstance(m.data, dict) and m.data.get("consensus")), None)
    last_assessment = None
    if d is not None:
        last_assessment = {**d["consensus"], "treatment": d.get("treatment"), "citations": d.get("citations")}
    return history, last_assessment


async def _store_uploads(session_id: str, uploads: List[tuple]) -> List[Dict[str, Any]]:
    """Lưu từng file lên object storage + ghi bảng documents. Cùng nội dung (sha256) trong một phiên thì dùng lại.

    Gọi bởi: _run_turn(). Gọi tới: get_storage(), _doc_payload().
    Đi tiếp: danh sách trả về trở thành payload PARSE_DOCUMENT gửi cho DocumentAgent.
    """
    storage = get_storage()
    documents = []
    for filename, mime, data in uploads:
        sha = hashlib.sha256(data).hexdigest()
        with session_scope() as s:
            existing = s.scalar(select(Document).where(Document.session_id == session_id, Document.sha256 == sha))
            if existing is not None:
                documents.append(_doc_payload(existing))
                continue
        key = f"uploads/{session_id}/{uuid.uuid4().hex}-{_ascii(filename)}"
        await asyncio.to_thread(storage.put, settings.s3_bucket_uploads, key, data, mime)
        with session_scope() as s:
            doc = Document(session_id=session_id, filename=filename, mime_type=mime, size_bytes=len(data), sha256=sha,
                           bucket=settings.s3_bucket_uploads, object_key=key)
            s.add(doc)
            s.flush()
            documents.append(_doc_payload(doc))
    return documents


def _doc_payload(doc: Document) -> Dict[str, Any]:
    """Một hàng documents → dict địa chỉ file (đúng các khóa DocumentAgent.handle cần). Gọi bởi: _store_uploads()."""
    return {"document_id": doc.id, "filename": doc.filename, "mime_type": doc.mime_type,
            "bucket": doc.bucket, "object_key": doc.object_key}


def _persist_result(s, session_id: str, message_id: str, profile: PatientProfile, result: Dict[str, Any]) -> None:
    """Ghi kết quả đầy đủ của lượt vào ba bảng của DB.

    documents: trạng thái đọc file; agent_messages: mọi thư các tác tử đã gửi; consultations: chỉ có hàng mới
    khi lượt đó thật sự có hội chẩn.
    Gọi bởi: _run_turn(). Gọi tới: _jsonable().
    """
    for d in result["data"].get("documents", []):
        doc = s.get(Document, d["document_id"])
        if doc is not None:
            doc.status = "failed" if d.get("error") else "parsed"
            doc.error = d.get("error")
            doc.extracted = d
    for m in result["transcript"]:
        s.add(AgentMessageLog(id=m["message_id"] + result["conversation_id"][:8], session_id=session_id,
                              conversation_id=m["conversation_id"], in_reply_to=m["in_reply_to"], sender=m["sender"],
                              receiver=m["receiver"], performative=m["performative"], msg_type=m["msg_type"],
                              payload=_jsonable(m["payload"]), elapsed_ms=m["elapsed_ms"],
                              created_at=datetime.fromisoformat(m["timestamp"]).astimezone()))
    consensus = result["data"].get("consensus")
    if consensus:
        s.add(Consultation(session_id=session_id, message_id=message_id, profile=profile.model_dump(),
                           risk_score=consensus["consensus_risk_score"], risk_level=consensus["risk_level"],
                           debate_rounds=consensus["debate_rounds"], result=_jsonable(result["data"])))


def _compact(result: Dict[str, Any]) -> Dict[str, Any]:
    """Dữ liệu gửi kèm tin nhắn bot cho giao diện (bản rút gọn; bản đầy đủ nằm trong consultations/agent_messages).

    Gọi bởi: _run_turn(). Gọi tới: summarize(), _graph_view(), _jsonable().
    Đi tiếp: cột chat_messages.data → giao diện dùng để vẽ thẻ kết quả, phòng hội chẩn, đồ thị, trích dẫn.
    """
    d = result["data"]
    out: Dict[str, Any] = {
        "intent": d["intent"], "plan": result["plan"], "generated_by": result["generated_by"],
        "updated_fields": d.get("updated_fields", []), "documents": d.get("documents", []),
        "transcript": [{k: m[k] for k in ("message_id", "in_reply_to", "sender", "receiver", "performative",
                                          "msg_type", "elapsed_ms")} | {"summary": summarize(m)}
                       for m in result["transcript"]],
    }
    # Lượt có hội chẩn: chọn phần cần hiển thị từ kết luận, mô hình, đồ thị và gợi ý can thiệp.
    if "consensus" in d:
        c, ml = d["consensus"], d["prediction"]["risk_model"]
        out["consensus"] = {k: c[k] for k in ("risk_level", "risk_label", "consensus_risk_score", "glycemic_status",
                                              "confirmation_required", "positive_evidence_plus",
                                              "negative_contradictions_minus", "safety_guardrails", "debate_rounds",
                                              "relative_note", "diet_risks")}
        out["consensus"]["debate"] = [{k: x[k] for k in ("round", "issue", "challenged", "challenge")}
                                      | {"statement": x["response"].get("statement")} for x in c["debate"]]
        out["ml"] = {k: ml[k] for k in ("risk_probability", "relative_risk", "top_risk_factors", "data_completeness",
                                        "model_metrics", "dataset", "disagreement")}
        out["ml"]["large_scale"] = ml.get("large_scale")
        out["ml"]["models"] = {k: {"name": v["model"], "kind": v["kind"], "risk_probability": v["risk_probability"]}
                               for k, v in ml["models"].items()}
        out["glycemia"] = d["knowledge"]["glycemia"]["findings"]
        out["graph_paths"] = d["knowledge"]["graph_rag"]["paths"][:12]
        out["graph"] = _graph_view(d["knowledge"]["graph_rag"])
        out["citations"] = d["knowledge"]["citations"]
        out["treatment"] = {
            k: d["treatment"].get(k)
            for k in (
                "recommended_action",
                "intervention_details",
                "reference_drugs_vn",
                "monitoring_plan",
                "notes",
                "overridden_by_consensus",
            )
        }
        out["profile_summary"] = d.get("profile_summary", [])
    # Lượt hỏi kiến thức: chỉ có trích dẫn và đường đi trên đồ thị.
    if "knowledge" in d and "consensus" not in d:
        out["citations"] = d["knowledge"].get("citations", [])
        if d["knowledge"].get("graph_rag", {}).get("edges"):
            out["graph_paths"] = d["knowledge"]["graph_rag"]["paths"][:12]
            out["graph"] = _graph_view(d["knowledge"]["graph_rag"])
    if "missing_required" in d:
        out["missing_required"] = d["missing_required"]
    return _jsonable(out)


def _jsonable(obj: Any) -> Any:
    """Ép mọi thứ về kiểu JSON (số numpy → float, còn lại → chuỗi) vì cột JSON của DB không nhận kiểu numpy. Gọi bởi:
    _compact(), _persist_result().
    """
    import json
    return json.loads(json.dumps(obj, ensure_ascii=False, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))


def _title(text: str, documents: List[Dict[str, Any]]) -> str:
    """Tên phiên = 60 ký tự đầu của tin nhắn đầu tiên; chỉ có file thì lấy tên file.

    Chỉ dùng khi phiên còn mang tên mặc định "Cuộc trò chuyện mới".
    Gọi bởi: _run_turn().
    """
    base = text.strip() or (f"Bệnh án: {documents[0]['filename']}" if documents else "Cuộc trò chuyện mới")
    return base[:60] + ("…" if len(base) > 60 else "")


def _ascii(name: str) -> str:
    """Tên file bỏ dấu, chỉ giữ ký tự an toàn, để dùng làm khóa lưu trữ và header HTTP. Gọi bởi: _store_uploads(),
    document_content().
    """
    import re
    import unicodedata
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9._-]+", "_", plain)[-120:] or "file"
