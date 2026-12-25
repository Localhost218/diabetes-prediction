"""
Tác tử Đọc Bệnh án (Document / Medical Record Intake Agent)
Đọc file người dùng tải lên từ SeaweedFS (S3): PDF, PDF scan, ảnh chụp phiếu xét nghiệm, DOCX, CSV chuỗi glucose
→ trích chỉ số (kết hợp LLM + luật regex bù khuyết) → chuẩn hóa đơn vị → PatientProfile có nguồn "file:<tên file>".

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Nhận: PARSE_DOCUMENT từ Orchestrator (một thông điệp cho mỗi file; file đã được routes_chat lưu lên S3)
  Trả:  INFORM kèm profile_delta (chỉ số bóc từ file) + loại tài liệu, tóm tắt; file lỗi/không liên quan → FAILURE
  Tác tử loại: phản xạ có mô hình (model-based reflex).
  Đi tiếp: src/storage/object_storage.py get() → src/document_processing/loaders.py load() → lab_extractor.py
           extract_profile() và src/llm; kết quả về Orchestrator để gộp vào hồ sơ.
  Ảnh: LLMClient hiện không gửi ảnh đi, nên ảnh và PDF scan chỉ đọc được khi máy có cài Tesseract OCR.
"""

import asyncio

from src.communication.message_bus import AgentMessage, BaseAgent
from src.document_processing import loaders
from src.document_processing.lab_extractor import extract_profile
from src.llm.client import Blob, llm
from src.llm.prompts import EXTRACTION_SYSTEM, ExtractedClinicalData
from src.storage.object_storage import get_storage

DOC_INSTRUCTION = (
    "Đây là tài liệu y tế người dùng tải lên ({filename}). Trích các chỉ số xét nghiệm và yếu tố nguy cơ "
    "của bệnh nhân, tóm tắt ngắn nội dung tài liệu. Nếu tài liệu không phải tài liệu y tế, đặt is_medical_document=false."
)


class DocumentAgent(BaseAgent):
    """Tác tử đọc file: bệnh án, phiếu xét nghiệm, CSV số đo → chỉ số có cấu trúc."""
    name = "DocumentAgent"
    handles = {"PARSE_DOCUMENT"}

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Đọc một file từ kho rồi bóc chỉ số, qua ba bước ghi trong thân hàm.

        Nhận: {document_id, filename, mime_type, bucket, object_key}.
        Trả: DOCUMENT_PARSED {profile_delta, kind, method, summary...} hoặc FAILURE nếu không đọc nổi.
        Gọi bởi: MessageBus.send(). Gọi tới: loaders.load(), loaders.ocr_images(), _llm_parts(), llm.parse(),
        extract_profile().
        """
        # ĐIỂM VÀO: MessageBus gọi với PARSE_DOCUMENT (mỗi file một thông điệp)
        p = msg.payload
        filename, mime = p["filename"], p["mime_type"]
        source = f"file:{filename}"
        # B1. Lấy file về và đổi thành chữ (hoặc ảnh). Chạy trong thread để không chặn các tác tử khác.
        data = await asyncio.to_thread(get_storage().get, p["bucket"], p["object_key"])
        doc = await asyncio.to_thread(loaders.load, data, filename, mime)

        text = doc.text or ""
        ocr_used = False
        if doc.images and not text.strip() and loaders.tesseract_available():
            text = await asyncio.to_thread(loaders.ocr_images, doc.images)
            ocr_used = True

        # B2. LLM bóc chỉ số từ phần chữ.
        profile, method, summary, is_medical = None, None, None, True
        llm_parts = self._llm_parts(doc, text, filename)
        if llm_parts is not None:
            extracted = await llm.parse(EXTRACTION_SYSTEM, llm_parts, ExtractedClinicalData)
            if extracted is not None:
                profile, method = extracted.to_profile(source), "llm"
                summary, is_medical = extracted.summary, extracted.is_medical_document

        # B3. Regex bóc lần nữa: thay thế nếu LLM không chạy, bù trường còn thiếu nếu LLM có chạy.
        rules_profile = extract_profile(text, source) if text.strip() else None
        if profile is None:
            if rules_profile is None:
                return self.reply(msg, "DOCUMENT_UNREADABLE", {
                    "error": "Ảnh/PDF scan cần LLM vision hoặc cài đặt Tesseract OCR để đọc.",
                    "kind": doc.kind,
                }, performative="FAILURE")
            profile = rules_profile
            method = "ocr+rules" if ocr_used else "rules"
        elif rules_profile is not None:
            filled = [n for n in rules_profile.fields if n not in profile.fields]
            for name in filled:
                profile.fields[name] = rules_profile.fields[name]
            if filled:
                method = "llm+rules"
                profile.derive()

        # File CSV chuỗi đo → glucose_history, về sau PredictionAgent dùng để tính chỉ số CGM và chạy LSTM.
        if doc.glucose_series and not profile.glucose_history:
            profile.glucose_history, profile.glucose_history_source = doc.glucose_series, source

        return self.reply(msg, "DOCUMENT_PARSED", {
            "document_id": p["document_id"],
            "filename": filename,
            "kind": doc.kind,
            "pages": doc.pages,
            "method": method,
            "is_medical_document": is_medical,
            "summary": summary,
            "notes": doc.notes,
            "fields": sorted(profile.fields),
            "profile_delta": profile.model_dump(),
        })

    @staticmethod
    def _llm_parts(doc: loaders.LoadedDocument, extracted_text: str, filename: str):
        """Chuẩn bị nội dung gửi LLM: có chữ thì gửi chữ (cắt 30.000 ký tự), chỉ có ảnh thì gửi trang đầu.

        Trả None nếu LLM tắt hoặc file không có gì để gửi. Gọi bởi: handle().
        """
        if not llm.enabled:
            return None
        instruction = DOC_INSTRUCTION.format(filename=filename)
        if extracted_text.strip():
            return [f"{instruction}\n\n--- Nội dung tài liệu ---\n{extracted_text[:30000]}"]
        if doc.kind in ("image", "pdf_scanned") and doc.images:
            return [Blob(doc.images[0], doc.image_mime or "image/png"), instruction]
        return None
