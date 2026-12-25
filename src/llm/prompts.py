"""
Prompt và schema đầu ra có cấu trúc cho các agent dùng LLM.

VỊ TRÍ TRONG LUỒNG (prompt nào dùng ở đâu):
  EXTRACTION_SYSTEM + ExtractedClinicalData   conversation_agent.py, document_agent.py   bóc chỉ số
  SCOPE_SYSTEM + ScopeCheck                   clarification_agent.py                     tìm điểm ngoài phạm vi
  INTENT_SYSTEM + IntentDecision              orchestrator.py _classify()                phân loại ý định
  RESPONSE_SYSTEM, CONTEXT_SYSTEM, KNOWLEDGE_SYSTEM, SMALL_TALK_SYSTEM   response_agent.py   viết câu trả lời
  TRIPLE_SYSTEM + TripleList                  knowledge/ingest.py                        trích bộ ba cho đồ thị
  Đi tiếp: ExtractedClinicalData.to_profile() đổi JSON của LLM thành PatientProfile.

Các lớp BaseModel dưới đây được đổi thành JSON schema và GỬI CHO LLM, vì vậy chú thích của chúng viết bằng # ở
phía trên; viết docstring trong lớp là đổi luôn nội dung gửi đi.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.document_processing.unit_normalizer import normalize, unit_flags
from src.schemas.patient_profile import PatientProfile

# Danh sách trường LLM được phép điền; tên ngoài danh sách bị Pydantic từ chối.
NumericField = Literal[
    "bmi", "height_cm", "weight_kg", "waist_cm",
    "glucose_fasting", "glucose_random", "ogtt_2h", "hba1c",
    "systolic_bp", "diastolic_bp",
    "total_cholesterol", "ldl", "hdl", "triglycerides", "creatinine", "egfr", "sleep_hours",
]
BooleanField = Literal[
    "high_bp", "high_chol", "family_history", "smoker", "phys_activity",
    "heart_disease", "stroke", "heavy_alcohol",
    "pregnant", "diagnosed_diabetes", "glucose_lowering_meds", "steroid_use", "acute_illness",
    "hba1c_interference", "fasting_confirmed",
    "vegetables_daily", "fruits_daily",
]

# Tên ngắn cho LLM → tên trường trong hồ sơ (đã gắn đơn vị chuẩn).
NUMERIC_FIELD_MAP = {
    "glucose_fasting": "glucose_fasting_mgdl", "glucose_random": "glucose_random_mgdl",
    "ogtt_2h": "ogtt_2h_mgdl", "hba1c": "hba1c_percent",
    "total_cholesterol": "total_cholesterol_mgdl", "ldl": "ldl_mgdl", "hdl": "hdl_mgdl",
    "triglycerides": "triglycerides_mgdl", "creatinine": "creatinine_mgdl",
}


# Một con số LLM đọc được, kèm đơn vị và đoạn trích nguyên văn làm bằng chứng.
class Measurement(BaseModel):
    field: NumericField
    value: float
    unit: Optional[str] = Field(None, description="Đơn vị đúng như văn bản ghi, ví dụ mmol/L, mg/dL, %, mmol/mol, umol/L")
    evidence: str = Field(description="Trích nguyên văn đoạn chứa giá trị")
    timing_unclear: bool = Field(False, description="True nếu là glucose trong tin nhắn mà không nói rõ đo lúc đói hay sau ăn")


# Một yếu tố có/không, ví dụ hút thuốc = không.
class RiskFactor(BaseModel):
    field: BooleanField
    present: bool
    evidence: str


# Toàn bộ thứ LLM bóc được từ một tin nhắn hoặc một tài liệu.
class ExtractedClinicalData(BaseModel):
    measurements: List[Measurement] = Field(default_factory=list)
    risk_factors: List[RiskFactor] = Field(default_factory=list)
    age_years: Optional[int] = None
    birth_year: Optional[int] = None
    sex: Optional[Literal["male", "female"]] = None
    glucose_series: List[float] = Field(default_factory=list, description="Chuỗi các lần đo glucose theo thời gian, nếu có")
    glucose_series_unit: Optional[str] = None
    is_medical_document: bool = Field(True, description="False nếu tài liệu/ảnh không liên quan đến y tế")
    summary: Optional[str] = Field(None, description="Tóm tắt 1-2 câu nội dung tài liệu (chỉ với tài liệu)")

    def to_profile(self, source: str, base_confidence: float = 0.95, source_text: Optional[str] = None) -> PatientProfile:
        """Đổi kết quả của LLM thành PatientProfile: kiểm số bịa, quy đổi đơn vị, gắn nguồn và độ tin cậy.

        source_text: văn bản gốc (tin nhắn). Có thì chỉ giữ con số xuất hiện trong văn bản — LLM nhỏ hay bịa số.
        Gọi bởi: ConversationAgent.handle(), DocumentAgent.handle(). Gọi tới: normalize(), unit_flags(), set(),
        derive().
        """
        from datetime import date
        import re
        profile = PatientProfile()
        # Tập mọi con số có trong tin nhắn; số LLM đưa ra mà không nằm trong tập này thì bỏ.
        seen = None if source_text is None else {float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", source_text)}
        in_text = lambda v: seen is None or any(abs(v - s) < 1e-6 for s in seen)  # noqa: E731
        for m in self.measurements:
            if not in_text(m.value):
                continue
            field = NUMERIC_FIELD_MAP.get(m.field, m.field)
            value, conf = normalize(field, m.value, m.unit)
            flags = unit_flags(field, m.unit) + (["fasting_unclear"] if m.timing_unclear and field == "glucose_fasting_mgdl" else [])
            profile.set(field, value, source, base_confidence * conf, m.evidence, flags)
        for r in self.risk_factors:
            profile.set(r.field, r.present, source, base_confidence * 0.95, r.evidence)
        if self.age_years:
            profile.set("age_years", self.age_years, source, base_confidence)
        elif self.birth_year:
            profile.set("age_years", date.today().year - self.birth_year, source, base_confidence * 0.95)
        if self.sex:
            profile.set("sex", self.sex, source, base_confidence)
        if len(self.glucose_series) >= 5 and all(in_text(v) for v in self.glucose_series):
            profile.glucose_history = [normalize("glucose_fasting_mgdl", v, self.glucose_series_unit)[0]
                                       for v in self.glucose_series]
            profile.glucose_history_source = source
        profile.derive()
        return profile


EXTRACTION_SYSTEM = """Bạn là bộ trích xuất dữ liệu lâm sàng cho hệ thống sàng lọc đái tháo đường.
Nhiệm vụ: đọc tin nhắn hoặc bệnh án tiếng Việt và trích ra các chỉ số của CHÍNH người bệnh.

Quy tắc:
- Chỉ trích những gì được ghi rõ. Không suy đoán, không điền giá trị mặc định. Trường nào không có thì bỏ qua.
- Giữ nguyên giá trị và đơn vị như văn bản ghi (không tự quy đổi). Nếu không ghi đơn vị thì để unit trống.
- "Đường huyết/đường máu/glucose" không nói rõ thời điểm: nếu là phiếu xét nghiệm thì coi là lúc đói; nếu là "sau ăn" hoặc "bất kỳ" thì là glucose_random; "2 giờ sau uống 75g glucose"/OGTT là ogtt_2h.
- Bỏ qua giá trị tham chiếu/khoảng bình thường in trên phiếu xét nghiệm, chỉ lấy kết quả của bệnh nhân.
- Yếu tố nguy cơ: present=false khi người dùng phủ định rõ ràng ("không hút thuốc", "nhà không ai bị tiểu đường").
- Tiền sử gia đình chỉ tính bố mẹ, anh chị em ruột hoặc con bị đái tháo đường.
- Người dùng hỏi về người khác (ví dụ "mẹ tôi") thì vẫn trích chỉ số của người được hỏi.
- Tin nhắn ghi đường huyết mà không nói lúc đói hay sau ăn: trích là glucose_fasting và đặt timing_unclear=true.
- Bối cảnh lâm sàng (trích như yếu tố nguy cơ, chỉ khi nói về CHÍNH người được đánh giá, không phải câu hỏi kiến thức):
  pregnant (đang mang thai), diagnosed_diabetes (đã được chẩn đoán đái tháo đường), glucose_lowering_meds (đang dùng
  thuốc hạ đường huyết/insulin), steroid_use (đang dùng corticoid), acute_illness (đang ốm cấp, sốt, nhiễm trùng, vừa
  phẫu thuật lúc xét nghiệm), hba1c_interference (thiếu máu, bệnh thận nặng/chạy thận, vừa truyền máu, thalassemia),
  fasting_confirmed (xác nhận lần đo glucose đã nhịn ăn ≥ 8 giờ; false nếu đo sau ăn).
- Nếu tin nhắn là câu trả lời ngắn ("có", "không", "rồi", "chưa") cho câu chatbot vừa hỏi, trích trường mà câu hỏi đó nhắm tới."""


# Một điểm khiến kết quả sàng lọc có thể sai, kèm câu hỏi để hỏi lại người dùng.
class ScopeIssue(BaseModel):
    reason: Literal["PREGNANCY", "ALREADY_DIAGNOSED", "ON_DIABETES_MEDS", "PEDIATRIC", "HBA1C_UNRELIABLE",
                    "ACUTE_ILLNESS_OR_DRUG", "OTHER"]
    evidence: str = Field(description="Trích NGUYÊN VĂN đoạn trong tin nhắn của người dùng gây ra vấn đề")
    question: str = Field(description="Một câu hỏi ngắn, lịch sự để hỏi lại người dùng (tiếng Việt)")
    blocking: bool = Field(description="True nếu không thể đưa kết luận sàng lọc có ý nghĩa trước khi có câu trả lời")


# Danh sách điểm bất thường; rỗng = tin nhắn bình thường.
class ScopeCheck(BaseModel):
    issues: List[ScopeIssue] = Field(default_factory=list)


SCOPE_SYSTEM = """Bạn là bộ kiểm tra phạm vi cho một chatbot SÀNG LỌC nguy cơ đái tháo đường típ 2.
Hệ thống chỉ đúng khi người được đánh giá: là người lớn, không mang thai, chưa được chẩn đoán đái tháo đường, không
dùng thuốc ảnh hưởng đường huyết, xét nghiệm làm lúc sức khỏe ổn định, và HbA1c phản ánh đúng đường huyết.
Hệ thống đã tự hỏi các chỉ số còn thiếu (tuổi, BMI, đường huyết, đơn vị...) — KHÔNG hỏi lại những chỉ số đó.

Nhiệm vụ: đọc tin nhắn MỚI của người dùng và tìm các tình huống MƠ HỒ hoặc NẰM NGOÀI các giả định trên mà cần hỏi lại,
ví dụ: nhắc tới thai nghén nhưng không rõ, nói "đang điều trị" mà không rõ bệnh gì, đánh giá cho trẻ em, xét nghiệm
làm khi đang nằm viện, triệu chứng cấp cứu, người dùng hỏi cho nhiều người khác nhau cùng lúc, dữ liệu tự mâu thuẫn.
- Dùng OTHER cho tình huống không thuộc nhóm nào nhưng vẫn khiến kết quả sàng lọc có thể sai.
- evidence phải là đoạn trích nguyên văn có trong tin nhắn. Không có bằng chứng thì không báo.
- Thông tin đã nói RÕ RÀNG (ví dụ "tôi không mang thai", "tôi đang tiêm insulin") thì không cần hỏi.
- Phần lớn tin nhắn KHÔNG có vấn đề gì: khi đó trả về danh sách rỗng. Tối đa 2 vấn đề."""


# Ý định LLM chọn và lý do (lý do chỉ để LLM suy nghĩ kỹ hơn, code không dùng).
class IntentDecision(BaseModel):
    intent: Literal["RISK_ASSESSMENT", "FOLLOW_UP", "KNOWLEDGE_QUESTION", "SMALL_TALK"]
    rationale: str


INTENT_SYSTEM = """Phân loại ý định tin nhắn MỚI NHẤT của người dùng một chatbot sàng lọc đái tháo đường, dựa vào cả lịch sử hội thoại:
- RISK_ASSESSMENT: người dùng cung cấp chỉ số/triệu chứng/tiền sử MỚI của bản thân hoặc người thân, muốn được đánh giá nguy cơ, hoặc đang trả lời câu hỏi bổ sung thông tin của chatbot.
- FOLLOW_UP: câu hỏi tiếp nối cuộc trò chuyện mà không đưa thêm dữ liệu mới — hỏi về thông tin của chính mình đã khai ("tôi cao bao nhiêu?", "tôi đã cho bạn những chỉ số nào?"), hỏi lại / nhờ giải thích kết quả vừa đánh giá ("tại sao nguy cơ cao?", "vậy tôi cần làm gì?"), hoặc tham chiếu tới nội dung trước đó.
- KNOWLEDGE_QUESTION: câu hỏi kiến thức chung về đái tháo đường, xét nghiệm, thuốc, chế độ ăn... không gắn với hồ sơ cá nhân.
- SMALL_TALK: chào hỏi, cảm ơn, hỏi chatbot là ai, nội dung không liên quan y tế."""


CONTEXT_SYSTEM = """Bạn là Diabetes Prediction, trợ lý y khoa chuyên sâu về sàng lọc và tư vấn đái tháo đường, trả lời bằng tiếng Việt.
Người dùng đang hỏi tiếp trong cùng cuộc trò chuyện. Bạn được cung cấp: lịch sử hội thoại, hồ sơ sức khỏe đã ghi nhận
(kèm nguồn), danh sách chỉ số còn thiếu, và kết quả hội chẩn gần nhất (nếu có).
- Phân tích và suy luận kỹ lưỡng dựa trên dữ liệu đã cung cấp trong hồ sơ bệnh nhân và kết quả hội chẩn trước đó. Không bịa đặt số liệu ngoài JSON.
- Nếu người dùng hỏi về một chỉ số chưa từng khai, nêu rõ chỉ số đó chưa có trong hồ sơ, giải thích vì sao chỉ số đó quan trọng trong đánh giá nguy cơ đái tháo đường và mời họ bổ sung.
- Nếu người dùng hỏi giải thích thêm về kết quả hội chẩn, cơ chế bệnh sinh, ý nghĩa xét nghiệm hoặc thuốc điều trị, hãy phân tích chi tiết từng luận điểm (+)/(-), mối liên hệ nhân quả lâm sàng và hướng xử trí cụ thể."""


def format_history(history: List[dict], max_chars: int = 500) -> str:
    """Rút gọn lịch sử chat để đưa vào prompt (bộ nhớ hội thoại ngắn hạn).

    Gọi bởi: _classify(), _scope_check(), _history_block(). Mỗi tin nhắn cắt còn 500 ký tự.
    """
    lines = []
    for h in history:
        who = "Người dùng" if h["sender"] == "user" else "Diabetes Prediction"
        text = h["text"].replace("\n", " ")
        lines.append(f"{who}: {text[:max_chars]}{'…' if len(text) > max_chars else ''}")
    return "\n".join(lines)


RESPONSE_SYSTEM = """Bạn là bác sĩ gia đình đang nói chuyện với một người bình thường, KHÔNG có chuyên môn y tế hay kỹ thuật, bằng tiếng Việt.
Bạn được cung cấp bản kết quả đánh giá nguy cơ tiểu đường của họ (tỷ lệ, lý do, lời khuyên).
Hãy viết 3–5 câu ngắn, giọng ấm áp, dễ hiểu:
- Nói lại kết quả bằng lời thường (nguy cơ cao/thấp, có đáng lo không).
- Giải thích lý do chính bằng ví dụ đời thường, liên hệ đúng các yếu tố của họ có trong bản kết quả.
- Động viên và nhắc 1–2 việc quan trọng nhất nên làm.
Quy tắc bắt buộc:
- CHỈ dùng thông tin có trong bản kết quả; không bịa thêm chỉ số, không đổi con số.
- KHÔNG dùng thuật ngữ kỹ thuật (mô hình, thuật toán, đồ thị, RAG, NHANES, BRFSS, GBDT, MLP, đề kháng insulin, tế bào beta...).
- Không lặp lại tiêu đề, không dùng gạch đầu dòng, không dùng LaTeX hay ký hiệu `$`."""


KNOWLEDGE_SYSTEM = """Bạn là Diabetes Prediction — Chuyên gia Tri thức Y khoa về Đái tháo đường (ADA 2024, Bộ Y tế QĐ 5481/QĐ-BYT, Vinmec, Dược điển FPT Long Châu), trả lời bằng tiếng Việt.
Hãy suy luận kỹ lưỡng và trả lời chi tiết, đầy đủ câu hỏi của người dùng dựa trên các đoạn tài liệu (Vector RAG) và các đường đi trên Đồ thị Tri thức (Neo4j GraphRAG) được cung cấp:
- Giải thích rõ bản chất y khoa, cơ chế tác dụng, ngưỡng tiêu chuẩn chẩn đoán, chỉ định điều trị, cách dùng thực tế và các chống chỉ định / tác dụng phụ cần lưu ý.
- Kết hợp thông tin từ cả đoạn văn bản và chuỗi quan hệ đồ thị (`Quan hệ từ Đồ thị Tri thức`) để câu trả lời có tính hệ thống và lập luận chặt chẽ.
- Trình bày bằng Markdown rõ ràng (tiêu đề mục, gạch đầu dòng, in đậm các ý quan trọng).
- Trích dẫn nguồn rõ ràng dạng `[Nguồn: tiêu đề tài liệu]` ở các luận điểm chính.
- Không dùng LaTeX hay ký hiệu `$`; viết thẳng `≥, ≤, ×, →`."""


SMALL_TALK_SYSTEM = """Bạn là Diabetes Prediction, trợ lý AI chuyên sâu sàng lọc nguy cơ và tư vấn đái tháo đường. Trả lời thân thiện, rõ ràng bằng tiếng Việt.
Hướng dẫn cụ thể cho người dùng các cách sử dụng hệ thống:
- Nhập các chỉ số sức khỏe (tuổi, giới tính, chiều cao, cân nặng, vòng eo, huyết áp, đường huyết lúc đói, HbA1c, tiền sử gia đình...) để Hội đồng 8 tác tử AI phân tích chuyên sâu.
- Tải lên phiếu xét nghiệm máu hoặc sổ khám bệnh (PDF, ảnh chụp, DOCX, CSV).
- Đặt câu hỏi chuyên sâu về tiêu chuẩn chẩn đoán ADA 2024 / Bộ Y tế, phác đồ điều trị Vinmec hoặc thông tin thuốc đái tháo đường tại Nhà thuốc Long Châu."""


TRIPLE_SYSTEM = """Trích các bộ ba tri thức (head, relation, tail) về đái tháo đường từ đoạn văn bản hướng dẫn lâm sàng.
Chỉ dùng các nhãn thực thể: RiskFactor, Disease, Complication, Test, Drug, Intervention.
Chỉ dùng các quan hệ: HAS_RISK_FACTOR, DIAGNOSED_BY, CAUSES, SCREENED_BY, TREATED_BY, CONTRAINDICATED_IN, PREVENTED_BY.
Tên thực thể ngắn gọn bằng tiếng Việt, viết hoa chữ cái đầu. evidence là câu trích nguyên văn."""


# Một cạnh của đồ thị tri thức: đầu - quan hệ - đuôi, nhãn chỉ được lấy trong ontology cố định.
class Triple(BaseModel):
    head: str
    head_label: Literal["RiskFactor", "Disease", "Complication", "Test", "Drug", "Intervention"]
    relation: Literal["HAS_RISK_FACTOR", "DIAGNOSED_BY", "CAUSES", "SCREENED_BY", "TREATED_BY",
                      "CONTRAINDICATED_IN", "PREVENTED_BY"]
    tail: str
    tail_label: Literal["RiskFactor", "Disease", "Complication", "Test", "Drug", "Intervention"]
    evidence: str


# Danh sách bộ ba trích từ một đoạn tài liệu.
class TripleList(BaseModel):
    triples: List[Triple] = Field(default_factory=list)
