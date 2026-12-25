"""
PatientProfile — "Blackboard" dùng chung giữa các tác tử.

Mỗi trường lưu kèm nguồn (text / file:<tên> / derived) và độ tin cậy, để ConsensusCriticAgent
phân biệt được giá trị người dùng cung cấp với giá trị suy luận hoặc bị thiếu.
Hệ thống KHÔNG tự điền giá trị mặc định cho các trường lâm sàng.

VỊ TRÍ TRONG LUỒNG:
  Điền bởi: lab_extractor.py (regex), prompts.py to_profile() (LLM), apply_form() (form), consultation() (API).
  Gộp ở: run_turn() trong orchestrator.py, bằng merge().
  Đọc bởi: mọi tác tử; mô hình đọc qua profile_to_row() trong src/models/datasets.py.
  Lưu ở: cột chat_sessions.profile; lượt sau _run_turn() đọc lại, nhờ vậy hồ sơ tích lũy dần.
  Ghi một giá trị luôn đi qua set(): sai kiểu hoặc ngoài miền hợp lệ thì bị loại ngay tại đó.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class FieldSpec:
    """Mô tả một trường: tên tiếng Việt, kiểu, miền hợp lệ, đơn vị, câu dùng để hỏi người bệnh."""
    label_vi: str
    kind: str  # number | int | bool | sex
    valid_range: Optional[Tuple[float, float]] = None
    unit: str = ""
    question_vi: str = ""


# Danh mục mọi trường của hồ sơ. Thêm một chỉ số mới = thêm một dòng ở đây.
FIELD_SPECS: Dict[str, FieldSpec] = {
    "age_years": FieldSpec("Tuổi", "int", (1, 120), "tuổi", "Bạn bao nhiêu tuổi?"),
    "sex": FieldSpec("Giới tính", "sex", None, "", "Giới tính của bạn là nam hay nữ?"),
    "height_cm": FieldSpec("Chiều cao", "number", (80, 230), "cm"),
    "weight_kg": FieldSpec("Cân nặng", "number", (20, 300), "kg"),
    "bmi": FieldSpec("BMI", "number", (10, 70), "kg/m²", "Chiều cao và cân nặng của bạn (hoặc chỉ số BMI)?"),
    "waist_cm": FieldSpec("Vòng eo", "number", (40, 200), "cm", "Vòng eo của bạn khoảng bao nhiêu cm?"),
    "glucose_fasting_mgdl": FieldSpec("Đường huyết lúc đói", "number", (30, 700), "mg/dL",
                                      "Đường huyết lúc đói gần nhất của bạn (ghi rõ mmol/L hay mg/dL)?"),
    "glucose_random_mgdl": FieldSpec("Đường huyết bất kỳ", "number", (30, 900), "mg/dL"),
    "ogtt_2h_mgdl": FieldSpec("Glucose 2 giờ sau nghiệm pháp (OGTT)", "number", (30, 900), "mg/dL"),
    "hba1c_percent": FieldSpec("HbA1c", "number", (3, 20), "%", "Chỉ số HbA1c gần nhất của bạn?"),
    "systolic_bp": FieldSpec("Huyết áp tâm thu", "number", (60, 260), "mmHg"),
    "diastolic_bp": FieldSpec("Huyết áp tâm trương", "number", (30, 160), "mmHg"),
    "total_cholesterol_mgdl": FieldSpec("Cholesterol toàn phần", "number", (50, 600), "mg/dL"),
    "ldl_mgdl": FieldSpec("LDL-C", "number", (10, 400), "mg/dL"),
    "hdl_mgdl": FieldSpec("HDL-C", "number", (5, 150), "mg/dL"),
    "triglycerides_mgdl": FieldSpec("Triglycerid", "number", (20, 3000), "mg/dL"),
    "creatinine_mgdl": FieldSpec("Creatinin máu", "number", (0.1, 20), "mg/dL"),
    "egfr": FieldSpec("eGFR", "number", (1, 200), "mL/phút/1.73m²"),
    "high_bp": FieldSpec("Tăng huyết áp", "bool", None, "", "Bạn có bị tăng huyết áp không?"),
    "high_chol": FieldSpec("Rối loạn mỡ máu", "bool", None, "", "Bạn có bị mỡ máu cao không?"),
    "family_history": FieldSpec("Tiền sử gia đình mắc ĐTĐ", "bool", None, "",
                                "Bố mẹ hoặc anh chị em ruột có ai bị tiểu đường không?"),
    "smoker": FieldSpec("Hút thuốc", "bool"),
    "phys_activity": FieldSpec("Vận động thể lực thường xuyên", "bool"),
    "heart_disease": FieldSpec("Bệnh tim mạch", "bool"),
    "stroke": FieldSpec("Tiền sử đột quỵ", "bool"),
    "heavy_alcohol": FieldSpec("Uống nhiều rượu bia", "bool"),
    "gen_hlth": FieldSpec("Tự đánh giá sức khỏe (1 rất tốt – 5 kém)", "int", (1, 5)),
    # Lối sống có trong dữ liệu huấn luyện: rau/trái cây (BRFSS), giờ ngủ (NHANES)
    "vegetables_daily": FieldSpec("Ăn rau xanh mỗi ngày", "bool", None, "",
                                  "Hầu hết các bữa trong ngày bạn có ăn rau xanh không?"),
    "fruits_daily": FieldSpec("Ăn trái cây mỗi ngày", "bool", None, "",
                              "Bạn có ăn trái cây hầu hết các ngày không?"),
    "sleep_hours": FieldSpec("Giờ ngủ mỗi đêm", "number", (2, 14), "giờ",
                             "Bình thường mỗi đêm bạn ngủ khoảng mấy tiếng?"),
    # Bối cảnh lâm sàng: không phải đặc trưng của mô hình, nhưng quyết định kết quả sàng lọc có áp dụng được không
    "pregnant": FieldSpec("Đang mang thai", "bool", None, "",
                          "Hiện bạn (hoặc người được đánh giá) có đang mang thai không?"),
    "diagnosed_diabetes": FieldSpec("Đã được chẩn đoán đái tháo đường", "bool", None, "",
                                    "Bạn đã từng được bác sĩ chẩn đoán đái tháo đường chưa?"),
    "glucose_lowering_meds": FieldSpec("Đang dùng thuốc hạ đường huyết / insulin", "bool", None, "",
                                       "Bạn có đang dùng thuốc hạ đường huyết hoặc tiêm insulin không?"),
    "steroid_use": FieldSpec("Đang dùng corticoid", "bool", None, "",
                             "Bạn có đang dùng thuốc corticoid (prednisolon, dexamethason...) không?"),
    "acute_illness": FieldSpec("Đang ốm cấp / nhiễm trùng / sau phẫu thuật", "bool", None, "",
                               "Lúc làm xét nghiệm, bạn có đang ốm, sốt, nhiễm trùng hoặc vừa phẫu thuật không?"),
    "hba1c_interference": FieldSpec("Thiếu máu / bệnh thận nặng / vừa truyền máu", "bool", None, "",
                                    "Bạn có bị thiếu máu, bệnh thận nặng hoặc vừa truyền máu trong 3 tháng gần đây không?"),
    "fasting_confirmed": FieldSpec("Glucose đo lúc đói (nhịn ăn ≥ 8 giờ)", "bool", None, "",
                                   "Lần đo đường huyết đó bạn đã nhịn ăn ít nhất 8 giờ chưa?"),
}

DIET_FIELDS = ["vegetables_daily", "fruits_daily"]  # trả lời "Có" là tốt
LIFESTYLE_FIELDS = DIET_FIELDS + ["sleep_hours"]

CONTEXT_FIELDS = ["pregnant", "diagnosed_diabetes", "glucose_lowering_meds", "steroid_use", "acute_illness",
                  "hba1c_interference", "fasting_confirmed"]

# Tối thiểu để chạy dự đoán: tuổi và BMI. Thiếu xét nghiệm đường huyết vẫn dự đoán, nhưng chỉ là ước tính tương đối
REQUIRED_FIELDS = ["age_years", "bmi"]
GLYCEMIC_FIELDS = ["glucose_fasting_mgdl", "hba1c_percent", "ogtt_2h_mgdl", "glucose_random_mgdl"]
# Hỏi thêm (không chặn dự đoán) để mô hình chính xác hơn
RECOMMENDED_FIELDS = ["sex", "high_bp", "family_history", "waist_cm"]


# Một giá trị kèm lý lịch: từ đâu, tin tới mức nào, trích từ câu nào, có điểm gì cần nghi ngờ (flags).
class FieldValue(BaseModel):
    value: Any
    source: str  # "text" | "file:<tên file>" | "derived" | "form"
    confidence: float = 1.0
    evidence: Optional[str] = None
    flags: List[str] = Field(default_factory=list)  # fasting_unclear | unit_inferred
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


# Hai nguồn cho hai giá trị khác nhau của cùng một trường; giữ cả hai để hỏi lại người dùng.
class Conflict(BaseModel):
    field: str
    existing: FieldValue
    incoming: FieldValue


# Hồ sơ của một người trong suốt phiên chat.
class PatientProfile(BaseModel):
    fields: Dict[str, FieldValue] = Field(default_factory=dict)
    glucose_history: Optional[List[float]] = None  # chuỗi glucose (mg/dL) cho RNN
    glucose_history_source: Optional[str] = None
    fundus_features: Optional[Dict[str, Any]] = None  # {"image_b64": ...} ảnh đáy mắt cho CNN
    conflicts: List[Conflict] = Field(default_factory=list)
    asked_questions: List[str] = Field(default_factory=list)  # mã câu hỏi làm rõ đã hỏi trong phiên (không hỏi lại)
    pending_questions: List[str] = Field(default_factory=list)  # câu hỏi của lượt bot vừa rồi, chờ người dùng trả lời

    # ---------- truy cập ----------
    def get(self, name: str, default: Any = None) -> Any:
        """Lấy giá trị của một trường (bỏ phần lý lịch); chưa có thì trả default."""
        fv = self.fields.get(name)
        return fv.value if fv is not None else default

    def has(self, name: str) -> bool:
        """Trường này đã có giá trị chưa."""
        return name in self.fields

    def set(self, name: str, value: Any, source: str, confidence: float = 1.0, evidence: Optional[str] = None,
            flags: Optional[List[str]] = None) -> bool:
        """Ghi một trường sau khi kiểm tra miền giá trị. Trả về False nếu giá trị bị loại.

        Khác với giá trị cũ từ nguồn khác thì ghi thêm Conflict, và giá trị MỚI được dùng.
        Gọi bởi: mọi nơi điền hồ sơ. Gọi tới: _coerce(), _close().
        """
        spec = FIELD_SPECS.get(name)
        if spec is None or value is None:
            return False
        value = _coerce(spec, value)
        if value is None:
            return False
        if spec.valid_range and not (spec.valid_range[0] <= float(value) <= spec.valid_range[1]):
            return False

        incoming = FieldValue(value=value, source=source, confidence=confidence, evidence=evidence, flags=flags or [])
        existing = self.fields.get(name)
        if existing is not None and existing.source != source and existing.source != "derived" \
                and not _close(existing.value, value):
            self.conflicts = [c for c in self.conflicts if c.field != name]
            self.conflicts.append(Conflict(field=name, existing=existing, incoming=incoming))
        self.fields[name] = incoming
        return True

    def apply_form(self, values: Dict[str, Any]) -> List[str]:
        """Ghi các trường nhập từ form (bỏ qua ô trống); trả về tên các trường bị loại vì sai miền giá trị. Gọi bởi:
        save_profile() trong routes_session.py.
        """
        rejected = [name for name, v in values.items() if v not in (None, "") and not self.set(name, v, "form")]
        self.derive()
        return rejected

    def merge(self, other: "PatientProfile") -> List[str]:
        """Gộp dữ liệu mới vào hồ sơ; trả về danh sách trường đã cập nhật.

        Gọi bởi: run_turn(). Danh sách trả về khác rỗng = lượt này có dữ liệu mới → hội đồng chạy lại.
        """
        updated = []
        for name, fv in other.fields.items():
            if self.set(name, fv.value, fv.source, fv.confidence, fv.evidence, fv.flags):
                updated.append(name)
        if other.glucose_history:
            self.glucose_history = other.glucose_history
            self.glucose_history_source = other.glucose_history_source
            updated.append("glucose_history")
        if other.fundus_features:
            self.fundus_features = other.fundus_features
            updated.append("fundus_features")
        self.derive()
        return updated

    def derive(self) -> None:
        """Suy ra các trường phụ thuộc (BMI từ chiều cao/cân nặng, tăng huyết áp từ số đo...).

        Nguồn ghi là "derived", nên khi người dùng khai trực tiếp thì giá trị khai thắng mà không báo mâu thuẫn.
        Gọi bởi: merge(), apply_form(), to_profile(), extract_profile(), apply_yes_no() và các tác tử bóc dữ liệu.
        """
        h, w = self.get("height_cm"), self.get("weight_kg")
        if h and w and (not self.has("bmi") or self.fields["bmi"].source == "derived"):
            self.set("bmi", round(w / (h / 100) ** 2, 1), "derived", 0.95, f"{w} kg / ({h} cm)²")

        sbp, dbp = self.get("systolic_bp"), self.get("diastolic_bp")
        if (sbp or dbp) and not self.has("high_bp"):
            hypertensive = (sbp or 0) >= 140 or (dbp or 0) >= 90
            self.set("high_bp", hypertensive, "derived", 0.8, f"Huyết áp đo được {sbp}/{dbp} mmHg")

        if not self.has("high_chol"):
            tc, ldl, tg = self.get("total_cholesterol_mgdl"), self.get("ldl_mgdl"), self.get("triglycerides_mgdl")
            if tc or ldl or tg:
                dyslipidemia = (tc or 0) >= 240 or (ldl or 0) >= 160 or (tg or 0) >= 200
                self.set("high_chol", dyslipidemia, "derived", 0.8, "Suy ra từ bộ mỡ máu")

        # Người dùng xác nhận lần đo glucose có/không nhịn ăn (chỉ áp dụng cho lần đo trước câu xác nhận)
        glucose, confirm = self.fields.get("glucose_fasting_mgdl"), self.fields.get("fasting_confirmed")
        if glucose and confirm and "fasting_unclear" in glucose.flags and confirm.updated_at >= glucose.updated_at:
            if confirm.value:
                glucose.flags = [f for f in glucose.flags if f != "fasting_unclear"]
            else:
                del self.fields["glucose_fasting_mgdl"]
                self.set("glucose_random_mgdl", glucose.value, glucose.source, glucose.confidence, glucose.evidence,
                         [f for f in glucose.flags if f != "fasting_unclear"])

    # ---------- đánh giá đủ dữ liệu ----------
    def has_glycemic(self) -> bool:
        """Đã có ít nhất một xét nghiệm đường huyết hoặc chuỗi đo chưa. Gọi bởi: missing_recommended(),
        rule_questions().
        """
        return any(self.has(f) for f in GLYCEMIC_FIELDS) or bool(self.glucose_history)

    def missing_required(self) -> List[str]:
        """Các trường bắt buộc còn thiếu (tuổi, BMI). Rỗng thì chạy dự đoán được. Gọi bởi: is_ready(), run_turn(),
        consultation().
        """
        return [f for f in REQUIRED_FIELDS if not self.has(f)]

    def missing_recommended(self) -> List[str]:
        """Các trường nên hỏi thêm cho kết quả sát hơn; thiếu vẫn dự đoán được. Gọi bởi: run_turn()."""
        labs = [] if self.has_glycemic() else ["glucose_fasting_mgdl"]
        return labs + [f for f in RECOMMENDED_FIELDS if not self.has(f)]

    def is_ready(self) -> bool:
        """Đủ dữ liệu tối thiểu để chạy mô hình chưa. run_turn() dùng để quyết định hỏi tiếp hay dự đoán. Gọi bởi:
        run_turn(), _decide_intent(), consultation().
        """
        return not self.missing_required()

    def summary_vi(self) -> List[str]:
        """Hồ sơ dạng danh sách dòng chữ "Tên: giá trị (nguồn)", dùng để hiển thị và đưa vào prompt. Gọi bởi:
        run_turn(), _classify(), _run_turn(), save_profile(), session_dict().
        """
        lines = [f"{FIELD_SPECS[name].label_vi}: {format_value(name, fv.value)} ({_source_vi(fv.source)})"
                 for name, fv in self.fields.items()]
        if self.glucose_history:
            lines.append(f"Chuỗi đường huyết: {len(self.glucose_history)} lần đo ({_source_vi(self.glucose_history_source or '')})")
        return lines


def format_value(name: str, value: Any) -> str:
    """Giá trị → chữ cho người đọc: True → "Có", 1 → "Nam", 6.5 → "6.5 %". Gọi bởi: summary_vi(), rule_questions(),
    _conclude().
    """
    spec = FIELD_SPECS[name]
    if spec.kind == "bool":
        return "Có" if value else "Không"
    if spec.kind == "sex":
        return "Nam" if value == 1 else "Nữ"
    return f"{value:g} {spec.unit}".strip() if isinstance(value, (int, float)) else str(value)


def source_vi(source: str) -> str:
    """Bản công khai của _source_vi(), cho hội đồng và scope.py dùng. Gọi bởi: rule_questions(), _conclude()."""
    return _source_vi(source)


def _coerce(spec: FieldSpec, value: Any) -> Any:
    """Ép giá trị về đúng kiểu của trường ("nam" → 1, "có" → True, "62" → 62). Không ép được → None. Gọi bởi: set()."""
    try:
        if spec.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "có", "co")
            return bool(value)
        if spec.kind == "sex":
            if isinstance(value, str):
                v = value.strip().lower()
                if v in ("male", "nam", "m", "1"):
                    return 1
                if v in ("female", "nữ", "nu", "f", "0"):
                    return 0
                return None
            return 1 if int(value) == 1 else 0
        if spec.kind == "int":
            return int(round(float(value)))
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


def _close(a: Any, b: Any) -> bool:
    """Hai giá trị coi là như nhau khi lệch không quá 2% (hoặc 0,05): khỏi báo mâu thuẫn chỉ vì làm tròn. Gọi bởi:
    set().
    """
    try:
        return abs(float(a) - float(b)) <= max(0.02 * abs(float(a)), 0.05)
    except (TypeError, ValueError):
        return a == b


def _source_vi(source: str) -> str:
    """Mã nguồn → chữ: "file:a.pdf" → "từ file a.pdf", "text" → "bạn cung cấp". Gọi bởi: source_vi(), summary_vi()."""
    if source.startswith("file:"):
        return f"từ file {source[5:]}"
    return {"text": "bạn cung cấp", "derived": "tính toán", "form": "nhập form"}.get(source, source)
