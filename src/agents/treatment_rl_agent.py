"""
Tác tử Gợi ý Can thiệp Học Tăng Cường (Treatment RL Agent)
Q-Learning (Off-Policy TD Control) chọn bước can thiệp kết hợp hướng dẫn ADA 2024, Bộ Y tế,
phác đồ cá thể hóa Vinmec và dữ liệu thuốc thực tế từ Nhà thuốc Long Châu.
Kết quả được ràng buộc bởi kết luận hội đồng và tri thức chống chỉ định từ Knowledge Graph.

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Nhận: RECOMMEND_TREATMENT từ Orchestrator {profile, consensus, knowledge}
  Trả:  TREATMENT_SUGGESTION {recommended_action, intervention_details, reference_drugs_vn, monitoring_plan, notes}
  Q-table: 24 trạng thái × 4 hành động, γ = 0,9 — huấn luyện lại trong bộ nhớ lúc khởi động (1.500 episode mô phỏng,
           seed 42, src/models/qlearning_treatment.py); file notebook/model/rl_qtable.npz chỉ là bản lưu từ notebook,
           agent không đọc.
  Khóa an toàn: chưa đủ tiêu chí chẩn đoán thì không gợi ý thuốc kê đơn; chống chỉ định lấy từ đồ thị tri thức.
  Tác tử loại: tác tử học (learning agent).
  Đi tiếp: src/models/qlearning_treatment.py recommend_treatment(); kết quả về Orchestrator → ResponseAgent mục "Hướng
    điều trị".
"""

from typing import Any, Dict, List

from src.communication.message_bus import AgentMessage, BaseAgent
from src.models.qlearning_treatment import ACTION_DESCRIPTIONS, DiabetesQLearningEngine
from src.schemas.patient_profile import PatientProfile


REFERRAL_GLUCOSE_MGDL = 250.0  # từ mức này chuyển khám chuyên khoa, không để bảng Q tự chọn phối hợp thuốc
SEVERE_CKD_EGFR = 30.0

# Hai hướng xử trí chỉ do Cổng an toàn chọn (không phải hành động của bảng Q), cùng bậc a3: khám chuyên khoa
HYPOGLYCEMIA_ACTION = {
    "name": "Xử trí hạ đường huyết & khám bác sĩ tìm nguyên nhân",
    "details": ("Ăn/uống ngay 15 g đường hấp thu nhanh (3–4 viên glucose hoặc nửa cốc nước ngọt có đường), đo lại sau 15 phút, lặp lại "
                "nếu vẫn dưới 70 mg/dL. Lơ mơ, co giật hoặc không nuốt được: gọi cấp cứu 115, không cho ăn uống. "
                "Nếu đang dùng insulin hoặc thuốc hạ đường huyết, liên hệ bác sĩ trước liều kế tiếp."),
    "reference_drugs_vn": [],
    "monitoring_plan": "Đo lại đường huyết cho tới khi ổn định trên 70 mg/dL; ghi lại thời điểm, bữa ăn và thuốc đã dùng để đưa bác sĩ.",
}
SEVERE_CKD_ACTION = {
    "name": "Khám chuyên khoa Nội tiết – Thận để chọn thuốc theo chức năng thận",
    "details": ("eGFR dưới 30 mL/phút/1,73m²: Metformin chống chỉ định. Bác sĩ chuyên khoa cần chọn thuốc và liều "
                "theo chức năng thận."),
    "reference_drugs_vn": ["Linagliptin (Trajenta 5mg — không cần chỉnh liều theo thận)"],
    "monitoring_plan": "Theo dõi eGFR, albumin niệu và đường huyết theo lịch của bác sĩ chuyên khoa.",
}


class TreatmentRLAgent(BaseAgent):
    """Tác tử gợi ý can thiệp: bảng Q đề xuất, các luật an toàn có quyền sửa lại đề xuất đó."""
    name = "TreatmentRLAgent"
    handles = {"RECOMMEND_TREATMENT"}

    def __init__(self, bus):
        """Tạo bộ Q-learning; bảng Q được huấn luyện ngay trong hàm tạo của nó (chưa tới một giây)."""
        super().__init__(bus)
        self.rl_engine = DiabetesQLearningEngine()

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Tra bảng Q rồi lần lượt áp các luật an toàn; luật nào sửa hành động thì ghi lý do vào `notes`.

        Hành động: 0 lối sống, 1 metformin, 2 phối hợp thuốc, 3 khám chuyên khoa.
        Gọi bởi: MessageBus.send(). Gọi tới: _state_glucose(), recommend_treatment().
        Trả: TREATMENT_SUGGESTION; overridden_by_consensus=True nghĩa là hành động cuối khác với bảng Q.
        """
        # ĐIỂM VÀO: RECOMMEND_TREATMENT — tra Q-table theo trạng thái bệnh nhân rồi áp khóa an toàn
        profile = PatientProfile.model_validate(msg.payload["profile"])
        consensus, knowledge = msg.payload["consensus"], msg.payload["knowledge"]

        # B1. Hồ sơ → trạng thái (đường huyết, BMI, bệnh kèm theo) → bảng Q chọn hành động.
        glucose, glucose_basis = _state_glucose(profile)
        bmi = profile.get("bmi", 22.0)
        severe_ckd = (profile.get("egfr") or SEVERE_CKD_EGFR) < SEVERE_CKD_EGFR
        has_bp = bool(profile.get("high_bp"))
        has_cvd = bool(profile.get("heart_disease") or profile.get("stroke"))

        plan = self.rl_engine.recommend_treatment({
            "Glucose": glucose,
            "BMI": bmi,
            "HighBP": int(has_bp),
            "HeartDiseaseorAttack": int(has_cvd),
        })
        notes: List[str] = [f"Trạng thái MDP tính từ {glucose_basis} (BMI={bmi:.1f})."]

        # Ràng buộc an toàn của hội đồng lên chính sách RL
        action_id = plan["optimal_action_id"]
        # B2. Chưa ở ngưỡng đái tháo đường → không gợi ý thuốc, chỉ lối sống.
        if consensus["glycemic_status"] in ("normal", "prediabetes_range", "unknown") and action_id > 0:
            action_id = 0
            notes.append("Hội đồng chưa xác định đái tháo đường → giới hạn ở can thiệp lối sống tích cực.")
            if consensus["glycemic_status"] == "prediabetes_range" and bmi >= 25.0 and not severe_ckd:
                notes.append(
                    "Theo ADA 2024 & Vinmec: Với tiền đái tháo đường kèm thừa cân/béo phì (BMI ≥ 25), "
                    "ngoài giảm 5–7% cân nặng có thể trao đổi với bác sĩ về dự phòng bằng Metformin (Glucophage 500–850mg)."
                )
        # B3. Đường huyết ≥ 250 → khám chuyên khoa, bất kể bảng Q nói gì.
        measured = max(profile.get("glucose_fasting_mgdl") or 0, profile.get("glucose_random_mgdl") or 0)
        if measured >= REFERRAL_GLUCOSE_MGDL and action_id != 3:
            action_id = 3
            notes.append(f"Glucose {measured:g} mg/dL (≥ {REFERRAL_GLUCOSE_MGDL:g}) → chuyển khám chuyên khoa Nội tiết.")
        # B4. Đang hạ đường huyết hoặc có cảnh báo khẩn → khám chuyên khoa.
        hypoglycemia = any(a.get("code") == "hypoglycemia" for a in consensus["safety_guardrails"])
        if hypoglycemia:
            action_id = 3
            notes.append("Hạ đường huyết → không gợi ý thuốc hạ đường huyết hay insulin.")
        elif any(a["level"] in ("emergency", "urgent") for a in consensus["safety_guardrails"]):
            action_id = 3
            notes.append("Safety Guardrail kích hoạt → ưu tiên khám chuyên khoa Nội tiết khẩn.")
        # B5. Chẩn đoán chưa được xác nhận bằng xét nghiệm lần hai → quay về lối sống.
        if consensus["confirmation_required"] and action_id in (1, 2):
            notes.append(
                f"RL đề xuất \"{ACTION_DESCRIPTIONS[action_id]['name']}\" nhưng chẩn đoán chưa được xác nhận → "
                "trước mắt thay đổi lối sống và xét nghiệm lại (FPG hoặc HbA1c); bác sĩ quyết định việc dùng thuốc."
            )
            action_id = 0

        # B6. Lấy nội dung hành động; suy thận nặng thì đổi hướng và bỏ metformin khỏi danh sách.
        action = HYPOGLYCEMIA_ACTION if hypoglycemia else ACTION_DESCRIPTIONS[action_id]
        if severe_ckd and action_id in (1, 2):
            action_id, action = 3, SEVERE_CKD_ACTION
        drugs = [d for d in action["reference_drugs_vn"] if not (severe_ckd and "Metformin" in d)]

        # Cá thể hóa khuyến nghị thuốc theo trục Tim-Thận & Cân nặng (ADA 2024 + Vinmec + Long Châu)
        if action_id in (1, 2):
            if has_cvd or has_bp:
                notes.append(
                    "Phác đồ Tim – Thận (ADA/Vinmec): Có bệnh đồng mắc huyết áp/tim mạch → ưu tiên phối hợp nhóm ức chế SGLT2 "
                    "(Dapagliflozin/Forxiga 10mg hoặc Empagliflozin/Jardiance 10–25mg) hoặc GLP-1 RA để bảo vệ tim – thận."
                )
            if bmi >= 23.0:
                notes.append(
                    "Trục kiểm soát cân nặng (người châu Á BMI ≥ 23): Ưu tiên thuốc hỗ trợ giảm cân/không gây tăng cân "
                    "(GLP-1 RA, SGLT2i, Metformin, DPP-4i); hạn chế dùng đơn độc Sulfonylurea (Diamicron MR) vì nguy cơ tăng cân và hạ đường huyết."
                )
            if (profile.get("age_years") or 0) >= 65:
                notes.append(
                    "Lưu ý dược lâm sàng cho người ≥ 65 tuổi (Long Châu/Vinmec): Tránh hạ đường huyết, kiểm tra eGFR trước khi dùng Metformin "
                    "(chống chỉ định khi eGFR < 30); có thể cân nhắc Linagliptin (Trajenta 5mg) không cần chỉnh liều theo thận."
                )

        # B7. Chống chỉ định đọc từ đồ thị tri thức (KnowledgeAgent._graph()) được ghi thêm vào lưu ý.
        for c in knowledge["graph_rag"]["recommendations"]["contraindications"]:
            notes.append(f"Lưu ý từ đồ thị tri thức: {c}.")

        return self.reply(msg, "TREATMENT_SUGGESTION", {
            "recommended_action": action["name"],
            "intervention_details": action["details"],
            "reference_drugs_vn": drugs,
            "monitoring_plan": action["monitoring_plan"],
            "action_id": action_id,
            "rl_action_id": plan["optimal_action_id"],
            "overridden_by_consensus": action_id != plan["optimal_action_id"],
            "q_values": plan["action_q_distribution"],
            "state_id": plan["state_id"],
            "notes": notes,
            "disclaimer": "Định hướng tham khảo (ADA 2024 / Bộ Y tế / Vinmec / Dược điển Long Châu) để trao đổi với bác sĩ; không tự ý mua và dùng thuốc kê đơn.",
        })


def _state_glucose(profile: PatientProfile):
    """Chọn một con số đường huyết để tính trạng thái: lúc đói → suy từ HbA1c → trung bình chuỗi đo → đường huyết bất
    kỳ.

    Không có số nào thì lấy 100. Trả: (giá trị mg/dL, mô tả nguồn). Gọi bởi: TreatmentRLAgent.handle().
    """
    if profile.get("glucose_fasting_mgdl") is not None:
        return profile.get("glucose_fasting_mgdl"), "glucose lúc đói"
    if profile.get("hba1c_percent") is not None:
        # eAG (ADAG): glucose trung bình ước tính = 28,7 × HbA1c − 46,7
        return round(28.7 * profile.get("hba1c_percent") - 46.7, 1), "glucose trung bình ước tính từ HbA1c (eAG)"
    if profile.glucose_history:
        return round(sum(profile.glucose_history) / len(profile.glucose_history), 1), "trung bình chuỗi đo glucose"
    return profile.get("glucose_random_mgdl", 100.0), "glucose bất kỳ"
