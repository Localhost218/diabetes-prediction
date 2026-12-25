"""
Tác tử Hội chẩn & Phản biện (Consensus & Critic Debate Agent)
Hiện thực hóa khối vòng tròn lớn có các ký hiệu (+ / -) trên sơ đồ của thầy:
  - Dấu (+): bằng chứng tương hỗ, đồng thuận giữa nhánh ML và nhánh tri thức.
  - Dấu (-): mâu thuẫn, điểm cần thận trọng.
  - Tranh biện nhiều vòng: khi phát hiện mâu thuẫn, tác tử gửi CHALLENGE qua MessageBus tới tác tử liên quan,
    nhận RESPONSE và cập nhật kết luận; lặp đến khi không còn vấn đề mới hoặc hết MAX_DEBATE_ROUNDS.
  - Safety Guardrail: các ngưỡng nguy hiểm luôn được ưu tiên, bất kể kết quả mô hình.

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Nhận: DELIBERATE từ Orchestrator {profile, prediction, knowledge}
  Gửi:  CHALLENGE_* tới PredictionAgent / KnowledgeAgent qua MessageBus (_detect_issues chọn vấn đề) → nhận RESPONSE
  Trả:  CONSENSUS_RESULT {risk_level, risk_label, điểm hội đồng, bằng chứng +/−, guardrails, debate, relative_note}
  Nguyên tắc: xét nghiệm (ADA) ưu tiên hơn mô hình dân số; thiếu xét nghiệm → nhãn "ước tính tương đối".
  Tác tử loại: hướng tiện ích (utility-based) — cân bằng chứng để chọn kết luận an toàn nhất.
  Đi tiếp: chất vấn → handle() của prediction_agent.py / knowledge_agent.py; kết luận → Orchestrator →
           TreatmentRLAgent (đọc glycemic_status, guardrails) → ResponseAgent (viết ra cho người dùng).
"""

import asyncio
from typing import Any, Dict, List, Tuple

from src.communication.message_bus import AgentMessage, BaseAgent
from src.config import settings
from src.knowledge.clinical_criteria import HYPOGLYCEMIA_MGDL, lowest_glucose
from src.knowledge.scope import scope_notes
from src.schemas.patient_profile import DIET_FIELDS, FIELD_SPECS, PatientProfile, format_value, source_vi

# Xác suất mô hình từ 30% coi là cao, dưới 15% coi là thấp (tỷ lệ mắc trung bình trong NHANES khoảng 20%).
ML_HIGH, ML_LOW = 0.30, 0.15
ML_DL_DISAGREEMENT = 0.15  # lệch xác suất giữa ML và DL đủ lớn để hội đồng chất vấn
# Mô hình chính (NHANES) và mô hình quy mô lớn (BRFSS) so theo nguy cơ tương đối: một bên ≥ 1,5 lần trung bình,
# bên kia ≤ 0,8 lần thì coi là bất đồng thật; hai bên cùng phía thì là bằng chứng (+)
COHORT_HIGH, COHORT_LOW = 1.5, 0.8
LEVELS = {
    "very_high": "Rất cao — xét nghiệm ở ngưỡng đái tháo đường",
    "high": "Cao — tiền đái tháo đường hoặc nhiều yếu tố nguy cơ",
    "moderate": "Trung bình — cần theo dõi và tầm soát định kỳ",
    "low": "Thấp — duy trì lối sống lành mạnh",
}
# Mọi kết quả sàng lọc đều là ước tính tương đối, không thay thế chẩn đoán
RELATIVE_NOTE = ("Kết quả chỉ mang tính tương đối: mô hình ước tính nguy cơ so với quần thể có đặc điểm giống bạn, "
                 "không phải chẩn đoán. Chẩn đoán đái tháo đường cần xét nghiệm và bác sĩ xác nhận.")
NO_LABS_NOTE = ("Chưa có xét nghiệm đường huyết: đây là ước tính tương đối chỉ dựa trên tuổi, cân nặng, tiền sử và "
                "lối sống. Hãy đo đường huyết lúc đói hoặc HbA1c để biết chính xác.")


def diet_findings(profile: PatientProfile) -> Tuple[List[str], List[str]]:
    """(thói quen làm tăng nguy cơ, thói quen bảo vệ): rau/trái cây và giờ ngủ (ngắn < 6 hoặc dài ≥ 9 giờ).

    Gọi bởi: _conclude(). Đi tiếp: khóa diet_risks → ResponseAgent chọn lời khuyên ăn, ngủ.
    """
    bad = [{"vegetables_daily": "Ít ăn rau xanh", "fruits_daily": "Ít ăn trái cây"}[f] for f in DIET_FIELDS
           if profile.get(f) is False]
    good = [FIELD_SPECS[f].label_vi for f in DIET_FIELDS if profile.get(f) is True]
    sleep = profile.get("sleep_hours")
    if sleep is not None:
        if sleep < 6 or sleep >= 9:
            bad.append(f"Ngủ {'ít' if sleep < 6 else 'nhiều'} ({sleep:g} giờ/đêm)")
        else:
            good.append(f"Ngủ đủ ({sleep:g} giờ/đêm)")
    return bad, good


class ConsensusCriticAgent(BaseAgent):
    """Chủ tọa hội đồng: tìm chỗ mâu thuẫn, bắt các tác tử khác giải trình, rồi kết luận."""
    name = "ConsensusCriticAgent"
    handles = {"DELIBERATE"}

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Vòng tranh biện: tìm vấn đề → gửi chất vấn (song song) → cập nhật trạng thái → tìm tiếp, tối đa
        MAX_DEBATE_ROUNDS vòng.

        Mỗi vấn đề chỉ nêu một lần (`raised`). Vòng 2 có thêm việc vì câu trả lời ở vòng 1 có thể làm lộ vấn đề mới.
        Gọi bởi: MessageBus.send(). Gọi tới: _initial_state(), _detect_issues(), ask(), _apply_response(), _conclude().
        """
        # ĐIỂM VÀO: DELIBERATE — chạy tranh biện nhiều vòng, tự gửi CHALLENGE cho các tác tử khác
        profile = PatientProfile.model_validate(msg.payload["profile"])
        prediction, knowledge = msg.payload["prediction"], msg.payload["knowledge"]
        state = _initial_state(profile, prediction, knowledge)

        # ---------------- tranh biện nhiều vòng ----------------
        debate: List[Dict[str, Any]] = []
        raised: set = set()
        for round_no in range(1, settings.max_debate_rounds + 1):
            issues = [i for i in _detect_issues(state) if i[0] not in raised]
            if not issues:
                break
            raised.update(i[0] for i in issues)
            replies = await asyncio.gather(*(
                self.ask(receiver, msg_type, payload, msg.conversation_id, performative="CHALLENGE")
                for _, receiver, msg_type, payload in issues
            ))
            for (issue_id, receiver, msg_type, _), reply in zip(issues, replies):
                debate.append({"round": round_no, "issue": issue_id, "challenged": receiver,
                               "challenge": msg_type, "performative": reply.performative, "response": reply.payload})
                if reply.performative == "RESPONSE":
                    _apply_response(state, issue_id, reply.payload)

        return self.reply(msg, "CONSENSUS_RESULT", _conclude(state, profile, debate))


# ---------------------------------------------------------------------------
def _initial_state(profile: PatientProfile, prediction: Dict, knowledge: Dict) -> Dict[str, Any]:
    """Gom mọi thứ hội đồng cần vào một dict `state`; các hàm dưới đọc và sửa chung dict này. Gọi bởi: handle()."""
    ml = prediction["risk_model"]
    return {
        "profile": profile, "prediction": prediction, "knowledge": knowledge,
        "ml": ml, "ml_confidence": 0.85, "glycemia": knowledge["glycemia"],
        "plus": [], "minus": [], "confirmation_required": knowledge["glycemia"]["needs_confirmation"],
    }


def _detect_issues(state: Dict[str, Any]) -> List[Tuple[str, str, str, Dict[str, Any]]]:
    """Trả về các vấn đề cần chất vấn: (mã, tác tử bị chất vấn, loại CHALLENGE, payload).

    Đang xét 7 vấn đề: thiếu dữ liệu, NHANES ngược BRFSS, ML lệch DL, ML cao mà xét nghiệm bình thường, ML thấp mà
    xét nghiệm vượt ngưỡng, cần kiểm tra tiêu chí chẩn đoán, và (từ vòng 2) lịch tầm soát.
    Gọi bởi: handle() ở đầu mỗi vòng. Đi tiếp: mỗi vấn đề thành một thư CHALLENGE.
    """
    ml, gly = state["ml"], state["glycemia"]
    issues = []
    if ml["data_completeness"] < 0.35:
        issues.append(("data_quality", "PredictionAgent", "CHALLENGE_DATA_QUALITY", {"risk_model": ml}))
    ls = ml.get("large_scale")
    if ls and ((ml["relative_risk"] >= COHORT_HIGH and ls["relative_risk"] <= COHORT_LOW)
               or (ml["relative_risk"] <= COHORT_LOW and ls["relative_risk"] >= COHORT_HIGH)):
        issues.append(("cohort_disagree", "PredictionAgent", "CHALLENGE_COHORT_DISAGREEMENT", {"risk_model": ml}))
    if ml.get("disagreement", 0) >= ML_DL_DISAGREEMENT:
        issues.append(("ml_dl_disagree", "PredictionAgent", "CHALLENGE_MODEL_DISAGREEMENT", {"risk_model": ml}))
    if ml["risk_probability"] >= ML_HIGH and gly["status"] == "normal":
        issues.append(("ml_high_labs_normal", "PredictionAgent", "CHALLENGE_ML_VS_LABS",
                       {"risk_model": ml, "glycemia": gly, "direction": "ml_high_labs_normal"}))
    if ml["risk_probability"] < ML_LOW and gly["status"] == "diabetes_range":
        issues.append(("ml_low_labs_diabetic", "PredictionAgent", "CHALLENGE_ML_VS_LABS",
                       {"risk_model": ml, "glycemia": gly, "direction": "ml_low_labs_diabetic"}))
    if gly["status"] == "diabetes_range":
        issues.append(("verify_diagnostic_criteria", "KnowledgeAgent", "CHALLENGE_VERIFY_CRITERIA", {"glycemia": gly}))
    # Vòng sau: ML giữ quan điểm nguy cơ dài hạn → hỏi nhánh tri thức lịch tầm soát cho người xét nghiệm bình thường
    if state.get("ml_maintains_long_term_risk"):
        issues.append(("screening_plan", "KnowledgeAgent", "CHALLENGE_SCREENING_PLAN",
                       {"glycemia": gly, "risk_factors": state["knowledge"]["graph_rag"]["start_entities"]}))
    return issues


def _apply_response(state: Dict[str, Any], issue: str, response: Dict[str, Any]) -> None:
    """Ghi câu trả lời của tác tử bị chất vấn vào `state`: thêm bằng chứng (+)/(-), hạ độ tin cậy, đổi cờ.

    Gọi bởi: handle(). Đi tiếp: _detect_issues() vòng sau và _conclude() đọc lại `state`.
    """
    if issue == "data_quality":
        state["ml_confidence"] = min(state["ml_confidence"], response["adjusted_confidence"])
        state["minus"].append(f"[-] Dữ liệu chưa đầy đủ: {response['statement']}")
    elif issue == "cohort_disagree":
        state["ml_confidence"] = min(state["ml_confidence"], response["adjusted_confidence"])
        state["minus"].append(f"[-] Mô hình chính và mô hình quy mô lớn bất đồng. {response['statement']}")
    elif issue == "ml_dl_disagree":
        state["ml_confidence"] = min(state["ml_confidence"], response["adjusted_confidence"])
        state["minus"].append(f"[-] Mô hình ML và DL bất đồng. Giải trình của PredictionAgent: {response['statement']}")
    elif issue == "ml_high_labs_normal":
        state["minus"].append(f"[-] ML cảnh báo nguy cơ cao nhưng xét nghiệm hiện bình thường. Phản biện của PredictionAgent: "
                              f"{response['statement']}")
        state["ml_maintains_long_term_risk"] = response["position"] == "maintain_long_term_risk"
    elif issue == "screening_plan":
        state["plus"].append(f"[+] Thống nhất kế hoạch theo dõi: {response['statement']}")
        state["screening_plan"] = response
    elif issue == "ml_low_labs_diabetic":
        state["minus"].append(f"[-] ML cho nguy cơ thấp nhưng xét nghiệm vượt ngưỡng đái tháo đường. {response['statement']}")
    elif issue == "verify_diagnostic_criteria":
        state["confirmation_required"] = response["position"] == "confirmation_required"
        sign = "[-]" if state["confirmation_required"] else "[+]"
        state["minus" if state["confirmation_required"] else "plus"].append(f"{sign} {response['statement']}")


def _guardrails(profile: PatientProfile) -> List[Dict[str, str]]:
    """Khóa an toàn: ngưỡng nguy hiểm so trực tiếp với số đo, không phụ thuộc mô hình.

    Trả: danh sách {level: emergency | urgent | priority, message}. Gọi bởi: _conclude(). Gọi tới: lowest_glucose().
    Đi tiếp: _conclude() nâng mức nguy cơ; TreatmentRLAgent ép sang khám chuyên khoa; ResponseAgent in cảnh báo lên đầu.
    """
    g = profile.get
    alerts = []
    worst_glucose = max(g("glucose_fasting_mgdl") or 0, g("glucose_random_mgdl") or 0, g("ogtt_2h_mgdl") or 0)
    if worst_glucose >= 600:
        alerts.append({"level": "emergency", "message": f"Glucose {worst_glucose:g} mg/dL — nguy cơ tăng áp lực thẩm thấu, "
                                                         "cần đến cơ sở y tế cấp cứu ngay."})
    elif worst_glucose >= 300 or (g("hba1c_percent") or 0) >= 10:
        alerts.append({"level": "urgent", "message": "Đường huyết rất cao (glucose ≥ 300 mg/dL hoặc HbA1c ≥ 10%) — cần khám "
                                                      "chuyên khoa Nội tiết sớm, có thể cần điều trị insulin."})
    lowest = lowest_glucose(profile)
    if lowest is not None and lowest < HYPOGLYCEMIA_MGDL:
        alerts.append({"level": "urgent", "code": "hypoglycemia",
                       "message": f"Có lần đo glucose {lowest:g} mg/dL (< 54) — hạ đường huyết mức 2. Nếu đang bị: ăn/uống ngay "
                                  "15 g đường, đo lại sau 15 phút; lơ mơ hoặc không nuốt được thì gọi cấp cứu 115."})
    if (g("bmi") or 0) >= 25 and g("high_bp") and (g("family_history") or g("heart_disease")):
        alerts.append({"level": "priority", "message": "Nhóm nguy cơ đỏ: béo phì (BMI ≥ 25, chuẩn châu Á) + tăng huyết áp + "
                                                        "tiền sử gia đình/tim mạch — ưu tiên xét nghiệm và kiểm soát yếu tố tim mạch."})
    return alerts


def _conclude(state: Dict[str, Any], profile: PatientProfile, debate: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Viết kết luận cuối: gom bằng chứng (+)/(-), phân mức nguy cơ, áp khóa an toàn, đặt nhãn.

    Phân mức: xét nghiệm trước, mô hình sau.
      xét nghiệm ngưỡng ĐTĐ → rất cao (điểm ≥ 0,9); ngưỡng tiền ĐTĐ → cao (≥ 0,6);
      còn lại theo xác suất mô hình: ≥ 0,30 cao, ≥ 0,15 trung bình, dưới nữa là thấp.
    Gọi bởi: handle(). Gọi tới: diet_findings(), scope_notes(), _guardrails().
    Đi tiếp: thư CONSENSUS_RESULT → run_turn() → TreatmentRLAgent và ResponseAgent.
    """
    ml, gly, knowledge = state["ml"], state["glycemia"], state["knowledge"]
    prob, status = ml["risk_probability"], gly["status"]
    plus, minus = state["plus"], state["minus"]

    # (+) bằng chứng xét nghiệm theo tiêu chuẩn
    for f in gly["findings"]:
        if f["status"] in ("diabetes_range", "prediabetes_range"):
            plus.insert(0, f"[+] {f['test']} = {f['value']:g} {f['unit']}: {f['status_vi'].lower()} ({f['threshold']}, ADA 2024).")
    # (+) đồng thuận giữa hai mô hình của nhánh dự đoán
    models = ml.get("models")
    if models and ml["disagreement"] < 0.05:
        plus.append(f"[+] Hai mô hình đồng thuận: ML (Gradient Boosting) {models['ml']['risk_probability'] * 100:.0f}% · "
                    f"DL (MLP) {models['dl']['risk_probability'] * 100:.0f}%.")
    # (+) mô hình quy mô lớn (BRFSS) cùng phía với mô hình chính
    ls = ml.get("large_scale")
    if ls and (ml["relative_risk"] >= 1) == (ls["relative_risk"] >= 1):
        side = "cao hơn" if ls["relative_risk"] >= 1 else "thấp hơn"
        plus.append(f"[+] Mô hình quy mô lớn ({ls['dataset']}) đồng thuận: nguy cơ {side} trung bình "
                    f"(gấp {ls['relative_risk']} lần, mô hình chính gấp {ml['relative_risk']} lần).")
    # (+) đồng thuận giữa nhánh dự đoán và nhánh tri thức
    if prob >= ML_HIGH and status in ("diabetes_range", "prediabetes_range"):
        plus.append(f"[+] Đồng thuận: mô hình dự đoán ước lượng nguy cơ {prob * 100:.0f}% và xét nghiệm cũng ở ngưỡng bất thường.")
    if prob < ML_LOW and status == "normal":
        plus.append(f"[+] Đồng thuận: mô hình dự đoán ước lượng nguy cơ thấp ({prob * 100:.0f}%) và xét nghiệm bình thường.")
    up = [f["feature_vi"] for f in ml["top_risk_factors"] if f["direction"] == "RISK_UP"][:3]
    if up and prob >= ML_LOW:
        plus.append(f"[+] Yếu tố làm tăng nguy cơ nhiều nhất theo mô hình: {', '.join(up)}.")
    bad_diet, good_diet = diet_findings(profile)
    if bad_diet:
        plus.append(f"[+] Lối sống làm tăng nguy cơ: {', '.join(bad_diet).lower()} (ít chất xơ làm đường huyết sau ăn tăng "
                    "nhanh; ngủ quá ít hoặc quá nhiều đi kèm đề kháng insulin).")
    if good_diet:
        minus.append(f"[-] Yếu tố bảo vệ: {', '.join(good_diet).lower()}.")
    entities = knowledge["graph_rag"]["start_entities"]
    risk_nodes = [e for e in entities if e not in ("Đái tháo đường típ 2", "Tiền đái tháo đường")]
    if len(risk_nodes) >= 2:
        plus.append(f"[+] Đồ thị tri thức khớp {len(risk_nodes)} yếu tố nguy cơ theo ADA: {', '.join(risk_nodes)}.")

    # (-) chất lượng dữ liệu đầu vào
    for c in profile.conflicts:
        minus.append(f"[-] {FIELD_SPECS[c.field].label_vi} không thống nhất: {format_value(c.field, c.existing.value)} "
                     f"({source_vi(c.existing.source)}) và {format_value(c.field, c.incoming.value)} "
                     f"({source_vi(c.incoming.source)}) — đang dùng giá trị sau, cần xác nhận lại.")
    for f in gly["findings"]:
        flags = f.get("flags", [])
        if "fasting_unclear" in flags:
            minus.append(f"[-] Chưa rõ glucose {f['value']:g} mg/dL có đo lúc đói hay không — kết luận có thể thay đổi.")
        if "unit_inferred" in flags:
            minus.append(f"[-] {f['test']} không ghi đơn vị (\"{f.get('evidence') or f['value']}\"), hệ thống hiểu là "
                         f"{f['value']:g} {f['unit']} — hãy xác nhận lại đơn vị (mmol/L hay mg/dL).")
    rnn = state["prediction"].get("rnn_temporal", {})
    if not rnn.get("skipped") and rnn.get("tbr_percentage", 0) > 4:
        minus.append(f"[-] Chuỗi đo có {rnn['tbr_percentage']}% thời gian dưới 70 mg/dL (mục tiêu < 4%) — nguy cơ hạ đường huyết.")

    if status == "unknown":
        minus.insert(0, f"[-] {NO_LABS_NOTE}")

    # Phân tầng: xét nghiệm là căn cứ chính, ML bổ sung nguy cơ dài hạn
    if status == "diabetes_range":
        level, score = "very_high", max(prob, 0.9)
    elif status == "prediabetes_range":
        level, score = "high", max(prob, 0.6)
    elif prob >= ML_HIGH:
        level, score = "high", prob
    elif prob >= ML_LOW:
        level, score = "moderate", prob
    else:
        level, score = "low", prob

    # Hồ sơ nằm ngoài giả định của mô hình (thai phụ, đã chẩn đoán, đang dùng thuốc...) → ghi (-) và cảnh báo phạm vi
    scope_alerts, scope_minus = scope_notes(profile)
    minus += scope_minus
    guardrails = _guardrails(profile)
    # Hạ đường huyết là khẩn cấp nhưng không phải bằng chứng mắc đái tháo đường → không nâng điểm nguy cơ
    if any(a["level"] in ("emergency", "urgent") and a.get("code") != "hypoglycemia" for a in guardrails):
        level, score = "very_high", max(score, 0.95)
    elif any(a["level"] == "priority" for a in guardrails) and level in ("low", "moderate"):
        level = "high"

    label = LEVELS[level]
    if status == "unknown":
        label = f"{label.split(' — ')[0]} — ước tính từ yếu tố nguy cơ, chưa có xét nghiệm đường huyết"
    if status == "diabetes_range":
        label = ("Rất cao — nghi ngờ đái tháo đường, cần xét nghiệm lại để xác nhận" if state["confirmation_required"]
                 else "Rất cao — đủ tiêu chí chẩn đoán đái tháo đường theo xét nghiệm")
    return {
        "risk_level": level,
        "risk_label": label,
        "consensus_risk_score": round(float(score), 3),
        "ml_probability": prob,
        "ml_confidence": state["ml_confidence"],
        "glycemic_status": status,
        "confirmation_required": state["confirmation_required"],
        "positive_evidence_plus": plus,
        "negative_contradictions_minus": minus,
        "safety_guardrails": guardrails + scope_alerts,
        "screening_plan": state.get("screening_plan"),
        "relative_note": NO_LABS_NOTE if status == "unknown" else RELATIVE_NOTE,
        "diet_risks": bad_diet,
        "debate_rounds": max((d["round"] for d in debate), default=0),
        "debate": debate,
        "summary": f"Hội đồng ghi nhận {len(plus)} bằng chứng (+) và {len(minus)} điểm cần lưu ý (-) sau "
                   f"{max((d['round'] for d in debate), default=0)} vòng tranh biện. Kết luận: {label}.",
    }
