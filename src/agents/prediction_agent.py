"""
Tác tử Dự đoán (nhánh DB → ML/DL → Prediction / Classification)
  - ML: HistGradientBoosting (`nhanes_gbdt.joblib`)
  - DL: MLP PyTorch 3 lớp ẩn 128–64–32 (`nhanes_mlp.pt`)
  Cả hai huấn luyện trên cùng dữ liệu từ DB quan hệ (SQLite, mặc định NHANES 2011–2018); kết quả là trung bình của hai
  mô hình,
  độ lệch giữa chúng là căn cứ để hội đồng chất vấn.
  - Ý kiến thứ hai quy mô lớn: cặp GBDT + MLP huấn luyện trên BRFSS 2021–2023 (120.000 mẫu sạch gần đây, nhãn tự khai).
    So sánh theo nguy cơ TƯƠNG ĐỐI (vì tỷ lệ nền hai bộ khác nhau); lệch nhiều thì hội đồng chất vấn.
  - RNN Temporal: chỉ số CGM khi có chuỗi đo glucose (≥ 5 lần), dự báo 15–60 phút bằng LSTM (`rnn_glucose_lstm.pt`) khi
    ≥ 12 lần.
  - CNN Vision: ResNet-18 phân độ bệnh võng mạc (`cnn_retinopathy_resnet18.pt`) khi có ảnh đáy mắt (Grad-CAM có sẵn
    trong lớp nhưng ở đây tắt).
Không tự sinh dữ liệu giả cho CNN/RNN khi người dùng không cung cấp.

VẤN ĐÁP — VỊ TRÍ TRONG LUỒNG:
  Nhận: PREDICT_RISK từ Orchestrator (song song với KnowledgeAgent) và các CHALLENGE_* từ ConsensusCriticAgent
  Trả:  RISK_PREDICTION {risk_model: xác suất, nguy cơ tương đối, top yếu tố, độ lệch ML–DL, large_scale (BRFSS)}
        hoặc RESPONSE giải trình khi bị chất vấn
  Nạp mô hình trong __init__: GradientBoostingRisk.load + MLPRisk.load (thư mục notebook/model)
  _ensemble(): trung bình xác suất GBDT và MLP (KHÔNG hiệu chỉnh Platt; MLP là MLP 3 lớp ẩn, không residual)
  Mô hình không dùng glucose/HbA1c làm đặc trưng (nhãn tạo từ chúng → rò rỉ nhãn); xét nghiệm do KnowledgeAgent đối
  chiếu.
  Tác tử loại: dùng mô hình đã học (learning-based).
  Đi tiếp: src/models/tabular_ml.py risk_report() → predict_proba() của GBDT và MLP; rnn_temporal.py; cnn_vision.py.
           Kết quả về Orchestrator → ConsensusCriticAgent.
  Ảnh đáy mắt chỉ tới được đây qua POST /api/consultation; ảnh tải lên trong khung chat không đi vào CNN.
"""

import asyncio
from typing import Any, Dict

from src.communication.message_bus import AgentMessage, BaseAgent
from src.config import settings
from src.models.cnn_vision import CNNRetinopathyEngine
from src.models.datasets import DATASETS
from src.models.deep_mlp import MLPRisk
from src.models.rnn_temporal import RNNTemporalEngine
from src.models.tabular_ml import GradientBoostingRisk, risk_report
from src.schemas.patient_profile import PatientProfile

# Hiện không hàm nào đọc hằng này; ngưỡng đang dùng là ML_DL_DISAGREEMENT trong consensus_critic_agent.py.
DISAGREEMENT_THRESHOLD = 0.15
LARGE_SCALE_DATASET = "brfss"


class PredictionAgent(BaseAgent):
    """Tác tử chạy mô hình: đưa ra xác suất và giải trình khi bị hội đồng chất vấn."""
    name = "PredictionAgent"
    handles = {"PREDICT_RISK", "CHALLENGE_ML_VS_LABS", "CHALLENGE_DATA_QUALITY", "CHALLENGE_MODEL_DISAGREEMENT",
               "CHALLENGE_COHORT_DISAGREEMENT"}

    def __init__(self, bus):
        """Nạp mọi mô hình một lần lúc khởi động.

        Bắt buộc: cặp GBDT + MLP của bộ chính (thiếu thì báo lỗi kèm lệnh huấn luyện). Tùy chọn: cặp BRFSS (thiếu thì bỏ
        qua).
        Gọi tới: GradientBoostingRisk.load(), MLPRisk.load(). CNN và LSTM chỉ nạp file khi dùng lần đầu.
        """
        super().__init__(bus)
        self.spec = DATASETS[settings.prediction_dataset]
        try:
            self.gbdt, self.mlp = GradientBoostingRisk.load(self.spec), MLPRisk.load(self.spec)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Chưa có mô hình cho bộ dữ liệu '{self.spec.name}'. "
                                    f"Chạy: python scripts/train_model.py --dataset {self.spec.name}") from exc
        self.large = None  # (spec, gbdt, mlp) của bộ quy mô lớn, nếu đã huấn luyện
        if settings.prediction_dataset != LARGE_SCALE_DATASET:
            spec = DATASETS[LARGE_SCALE_DATASET]
            try:
                self.large = (spec, GradientBoostingRisk.load(spec), MLPRisk.load(spec))
            except FileNotFoundError:
                pass
        self.cnn_vision = CNNRetinopathyEngine()
        self.rnn_temporal = RNNTemporalEngine()

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Điểm vào: PREDICT_RISK → _predict(); CHALLENGE_* → hàm giải trình tương ứng.

        Gọi bởi: MessageBus.send(). Gọi tới: _predict(), _defend_ml_vs_labs(), _defend_data_quality(),
        _explain_disagreement(), _explain_cohort_disagreement().
        """
        # ĐIỂM VÀO: PREDICT_RISK từ Orchestrator, hoặc CHALLENGE_* từ hội đồng (trả RESPONSE giải trình)
        if msg.msg_type == "PREDICT_RISK":
            return self.reply(msg, "RISK_PREDICTION", await asyncio.to_thread(self._predict, msg.payload))
        handler = {"CHALLENGE_ML_VS_LABS": self._defend_ml_vs_labs, "CHALLENGE_DATA_QUALITY": self._defend_data_quality,
                   "CHALLENGE_MODEL_DISAGREEMENT": self._explain_disagreement,
                   "CHALLENGE_COHORT_DISAGREEMENT": self._explain_cohort_disagreement}[msg.msg_type]
        return self.reply(msg, "CHALLENGE_RESPONSE", handler(msg.payload), "RESPONSE")

    # ------------------------------------------------------------------
    def _predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Chạy mọi mô hình có đủ dữ liệu đầu vào cho hồ sơ này.

        Trả: {risk_model (luôn có), cnn_vision, rnn_temporal}; hai phần sau ghi skipped=True khi thiếu ảnh / thiếu chuỗi
        đo.
        Gọi bởi: handle(). Gọi tới: _ensemble(), analyze_fundus(), analyze_glucose_trajectory().
        Đi tiếp: thư RISK_PREDICTION → run_turn() → _initial_state() trong consensus_critic_agent.py.
        """
        profile = PatientProfile.model_validate(payload["profile"])
        result: Dict[str, Any] = {"risk_model": self._ensemble(profile)}

        if profile.fundus_features:
            result["cnn_vision"] = self.cnn_vision.analyze_fundus(profile.fundus_features)
        else:
            result["cnn_vision"] = {"skipped": True, "reason": "Không có dữ liệu ảnh đáy mắt"}

        if profile.glucose_history and len(profile.glucose_history) >= 5:
            rnn = self.rnn_temporal.analyze_glucose_trajectory(profile.glucose_history)
            result["rnn_temporal"] = rnn
        else:
            result["rnn_temporal"] = {"skipped": True, "reason": "Không có chuỗi đo glucose (cần ≥ 5 lần đo)"}
        return result

    def _ensemble(self, profile: PatientProfile) -> Dict[str, Any]:
        """Kết quả chính: trung bình xác suất của GBDT và MLP, kèm lý do và độ lệch giữa hai mô hình.

        Trả: risk_probability, relative_risk (= xác suất / tỷ lệ mắc trung bình), top_risk_factors, disagreement,
        large_scale...
        Gọi bởi: _predict(). Gọi tới: risk_report() hai lần, _large_scale().
        Đi tiếp: `disagreement` ≥ 0,15 thì hội đồng sẽ gửi thư chất vấn ngược lại.
        """
        ml, dl = risk_report(self.gbdt, profile), risk_report(self.mlp, profile)
        prob = (ml["risk_probability"] + dl["risk_probability"]) / 2

        # Gộp giải thích của hai mô hình: trung bình mức đóng góp của từng đặc trưng
        impacts: Dict[str, Dict[str, Any]] = {}
        for report in (ml, dl):
            for f in report["top_risk_factors"]:
                entry = impacts.setdefault(f["feature"], {**f, "impact": 0.0})
                entry["impact"] += f["impact"] / 2
        factors = sorted(impacts.values(), key=lambda f: abs(f["impact"]), reverse=True)
        for f in factors:
            f["impact"] = round(f["impact"], 4)
            f["direction"] = "RISK_UP" if f["impact"] > 0 else "PROTECTIVE"

        return {
            "risk_probability": round(prob, 4),
            "relative_risk": round(prob / self.gbdt.base_rate, 2),
            "population_base_rate": round(self.gbdt.base_rate, 4),
            "top_risk_factors": [f for f in factors if abs(f["impact"]) >= 0.005][:6],
            "imputed_features": ml["imputed_features"],
            "data_completeness": ml["data_completeness"],
            "dataset": self.spec.title,
            "models": {"ml": ml, "dl": dl},
            "disagreement": round(abs(ml["risk_probability"] - dl["risk_probability"]), 4),
            "model_metrics": {"ml": self.gbdt.metrics, "dl": self.mlp.metrics},
            "large_scale": self._large_scale(profile),
        }

    def _large_scale(self, profile: PatientProfile) -> Dict[str, Any] | None:
        """Ý kiến thứ hai: cặp mô hình huấn luyện trên BRFSS, cũng lấy trung bình hai xác suất.

        Trả None nếu chưa huấn luyện BRFSS. Gọi bởi: _ensemble(). Gọi tới: risk_report().
        Đi tiếp: hội đồng so `relative_risk` của hai bộ (không so xác suất, vì tỷ lệ mắc nền khác nhau).
        """
        if self.large is None:
            return None
        spec, gbdt, mlp = self.large
        ml, dl = risk_report(gbdt, profile), risk_report(mlp, profile)
        prob = (ml["risk_probability"] + dl["risk_probability"]) / 2
        up = {}
        for r in (ml, dl):
            for f in r["top_risk_factors"]:
                up[f["feature_vi"]] = up.get(f["feature_vi"], 0) + f["impact"] / 2
        return {
            "dataset": spec.title,
            "n_train": gbdt.metrics.get("n_train"),
            "risk_probability": round(prob, 4),
            "relative_risk": round(prob / gbdt.base_rate, 2),
            "population_base_rate": round(gbdt.base_rate, 4),
            "models": {"ml": ml["risk_probability"], "dl": dl["risk_probability"]},
            "roc_auc": {"ml": gbdt.metrics.get("roc_auc"), "dl": mlp.metrics.get("roc_auc")},
            "data_completeness": ml["data_completeness"],
            "top_risk_factors": [k for k, v in sorted(up.items(), key=lambda kv: -kv[1]) if v >= 0.005][:3],
        }

    # ------------------------------------------------------------------ trả lời chất vấn của hội đồng
    def _defend_ml_vs_labs(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Giải trình khi mô hình và xét nghiệm nói ngược nhau.

        Mô hình cao, xét nghiệm bình thường → giữ ý kiến về nguy cơ dài hạn. Mô hình thấp, xét nghiệm vượt ngưỡng → nhận
        sai.
        Gọi bởi: handle(). Đi tiếp: _apply_response(); `position` "maintain_long_term_risk" mở ra vòng chất vấn thứ 2.
        """
        rm = payload["risk_model"]
        factors = ", ".join(f["feature_vi"] for f in rm["top_risk_factors"] if f["direction"] == "RISK_UP")[:200]
        if payload["direction"] == "ml_high_labs_normal":
            return {
                "position": "maintain_long_term_risk",
                "statement": (f"Hai mô hình (ML + DL) ước lượng nguy cơ {rm['risk_probability'] * 100:.0f}% (gấp "
                              f"{rm['relative_risk']} lần trung bình) dựa trên yếu tố nguy cơ: {factors or 'tổ hợp nhiều yếu tố'}. "
                              "Mô hình không dùng glucose/HbA1c nên phản ánh nguy cơ tiến triển, không phải chẩn đoán hiện tại. "
                              "Đồng ý xét nghiệm là căn cứ chẩn đoán; đề nghị giữ khuyến cáo tầm soát định kỳ."),
                "concede_diagnosis_to_labs": True,
            }
        return {
            "position": "concede",
            "statement": ("Hai mô hình chỉ dựa trên yếu tố nguy cơ và cho nguy cơ thấp, nhưng xét nghiệm đường huyết đã vượt "
                          "ngưỡng chẩn đoán. Xét nghiệm là tiêu chuẩn vàng — nhánh dự đoán rút lại nhận định nguy cơ thấp."),
            "concede_diagnosis_to_labs": True,
        }

    def _defend_data_quality(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Giải trình khi hồ sơ thiếu nhiều đặc trưng: tự hạ độ tin cậy theo tỷ lệ dữ liệu đã có.

        Gọi bởi: handle(). Đi tiếp: _apply_response() lấy adjusted_confidence.
        """
        rm = payload["risk_model"]
        completeness = rm["data_completeness"]
        adjusted = round(min(0.9, 0.35 + completeness), 2)
        missing = ", ".join(self.spec.feature_vi[f] for f in rm["imputed_features"][:5])
        return {
            "position": "lower_confidence",
            "statement": (f"Mới có {completeness * 100:.0f}% đặc trưng (thiếu: {missing}). Mô hình được huấn luyện để dự đoán "
                          f"khi thiếu dữ liệu (AUC khi thiếu ≈ {rm['model_metrics']['ml'].get('partial_data_auc', 'n/a')}), "
                          f"nhưng hạ độ tin cậy xuống {adjusted}."),
            "adjusted_confidence": adjusted,
            "imputed_features": rm["imputed_features"],
        }

    def _explain_cohort_disagreement(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Giải trình khi mô hình NHANES và mô hình BRFSS ở hai phía của mức trung bình. Gọi bởi: handle()."""
        rm, ls = payload["risk_model"], payload["risk_model"]["large_scale"]
        return {
            "position": "explain_cohort_difference",
            "statement": (f"Mô hình chính (NHANES, nhãn xác nhận bằng xét nghiệm) cho nguy cơ gấp {rm['relative_risk']} lần "
                          f"trung bình; mô hình quy mô lớn (BRFSS, {f'{ls["n_train"] or 0:,}'.replace(',', '.')} người huấn luyện, nhãn tự khai) cho gấp "
                          f"{ls['relative_risk']} lần. Hai bộ khác nhau ở cách xác định bệnh (BRFSS bỏ sót người mắc mà chưa "
                          "được chẩn đoán) và ở đặc trưng (BRFSS không có vòng eo, số đo huyết áp, tiền sử gia đình). "
                          "Giữ kết quả mô hình chính, hạ độ tin cậy và đề nghị xét nghiệm để phân xử."),
            "adjusted_confidence": 0.6,
        }

    def _explain_disagreement(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Giải trình khi GBDT và MLP lệch nhau nhiều: tìm hai đặc trưng mà hai mô hình đánh giá khác nhau nhất.

        Gọi bởi: handle(). Đi tiếp: _apply_response() hạ độ tin cậy còn 0,6 và ghi điểm (-).
        """
        rm = payload["risk_model"]
        ml, dl = rm["models"]["ml"], rm["models"]["dl"]
        ml_imp = {f["feature"]: f["impact"] for f in ml["top_risk_factors"]}
        dl_imp = {f["feature"]: f["impact"] for f in dl["top_risk_factors"]}
        diffs = sorted(set(ml_imp) | set(dl_imp), key=lambda f: abs(ml_imp.get(f, 0) - dl_imp.get(f, 0)), reverse=True)
        drivers = [f"{self.spec.feature_vi[f]} (ML {ml_imp.get(f, 0) * 100:+.1f}%, DL {dl_imp.get(f, 0) * 100:+.1f}%)"
                   for f in diffs[:2]]
        better = "DL" if self.mlp.metrics.get("roc_auc", 0) >= self.gbdt.metrics.get("roc_auc", 0) else "ML"
        return {
            "position": "use_ensemble_lower_confidence",
            "statement": (f"ML (Gradient Boosting) cho {ml['risk_probability'] * 100:.0f}%, DL (MLP) cho "
                          f"{dl['risk_probability'] * 100:.0f}%. Khác biệt chủ yếu ở cách hai mô hình đánh giá: "
                          f"{'; '.join(drivers) or 'tương tác giữa các yếu tố'}. Ca này nằm ở vùng hai mô hình học khác nhau "
                          f"(thường do dữ liệu thiếu hoặc tổ hợp yếu tố hiếm) → dùng trung bình "
                          f"{rm['risk_probability'] * 100:.0f}% và hạ độ tin cậy; trên tập kiểm tra {better} có AUC cao hơn."),
            "adjusted_confidence": 0.6,
        }
