"""
Chương 2: Học Máy (Machine Learning) & Explainable AI (XAI)
Gradient Boosting trên dữ liệu bảng; xử lý trực tiếp giá trị thiếu (NaN) nên dự đoán được khi người dùng
chỉ khai một phần thông tin.

Dùng chung cho cả hai mô hình của nhánh DB → ML/DL:
  - risk_report(): xác suất + giải thích cục bộ bằng che đặc trưng (occlusion): xác suất thay đổi bao nhiêu
    nếu đặc trưng đó chưa được biết.

VỊ TRÍ TRONG LUỒNG:
  Lúc chat:       PredictionAgent._ensemble(), _large_scale() → risk_report() → predict_proba().
  Lúc huấn luyện: scripts/train_model.py → GradientBoostingRisk.train() → save() → notebook/model/<tên bộ>_gbdt.joblib.
  Đi tiếp: xác suất và top_risk_factors → hội đồng tranh biện và phần "Vì sao" của câu trả lời.
"""

from datetime import datetime
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import settings
from src.models.datasets import DatasetSpec
from src.schemas.patient_profile import PatientProfile


class GradientBoostingRisk:
    """Mô hình ML: nhiều cây nhỏ nối tiếp, cây sau sửa sai cho các cây trước (lý thuyết ở notebook 04)."""
    kind = "ML"
    algorithm = "HistGradientBoostingClassifier"

    def __init__(self, spec: DatasetSpec, model: HistGradientBoostingClassifier, base_rate: float,
                 metrics: Dict[str, Any] = None):
        """base_rate: tỷ lệ mắc bệnh trong tập huấn luyện, dùng làm mẫu số khi tính nguy cơ tương đối."""
        self.spec, self.model, self.base_rate = spec, model, base_rate
        self.metrics = metrics or {}

    @staticmethod
    def path(spec: DatasetSpec):
        """Nơi lưu mô hình: notebook/model/<tên bộ>_gbdt.joblib."""
        return settings.model_dir / f"{spec.name}_gbdt.joblib"

    @classmethod
    def train(cls, spec: DatasetSpec, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingRisk":
        """Huấn luyện tối đa 400 cây, tự dừng khi 10% dữ liệu tách riêng không còn cải thiện.

        Gọi bởi: scripts/train_model.py run().
        """
        # Lưu ý: X đã nhân đôi bởi mask_augment(), nên bản gốc và bản che của cùng một người có thể rơi vào hai phía của
        # phép tách 10% này; vì vậy mô hình dừng muộn hơn mức cần thiết (phân tích ở notebook 04).
        model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                               l2_regularization=1.0, early_stopping=True, random_state=42)
        model.fit(X[spec.features].astype(float), y)
        return cls(spec, model, float(y.mean()))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Bảng đặc trưng → xác suất mắc bệnh của từng hàng. NaN được cây xử lý trực tiếp. Gọi bởi: risk_report()."""
        return self.model.predict_proba(X[self.spec.features].astype(float))[:, 1]

    def save(self) -> None:
        """Ghi mô hình, tỷ lệ nền và điểm số ra file. Gọi bởi: scripts/train_model.py run()."""
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "base_rate": self.base_rate, "metrics": self.metrics,
                     "saved_at": datetime.now().isoformat(timespec="seconds")}, self.path(self.spec))

    @classmethod
    def load(cls, spec: DatasetSpec) -> "GradientBoostingRisk":
        """Đọc lại mô hình đã lưu. Gọi bởi: PredictionAgent.__init__() lúc khởi động."""
        bundle = joblib.load(cls.path(spec))
        return cls(spec, bundle["model"], bundle["base_rate"], bundle["metrics"])


def risk_report(model, profile: PatientProfile) -> Dict[str, Any]:
    """Dự đoán cho một bệnh nhân + giải thích đặc trưng; dùng được cho cả GBDT (ML) và MLP (DL).

    Trả: risk_probability, relative_risk, top_risk_factors (tối đa 6), imputed_features (chưa biết),
    data_completeness...
    Cách giải thích: che từng đặc trưng đã biết (đổi thành NaN) rồi xem xác suất đổi bao nhiêu.
    Mốc so sánh là "chưa biết", không phải "người khỏe mạnh": một BMI cao vừa phải vẫn có thể hiện là làm GIẢM nguy cơ,
    nếu nhóm không rõ BMI trong dữ liệu có tỷ lệ bệnh cao hơn.
    Gọi bởi: _ensemble(), _large_scale(). Gọi tới: spec.profile_to_row(), predict_proba().
    """
    spec = model.spec
    row = spec.profile_to_row(profile)
    known = [f for f in spec.features if row[f] is not None]
    base = pd.DataFrame([{f: (np.nan if v is None else v) for f, v in row.items()}], columns=spec.features)
    prob = float(model.predict_proba(base)[0])

    contributions: List[Dict[str, Any]] = []
    if known:
        # Bảng có mỗi hàng là hồ sơ này với đúng một đặc trưng bị che; dự đoán một lần cho cả bảng.
        occluded = pd.concat([base] * len(known), ignore_index=True)
        for i, f in enumerate(known):
            occluded.loc[i, f] = np.nan
        deltas = prob - model.predict_proba(occluded)
        for f, d in zip(known, deltas):
            if abs(d) >= 0.005:
                contributions.append({"feature": f, "feature_vi": spec.feature_vi[f], "value": row[f],
                                      "impact": round(float(d), 4), "direction": "RISK_UP" if d > 0 else "PROTECTIVE"})
    contributions.sort(key=lambda c: abs(c["impact"]), reverse=True)
    return {
        "model": model.algorithm,
        "kind": model.kind,
        "risk_probability": round(prob, 4),
        "relative_risk": round(prob / model.base_rate, 2),
        "top_risk_factors": contributions[:6],
        "imputed_features": [f for f in spec.features if f not in known],
        "data_completeness": round(len(known) / len(spec.features), 2),
        "model_metrics": model.metrics,
    }
