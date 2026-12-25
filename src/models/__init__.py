"""
Các mô hình ML / DL / RL: HistGBDT, Deep MLP, ResNet-18 CNN, LSTM CGM, Q-Learning RL.

  datasets.py            bộ dữ liệu nào có đặc trưng gì; hồ sơ → một hàng đặc trưng
  tabular_ml.py          Gradient Boosting; risk_report() dùng chung cho cả hai mô hình
  deep_mlp.py            mạng MLP PyTorch
  rnn_temporal.py        chỉ số CGM + LSTM dự báo đường huyết
  cnn_vision.py          ResNet-18 phân độ ảnh đáy mắt
  qlearning_treatment.py bảng Q gợi ý can thiệp
Bốn file đầu được PredictionAgent và scripts/train_model.py gọi; file cuối do TreatmentRLAgent gọi.
Lý thuyết và cách huấn luyện từng mô hình: xem notebook/00 đến notebook/09.
"""
