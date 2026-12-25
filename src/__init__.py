"""
Core backend & Multi-Agent System cho dự án Sàng lọc và Hội chẩn Đái tháo đường.

BẢN ĐỒ ĐƯỜNG ĐI CỦA MỘT TIN NHẮN (đọc từ trên xuống; muốn xem kỹ bước nào thì mở file của bước đó)

  Trình duyệt: web/src/App.jsx → web/src/services/llmService.js sendChatStream()
    │  POST /api/chat/stream (chỉ có chữ) hoặc /api/chat/upload/stream (kèm file)
    ▼
  app.py                              nhận request, chọn router theo đường dẫn
    ▼
  src/api/routes_chat.py              _stream() → _run_turn(): mở phiên, lưu file, chạy hội đồng, lưu kết quả
    ▼
  src/agents/orchestrator.py          run_turn(): lập kế hoạch của lượt rồi gửi thư cho 8 tác tử
    │  mọi thư đi qua src/communication/message_bus.py: ask() → send() → handle() của tác tử nhận
    ▼
  B1 Tiếp nhận, chạy song song        conversation_agent.py   chữ trong tin nhắn → chỉ số
                                      clarification_agent.py  có gì nằm ngoài phạm vi sàng lọc không
                                      document_agent.py       file tải lên → chỉ số
                                      (cả ba dùng src/document_processing, src/llm; gộp vào src/schemas PatientProfile)
  B2 Chốt ý định                      _decide_intent(): chào hỏi | hỏi tiếp | hỏi kiến thức | đánh giá nguy cơ
  B3 Hỏi lại nếu thiếu hoặc mơ hồ     clarification_agent.py + src/knowledge/scope.py
  B4 Hai nhánh, chạy song song        prediction_agent.py     → src/models      (DB → ML/DL → xác suất)
                                      knowledge_agent.py      → src/knowledge, src/storage (KB → RAG + đồ thị)
  B5 Hội đồng tranh biện              consensus_critic_agent.py chất vấn lại hai nhánh trên rồi kết luận
  B6 Gợi ý can thiệp                  treatment_rl_agent.py   → src/models/qlearning_treatment.py
  B7 Viết câu trả lời                 response_agent.py       → src/llm
    ▼
  routes_chat.py lưu DB (src/storage), đẩy sự kiện "final" → giao diện hiển thị

HAI LUỒNG NGOÀI GIỜ CHAT (chạy bằng tay, chuẩn bị dữ liệu cho luồng trên)
  Nạp tri thức:     scripts/ingest_kb.py   → src/knowledge/ingest.py → SQLite + Qdrant + Neo4j
  Huấn luyện:       scripts/train_model.py → src/models/datasets.py → deep_mlp.py, tabular_ml.py → notebook/model/

CÁCH ĐỌC CHÚ THÍCH TRONG TỪNG HÀM
  Nhận / Trả  dữ liệu vào và ra
  Gọi bởi     hàm nào gọi hàm này
  Gọi tới     hàm này gọi tiếp những hàm nào
  Đi tiếp     kết quả được đưa đi đâu
"""
