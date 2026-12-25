"""
Cơ sở tri thức y khoa: Luật ADA 2024 / Bộ Y tế, Hybrid Vector/FTS5 RAG và Neo4j GraphRAG.

  Dùng trong lúc chat:
    clinical_criteria.py  so xét nghiệm với ngưỡng ADA; hồ sơ → tên nút trên đồ thị
    scope.py              luật phạm vi áp dụng, câu hỏi làm rõ
    entity_linking.py     câu hỏi → tên nút trên đồ thị
    embedder.py           câu chữ → vector
  Chạy bằng tay để nạp dữ liệu:
    ingest.py             PDF/web → đoạn văn → vector + đồ thị
"""
