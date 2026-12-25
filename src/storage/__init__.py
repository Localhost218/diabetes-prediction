"""
Tầng lưu trữ đa phương thức: SQLite + FTS5, Qdrant Vector DB, Neo4j Knowledge Graph, SeaweedFS S3.

  db.py              kết nối DB quan hệ, session_scope()
  models.py          định nghĩa các bảng
  vector_store.py    tìm đoạn văn theo nghĩa + theo từ khóa (RAG)
  graph_store.py     đồ thị tri thức (GraphRAG)
  object_storage.py  file gốc: bệnh án tải lên, tài liệu nguồn
"""
