"""
Embedding văn bản cho RAG.

- FastEmbedEmbedder: mô hình đa ngôn ngữ chạy ONNX trên CPU (không cần PyTorch/GPU).
- HashingEmbedder: dự phòng offline (không tải được mô hình) — vector băm n-gram, chỉ khớp từ vựng.

Cả hai cho ra vector cùng số chiều (EMBEDDING_DIM) để dùng chung collection Qdrant (hoặc cột pgvector);
`name` được lưu cùng mỗi chunk và ingest sẽ embed lại khi đổi backend.

VỊ TRÍ TRONG LUỒNG:
  Gọi bởi: KnowledgeAgent (nhúng câu hỏi), ingest.py (nhúng tài liệu).
  Đi tiếp: vector → src/storage/vector_store.py. Câu hỏi và tài liệu PHẢI dùng cùng một mô hình thì mới so được.
"""

import logging
from functools import lru_cache
from typing import List

import numpy as np

from src.config import settings

log = logging.getLogger(__name__)


class FastEmbedEmbedder:
    """Embedding thật, khớp theo nghĩa. Mặc định: paraphrase-multilingual-MiniLM-L12-v2, 384 chiều."""
    def __init__(self, model_name: str, dim: int):
        """Tải mô hình ONNX (lần đầu cần mạng, sau đó đọc từ bộ nhớ đệm trên máy)."""
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name)
        self.name = model_name
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Danh sách câu → danh sách vector; báo lỗi nếu số chiều khác cấu hình. Gọi bởi: _search(),
        embed_sections().
        """
        vectors = [v.tolist() for v in self.model.embed(texts)]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"Mô hình {self.name} trả về {len(vectors[0])} chiều, cấu hình EMBEDDING_DIM={self.dim}")
        return vectors


class HashingEmbedder:
    """Phương án dự phòng: băm các cụm 2–4 ký tự thành vector. Chỉ khớp mặt chữ, không hiểu nghĩa."""
    def __init__(self, dim: int):
        """Không có gì để tải: chỉ dựng bộ băm với số ô bằng số chiều cần có."""
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vectorizer = HashingVectorizer(n_features=dim, analyzer="char_wb", ngram_range=(2, 4),
                                            norm="l2", alternate_sign=False, strip_accents="unicode")
        self.name = f"hashing-char-2-4-{dim}"
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Như FastEmbedEmbedder.embed() nhưng bằng phép băm."""
        matrix = self.vectorizer.transform([t.lower() for t in texts])
        return np.asarray(matrix.todense(), dtype=np.float32).tolist()


@lru_cache(maxsize=1)
def get_embedder():
    """Chọn embedder theo cấu hình, giữ lại dùng chung (lru_cache). Không tải được mô hình thì lùi về bản băm.

    Gọi bởi: KnowledgeAgent.__init__(), ingest_documents().
    """
    if settings.embedding_backend == "fastembed":
        try:
            return FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim)
        except Exception as exc:  # noqa: BLE001
            log.warning("Không tải được mô hình embedding (%s), dùng HashingEmbedder", exc)
    return HashingEmbedder(settings.embedding_dim)
