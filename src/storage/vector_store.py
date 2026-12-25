"""
Vector store cho RAG: hybrid search (vector + full-text) gộp bằng Reciprocal Rank Fusion.

Full-text giúp bắt đúng từ khóa chuyên môn (HbA1c, SGLT2, eGFR...) mà embedding câu
đôi khi bỏ lỡ; vector giúp khớp theo nghĩa ("khát nước nhiều" ~ "uống nhiều").

- QdrantVectorStore (mặc định): vector ở Qdrant (point id = kb_chunks.id), full-text bằng FTS5
  của SQLite, nội dung đoạn văn đọc từ bảng kb_chunks; RRF gộp ở phía Python.
- PgVectorStore: toàn bộ trong PostgreSQL (pgvector + tsvector), RRF trong một câu SQL.
Chọn bằng VECTOR_BACKEND=qdrant|pgvector.

VỊ TRÍ TRONG LUỒNG:
  Đọc: KnowledgeAgent._search() → hybrid_search(); KnowledgeAgent._graph() → chunks_by_ids().
  Ghi: ingest.py ingest_documents() → index_chunks(), delete_document(), has_document().
  Một lần tìm: _vector_ranked() (Qdrant) + _fts_ranked() (FTS5) → _rrf() gộp hạng → _attach() lấy nội dung.
  Đi tiếp: các đoạn văn → trích dẫn và ngữ cảnh cho LLM trong ResponseAgent.
"""

import logging
from functools import lru_cache
from typing import Any, Dict, List, Protocol, Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from src.config import settings

log = logging.getLogger(__name__)

# Hằng số của RRF: điểm = 1 / (60 + hạng). Số lớn thì hạng 1 và hạng 2 chênh nhau ít.
RRF_K = 60

CHUNK_COLUMNS = "c.id, c.document_id, c.chunk_index, c.heading, c.content, d.title, d.source, d.url"


class VectorStore(Protocol):
    """Khuôn chung của hai kiểu lưu vector.

    index_chunks: ghi vector; delete_document / has_document: xóa, kiểm tra theo tài liệu; vector_search: tìm theo
    nghĩa;
    fulltext_search: tìm theo từ khóa; hybrid_search: gộp cả hai; chunks_by_ids: lấy đoạn theo id.
    """
    def index_chunks(self, chunks: Sequence[Any], vectors: List[List[float]]) -> None: ...
    def delete_document(self, document_id: str) -> None: ...
    def has_document(self, document_id: str) -> bool: ...
    def vector_search(self, query_vec: List[float], k: int = 5) -> List[Dict[str, Any]]: ...
    def fulltext_search(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]: ...
    def hybrid_search(self, query_text: str, query_vec: List[float], k: int = 5, pool: int = 30) -> List[Dict[str, Any]]: ...
    def chunks_by_ids(self, ids: List[int]) -> List[Dict[str, Any]]: ...


def _clean(q: str) -> str:
    """Bỏ dấu câu, chỉ giữ chữ, số và khoảng trắng. Gọi bởi: _words()."""
    keep = [ch if ch.isalnum() or ch.isspace() else " " for ch in q]
    return " ".join("".join(keep).split())


# Từ hư / từ hỏi phổ biến: ở truy vấn OR chúng khớp gần như mọi đoạn và làm nhiễu bm25
VI_STOPWORDS = {
    "bao", "nhiêu", "thì", "là", "gì", "nào", "sao", "có", "không", "của", "và", "các", "những", "một",
    "cho", "với", "được", "bị", "khi", "nếu", "này", "đó", "thế", "như", "tôi", "mình", "em", "anh", "chị",
    "nên", "phải", "cần", "hay", "hoặc", "để", "vậy", "ạ", "à", "nhé", "lắm", "rất", "ở", "trong", "về",
}


# Người dùng nói "tiểu đường", tài liệu chuyên môn viết "đái tháo đường" → thêm từ chuyên môn vào truy vấn từ khóa
SYNONYMS = {"tiểu đường": "đái tháo đường"}


def _words(q: str) -> List[str]:
    """Câu hỏi → các từ khóa đáng tìm: thêm từ đồng nghĩa, bỏ từ hư và từ một ký tự.

    Gọi bởi: _fts_ranked() (SQLite), fulltext_search() và hybrid_search() của PgVectorStore.
    """
    q = q + "".join(f" {v}" for k, v in SYNONYMS.items() if k in q.lower())
    return [w for w in _clean(q).split() if len(w) > 1 and w.lower() not in VI_STOPWORDS]


def _chunks_by_ids(session: Session, ids: List[int]) -> Dict[int, Dict[str, Any]]:
    """Lấy nội dung các đoạn kèm tiêu đề và link tài liệu từ DB quan hệ. Trả dict id → đoạn. Gọi bởi: _attach(),
    chunks_by_ids().
    """
    if not ids:
        return {}
    rows = session.execute(
        text(f"SELECT {CHUNK_COLUMNS} FROM kb_chunks c JOIN kb_documents d ON d.id = c.document_id "
             "WHERE c.id IN :ids").bindparams(bindparam("ids", expanding=True)),
        {"ids": list(ids)}).mappings().all()
    return {r["id"]: dict(r) for r in rows}


def _rrf(vec: List[tuple], fts: List[tuple], k: int) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion: gộp hai bảng xếp hạng bằng THỨ HẠNG, vì điểm cosine và điểm bm25 không cùng thang đo.

    vec: [(id, cosine)], fts: [(id, score)] — đã sắp theo hạng. Trả [{id, score, cosine, vec_rank, fts_rank}].
    Ví dụ: hạng 1 bên vector và hạng 3 bên từ khóa → 1/61 + 1/63 = 0,0323.
    Gọi bởi: QdrantVectorStore.hybrid_search().
    """
    fused: Dict[int, Dict[str, Any]] = {}
    for rank, (cid, cos) in enumerate(vec, 1):
        fused[cid] = {"id": cid, "score": 1.0 / (RRF_K + rank), "cosine": cos, "vec_rank": rank, "fts_rank": None}
    for rank, (cid, _) in enumerate(fts, 1):
        f = fused.setdefault(cid, {"id": cid, "score": 0.0, "cosine": None, "vec_rank": None, "fts_rank": None})
        f["score"] += 1.0 / (RRF_K + rank)
        f["fts_rank"] = rank
    return sorted(fused.values(), key=lambda f: f["score"], reverse=True)[:k]


# ======================================================================= Qdrant + SQLite FTS5
@lru_cache(maxsize=1)
def qdrant_client():
    """Kết nối Qdrant dùng chung: có QDRANT_URL thì nối server, không thì mở kho ngay trên đĩa. Gọi bởi:
    QdrantVectorStore.__init__().
    """
    from qdrant_client import QdrantClient
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))  # chế độ nhúng, không cần server


class QdrantVectorStore:
    """Kiểu mặc định: vector ở Qdrant, từ khóa ở SQLite FTS5, nội dung ở bảng kb_chunks."""
    def __init__(self, session: Session):
        """Mở collection; chưa có thì tạo với khoảng cách cosine."""
        from qdrant_client import models
        self.session = session
        self.client = qdrant_client()
        self.collection = settings.qdrant_collection
        self.m = models
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE))
            self.client.create_payload_index(self.collection, "document_id", models.PayloadSchemaType.KEYWORD)

    def _doc_filter(self, document_id: str):
        """Điều kiện "chỉ các điểm của tài liệu này" cho Qdrant. Gọi bởi: delete_document(), has_document()."""
        return self.m.Filter(must=[self.m.FieldCondition(key="document_id", match=self.m.MatchValue(value=document_id))])

    def index_chunks(self, chunks: Sequence[Any], vectors: List[List[float]]) -> None:
        """Ghi vector của các đoạn vào Qdrant, mã điểm = id của đoạn. Gọi bởi: ingest_documents()."""
        points = [self.m.PointStruct(id=int(c.id), vector=list(v),
                                     payload={"document_id": c.document_id, "heading": c.heading,
                                              "embedding_model": c.embedding_model})
                  for c, v in zip(chunks, vectors)]
        if points:
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_document(self, document_id: str) -> None:
        """Xóa mọi vector của một tài liệu (trước khi nạp bản mới)."""
        self.client.delete(self.collection, points_selector=self.m.FilterSelector(filter=self._doc_filter(document_id)),
                           wait=True)

    def has_document(self, document_id: str) -> bool:
        """Qdrant đã có vector của tài liệu này chưa."""
        return self.client.count(self.collection, count_filter=self._doc_filter(document_id), exact=True).count > 0

    def _vector_ranked(self, query_vec: List[float], limit: int) -> List[tuple]:
        """Tìm theo nghĩa: các vector gần câu hỏi nhất. Trả [(id, cosine)]. Gọi bởi: vector_search(),
        hybrid_search().
        """
        hits = self.client.query_points(self.collection, query=list(query_vec), limit=limit, with_payload=False).points
        return [(int(h.id), float(h.score)) for h in hits]

    def _fts_ranked(self, query_text: str, limit: int) -> List[tuple]:
        """Tìm theo từ khóa bằng BM25 của SQLite FTS5. Trả [(id, điểm)]. Gọi bởi: fulltext_search(), hybrid_search()."""
        words = _words(query_text)
        if not words:
            return []
        # Câu hỏi tự nhiên: nối các từ bằng OR (AND quá chặt); bm25() càng nhỏ càng khớp
        match = " OR ".join('"' + w.replace('"', "") + '"' for w in words)
        # trọng số cột: tiêu đề mục ×3 so với nội dung
        rows = self.session.execute(text(
            "SELECT rowid, -bm25(kb_chunks_fts, 3.0, 1.0) AS score FROM kb_chunks_fts WHERE kb_chunks_fts MATCH :q "
            "ORDER BY bm25(kb_chunks_fts, 3.0, 1.0) LIMIT :n"), {"q": match, "n": limit}).all()
        return [(int(r[0]), float(r[1])) for r in rows]

    def _attach(self, ranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Từ danh sách id đã xếp hạng → gắn thêm nội dung, tiêu đề, link. Gọi tới: _chunks_by_ids(). Gọi bởi:
        vector_search(), fulltext_search(), hybrid_search().
        """
        rows = _chunks_by_ids(self.session, [r["id"] for r in ranked])
        # bỏ point mồ côi (chunk đã xóa khỏi SQLite nhưng còn trong Qdrant)
        return [{**rows[r["id"]], **r} for r in ranked if r["id"] in rows]

    def vector_search(self, query_vec: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """Chỉ tìm theo nghĩa. scripts/evaluate_system.py dùng để so ba cách tìm."""
        return self._attach([{"id": i, "score": s} for i, s in self._vector_ranked(query_vec, k)])

    def fulltext_search(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]:
        """Chỉ tìm theo từ khóa. scripts/evaluate_system.py dùng để so ba cách tìm."""
        return self._attach([{"id": i, "score": s} for i, s in self._fts_ranked(query_text, k)])

    def hybrid_search(self, query_text: str, query_vec: List[float], k: int = 5, pool: int = 30) -> List[Dict[str, Any]]:
        """Cách tìm dùng thật trong hệ thống: lấy 30 kết quả mỗi bên, gộp bằng RRF, trả k đoạn tốt nhất.

        Lấy dư 5 đoạn phòng khi có điểm mồ côi bị _attach() loại.
        Gọi bởi: KnowledgeAgent._search(). Gọi tới: _vector_ranked(), _fts_ranked(), _rrf(), _attach().
        """
        fused = _rrf(self._vector_ranked(query_vec, pool), self._fts_ranked(query_text, pool), k + 5)
        return self._attach(fused)[:k]

    def chunks_by_ids(self, ids: List[int]) -> List[Dict[str, Any]]:
        """Lấy các đoạn theo id, giữ đúng thứ tự yêu cầu.

        Gọi bởi: KnowledgeAgent._graph(), để lấy đoạn văn gốc làm bằng chứng cho cạnh đồ thị.
        """
        rows = _chunks_by_ids(self.session, ids)
        return [rows[i] for i in ids if i in rows]


# ======================================================================= PostgreSQL + pgvector
HYBRID_SQL = text("""
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank,
           1 - (embedding <=> CAST(:qvec AS vector)) AS cosine
    FROM kb_chunks
    ORDER BY embedding <=> CAST(:qvec AS vector)
    LIMIT :pool
),
fts AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rank
    FROM kb_chunks, websearch_to_tsquery('simple', immutable_unaccent(:qtext)) AS q
    WHERE tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT :pool
),
fused AS (
    SELECT coalesce(vec.id, fts.id) AS id,
           coalesce(1.0 / (:rrf_k + vec.rank), 0) + coalesce(1.0 / (:rrf_k + fts.rank), 0) AS score,
           vec.cosine, vec.rank AS vec_rank, fts.rank AS fts_rank
    FROM vec FULL OUTER JOIN fts ON vec.id = fts.id
)
SELECT c.id, c.document_id, c.chunk_index, c.heading, c.content,
       d.title, d.source, d.url,
       f.score, f.cosine, f.vec_rank, f.fts_rank
FROM fused f
JOIN kb_chunks c ON c.id = f.id
JOIN kb_documents d ON d.id = c.document_id
ORDER BY f.score DESC
LIMIT :k
""")

PG_VECTOR_SQL = text(f"""SELECT {CHUNK_COLUMNS}, 1 - (c.embedding <=> CAST(:qvec AS vector)) AS score
                     FROM kb_chunks c JOIN kb_documents d ON d.id = c.document_id
                     ORDER BY c.embedding <=> CAST(:qvec AS vector) LIMIT :k""")
PG_FTS_SQL = text(f"""SELECT {CHUNK_COLUMNS}, ts_rank_cd(c.tsv, q) AS score
                  FROM kb_chunks c JOIN kb_documents d ON d.id = c.document_id,
                       websearch_to_tsquery('simple', immutable_unaccent(:q)) AS q
                  WHERE c.tsv @@ q ORDER BY score DESC LIMIT :k""")


class PgVectorStore:
    """Cùng chức năng, tất cả nằm trong PostgreSQL (VECTOR_BACKEND=pgvector)."""
    def __init__(self, session: Session):
        """Giữ phiên DB để chạy SQL."""
        self.session = session

    def index_chunks(self, chunks: Sequence[Any], vectors: List[List[float]]) -> None:
        """Vector là một cột của kb_chunks nên chỉ cần gán vào đối tượng."""
        for c, v in zip(chunks, vectors):
            c.embedding = v

    def delete_document(self, document_id: str) -> None:
        """Không phải làm gì."""
        pass  # vector nằm cùng hàng kb_chunks, bị xóa theo

    def has_document(self, document_id: str) -> bool:
        """Luôn đúng: vector nằm cùng hàng với đoạn văn."""
        return True

    def vector_search(self, query_vec: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """Chỉ tìm theo nghĩa."""
        return [dict(r) for r in self.session.execute(PG_VECTOR_SQL, {"qvec": str(list(query_vec)), "k": k}).mappings()]

    def fulltext_search(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]:
        """Chỉ tìm theo từ khóa."""
        return [dict(r) for r in self.session.execute(PG_FTS_SQL, {"q": " OR ".join(_words(query_text)), "k": k}).mappings()]

    def hybrid_search(self, query_text: str, query_vec: List[float], k: int = 5, pool: int = 30) -> List[Dict[str, Any]]:
        """Như bản Qdrant, nhưng RRF tính ngay trong câu SQL HYBRID_SQL."""
        # websearch_to_tsquery dùng AND giữa các từ — với câu hỏi tự nhiên thì quá chặt, nên đổi sang OR
        rows = self.session.execute(HYBRID_SQL, {
            "qvec": str(list(query_vec)), "qtext": " OR ".join(_words(query_text)), "pool": pool, "k": k,
            "rrf_k": RRF_K,
        }).mappings().all()
        return [dict(r) for r in rows]

    def chunks_by_ids(self, ids: List[int]) -> List[Dict[str, Any]]:
        """Lấy các đoạn theo id, giữ đúng thứ tự yêu cầu."""
        rows = _chunks_by_ids(self.session, ids)
        return [rows[i] for i in ids if i in rows]


def get_vector_store(session: Session) -> VectorStore:
    """Chọn lớp theo VECTOR_BACKEND (mặc định qdrant).

    Gọi bởi: _search(), _graph(), ingest_documents().
    """
    return PgVectorStore(session) if settings.vector_backend == "pgvector" else QdrantVectorStore(session)
