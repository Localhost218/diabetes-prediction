"""
Cấu hình hệ thống, đọc từ biến môi trường (và file .env ở thư mục gốc nếu có).

VỊ TRÍ TRONG LUỒNG:
  Được đọc bởi: gần như mọi file, qua `from src.config import settings`.
  Thứ tự: import file này → _load_dotenv() nạp .env → tạo `settings` một lần, sau đó chỉ đọc (frozen).
  Đổi hành vi hệ thống (đổi DB, tắt LLM, số vòng tranh biện...) = sửa .env rồi khởi động lại backend.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Nạp file .env đơn giản (KEY=VALUE), không ghi đè biến đã có trong môi trường.

    Gọi bởi: ngay dòng dưới, lúc import file. Biến đặt sẵn ngoài môi trường luôn thắng .env (setdefault).
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")


def _env(key: str, default: str) -> str:
    """Đọc một biến môi trường, không có thì lấy giá trị mặc định. Dùng cho mọi dòng trong Settings."""
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool) -> bool:
    """Như _env() nhưng đổi "1/true/yes/on" thành True. Hiện chưa cấu hình nào dùng tới."""
    return _env(key, str(default)).lower() in ("1", "true", "yes", "on")


def _llm_enabled() -> bool:
    """LLM_ENABLED = off/0/false/no → tắt hẳn LLM; còn lại (mặc định "auto") → cho phép dùng.

    Đây mới là "cho phép"; LLMClient (src/llm/client.py) còn đòi có OPENAI_BASE_URL mới bật thật.
    Gọi bởi: Settings, lúc tạo `settings`.
    """
    mode = _env("LLM_ENABLED", "auto").lower()
    if mode in ("0", "false", "no", "off"):
        return False
    return mode in ("auto", "1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    """Toàn bộ cấu hình ở một chỗ. frozen=True: chạy rồi thì không nơi nào sửa được giữa chừng."""
    # Bộ lưu trữ mặc định: SQLite (DB quan hệ + full-text FTS5) · Qdrant (vector) · Neo4j (Knowledge Graph).
    # Bộ cũ vẫn dùng được: DATABASE_URL=postgresql+psycopg://... VECTOR_BACKEND=pgvector KG_BACKEND=age|sql
    database_url: str = _env("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'output' / 'storage' / 'multiagent.db'}")
    vector_backend: str = _env("VECTOR_BACKEND", "qdrant")  # qdrant | pgvector
    kg_backend: str = _env("KG_BACKEND", "neo4j")  # neo4j | age | sql
    kg_graph_name: str = _env("KG_GRAPH_NAME", "diabetes_kg")

    # Qdrant: QDRANT_URL rỗng → chế độ nhúng (lưu trên đĩa tại QDRANT_PATH, không cần server)
    qdrant_url: str = _env("QDRANT_URL", "")
    qdrant_api_key: str = _env("QDRANT_API_KEY", "")
    qdrant_path: Path = Path(_env("QDRANT_PATH", str(BASE_DIR / "data" / "output" / "storage" / "qdrant")))
    qdrant_collection: str = _env("QDRANT_COLLECTION", "kb_chunks")

    # Neo4j
    neo4j_uri: str = _env("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = _env("NEO4J_USER", "neo4j")
    neo4j_password: str = _env("NEO4J_PASSWORD", "multiagent-neo4j")
    neo4j_database: str = _env("NEO4J_DATABASE", "neo4j")

    @property
    def is_postgres(self) -> bool:
        """True nếu DATABASE_URL trỏ tới PostgreSQL. db.py, models.py dùng để chọn kiểu cột và câu SQL khởi tạo."""
        return self.database_url.startswith("postgresql")

    # Lưu trữ file (SeaweedFS qua S3 API)
    storage_backend: str = _env("STORAGE_BACKEND", "s3")  # s3 | local
    s3_endpoint_url: str = _env("S3_ENDPOINT_URL", "http://localhost:8333")
    s3_access_key: str = _env("S3_ACCESS_KEY", "astarcare")
    s3_secret_key: str = _env("S3_SECRET_KEY", "astarcare-dev-secret")
    s3_region: str = _env("S3_REGION", "us-east-1")
    s3_bucket_uploads: str = _env("S3_BUCKET_UPLOADS", "astarcare-uploads")
    s3_bucket_kb: str = _env("S3_BUCKET_KB", "astarcare-kb")
    local_storage_dir: Path = BASE_DIR / "data" / "output" / "storage" / "local_storage"
    upload_ttl_days: int = int(_env("UPLOAD_TTL_DAYS", "30"))
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "15"))

    # LLM — mọi agent đều có nhánh dự phòng bằng luật khi LLM tắt hoặc lỗi
    llm_enabled: bool = field(default_factory=_llm_enabled)
    # Server OpenAI-compatible (vLLM); để trống OPENAI_BASE_URL thì hệ thống chạy hoàn toàn bằng luật
    openai_base_url: str = _env("OPENAI_BASE_URL", "")
    openai_api_key: str = _env("OPENAI_API_KEY", "")
    openai_model: str = _env("OPENAI_MODEL", "")
    openai_timeout_s: float = float(_env("OPENAI_TIMEOUT_S", "30"))

    # Embedding cho RAG
    embedding_backend: str = _env("EMBEDDING_BACKEND", "fastembed")  # fastembed | hashing
    embedding_model: str = _env("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embedding_dim: int = int(_env("EMBEDDING_DIM", "384"))

    # Bộ dữ liệu của mô hình dự đoán: nhanes (dữ liệu thật CDC) | vn (vietnam_diabetes_dataset)
    prediction_dataset: str = _env("PREDICTION_DATASET", "nhanes")

    # Hội đồng tranh biện
    max_debate_rounds: int = int(_env("MAX_DEBATE_ROUNDS", "2"))

    # Đường dẫn dữ liệu (chia thành data/download và data/output)
    download_dir: Path = BASE_DIR / "data" / "download"
    output_dir: Path = BASE_DIR / "data" / "output"
    dataset_csv: Path = BASE_DIR / "data" / "output" / "datasets" / "vietnam_diabetes_dataset.csv"
    model_dir: Path = BASE_DIR / "notebook" / "model"
    kb_sources_dir: Path = BASE_DIR / "data" / "output" / "kb" / "kb_sources"
    frontend_dist: Path = BASE_DIR / "web" / "dist"


settings = Settings()
