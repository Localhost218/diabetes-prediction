"""
Lưu trữ file: SeaweedFS qua S3 API (mặc định) hoặc thư mục cục bộ (STORAGE_BACKEND=local).

Đổi sang AWS S3 chỉ cần đổi S3_ENDPOINT_URL và khóa truy cập.

VỊ TRÍ TRONG LUỒNG:
  Ghi: _store_uploads() (bệnh án), ingest_documents() (tài liệu nguồn).
  Đọc: DocumentAgent.handle(), document_content(). Xóa: delete_session().
"""

import logging
from pathlib import Path
from typing import Optional, Protocol

from src.config import settings

log = logging.getLogger(__name__)


class ObjectStorage(Protocol):
    """Khuôn chung mà cả hai kiểu lưu trữ bên dưới phải có: put ghi, get đọc, delete xóa, presigned_url link tạm."""
    def put(self, bucket: str, key: str, data: bytes, content_type: str) -> None: ...
    def get(self, bucket: str, key: str) -> bytes: ...
    def delete(self, bucket: str, key: str) -> None: ...
    def presigned_url(self, bucket: str, key: str, expires_s: int = 300) -> Optional[str]: ...


class S3Storage:
    """Lưu qua giao thức S3 (SeaweedFS chạy trên máy, hoặc AWS S3)."""
    def __init__(self):
        """Mở kết nối S3 theo cấu hình. `_ready` nhớ các bucket đã kiểm tra để khỏi hỏi lại."""
        import boto3
        from botocore.config import Config

        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=Config(s3={"addressing_style": "path"}, signature_version="s3v4",
                          retries={"max_attempts": 3}),
        )
        self._ready: set = set()

    def _ensure_bucket(self, bucket: str) -> None:
        """Bucket chưa có thì tạo; riêng bucket bệnh án thì hẹn tự xóa. Gọi bởi: put()."""
        if bucket in self._ready:
            return
        from botocore.exceptions import ClientError
        try:
            self.client.head_bucket(Bucket=bucket)
        except ClientError:
            self.client.create_bucket(Bucket=bucket)
            if bucket == settings.s3_bucket_uploads:
                self._apply_upload_lifecycle(bucket)
        self._ready.add(bucket)

    def _apply_upload_lifecycle(self, bucket: str) -> None:
        """Tự xóa bệnh án sau UPLOAD_TTL_DAYS ngày (nếu backend S3 hỗ trợ lifecycle). Gọi bởi: _ensure_bucket()."""
        try:
            self.client.put_bucket_lifecycle_configuration(
                Bucket=bucket,
                LifecycleConfiguration={"Rules": [{
                    "ID": "expire-uploads", "Status": "Enabled", "Filter": {"Prefix": ""},
                    "Expiration": {"Days": settings.upload_ttl_days},
                }]},
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Không đặt được lifecycle cho bucket %s: %s", bucket, exc)

    def put(self, bucket: str, key: str, data: bytes, content_type: str) -> None:
        """Ghi một file."""
        self._ensure_bucket(bucket)
        self.client.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, bucket: str, key: str) -> bytes:
        """Đọc toàn bộ một file."""
        return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()

    def delete(self, bucket: str, key: str) -> None:
        """Xóa một file."""
        self.client.delete_object(Bucket=bucket, Key=key)

    def presigned_url(self, bucket: str, key: str, expires_s: int = 300) -> Optional[str]:
        """Link tải tạm thời, hết hạn sau expires_s giây. Hiện chưa nơi nào gọi."""
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_s)


class LocalStorage:
    """Lưu vào thư mục trên máy, dùng khi không có SeaweedFS (STORAGE_BACKEND=local)."""
    def __init__(self, root: Path = settings.local_storage_dir):
        """root: thư mục gốc chứa mọi bucket."""
        self.root = root

    def _path(self, bucket: str, key: str) -> Path:
        """Đường dẫn thật của một file; từ chối khóa kiểu "../.." trỏ ra ngoài thư mục gốc. Gọi bởi: put(), get(),
        delete().
        """
        path = (self.root / bucket / key).resolve()
        if not str(path).startswith(str(self.root.resolve())):
            raise ValueError("Đường dẫn không hợp lệ")
        return path

    def put(self, bucket: str, key: str, data: bytes, content_type: str) -> None:
        """Ghi một file, tự tạo thư mục."""
        path = self._path(bucket, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, bucket: str, key: str) -> bytes:
        """Đọc một file."""
        return self._path(bucket, key).read_bytes()

    def delete(self, bucket: str, key: str) -> None:
        """Xóa một file; không có thì thôi."""
        self._path(bucket, key).unlink(missing_ok=True)

    def presigned_url(self, bucket: str, key: str, expires_s: int = 300) -> Optional[str]:
        """Lưu trên máy thì không có link tạm."""
        return None


_storage: Optional[ObjectStorage] = None


def get_storage() -> ObjectStorage:
    """Trả về nơi lưu trữ theo cấu hình, tạo một lần rồi dùng chung.

    Gọi bởi: _store_uploads(), document_content(), delete_session(), DocumentAgent.handle(), ingest_documents().
    """
    global _storage
    if _storage is None:
        _storage = LocalStorage() if settings.storage_backend == "local" else S3Storage()
    return _storage
