"""
Pipeline nạp tri thức (khối PDF/Web → KB trên sơ đồ):

  file .md/.txt/.pdf/.html hoặc URL
    → lưu bản gốc lên SeaweedFS (bucket KB)
    → trích văn bản → chia đoạn theo mục
    → nội dung đoạn vào DB quan hệ (kb_chunks, có chỉ mục full-text)
    → embedding → Qdrant (hoặc pgvector)
    → bộ ba tri thức (tuyển chọn thủ công + trích bằng LLM nếu bật) → Neo4j (hoặc Apache AGE)

Chạy lại an toàn: tài liệu không đổi (cùng sha256 và cùng mô hình embedding) sẽ được bỏ qua.

VỊ TRÍ TRONG LUỒNG (chạy bằng tay, KHÔNG chạy trong lúc chat):
  Gọi bởi: scripts/ingest_kb.py main():
    discover_sources() (+ load_url()) → ingest_documents() → rebuild_graph()
  Đi tiếp: dữ liệu nằm sẵn trong SQLite, Qdrant, Neo4j; lúc chat KnowledgeAgent._search() và _graph() đọc ra.
"""

import asyncio
import hashlib
import html
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import delete, select

from src.config import settings
from src.knowledge.embedder import get_embedder
from src.storage.db import session_scope
from src.storage.graph_store import get_graph_store
from src.storage.models import KbChunk, KbDocument
from src.storage.object_storage import get_storage
from src.storage.vector_store import get_vector_store

log = logging.getLogger(__name__)

CURATED_TRIPLES = settings.kb_sources_dir / "curated_triples.json"
MAX_CHUNK_CHARS = 1200
EMBED_WINDOW_CHARS = 350  # MiniLM chỉ đọc 128 token đầu; dài hơn thì phần sau của đoạn không được embed
EMBED_WINDOW_OVERLAP = 50


@dataclass
class SourceDoc:
    """Một tài liệu nguồn đã đọc xong: thông tin trích dẫn, bản gốc, và các đoạn (tiêu đề, nội dung)."""
    id: str
    title: str
    source: str
    url: Optional[str]
    raw: bytes
    ext: str
    sections: List[Tuple[str, str]] = field(default_factory=list)  # (heading, content)

    @property
    def sha256(self) -> str:
        """Dấu vân tay của bản gốc; không đổi nghĩa là khỏi nạp lại. Gọi bởi: ingest_documents()."""
        return hashlib.sha256(self.raw).hexdigest()


# ------------------------------------------------------------------ đọc nguồn
def _slug(name: str) -> str:
    """Tên file hoặc URL → mã tài liệu chỉ gồm chữ thường, số và dấu gạch. Gọi bởi: load_markdown(), load_pdf(),
    load_html().
    """
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:90] or "doc"


def _split_markdown(body: str) -> List[Tuple[str, str]]:
    """Chia Markdown theo tiêu đề "## ": mỗi mục là một đoạn. Gọi bởi: load_markdown()."""
    sections, heading, buf = [], None, []
    for line in body.splitlines():
        if line.startswith("## "):
            if heading and "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    if heading and "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _split_plain(text: str, title: str) -> List[Tuple[str, str]]:
    """Chia văn bản không có tiêu đề mục thành các đoạn ~MAX_CHUNK_CHARS theo ranh giới đoạn văn.

    Gọi bởi: load_markdown() (khi không có mục "##"), load_pdf(), load_html().
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paragraphs:
        if buf and len(buf) + len(p) > MAX_CHUNK_CHARS:
            chunks.append(buf)
            buf = buf[-200:]  # chồng lấp để không cắt ngang ý
        buf = f"{buf}\n\n{p}".strip()
    if buf:
        chunks.append(buf)
    return [(f"{title} — phần {i + 1}", c) for i, c in enumerate(chunks)]


def load_markdown(path: Path) -> SourceDoc:
    """Đọc .md/.txt; phần đầu file giữa hai dòng "---" là id, tiêu đề, nguồn, link. Gọi bởi: discover_sources()."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    meta, body = {}, text
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = text[m.end():]
    doc = SourceDoc(id=meta.get("id", _slug(path.stem)), title=meta.get("title", path.stem),
                    source=meta.get("source", path.name), url=meta.get("url"), raw=raw, ext=".md")
    doc.sections = _split_markdown(body) or _split_plain(body, doc.title)
    return doc


def load_pdf(path_or_bytes, name: str) -> SourceDoc:
    """Đọc PDF (từ file hoặc từ dữ liệu tải về) → SourceDoc. Gọi bởi: discover_sources(), load_url()."""
    import pymupdf as fitz
    raw = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    with fitz.open(stream=raw, filetype="pdf") as pdf:
        title = (pdf.metadata or {}).get("title") or name
        text = "\n\n".join(page.get_text() for page in pdf)
    doc = SourceDoc(id=_slug(Path(name).stem), title=title, source=name, url=None, raw=raw, ext=".pdf")
    doc.sections = _split_plain(text, title)
    return doc


def _html_to_text(raw_html: str) -> Tuple[str, str]:
    """HTML → (tiêu đề, chữ): bỏ script, menu, chân trang rồi bỏ mọi thẻ. Gọi bởi: load_html()."""
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.S | re.I)
    body = re.sub(r"<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    body = re.sub(r"<(br|p|div|li|h[1-6]|tr)[^>]*>", "\n\n", body, flags=re.I)
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    body = re.sub(r"[ \t]+", " ", body)
    return (html.unescape(title_m.group(1).strip()) if title_m else ""), body


def load_html(raw: bytes, name: str, url: Optional[str] = None) -> SourceDoc:
    """Trang web đã tải → SourceDoc. Gọi bởi: discover_sources(), load_url(). Gọi tới: _html_to_text(),
    _split_plain().
    """
    title, text = _html_to_text(raw.decode("utf-8", errors="ignore"))
    doc = SourceDoc(id=_slug(Path(name).stem if not url else url.split("//")[-1]), title=title or name,
                    source=url or name, url=url, raw=raw, ext=".html")
    doc.sections = _split_plain(text, doc.title)
    return doc


def load_url(url: str) -> SourceDoc:
    """Tải một địa chỉ web rồi đọc theo loại (PDF hoặc HTML). Gọi bởi: scripts/ingest_kb.py với --url."""
    import httpx
    response = httpx.get(url, follow_redirects=True, timeout=30, headers={"User-Agent": "DiabetesPrediction-KB-Ingest/1.0"})
    response.raise_for_status()
    if "pdf" in response.headers.get("content-type", ""):
        doc = load_pdf(response.content, url.rsplit("/", 1)[-1] or "document.pdf")
        doc.url, doc.source = url, url
        return doc
    return load_html(response.content, url, url)


def discover_sources(directory: Path) -> List[SourceDoc]:
    """Đọc mọi tài liệu trong thư mục kb_sources, bổ sung tiêu đề/link từ sources.json.

    Gọi bởi: scripts/ingest_kb.py. Gọi tới: load_markdown(), load_pdf(), load_html().
    """
    # PDF/HTML/TXT không có front-matter như .md → khai id, tiêu đề, nguồn, link gốc trong sources.json
    manifest_path = directory / "sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    docs = []
    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix in (".md", ".txt"):
            doc = load_markdown(path)
        elif suffix == ".pdf":
            doc = load_pdf(path, path.name)
        elif suffix in (".html", ".htm"):
            doc = load_html(path.read_bytes(), path.name)
        else:
            continue
        meta = manifest.get(path.name)
        if meta:
            doc.id, doc.source, doc.url = meta.get("id", doc.id), meta.get("source", doc.source), meta.get("url", doc.url)
            if meta.get("title"):
                doc.sections = [(h.replace(doc.title, meta["title"], 1), c) for h, c in doc.sections]
                doc.title = meta["title"]
        docs.append(doc)
    return docs


# ------------------------------------------------------------------ nạp vào KB
def _windows(text: str) -> List[str]:
    """Cắt đoạn thành các cửa sổ chồng lấp vừa giới hạn token của mô hình embedding, không cắt giữa từ. Gọi bởi:
    embed_sections().
    """
    out, start = [], 0
    while True:
        end = min(len(text), start + EMBED_WINDOW_CHARS)
        if end < len(text):
            space = text.rfind(" ", start + EMBED_WINDOW_CHARS // 2, end)
            end = space if space > 0 else end
        out.append(text[start:end])
        if end >= len(text):
            return out
        start = end - EMBED_WINDOW_OVERLAP


def embed_sections(embedder, sections: List[Tuple[str, str]]) -> List[List[float]]:
    """Mỗi đoạn một vector = trung bình vector (đã chuẩn hóa) của các cửa sổ, để toàn bộ nội dung đều được embed.

    Tiêu đề mục được ghép vào đầu mỗi cửa sổ để vector biết đoạn đó nói về chủ đề gì.
    Gọi bởi: ingest_documents(). Gọi tới: _windows(), embed().
    """
    windows = [(i, f"{heading}. {w}") for i, (heading, content) in enumerate(sections) for w in _windows(content)]
    if not windows:
        return []
    vectors = np.asarray(embedder.embed([w for _, w in windows]), dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    pooled = np.zeros((len(sections), vectors.shape[1]))
    np.add.at(pooled, [i for i, _ in windows], vectors)
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()


CONTENT_TYPES = {".md": "text/markdown", ".pdf": "application/pdf", ".html": "text/html"}


def ingest_documents(docs: List[SourceDoc], force: bool = False) -> Dict[str, int]:
    """Nạp từng tài liệu: bản gốc → object storage, đoạn văn → kb_chunks, vector → Qdrant. Tài liệu không đổi thì bỏ
    qua.

    Trả: số tài liệu đã nạp, bỏ qua, số đoạn.
    Gọi bởi: scripts/ingest_kb.py. Gọi tới: get_embedder(), get_storage(), get_vector_store(), embed_sections().
    """
    embedder = get_embedder()
    # tên kèm cách cắt cửa sổ: đổi cách embed thì lần nạp sau tự embed lại
    model_tag = f"{embedder.name}+win{EMBED_WINDOW_CHARS}"
    storage = get_storage()
    stats = {"documents": 0, "skipped": 0, "chunks": 0}
    for doc in docs:
        with session_scope() as s:
            vstore = get_vector_store(s)
            existing = s.get(KbDocument, doc.id)
            same_model = existing is not None and s.scalar(
                select(KbChunk.embedding_model).where(KbChunk.document_id == doc.id).limit(1)) == model_tag
            if existing and existing.sha256 == doc.sha256 and same_model and vstore.has_document(doc.id) and not force:
                # nội dung không đổi → không embed lại, nhưng vẫn cập nhật tiêu đề/nguồn/link (vd. sửa link chết)
                existing.title, existing.source, existing.url = doc.title, doc.source, doc.url
                stats["skipped"] += 1
                continue

            key = f"kb-sources/{doc.id}{doc.ext}"
            try:
                storage.put(settings.s3_bucket_kb, key, doc.raw, CONTENT_TYPES.get(doc.ext, "application/octet-stream"))
            except Exception as exc:  # noqa: BLE001 — KB vẫn dùng được khi object storage tạm lỗi
                log.warning("Không lưu được bản gốc %s lên object storage: %s", doc.id, exc)
                key = None

            if existing:
                s.execute(delete(KbChunk).where(KbChunk.document_id == doc.id))
                vstore.delete_document(doc.id)
                existing.title, existing.source, existing.url, existing.sha256 = doc.title, doc.source, doc.url, doc.sha256
                existing.bucket, existing.object_key = settings.s3_bucket_kb, key
            else:
                s.add(KbDocument(id=doc.id, title=doc.title, source=doc.source, url=doc.url, sha256=doc.sha256,
                                 bucket=settings.s3_bucket_kb, object_key=key))
            s.flush()

            vectors = embed_sections(embedder, doc.sections)
            chunks = [KbChunk(document_id=doc.id, chunk_index=i, heading=heading, content=content,
                              embedding_model=model_tag)
                      for i, (heading, content) in enumerate(doc.sections)]
            s.add_all(chunks)
            s.flush()  # cần id của chunk làm point id trong Qdrant
            vstore.index_chunks(chunks, vectors)
            stats["documents"] += 1
            stats["chunks"] += len(doc.sections)
    return stats


def _chunk_lookup() -> Dict[Tuple[str, str], int]:
    """Bảng tra (mã tài liệu, tiêu đề mục) → id đoạn, để nối cạnh đồ thị với đoạn văn gốc. Gọi bởi:
    load_curated_triples().
    """
    with session_scope() as s:
        return {(d, h): cid for cid, d, h in s.execute(select(KbChunk.id, KbChunk.document_id, KbChunk.heading))}


def load_curated_triples() -> List[dict]:
    """Đọc các bộ ba soạn tay (curated_triples.json) và gắn cho mỗi bộ ba id đoạn văn làm bằng chứng (chunk_ids).

    Gọi bởi: rebuild_graph(). Gọi tới: _chunk_lookup(), _norm().
    """
    if not CURATED_TRIPLES.exists():
        return []
    lookup = _chunk_lookup()
    triples = json.loads(CURATED_TRIPLES.read_text(encoding="utf-8"))
    with session_scope() as s:
        contents = [(cid, d, _norm(c)) for cid, d, c in s.execute(select(KbChunk.id, KbChunk.document_id, KbChunk.content))]
    for t in triples:
        chunk_id = lookup.get((t["source_doc"], t.pop("section", None)))
        ids = [chunk_id] if chunk_id else []
        # "quotes": đoạn trích nguyên văn trong tài liệu gốc (PDF/web) → nối cạnh đồ thị tới đúng chunk chứa đoạn đó
        for q in t.pop("quotes", []):
            hit = next((cid for cid, d, c in contents if d == q["doc"] and _norm(q["text"]) in c), None)
            if hit is None:
                log.warning("Không tìm thấy trích dẫn trong %s: %s", q["doc"], q["text"][:60])
            else:
                ids.append(hit)
        t["chunk_ids"] = list(dict.fromkeys(ids))
    return triples


def _norm(text: str) -> str:
    """Gộp mọi khoảng trắng thành một dấu cách, để so câu trích dẫn với nội dung PDF bị ngắt dòng. Gọi bởi:
    load_curated_triples().
    """
    return re.sub(r"\s+", " ", text).strip()


async def extract_llm_triples() -> List[dict]:
    """Trích thêm bộ ba từ từng chunk bằng LLM (khi có API key).

    Gọi bởi: rebuild_graph() khi có --llm-triples. Tối đa 4 lời gọi LLM cùng lúc.
    """
    from src.llm.client import llm
    from src.llm.prompts import TRIPLE_SYSTEM, TripleList

    with session_scope() as s:
        chunks = s.execute(select(KbChunk.id, KbChunk.document_id, KbChunk.heading, KbChunk.content)).all()
    sem = asyncio.Semaphore(4)

    async def one(chunk):
        """Trích bộ ba của một đoạn, gắn luôn nguồn và id đoạn. Gọi bởi: extract_llm_triples()."""
        async with sem:
            result = await llm.parse(TRIPLE_SYSTEM, [f"Mục: {chunk.heading}\n\n{chunk.content}"], TripleList)
        return [{**t.model_dump(), "source_doc": chunk.document_id, "chunk_ids": [chunk.id]}
                for t in (result.triples if result else [])]

    results = await asyncio.gather(*(one(c) for c in chunks))
    return [t for batch in results for t in batch]


def rebuild_graph(llm_triples: bool = False) -> Dict[str, int]:
    """XÓA đồ thị cũ rồi dựng lại từ các bộ ba. Trả về số nút, số cạnh.

    Gọi bởi: scripts/ingest_kb.py. Gọi tới: load_curated_triples(), extract_llm_triples(), upsert_triples().
    """
    triples = load_curated_triples()
    if llm_triples:
        triples += asyncio.run(extract_llm_triples())
    with session_scope() as s:
        graph = get_graph_store(s)
        graph.clear()
        graph.upsert_triples(triples)
        return graph.stats()
