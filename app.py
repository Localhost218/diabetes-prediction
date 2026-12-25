"""
Diabetes Prediction — Hệ thống Chatbot Đa Tác Tử sàng lọc nguy cơ đái tháo đường (Project 01).

    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Giao diện chatbot: http://localhost:8000/   ·   Swagger: /docs

VỊ TRÍ TRONG LUỒNG:
  Chạy bởi: uvicorn (lệnh ở trên) hoặc `python app.py`.
  Khởi động: lifespan() → init_db() trong src/storage/db.py → get_orchestrator() trong src/api/deps.py.
  Có request: FastAPI chọn router theo đường dẫn
    /api/chat...                                   → src/api/routes_chat.py     (luồng chính)
    /api/sessions...                               → src/api/routes_session.py
    /health, /api/system, /api/kb, /api/consultation... → src/api/routes_system.py
    các đường dẫn còn lại                          → file tĩnh trong web/dist (giao diện đã build)
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api import routes_chat, routes_session, routes_system
from src.api.deps import get_orchestrator
from src.config import settings
from src.storage.db import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Phần trước `yield` chạy một lần lúc khởi động, phần sau (không có) chạy lúc tắt.

    Tạo bảng DB và nạp sẵn mọi mô hình, để người dùng đầu tiên không phải chờ nạp mô hình.
    Gọi bởi: FastAPI, qua tham số lifespan bên dưới.
    Gọi tới: init_db(), get_orchestrator().
    """
    init_db()
    get_orchestrator()  # nạp mô hình ML, embedding và đăng ký các tác tử ngay khi khởi động
    yield


app = FastAPI(
    title="Diabetes Prediction — Multi-Agent Diabetes Screening",
    description="Chatbot đa tác tử: Orchestrator, Conversation, Document, Prediction, Knowledge, "
                "ConsensusCritic, TreatmentRL, Response.",
    version="2.0.0",
    lifespan=lifespan,
)
# CORS: chỉ cho giao diện chạy ở cổng dev (Vite 5173) và bản desktop (tauri) gọi API từ nguồn khác.
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "tauri://localhost"],
                   allow_methods=["*"], allow_headers=["*"])

# Đăng ký các nhóm đường dẫn; từ đây mỗi request nhảy thẳng vào hàm có @router tương ứng.
app.include_router(routes_system.router)
app.include_router(routes_session.router)
app.include_router(routes_chat.router)


@app.get("/chat", include_in_schema=False)
def chat_redirect():
    """Đường dẫn cũ /chat → chuyển về trang chủ / (giao diện chat nằm ở đó)."""
    return RedirectResponse("/")


# Giao diện Diabetes Prediction (bản build của web/) — mount sau cùng để không che các route /api
if settings.frontend_dist.exists():
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
