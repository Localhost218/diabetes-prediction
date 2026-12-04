"""
Lớp trừu tượng LLM: các agent chỉ gọi `llm.parse(...)` / `llm.generate(...)`.
Chỉ dùng một server OpenAI-compatible (vLLM, OPENAI_BASE_URL/OPENAI_MODEL trong .env).
Server lỗi hoặc chưa cấu hình → trả về `None` để từng agent chuyển sang nhánh dự phòng bằng luật.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import List, Optional, Type, TypeVar, Union

import httpx
from pydantic import BaseModel

from src.config import settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class Blob:
    """Dữ liệu nhị phân gửi kèm prompt (ảnh, PDF, audio)."""
    data: bytes
    mime_type: str


Part = Union[str, Blob]


def _extract_json_str(raw: str) -> str:
    """Tách khối JSON hợp lệ đầu tiên từ đầu ra văn bản của mô hình."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class LLMClient:
    _remote_down_until = 0.0  # server chập chờn: lỗi một lần thì bỏ qua 60 s, đi thẳng nhánh luật, khỏi chờ timeout mỗi câu

    def __init__(self):
        self.provider = "openai"
        self.model = settings.openai_model
        self.enabled = settings.llm_enabled and bool(settings.openai_base_url)

    async def parse(self, system: str, parts: List[Part], schema: Type[T]) -> Optional[T]:
        """Sinh JSON theo schema Pydantic. Trả về None nếu không dùng được LLM."""
        raw = await self._chat(system, parts, schema) if self.enabled else None
        if not raw:
            return None
        try:
            return schema.model_validate_json(_extract_json_str(raw))
        except Exception as exc:  # noqa: BLE001
            log.warning("Server LLM trả JSON không hợp lệ: %s", exc)
            return None

    async def generate(self, system: str, parts: List[Part], max_tokens: int = 1024) -> Optional[str]:
        """Sinh văn bản tự do. Trả về None nếu không dùng được LLM."""
        text = await self._chat(system, parts, max_tokens=max_tokens) if self.enabled else None
        return text.strip() if text else None

    async def _chat(self, system: str, parts: List[Part], schema: Optional[Type[BaseModel]] = None,
                    max_tokens: int = 1024) -> Optional[str]:
        # dữ liệu nhị phân (ảnh/PDF/audio) không gửi lên server: agent dùng OCR/luật
        if time.monotonic() < LLMClient._remote_down_until or any(isinstance(p, Blob) for p in parts):
            return None
        payload = {
            "model": settings.openai_model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "\n\n".join(p for p in parts if isinstance(p, str))}],
            "temperature": 0.2, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # Qwen3.x: tắt <think> để trả lời ngay
        }
        if schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        try:
            # kết nối hỏng thì bỏ sau 5 s (server chập chờn), còn sinh chữ được chờ đủ OPENAI_TIMEOUT_S
            async with httpx.AsyncClient(timeout=httpx.Timeout(settings.openai_timeout_s, connect=5)) as client:
                resp = await client.post(f"{settings.openai_base_url.rstrip('/')}/chat/completions", json=payload,
                                         headers={"Authorization": f"Bearer {settings.openai_api_key}"})
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            LLMClient._remote_down_until = time.monotonic() + 60
            log.warning("Server LLM %s lỗi (%s: %s), dùng nhánh luật trong 60 s tới",
                        settings.openai_base_url, type(exc).__name__, exc)
            return None


llm = LLMClient()
