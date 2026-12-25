"""
Cửa duy nhất để gọi mô hình ngôn ngữ (server OpenAI-compatible, ví dụ vLLM chạy Qwen).

  client.py   llm.parse() / llm.generate(): gửi prompt, nhận JSON hoặc văn bản; lỗi thì trả None
  prompts.py  mọi câu lệnh hệ thống và khuôn JSON mà LLM phải trả về
"""
from src.llm.client import Blob, LLMClient, llm
__all__ = ["Blob", "LLMClient", "llm"]
