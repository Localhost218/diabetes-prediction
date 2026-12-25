"""
Hệ thống 9 tác tử thông minh (Orchestrator + 8 tác tử chuyên biệt).

  orchestrator.py            điều phối: đọc file này trước tiên
  conversation_agent.py      bóc chỉ số từ tin nhắn          clarification_agent.py  hỏi lại khi mơ hồ
  document_agent.py          bóc chỉ số từ file tải lên       prediction_agent.py     mô hình ML/DL
  knowledge_agent.py         RAG + đồ thị tri thức            consensus_critic_agent.py  hội đồng tranh biện
  treatment_rl_agent.py      gợi ý can thiệp (Q-learning)     response_agent.py       viết câu trả lời
Mỗi file có một lớp tác tử với hàm handle() là điểm vào; các tác tử không import lẫn nhau, chỉ gửi thư.
"""
from src.agents.orchestrator import OrchestratorAgent
__all__ = ["OrchestratorAgent"]
