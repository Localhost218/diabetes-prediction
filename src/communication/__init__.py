"""
Giao thức giao tiếp nội bộ giữa các tác tử (MessageBus, AgentMessage, Summary).

  message_bus.py  tổng đài: chuyển thư giữa các tác tử, ghi lại toàn bộ
  summary.py      đổi mỗi thư thành một câu tiếng Việt cho giao diện "Phòng hội chẩn"
"""
from src.communication.message_bus import AgentMessage, BaseAgent, MessageBus
__all__ = ["AgentMessage", "BaseAgent", "MessageBus"]
