"""
Giao thức truyền thông Đa Tác Tử (Agent Communication & Message Bus)
Chuẩn theo Mục 5.2 Slide Developing Multiagent Systems (Intelligent System Development)

Các tác tử KHÔNG gọi hàm của nhau. Mọi tương tác đi qua MessageBus bằng AgentMessage có
performative theo tinh thần FIPA-ACL (REQUEST, INFORM, CHALLENGE, RESPONSE, FAILURE).
Bus định tuyến tin theo `receiver`, gọi `handle()` của tác tử nhận và ghi toàn bộ hội thoại
(audit trail) theo `conversation_id` — mỗi lượt chat là một conversation.

VỊ TRÍ TRONG LUỒNG:
  Gọi bởi: mọi tác tử, qua self.ask(...).
  Một lần gửi thư đi như sau:
    A.ask("B", "LOẠI_THƯ", payload) → tạo AgentMessage → MessageBus.send() → ghi nhật ký → B.handle(thư)
      → B.reply(...) tạo thư trả lời → MessageBus ghi nhật ký → trả về cho A
  Đi tiếp: handle() của tác tử nhận (src/agents/*.py); bản ghi thư → stream_sink → giao diện, và → bảng agent_messages.
  Thêm tác tử mới: kế thừa BaseAgent, đặt `name`, `handles`, viết handle() rồi tạo nó trong OrchestratorAgent.
"""

import logging
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)

PERFORMATIVES = {"REQUEST", "INFORM", "CHALLENGE", "RESPONSE", "FAILURE"}

# Nơi nhận thông điệp ngay khi bus ghi nhận (để giao diện hiện "suy luận" trực tiếp). Đặt theo từng lượt chat;
# các task con tạo bằng asyncio.gather thừa hưởng context nên mọi thông điệp của lượt đó đều đi qua đây.
stream_sink: ContextVar[Optional[Callable[["AgentMessage"], None]]] = ContextVar("stream_sink", default=None)


@dataclass
class AgentMessage:
    """Một lá thư giữa hai tác tử.

    performative = mục đích (nhờ làm, báo tin, chất vấn...); msg_type = việc cụ thể (PREDICT_RISK...);
    payload = dữ liệu; conversation_id = mã của lượt chat; in_reply_to = thư này trả lời thư nào.
    """
    sender: str
    receiver: str
    performative: str
    msg_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    conversation_id: str = ""
    in_reply_to: Optional[str] = None
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))
    elapsed_ms: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Thư → dict để lưu DB và gửi giao diện. Gọi bởi: on_message() trong routes_chat.py, pop_transcript()."""
        return {
            "message_id": self.message_id,
            "conversation_id": self.conversation_id,
            "in_reply_to": self.in_reply_to,
            "sender": self.sender,
            "receiver": self.receiver,
            "performative": self.performative,
            "msg_type": self.msg_type,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "elapsed_ms": self.elapsed_ms,
        }


class BaseAgent:
    """Lớp cơ sở cho mọi tác tử: tự đăng ký vào bus, nhận tin qua handle(), gửi tin qua ask()."""

    name: str = "BaseAgent"
    handles: set = set()

    def __init__(self, bus: "MessageBus"):
        """Mỗi tác tử khi được tạo ra thì tự ghi tên vào tổng đài."""
        self.bus = bus
        bus.register(self)

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Điểm vào của tác tử, lớp con PHẢI viết lại. Chỉ MessageBus.send() được gọi hàm này."""
        raise NotImplementedError

    def reply(self, msg: AgentMessage, msg_type: str, payload: Dict[str, Any],
              performative: str = "INFORM") -> AgentMessage:
        """Tạo thư trả lời: tự đảo người gửi/nhận, giữ nguyên mã lượt chat và gắn in_reply_to.

        Chỉ tạo thư chứ không gửi; thư được `return` từ handle() về cho MessageBus.send().
        Gọi bởi: handle() của mọi tác tử, và send() khi phải báo lỗi thay.
        """
        return AgentMessage(
            sender=self.name, receiver=msg.sender, performative=performative, msg_type=msg_type,
            payload=payload, conversation_id=msg.conversation_id, in_reply_to=msg.message_id,
        )

    async def ask(self, receiver: str, msg_type: str, payload: Dict[str, Any], conversation_id: str,
                  performative: str = "REQUEST") -> AgentMessage:
        """Gửi thư cho tác tử khác và chờ trả lời.

        Gọi bởi: OrchestratorAgent.run_turn() (REQUEST) và ConsensusCriticAgent.handle() (CHALLENGE).
        Gọi tới: MessageBus.send(). Hai lời gọi ask() đặt trong asyncio.gather thì chạy song song.
        """
        return await self.bus.send(AgentMessage(
            sender=self.name, receiver=receiver, performative=performative, msg_type=msg_type,
            payload=payload, conversation_id=conversation_id,
        ))


class MessageBus:
    """Kênh truyền thông trung tâm: định tuyến tin nhắn và lưu audit trail theo từng conversation."""

    def __init__(self):
        """agents: tên → tác tử (danh bạ). transcripts: mã lượt chat → các thư của lượt đó (nhật ký)."""
        self.agents: Dict[str, BaseAgent] = {}
        self.transcripts: Dict[str, List[AgentMessage]] = {}

    def register(self, agent: BaseAgent) -> None:
        """Ghi tác tử vào danh bạ. Gọi bởi: BaseAgent.__init__()."""
        self.agents[agent.name] = agent

    def _record(self, msg: AgentMessage) -> None:
        """Ghi thư vào nhật ký, và báo ngay cho giao diện nếu lượt này đang stream.

        Gọi bởi: send(), hai lần cho mỗi lượt hỏi đáp (thư đi, thư về).
        Đi tiếp: sink = on_message() trong routes_chat.py _stream().
        """
        self.transcripts.setdefault(msg.conversation_id, []).append(msg)
        sink = stream_sink.get()
        if sink is not None:
            try:
                sink(msg)
            except Exception:  # noqa: BLE001 — lỗi ở phía hiển thị không được làm hỏng lượt hội chẩn
                log.exception("stream_sink lỗi")

    async def send(self, msg: AgentMessage) -> AgentMessage:
        """Chuyển một thư tới đúng người nhận và trả về thư trả lời.

        Không bao giờ ném lỗi của tác tử ra ngoài: tác tử hỏng thì người gửi nhận được thư FAILURE và tự quyết định
        tiếp.
        Gọi bởi: BaseAgent.ask(). Gọi tới: _record(), rồi handle() của tác tử nhận.
        """
        if msg.performative not in PERFORMATIVES:
            raise ValueError(f"Performative không hợp lệ: {msg.performative}")
        self._record(msg)
        agent = self.agents.get(msg.receiver)
        started = time.perf_counter()
        # Ba trường hợp: không có tác tử tên đó | tác tử không nhận loại thư này | gửi được bình thường.
        if agent is None:
            reply = AgentMessage(sender="MessageBus", receiver=msg.sender, performative="FAILURE",
                                 msg_type="UNKNOWN_RECEIVER", payload={"error": msg.receiver},
                                 conversation_id=msg.conversation_id, in_reply_to=msg.message_id)
        elif msg.msg_type not in agent.handles:
            reply = agent.reply(msg, "NOT_UNDERSTOOD", {"error": f"{agent.name} không xử lý {msg.msg_type}"},
                                performative="FAILURE")
        else:
            try:
                reply = await agent.handle(msg)
            except Exception as exc:  # noqa: BLE001 — lỗi của một tác tử không làm sập cả hội đồng
                log.exception("Tác tử %s lỗi khi xử lý %s", agent.name, msg.msg_type)
                reply = agent.reply(msg, f"{msg.msg_type}_FAILED", {"error": f"{type(exc).__name__}: {exc}"},
                                    performative="FAILURE")
        reply.elapsed_ms = int((time.perf_counter() - started) * 1000)
        self._record(reply)
        return reply

    def pop_transcript(self, conversation_id: str) -> List[Dict[str, Any]]:
        """Lấy nhật ký của một lượt và xóa khỏi bộ nhớ.

        Gọi bởi: OrchestratorAgent._finish(). Đi tiếp: routes_chat.py lưu vào bảng agent_messages.
        """
        return [m.to_dict() for m in self.transcripts.pop(conversation_id, [])]
