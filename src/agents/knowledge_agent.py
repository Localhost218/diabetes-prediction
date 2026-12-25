"""
Tác tử Tri thức (nhánh PDF/Web → KB → RAG → Agent trên sơ đồ)

LUỒNG TỪ GIAO DIỆN XUỐNG RAG + KB (vấn đáp câu 7, 8):
  web/src/App.jsx              handleSendMessage → sendChatStream()
  web/src/services/llmService.js  fetch('/api/chat/stream')
  src/api/routes_chat.py       chat_stream → _stream → _run_turn → get_orchestrator().run_turn(...)
  src/agents/orchestrator.py   run_turn():
                                 - câu hỏi kiến thức → ask("KnowledgeAgent", "ANSWER_QUESTION")   → _answer_question()
                                 - đánh giá nguy cơ  → ask("KnowledgeAgent", "RETRIEVE_EVIDENCE") → _evidence()
                                   (chạy song song với PredictionAgent bằng asyncio.gather)
  src/communication/message_bus.py  MessageBus.send() → KnowledgeAgent.handle()   ← điểm vào của file này
  Trong file này:
    _search()  = RAG văn bản: Qdrant (vector) + SQLite FTS5 (từ khóa), gộp bằng RRF
    _graph()   = KB đồ thị: Neo4j (chính là nội dung data/output/kb/db_diabet.cypher), duyệt 1–2 bước
    chunk_ids trên mỗi cạnh đồ thị = cầu nối KB → RAG (lấy lại đoạn văn gốc trong PDF/web làm bằng chứng)

  - Đối chiếu xét nghiệm với tiêu chuẩn ADA 2024 / QĐ 5481/QĐ-BYT
  - Vector RAG: hybrid search (Qdrant + full-text) (Chương 5)
  - GraphRAG: duyệt đồ thị tri thức Neo4j từ các yếu tố nguy cơ của bệnh nhân (Chương 5)
  Đi tiếp: _search() → src/knowledge/embedder.py + src/storage/vector_store.py; _graph() → src/storage/graph_store.py;
           bằng chứng về Orchestrator → ConsensusCriticAgent → ResponseAgent.
"""

import asyncio
from collections import Counter
from typing import Any, Dict, List

from src.communication.message_bus import AgentMessage, BaseAgent
from src.knowledge.clinical_criteria import evaluate_glycemia, graph_entities
from src.knowledge.embedder import get_embedder
from src.knowledge.entity_linking import link_entities
from src.schemas.patient_profile import PatientProfile
from src.storage.db import session_scope
from src.storage.graph_store import get_graph_store
from src.storage.vector_store import get_vector_store

# Tên quan hệ trong Neo4j → cụm từ tiếng Việt, để in đường suy luận cho người đọc.
RELATION_VI = {"HAS_RISK_FACTOR": "có yếu tố nguy cơ", "DIAGNOSED_BY": "chẩn đoán bằng", "CAUSES": "gây/dẫn tới",
               "SCREENED_BY": "tầm soát bằng", "TREATED_BY": "điều trị/can thiệp bằng",
               "CONTRAINDICATED_IN": "chống chỉ định khi", "PREVENTED_BY": "dự phòng bằng"}


class KnowledgeAgent(BaseAgent):
    """Tác tử tra cứu: trả bằng chứng kèm nguồn, không tự kết luận nguy cơ."""
    name = "KnowledgeAgent"
    handles = {"RETRIEVE_EVIDENCE", "ANSWER_QUESTION", "CHALLENGE_VERIFY_CRITERIA", "CHALLENGE_SCREENING_PLAN"}

    def __init__(self, bus):
        """Nạp sẵn mô hình embedding (dùng cho mọi lần _search())."""
        super().__init__(bus)
        self.embedder = get_embedder()

    async def handle(self, msg: AgentMessage) -> AgentMessage:
        """Điểm vào: chọn hàm theo loại thư.

        RETRIEVE_EVIDENCE → _evidence(); ANSWER_QUESTION → _answer_question();
        CHALLENGE_SCREENING_PLAN → _screening_plan(); CHALLENGE_VERIFY_CRITERIA → _verify_criteria().
        Gọi bởi: MessageBus.send().
        """
        # ĐIỂM VÀO: MessageBus gọi hàm này với thư do Orchestrator / ConsensusCriticAgent gửi.
        # Truy vấn DB là đồng bộ nên chạy trong thread (asyncio.to_thread) để không chặn các tác tử chạy song song.
        if msg.msg_type == "RETRIEVE_EVIDENCE":  # lượt đánh giá nguy cơ: bằng chứng theo hồ sơ bệnh nhân
            return self.reply(msg, "CLINICAL_EVIDENCE", await asyncio.to_thread(self._evidence, msg.payload))
        if msg.msg_type == "ANSWER_QUESTION":  # câu hỏi kiến thức chung ("HbA1c bao nhiêu là tiền ĐTĐ?")
            return self.reply(msg, "KNOWLEDGE_PASSAGES", await asyncio.to_thread(self._answer_question, msg.payload["question"]))
        # Hai loại còn lại là CHALLENGE của hội đồng tranh biện → trả RESPONSE
        if msg.msg_type == "CHALLENGE_SCREENING_PLAN":
            return self.reply(msg, "CHALLENGE_RESPONSE", await asyncio.to_thread(self._screening_plan, msg.payload),
                              "RESPONSE")
        return self.reply(msg, "CHALLENGE_RESPONSE", await asyncio.to_thread(self._verify_criteria, msg.payload),
                          "RESPONSE")

    def _answer_question(self, question: str) -> Dict[str, Any]:
        """Câu hỏi kiến thức: RAG văn bản + GraphRAG từ các thực thể nhắc tới trong câu hỏi.

        Trả: {passages, citations, graph_rag}.
        Gọi bởi: handle(). Gọi tới: _search(), link_entities(), _graph(), _citations().
        Đi tiếp: ResponseAgent (COMPOSE_KNOWLEDGE_ANSWER) viết câu trả lời từ các đoạn này.
        """
        passages = self._search(question, 5)                 # 1) RAG: 5 đoạn văn liên quan nhất
        matched_entities = link_entities(question)           # 2) "metformin", "béo phì"… → tên nút trong Neo4j
        graph = self._graph(matched_entities) if matched_entities else {"start_entities": [], "paths": [], "edges": [], "linked_chunks": []}
        # 3) Bổ sung đoạn văn gốc mà các cạnh đồ thị trỏ tới (chunk_ids), bỏ trùng, tối đa 6 đoạn
        seen = {p["chunk_id"] for p in passages}
        for c in graph.get("linked_chunks", []):
            if c["chunk_id"] not in seen and len(passages) < 6:
                seen.add(c["chunk_id"])
                passages.append({**c, "score": 0.01})
        return {
            "passages": passages,
            "citations": _citations(passages),
            "graph_rag": {k: v for k, v in graph.items() if k != "linked_chunks"},
        }

    # ------------------------------------------------------------------
    def _search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """RAG văn bản (hybrid search) trên 1.137 đoạn của 56 tài liệu KB (PDF QĐ 5481 + Vinmec + Long Châu + ADA…).

        Gọi bởi: _answer_question(), _evidence(), _verify_criteria(), _screening_plan(), và kb_search() ở tab Tri thức.
        Gọi tới: embed(), get_vector_store(), hybrid_search().
        """
        vec = self.embedder.embed([query])[0]                # nhúng câu truy vấn: paraphrase-multilingual-MiniLM-L12-v2
        with session_scope() as s:
            # Qdrant (vector, cosine) + SQLite FTS5 (BM25 từ khóa) → gộp Reciprocal Rank Fusion (vector_store.py)
            rows = get_vector_store(s).hybrid_search(query, vec, k=k)
        return [{"chunk_id": r["id"], "document_id": r["document_id"], "title": r["title"], "heading": r["heading"],
                 "source": r["source"], "url": r["url"], "content": r["content"],
                 "score": round(float(r["score"]), 4)} for r in rows]

    def _graph(self, entities: List[str]) -> Dict[str, Any]:
        """GraphRAG trên đồ thị tri thức Neo4j (69 nút, 104 cạnh — bản xuất là data/output/kb/db_diabet.cypher).

        Nhận: tên các nút xuất phát. Trả: {paths, edges, recommendations, linked_chunks...}.
        Gọi bởi: _answer_question(), _evidence(). Gọi tới: neighborhood(), chunks_by_ids(), _tails().
        Đi tiếp: recommendations["contraindications"] được TreatmentRLAgent đọc để ghi lưu ý chống chỉ định.
        """
        with session_scope() as s:
            # Cypher: MATCH p = (s)-[*1..2]-(t) WHERE s.name IN $names  (graph_store.py: neighborhood)
            edges = get_graph_store(s).neighborhood(entities, max_hops=2, limit=60)
            # CẦU NỐI KB → RAG: mỗi cạnh lưu chunk_ids = đoạn văn gốc chứa trích dẫn của cạnh đó
            # đoạn được nhiều cạnh 1 bước trỏ tới nhất xếp trước (không lấy theo id nhỏ nhất)
            chunk_ids = [c for c, _ in Counter(c for e in edges if e["hops"] == 1 for c in e["chunk_ids"]).most_common(6)]
            chunks = get_vector_store(s).chunks_by_ids(chunk_ids)
        # Đọc khuyến nghị trực tiếp từ loại cạnh: tầm soát, can thiệp, thuốc, biến chứng, chống chỉ định
        recommendations = {
            "screenings": _tails(edges, "SCREENED_BY"),
            "interventions": _tails(edges, "TREATED_BY", {"Intervention"}) + _tails(edges, "PREVENTED_BY"),
            "drug_classes": _tails(edges, "TREATED_BY", {"Drug"}),
            "complications": _tails(edges, "CAUSES", {"Complication"}),
            "contraindications": [f"{e['head']} chống chỉ định khi {e['tail']}" for e in edges
                                  if e["relation"] == "CONTRAINDICATED_IN" and e["tail"] in entities],
        }
        return {
            "start_entities": entities,
            "paths": [f"{e['head']} —{RELATION_VI[e['relation']]}→ {e['tail']}" for e in edges[:25]],
            "edges": edges,
            "recommendations": recommendations,
            "linked_chunks": [{"chunk_id": c["id"], "document_id": c["document_id"], "title": c["title"],
                               "heading": c["heading"], "source": c["source"], "url": c["url"],
                               "content": c["content"]} for c in chunks],
        }

    def _evidence(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Lượt đánh giá nguy cơ: đối chiếu ADA + GraphRAG từ yếu tố nguy cơ của bệnh nhân + RAG văn bản.

        Trả: {glycemia, graph_rag, passages, citations}.
        Gọi bởi: handle(). Gọi tới: evaluate_glycemia(), graph_entities(), _graph(), _search(), _citations().
        Đi tiếp: glycemia["status"] là căn cứ chính của hội đồng khi phân mức nguy cơ (_conclude()).
        """
        profile = PatientProfile.model_validate(payload["profile"])
        glycemia = evaluate_glycemia(profile)                # 1) so xét nghiệm với ngưỡng ADA 2024 / QĐ 5481
        entities = graph_entities(profile, glycemia["status"])  # 2) hồ sơ → nút xuất phát ("Thừa cân/béo phì", "Tuổi ≥ 35"…)
        graph = self._graph(entities)                        # 3) duyệt đồ thị Neo4j từ các nút đó

        # 4) RAG văn bản với truy vấn ghép từ tình trạng đường huyết + yếu tố nguy cơ
        query_terms = [glycemia["status_vi"]] + [f["test"] for f in glycemia["findings"]] + entities[:5]
        if glycemia["status"] in ("unknown", "normal"):
            query_terms.append("sàng lọc yếu tố nguy cơ")
        passages = self._search(" ".join(query_terms), 4)

        # Gộp đoạn văn từ vector RAG và từ đồ thị, bỏ trùng
        seen, merged = set(), []
        for p in passages + graph["linked_chunks"]:
            if p["chunk_id"] not in seen:
                seen.add(p["chunk_id"])
                merged.append(p)

        return {
            "glycemia": glycemia,
            "graph_rag": {k: v for k, v in graph.items() if k != "linked_chunks"},
            "passages": merged[:6],
            "citations": _citations(merged[:6]),
        }

    def _verify_criteria(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Trả lời chất vấn "đã đủ tiêu chí chẩn đoán chưa?": một kết quả bất thường thì cần xét nghiệm lại, hai thì đủ.

        Trả: {position, statement, citation}.
        Gọi bởi: handle(). Gọi tới: _search(), _citations().
        Đi tiếp: _apply_response() trong consensus_critic_agent.py đổi cờ confirmation_required theo `position`.
        """
        glycemia = payload["glycemia"]
        passages = self._search("cần xác nhận lại kết quả hai xét nghiệm bất thường chẩn đoán", 2)
        rule = next((p for p in passages if "xác nhận" in (p["heading"] or "").lower()), passages[0] if passages else None)
        abnormal = [f"{f['test']} {f['value']:g} {f['unit']}" for f in glycemia["findings"] if f["status"] == "diabetes_range"]
        return {
            "position": "confirmation_required" if glycemia["needs_confirmation"] else "criteria_met",
            "statement": (f"Theo ADA 2024, khi không có tăng đường huyết rõ ràng cần 2 kết quả bất thường để chẩn đoán xác định. "
                          f"Hiện có {len(abnormal)} kết quả vượt ngưỡng ({', '.join(abnormal)}): "
                          + ("cần xét nghiệm lại (FPG hoặc HbA1c) để xác nhận." if glycemia["needs_confirmation"]
                             else "đã đủ tiêu chí.")),
            "citation": _citations([rule])[0] if rule else None,
        }


    def _screening_plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Trả lời chất vấn vòng 2: xét nghiệm bình thường nhưng mô hình báo nguy cơ cao thì nên sàng lọc lại khi nào.

        Gọi bởi: handle(). Gọi tới: _search(), _citations(). Đi tiếp: _apply_response() ghi thành bằng chứng (+).
        """
        passages = self._search("sàng lọc lặp lại ít nhất mỗi 3 năm người có yếu tố nguy cơ thay đổi lối sống", 3)
        rule = next((p for p in passages if p["document_id"] == "sang-loc-nguoi-viet"), passages[0] if passages else None)
        factors = [f for f in payload["risk_factors"] if f not in ("Tuổi ≥ 35",)]
        return {
            "position": "screening_schedule",
            "statement": ("Xét nghiệm hiện chưa vượt ngưỡng nhưng có yếu tố nguy cơ "
                          f"({', '.join(factors) or 'theo mô hình ML'}): ADA khuyến cáo sàng lọc lại ít nhất mỗi 3 năm, "
                          "nên làm sớm hơn (mỗi năm) khi có nhiều yếu tố nguy cơ, kết hợp giảm cân và vận động 150 phút/tuần."),
            "citation": _citations([rule])[0] if rule else None,
        }


def _tails(edges: List[Dict[str, Any]], relation: str, labels: set = None) -> List[str]:
    """Lấy tên các nút đích của một loại quan hệ (lọc thêm theo nhãn nút), không trùng, giữ thứ tự gần → xa.

    Gọi bởi: _graph().
    """
    out = []
    for e in edges:
        if e["relation"] == relation and (labels is None or e["tail_label"] in labels) and e["tail"] not in out:
            out.append(e["tail"])
    return out


def _citations(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Danh sách đoạn văn → danh sách nguồn để hiển thị; cùng tài liệu và cùng mục thì chỉ ghi một lần.

    Gọi bởi: _answer_question(), _evidence(), _verify_criteria(), _screening_plan().
    """
    seen, out = set(), []
    for p in passages:
        key = (p["document_id"], p["heading"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"document_id": p["document_id"], "title": p["title"], "section": p["heading"],
                    "source": p["source"], "url": p["url"]})
    return out
