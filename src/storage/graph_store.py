"""
Knowledge Graph store.

- Neo4jGraphStore: Neo4j (Cypher, giao thức Bolt) — mặc định.
- AgeGraphStore: Apache AGE (openCypher chạy trong PostgreSQL).
- SqlGraphStore: bảng kg_nodes/kg_edges + WITH RECURSIVE — dự phòng cho Postgres không cài được AGE
  (ví dụ AWS RDS). Chọn bằng KG_BACKEND=neo4j|age|sql.

Mỗi cạnh lưu `chunk_ids` trỏ về kb_chunks để GraphRAG trích dẫn được đoạn văn bản gốc.

VỊ TRÍ TRONG LUỒNG:
  Đọc: KnowledgeAgent._graph() và kb_graph() (tab Tri thức) → neighborhood().
  Ghi: ingest.py rebuild_graph() → clear() rồi upsert_triples().
  Đi tiếp: danh sách cạnh → câu suy luận, khuyến nghị, chống chỉ định trong KnowledgeAgent._graph().
  Ba lớp bên dưới làm cùng một việc trên ba loại DB; mặc định chỉ Neo4jGraphStore chạy.
"""

import json
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Protocol

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.config import settings

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Ontology: đồ thị chỉ được có 6 loại nút và 7 loại quan hệ này.
LABELS = {"RiskFactor", "Disease", "Complication", "Test", "Drug", "Intervention"}
RELATIONS = {"HAS_RISK_FACTOR", "DIAGNOSED_BY", "CAUSES", "SCREENED_BY", "TREATED_BY",
             "CONTRAINDICATED_IN", "PREVENTED_BY"}


class GraphStore(Protocol):
    """Khuôn chung của ba kiểu lưu đồ thị.

    upsert_triples: thêm/cập nhật cạnh; neighborhood: lấy vùng quanh các nút; stats: đếm; clear: xóa hết.
    """
    def upsert_triples(self, triples: Iterable[Dict[str, Any]]) -> int: ...
    def neighborhood(self, start_names: List[str], max_hops: int = 2, limit: int = 60) -> List[Dict[str, Any]]: ...
    def stats(self) -> Dict[str, int]: ...
    def clear(self) -> None: ...


def _validate(t: Dict[str, Any]) -> None:
    """Từ chối bộ ba có nhãn hoặc quan hệ ngoài ontology. Gọi bởi: upsert_triples() của cả ba lớp."""
    if t["head_label"] not in LABELS or t["tail_label"] not in LABELS or t["relation"] not in RELATIONS:
        raise ValueError(f"Bộ ba ngoài ontology: {t}")


def _cypher_str(s: str) -> str:
    """Bọc chuỗi an toàn để chèn vào câu Cypher của AGE (AGE không nhận tham số như Neo4j). Gọi bởi:
    AgeGraphStore.upsert_triples(), AgeGraphStore.neighborhood().
    """
    s = str(s)
    if "$cy$" in s:
        raise ValueError("Chuỗi chứa ký tự không hợp lệ")
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


@lru_cache(maxsize=1)
def neo4j_driver():
    """Kết nối Neo4j dùng chung, mở một lần; lần đầu tạo luôn ràng buộc "tên nút là duy nhất". Gọi bởi:
    Neo4jGraphStore.__init__().
    """
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password),
                                  notifications_min_severity="OFF")  # bỏ thông báo "constraint đã tồn tại"
    with driver.session(database=settings.neo4j_database) as s:
        for label in sorted(LABELS):  # ràng buộc duy nhất cũng tạo chỉ mục cho tra cứu theo tên
            s.run(f"CREATE CONSTRAINT {label.lower()}_name IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE")
    return driver


class Neo4jGraphStore:
    """Nhãn nút / loại cạnh lấy từ ontology cố định (đã kiểm tra trong _validate) nên chèn thẳng vào Cypher;
    mọi giá trị khác truyền qua tham số."""

    def __init__(self, session: Session = None):
        """Tham số session không dùng tới; giữ để ba lớp được tạo giống nhau trong get_graph_store()."""
        self.driver = neo4j_driver()

    def _run(self, query: str, **params) -> List[Any]:
        """Chạy một câu Cypher, trả danh sách bản ghi. Gọi bởi: neighborhood(), stats(), clear()."""
        with self.driver.session(database=settings.neo4j_database) as s:
            return list(s.run(query, **params))

    def upsert_triples(self, triples: Iterable[Dict[str, Any]]) -> int:
        """Ghi các bộ ba theo lô: gom những bộ ba cùng loại rồi dùng MERGE (có rồi thì cập nhật, chưa có thì tạo).

        Trả: số bộ ba đã ghi. Gọi bởi: rebuild_graph(). Gọi tới: _validate().
        """
        groups: Dict[tuple, List[Dict[str, Any]]] = {}
        for t in triples:
            _validate(t)
            groups.setdefault((t["head_label"], t["relation"], t["tail_label"]), []).append({
                "head": str(t["head"]), "tail": str(t["tail"]), "evidence": t.get("evidence", ""),
                "source_doc": t.get("source_doc", ""), "chunk_ids": [int(c) for c in t.get("chunk_ids", [])],
            })
        n = 0
        with self.driver.session(database=settings.neo4j_database) as s:
            for (hl, rel, tl), rows in groups.items():
                s.run(f"UNWIND $rows AS row "
                      f"MERGE (h:{hl} {{name: row.head}}) MERGE (x:{tl} {{name: row.tail}}) "
                      f"MERGE (h)-[r:{rel}]->(x) "
                      f"SET r.evidence = row.evidence, r.source_doc = row.source_doc, r.chunk_ids = row.chunk_ids",
                      rows=rows).consume()
                n += len(rows)
        return n

    def neighborhood(self, start_names: List[str], max_hops: int = 2, limit: int = 60) -> List[Dict[str, Any]]:
        """Duyệt đồ thị 1..max_hops bước quanh các nút xuất phát, không kể chiều mũi tên.

        Trả: danh sách cạnh không trùng {head, relation, tail, evidence, chunk_ids, hops}, gần trước xa sau.
        Gọi bởi: _graph() trong knowledge_agent.py, kb_graph() trong routes_system.py. Gọi tới: _run().
        """
        if not start_names:
            return []
        records = self._run(f"MATCH p = (s)-[*1..{int(max_hops)}]-(t) WHERE s.name IN $names "
                            f"RETURN p LIMIT $lim", names=list(start_names), lim=int(limit) * 4)
        edges: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            # Một cạnh có thể nằm trên nhiều đường đi: chỉ giữ một lần, ghi số bước nhỏ nhất.
            for hop, rel in enumerate(rec["p"].relationships, 1):
                key = rel.element_id
                if key in edges:
                    edges[key]["hops"] = min(edges[key]["hops"], hop)
                    continue
                head, tail = rel.start_node, rel.end_node
                edges[key] = {
                    "head": head["name"], "head_label": next(iter(head.labels)),
                    "relation": rel.type,
                    "tail": tail["name"], "tail_label": next(iter(tail.labels)),
                    "evidence": rel.get("evidence", ""), "source_doc": rel.get("source_doc", ""),
                    "chunk_ids": list(rel.get("chunk_ids") or []), "hops": hop,
                }
        return sorted(edges.values(), key=lambda e: e["hops"])[:limit]

    def stats(self) -> Dict[str, int]:
        """Đếm số nút và số cạnh."""
        nodes = self._run("MATCH (n) RETURN count(n) AS c")[0]["c"]
        edges = self._run("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
        return {"nodes": int(nodes), "edges": int(edges)}

    def clear(self) -> None:
        """Xóa toàn bộ đồ thị. Chỉ rebuild_graph() gọi, ngay trước khi dựng lại."""
        self._run("MATCH (n) DETACH DELETE n")


class AgeGraphStore:
    """Cùng chức năng, chạy bằng phần mở rộng Apache AGE của PostgreSQL."""
    def __init__(self, session: Session, graph: str = settings.kg_graph_name):
        """Kiểm tra tên đồ thị rồi nạp phần mở rộng AGE cho phiên DB này."""
        if not IDENT.match(graph):
            raise ValueError("Tên graph không hợp lệ")
        self.session = session
        self.graph = graph
        self.session.execute(text("LOAD 'age'"))
        self.session.execute(text('SET search_path = "$user", public, ag_catalog'))

    def _cypher(self, query: str, columns: str = "result agtype") -> List[Any]:
        """Bọc câu Cypher vào câu SQL mà AGE hiểu rồi chạy. Gọi bởi: upsert_triples(), neighborhood(), stats(),
        clear().
        """
        sql = f"SELECT * FROM ag_catalog.cypher('{self.graph}', $cy$ {query} $cy$) AS ({columns})"
        return self.session.execute(text(sql)).all()

    def upsert_triples(self, triples: Iterable[Dict[str, Any]]) -> int:
        """Như bản Neo4j nhưng ghi từng bộ ba một."""
        n = 0
        for t in triples:
            _validate(t)
            chunk_ids = "[" + ", ".join(str(int(c)) for c in t.get("chunk_ids", [])) + "]"
            self._cypher(
                f"MERGE (h:{t['head_label']} {{name: {_cypher_str(t['head'])}}}) "
                f"MERGE (x:{t['tail_label']} {{name: {_cypher_str(t['tail'])}}}) "
                f"MERGE (h)-[r:{t['relation']}]->(x) "
                f"SET r.evidence = {_cypher_str(t.get('evidence', ''))}, "
                f"r.source_doc = {_cypher_str(t.get('source_doc', ''))}, r.chunk_ids = {chunk_ids} "
                f"RETURN id(r)"
            )
            n += 1
        return n

    def neighborhood(self, start_names: List[str], max_hops: int = 2, limit: int = 60) -> List[Dict[str, Any]]:
        """Như bản Neo4j; AGE trả đường đi dạng chữ nên phải tách JSON bằng tay."""
        if not start_names:
            return []
        names = "[" + ", ".join(_cypher_str(n) for n in start_names) + "]"
        rows = self._cypher(
            f"MATCH p = (s)-[*1..{int(max_hops)}]-(t) WHERE s.name IN {names} "
            f"RETURN p LIMIT {int(limit) * 4}",
            "p agtype",
        )
        edges: Dict[Any, Dict[str, Any]] = {}
        for (path,) in rows:
            items = json.loads(re.sub(r"::(vertex|edge|path)", "", str(path)))
            vertices = {v["id"]: v for v in items if "start_id" not in v}
            hop = 0
            for item in items:
                if "start_id" not in item:
                    continue
                hop += 1
                key = item["id"]
                if key in edges:
                    edges[key]["hops"] = min(edges[key]["hops"], hop)
                    continue
                head, tail = vertices[item["start_id"]], vertices[item["end_id"]]
                props = item.get("properties", {})
                edges[key] = {
                    "head": head["properties"]["name"], "head_label": head["label"],
                    "relation": item["label"],
                    "tail": tail["properties"]["name"], "tail_label": tail["label"],
                    "evidence": props.get("evidence", ""), "source_doc": props.get("source_doc", ""),
                    "chunk_ids": props.get("chunk_ids", []), "hops": hop,
                }
        return sorted(edges.values(), key=lambda e: e["hops"])[:limit]

    def stats(self) -> Dict[str, int]:
        """Đếm số nút và số cạnh."""
        nodes = self._cypher("MATCH (n) RETURN count(n)")[0][0]
        edges = self._cypher("MATCH ()-[r]->() RETURN count(r)")[0][0]
        return {"nodes": int(str(nodes)), "edges": int(str(edges))}

    def clear(self) -> None:
        """Xóa toàn bộ đồ thị."""
        self._cypher("MATCH (n) DETACH DELETE n")


class SqlGraphStore:
    """Cùng chức năng, chỉ dùng hai bảng kg_nodes, kg_edges của PostgreSQL thường."""
    def __init__(self, session: Session):
        """Giữ phiên DB để chạy SQL."""
        self.session = session

    def _node_id(self, label: str, name: str) -> int:
        """Lấy id của nút, chưa có thì tạo. Gọi bởi: upsert_triples()."""
        return self.session.execute(text("""
            INSERT INTO kg_nodes (label, name) VALUES (:label, :name)
            ON CONFLICT (label, name) DO UPDATE SET name = EXCLUDED.name RETURNING id
        """), {"label": label, "name": name}).scalar_one()

    def upsert_triples(self, triples: Iterable[Dict[str, Any]]) -> int:
        """Ghi từng bộ ba vào kg_edges, trùng thì cập nhật."""
        n = 0
        for t in triples:
            _validate(t)
            h, x = self._node_id(t["head_label"], t["head"]), self._node_id(t["tail_label"], t["tail"])
            self.session.execute(text("""
                INSERT INTO kg_edges (head_id, relation, tail_id, evidence, source_doc, chunk_ids)
                VALUES (:h, :r, :x, :e, :s, CAST(:c AS jsonb))
                ON CONFLICT (head_id, relation, tail_id)
                DO UPDATE SET evidence = EXCLUDED.evidence, chunk_ids = EXCLUDED.chunk_ids
            """), {"h": h, "r": t["relation"], "x": x, "e": t.get("evidence", ""), "s": t.get("source_doc"),
                   "c": json.dumps([int(c) for c in t.get("chunk_ids", [])])})
            n += 1
        return n

    def neighborhood(self, start_names: List[str], max_hops: int = 2, limit: int = 60) -> List[Dict[str, Any]]:
        """Duyệt đồ thị bằng SQL đệ quy (WITH RECURSIVE); `visited` chặn đi vòng tròn."""
        if not start_names:
            return []
        rows = self.session.execute(text("""
            WITH RECURSIVE walk(node_id, edge_id, hops, visited) AS (
                SELECT n.id, NULL::int, 0, ARRAY[n.id] FROM kg_nodes n WHERE n.name = ANY(:names)
                UNION ALL
                SELECT CASE WHEN e.head_id = w.node_id THEN e.tail_id ELSE e.head_id END,
                       e.id, w.hops + 1,
                       w.visited || CASE WHEN e.head_id = w.node_id THEN e.tail_id ELSE e.head_id END
                FROM walk w JOIN kg_edges e ON w.node_id IN (e.head_id, e.tail_id)
                WHERE w.hops < :max_hops
                  AND NOT (CASE WHEN e.head_id = w.node_id THEN e.tail_id ELSE e.head_id END) = ANY(w.visited)
            )
            SELECT h.name AS head, h.label AS head_label, e.relation, t.name AS tail, t.label AS tail_label,
                   e.evidence, e.source_doc, e.chunk_ids, min(w.hops) AS hops
            FROM walk w JOIN kg_edges e ON e.id = w.edge_id
            JOIN kg_nodes h ON h.id = e.head_id JOIN kg_nodes t ON t.id = e.tail_id
            GROUP BY e.id, h.name, h.label, t.name, t.label
            ORDER BY hops LIMIT :limit
        """), {"names": start_names, "max_hops": max_hops, "limit": limit}).mappings().all()
        return [dict(r) for r in rows]

    def stats(self) -> Dict[str, int]:
        """Đếm số nút và số cạnh."""
        return {"nodes": self.session.execute(text("SELECT count(*) FROM kg_nodes")).scalar_one(),
                "edges": self.session.execute(text("SELECT count(*) FROM kg_edges")).scalar_one()}

    def clear(self) -> None:
        """Xóa cạnh trước, nút sau (vì cạnh tham chiếu tới nút)."""
        self.session.execute(text("DELETE FROM kg_edges"))
        self.session.execute(text("DELETE FROM kg_nodes"))


def get_graph_store(session: Session) -> GraphStore:
    """Chọn lớp theo KG_BACKEND (mặc định neo4j).

    Gọi bởi: _graph(), kb_graph(), kb_stats(), rebuild_graph().
    """
    if settings.kg_backend == "neo4j":
        return Neo4jGraphStore(session)
    return SqlGraphStore(session) if settings.kg_backend == "sql" else AgeGraphStore(session)
