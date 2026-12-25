"""
Liên kết thực thể cho GraphRAG: tìm các nút của đồ thị tri thức Neo4j được nhắc tới trong câu hỏi tự do.

So khớp trên chuỗi đã chuẩn hóa (chữ thường, bỏ dấu tiếng Việt) theo tên nút và các từ đồng nghĩa / tên biệt dược
thường gặp (ADA 2024, Bộ Y tế QĐ 5481/QĐ-BYT, Vinmec, Nhà thuốc FPT Long Châu).

VỊ TRÍ TRONG LUỒNG:
  Gọi bởi: KnowledgeAgent._answer_question() (nhánh câu hỏi kiến thức).
  Đi tiếp: tên nút → KnowledgeAgent._graph() → duyệt đồ thị từ các nút đó.
  Nhánh đánh giá nguy cơ không dùng file này: nút xuất phát lấy từ hồ sơ, bằng graph_entities() trong
  clinical_criteria.py.
"""

import unicodedata
from typing import Iterable, List

# Tên nút trong Neo4j → các cách người dùng hay gọi (đã bỏ dấu). Thêm nút mới vào đồ thị thì thêm một dòng ở đây.
ALIASES = {
    "Đái tháo đường típ 2": ["dai thao duong", "tieu duong", "dtd", "type 2", "tuyp 2", "tip 2"],
    "Tiền đái tháo đường": ["tien dai thao duong", "tien tieu duong", "prediabetes"],
    "Thừa cân/béo phì": ["thua can", "beo phi", "bmi", "can nang"],
    "Tăng huyết áp": ["tang huyet ap", "huyet ap", "cao huyet ap"],
    "Tiền sử gia đình ĐTĐ": ["gia dinh", "bo me", "di truyen"],
    "Rối loạn lipid máu": ["lipid", "mo mau", "hdl", "ldl", "triglyceride", "cholesterol"],
    "Ít vận động": ["it van dong", "luoi van dong", "ngoi nhieu"],
    "Béo bụng": ["vong eo", "beo bung", "bung to"],
    "HbA1c": ["hba1c", "a1c"],
    "Glucose huyết tương lúc đói": ["luc doi", "duong huyet doi", "fpg", "glucose doi"],
    "Nghiệm pháp dung nạp glucose (OGTT)": ["ogtt", "dung nap", "sau uong duong", "2 gio"],
    "Metformin": ["metformin", "biguanide", "panfor"],
    "Metformin (Glucophage 500mg/850mg)": ["glucophage", "glucophage xr", "metformin 500", "metformin 850"],
    "Ức chế SGLT2": ["sglt2", "sglt2i", "tha duong qua nuoc tieu"],
    "Suy tim": ["suy tim"],
    "Bệnh thận mạn": ["than man", "benh than man"],
    "Suy gan": ["suy gan", "benh gan"],
    "Đái tháo đường típ 1": ["tip 1", "type 1", "tuyp 1"],
    "Đái tháo đường thai kỳ": ["thai ky", "mang thai", "co thai"],
    "Pioglitazone (nhóm TZD)": ["pioglitazone", "glitazone", "tzd"],
    "Nhóm Glinide (Nateglinid, Repaglinid)": ["glinide", "repaglinid", "nateglinid"],
    "Nhiễm toan acid lactic": ["acid lactic", "toan lactic"],
    "Thiếu vitamin B12": ["b12"],
    "Viêm tụy": ["viem tuy"],
    "Nhiễm trùng sinh dục – tiết niệu": ["nhiem trung tiet nieu", "nhiem nam", "sinh duc"],
    "Loạn dưỡng mỡ chỗ tiêm": ["loan duong mo", "cho tiem"],
    "Tiền sử ĐTĐ thai kỳ": ["tien su thai ky", "sinh con nang", "con to"],
    "Hội chứng buồng trứng đa nang": ["buong trung da nang", "pcos"],
    "Ức chế alpha-glucosidase (Acarbose)": ["acarbose", "alpha-glucosidase", "alpha glucosidase", "glucobay"],
    "Đường huyết mao mạch": ["duong huyet mao mach", "dau ngon tay", "may do duong huyet"],
    "Quy tắc 15–15 (ăn 15 g đường)": ["15 gam", "15-15", "xu tri ha duong", "an keo"],
    "Chế độ ăn giàu chất xơ, kiểm soát carbohydrate": ["nen an gi", "che do an", "chat xo", "tinh bot", "kieng gi"],
    "Uống rượu": ["ruou", "bia"],
    "Dapagliflozin (Forxiga 10mg)": ["dapagliflozin", "forxiga", "xigduo"],
    "Empagliflozin (Jardiance 25mg)": ["empagliflozin", "jardiance", "synjardy"],
    "Sitagliptin (Januvia 100mg)": ["dpp-4", "dpp4", "sitagliptin", "januvia", "janumet", "galvus", "vildagliptin"],
    "Linagliptin (Trajenta 5mg)": ["linagliptin", "trajenta"],
    "Đồng vận GLP-1": ["glp-1", "glp1", "semaglutide", "liraglutide", "ozempic", "victoza", "giam can"],
    "Phối hợp Metformin + SGLT2i/GLP-1 RA": ["phoi hop thuoc", "phac do kep", "da tri lieu"],
    "Insulin": ["insulin", "tiem insulin"],
    "Insulin Glargine (Lantus SoloStar)": ["lantus", "solostar", "glargine", "insulin nen"],
    "Gliclazide MR (Diamicron MR 60mg)": ["diamicron", "gliclazide", "sulfonylurea", "amaryl", "glimepiride"],
    "Statin": ["statin", "rosuvastatin", "atorvastatin", "ha mo mau"],
    "Bệnh thận ĐTĐ": ["than", "egfr", "albumin", "suy than", "ckd"],
    "Suy thận nặng (eGFR < 30)": ["egfr < 30", "suy than nang", "chong chi dinh"],
    "Bệnh võng mạc ĐTĐ": ["mat", "vong mac", "day mat", "mu loa"],
    "Bệnh thần kinh ngoại biên": ["ban chan", "than kinh", "te bi", "loet chan"],
    "Bệnh tim mạch xơ vữa": ["tim mach", "xo vua", "nhoi mau", "dot quy", "ascvd"],
    "Hạ đường huyết": ["ha duong", "tut duong", "run tay", "va mo hoi"],
    "Nhiễm toan ceton": ["ceton", "hon me"],
    "Hôn mê tăng áp lực thẩm thấu": ["tham thau", "hon me"],
    "Loét bàn chân ĐTĐ": ["loet", "ban chan", "cat cut"],
    "Hút thuốc lá": ["hut thuoc", "thuoc la"],
    "Tuổi ≥ 35": ["tuoi", "35 tuoi", " sàng lọc"],
}


def fold(s: str) -> str:
    """Chữ thường + bỏ dấu tiếng Việt (đ → d). Gọi bởi: link_entities()."""
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def link_entities(question: str, nodes: Iterable[str] = None) -> List[str]:
    """Câu hỏi → danh sách tên nút được nhắc tới. Ví dụ "glucophage uống lúc nào" → nút Metformin (Glucophage
    500mg/850mg).

    nodes: chỉ xét các nút này (mặc định là mọi nút trong ALIASES).
    Gọi bởi: _answer_question(). Gọi tới: fold().
    """
    fq = fold(question)
    candidates = list(nodes) if nodes is not None else list(ALIASES.keys())
    hits = {n: [a for a in map(fold, [n, *ALIASES.get(n, [])]) if a in fq] for n in candidates}
    hits = {n: h for n, h in hits.items() if h}
    # Bỏ khớp lồng: "tieu duong" nằm trong "tien tieu duong" → câu hỏi nói về tiền ĐTĐ, không phải ĐTĐ típ 2
    longer = {n: [b for m, hb in hits.items() if m != n for b in hb] for n in hits}
    return [n for n, h in hits.items() if not all(any(a in b and a != b for b in longer[n]) for a in h)]
