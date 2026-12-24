"""
Đánh giá truy xuất tri thức (24 câu hỏi) và toàn hệ thống (12 ca bệnh mẫu), chạy không LLM.
Cần Neo4j + Qdrant đang chạy và KB đã nạp. Đáp án của ca bệnh đặt theo tiêu chuẩn ADA 2024, không lấy từ đầu ra hệ thống.

    python scripts/evaluate_system.py
"""

import asyncio
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ["LLM_ENABLED"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.orchestrator import OrchestratorAgent  # noqa: E402
from src.knowledge.embedder import get_embedder  # noqa: E402
from src.schemas.patient_profile import PatientProfile  # noqa: E402
from src.storage.db import session_scope  # noqa: E402
from src.storage.vector_store import get_vector_store  # noqa: E402

# (câu hỏi, mẫu nhận diện đoạn văn có câu trả lời)
QUESTIONS = [
    ("Dấu hiệu nhiễm toan ceton là gì?",r"(thở|hơi thở).{0,80}(trái cây|ceton|táo|kussmaul)|kussmaul"),
    ("Hôn mê tăng áp lực thẩm thấu chẩn đoán thế nào?",r"áp lực thẩm thấu.{0,120}3[23]0"),
    ("Người tiểu đường nên rửa chân bằng nước nóng không?",r"nước (ấm|nóng)[^.]{0,200}(chân|bỏng)|chân[^.]{0,200}nước (ấm|nóng)"),
    ("Tiểu đường nên chọn giày dép ra sao?",r"(chọn|mang|đi) (giày|dép)"),
    ("Bệnh thận đái tháo đường có mấy giai đoạn?",r"giai đoạn [45V]"),
    ("Albumin niệu bao nhiêu là bất thường?",r"(albumin|acr).{0,150}\b30\b"),
    ("Tập thể dục bao nhiêu phút mỗi tuần?",r"150 phút"),
    ("Bao lâu nên xét nghiệm HbA1c một lần?",r"hba1c.{0,250}(3 tháng|6 tháng|2 lần|4 lần)"),
    ("HbA1c bao nhiêu là tiền tiểu đường?",r"5[.,]7.{0,40}6[.,]4"),
    ("Hạ đường huyết là dưới bao nhiêu?",r"(< ?|dưới )(70|3[.,]9)"),
    ("Quy tắc 15-15 xử trí hạ đường huyết",r"15 ?(g|gam|gram).{0,200}15 phút"),
    ("Metformin chống chỉ định khi suy thận nào?",r"(egfr|gfr|lọc cầu thận|thanh thải).{0,80}30"),
    ("Tác dụng phụ của metformin",r"(buồn nôn|tiêu chảy).{0,250}"),
    ("Forxiga có gây nhiễm trùng tiểu không?",r"nhiễm (trùng|khuẩn|nấm)[^.]{0,40}(tiểu|tiết niệu|sinh dục)"),
    ("Insulin glargine tiêm lúc nào trong ngày?",r"(một|1) lần.{0,30}ngày.{0,200}"),
    ("Trajenta có cần chỉnh liều ở người suy thận?",r"suy thận.{0,150}(không cần|chỉnh liều)|(không cần).{0,80}liều.{0,80}thận"),
    ("Ngưỡng chẩn đoán đái tháo đường thai kỳ nghiệm pháp 75g",r"(5[.,]1|92).{0,200}(10[.,]0|180)"),
    ("Bà bầu tiểu đường nên ăn bao nhiêu bữa?",r"bữa phụ"),
    ("Khi nào cần khám mắt võng mạc?",r"(khám|sàng lọc|soi)[^.]{0,80}(mắt|võng mạc)"),
    ("Kháng thể nào giúp chẩn đoán tiểu đường típ 1?",r"gad|ica|ia-?2"),
    ("Người châu Á BMI bao nhiêu là thừa cân?",r"bmi.{0,40}23"),
    ("Mục tiêu huyết áp người đái tháo đường",r"1[34]0/[89]0"),
    ("Tê bì tay chân ở người tiểu đường do đâu?",r"(tê|kiến bò)[^.]{0,200}(thần kinh|chân|tay)"),
    ("Tiểu đường ảnh hưởng tim mạch thế nào?",r"(mạch vành|nhồi máu|xơ vữa)"),
]

FPG, A1C, RANDOM = "glucose_fasting_mgdl", "hba1c_percent", "glucose_random_mgdl"
LIFESTYLE, MONO, REFER = "Can thiệp lối sống", "Đơn trị liệu", "Hội chẩn Chuyên khoa"
HYPO, RENAL, COMBO = "Xử trí hạ đường huyết", "Khám chuyên khoa Nội tiết – Thận", "Phác đồ Phối hợp"
# (tin nhắn, trường phải trích đúng, trạng thái đường huyết, cần xét nghiệm lại, hướng xử trí)
CASES = [
    ("Tôi 30 tuổi, nam, BMI 21, đường huyết lúc đói 88 mg/dL", {"age_years": 30, "bmi": 21, FPG: 88}, "normal", False, LIFESTYLE),
    ("Tôi 52 tuổi, nam, cao 1m65 nặng 72kg", {"age_years": 52, "bmi": 26.4}, "unknown", False, LIFESTYLE),
    ("Tôi 48 tuổi, nam, BMI 27, HbA1c 6.0%", {"age_years": 48, "bmi": 27, A1C: 6.0}, "prediabetes_range", False, LIFESTYLE),
    ("Tôi 55 tuổi, nam, BMI 24, đường huyết lúc đói 7.4 mmol/L", {"age_years": 55, "bmi": 24, FPG: 133.3}, "diabetes_range", True, LIFESTYLE),
    ("Tôi 55 tuổi, nam, BMI 24, đường huyết lúc đói 140 mg/dL, HbA1c 7.0%", {FPG: 140, A1C: 7.0}, "diabetes_range", False, MONO),
    ("Tôi 60 tuổi, nam, BMI 29, tăng huyết áp, đường huyết lúc đói 150 mg/dL, HbA1c 7.5%", {"high_bp": True, FPG: 150, A1C: 7.5}, "diabetes_range", False, COMBO),
    ("Tôi 58 tuổi, nam, BMI 26, đường huyết lúc đói 260 mg/dL, HbA1c 9.4%", {FPG: 260, A1C: 9.4}, "diabetes_range", False, REFER),
    ("Tôi 40 tuổi, nam, BMI 22, đường huyết lúc đói 320 mg/dL", {FPG: 320}, "diabetes_range", False, REFER),
    ("Tôi 60 tuổi, nam, BMI 26, đường huyết lúc đói 45 mg/dL", {FPG: 45}, "normal", False, HYPO),
    ("Tôi 60 tuổi, nam, BMI 26, đường huyết bất kỳ 48 mg/dL", {RANDOM: 48}, "unknown", False, HYPO),
    ("Tôi 67 tuổi, nam, BMI 25, eGFR 25, đường huyết lúc đói 150 mg/dL, HbA1c 7.2%", {"egfr": 25, FPG: 150, A1C: 7.2}, "diabetes_range", False, RENAL),
    ("Tôi 45 tuổi, nam, BMI 25, không tăng huyết áp, đường huyết lúc đói 6.0 mmol/L", {"high_bp": False, FPG: 108.1}, "prediabetes_range", False, LIFESTYLE),
]


def retrieval() -> None:
    vectors = get_embedder().embed([q for q, _ in QUESTIONS])
    with session_scope() as s:
        store = get_vector_store(s)
        modes = {"từ khóa": lambda q, v: store.fulltext_search(q, 10), "vector": lambda q, v: store.vector_search(v, 10),
                 "lai (RRF)": lambda q, v: store.hybrid_search(q, v, 10)}
        for name, search in modes.items():
            ranks = []
            for (q, pattern), v in zip(QUESTIONS, vectors):
                ranks.append(next((i for i, r in enumerate(search(q, v), 1)
                                   if re.search(pattern, r["content"].lower(), re.S)), None))
            hit = lambda k: sum(r is not None and r <= k for r in ranks)  # noqa: E731
            print(f"{name:10} Hit@1 {hit(1)}/{len(ranks)}  Hit@5 {hit(5)}/{len(ranks)}  "
                  f"MRR {sum(1 / r for r in ranks if r) / len(ranks):.3f}")


def cases() -> bool:
    orchestrator, seconds = OrchestratorAgent(), []
    totals = {"trích xuất": [0, 0], "đường huyết": [0, 0], "xét nghiệm lại": [0, 0], "xử trí": [0, 0]}
    for i, (message, fields, status, confirm, action) in enumerate(CASES, 1):
        profile, started = PatientProfile(), time.perf_counter()
        data = asyncio.run(orchestrator.run_turn(profile, message, []))["data"]
        seconds.append(time.perf_counter() - started)
        c, t = data["consensus"], data["treatment"]
        checks = [("trích xuất", profile.get(k) is not None and abs(profile.get(k) - v) < 0.1) for k, v in fields.items()]
        checks += [("đường huyết", c["glycemic_status"] == status), ("xét nghiệm lại", c["confirmation_required"] == confirm),
                   ("xử trí", t["recommended_action"].startswith(action))]
        for name, ok in checks:
            totals[name][0] += ok
            totals[name][1] += 1
        failed = [name for name, ok in checks if not ok]
        print(f"{i:2} {'ĐẠT ' if not failed else 'SAI ' + str(failed)} {c['consensus_risk_score']:.0%} {c['risk_level']} | "
              f"{c['glycemic_status']} | {t['recommended_action'][:60]} | {message}")
    print({k: f"{a}/{b}" for k, (a, b) in totals.items()}, f"trung vị {statistics.median(seconds):.2f} s/ca")
    return all(a == b for a, b in totals.values())


if __name__ == "__main__":
    retrieval()
    sys.exit(0 if cases() else 1)
