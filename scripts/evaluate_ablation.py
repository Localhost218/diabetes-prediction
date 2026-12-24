"""
Thử bỏ từng thành phần và gây sự cố trên 12 ca của evaluate_system.py (không LLM, không ghi dữ liệu).
Mỗi cấu hình chạy trong một tiến trình riêng, chỉ đổi biến môi trường của tiến trình đó; dịch vụ đang chạy không bị đụng tới.

    DATABASE_URL=sqlite:////duong/dan/ban-sao.db python scripts/evaluate_ablation.py
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEAD = "localhost:1"  # cổng không có dịch vụ nào nghe
CONFIGS = {
    "đầy đủ": {},
    "bỏ tranh biện": {"MAX_DEBATE_ROUNDS": "0"},
    "Neo4j tắt": {"NEO4J_URI": f"bolt://{DEAD}"},
    "Qdrant tắt": {"QDRANT_URL": f"http://{DEAD}"},
    "LLM tắt": {"LLM_ENABLED": "true", "OPENAI_BASE_URL": f"http://{DEAD}/v1", "OPENAI_MODEL": "x"},
}
FAULTS = ("Neo4j tắt", "Qdrant tắt", "LLM tắt")
QUESTION = "Metformin chống chỉ định khi nào?"


def worker(name: str) -> dict:
    llm = os.environ.get("LLM_ENABLED", "false")
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from evaluate_system import CASES  # đặt LLM_ENABLED=false khi import → khôi phục ngay sau đó
    os.environ["LLM_ENABLED"] = llm
    # evaluate_system đã nạp settings; nạp lại giá trị LLM cho riêng tiến trình này
    from src.config import settings
    from src.llm.client import llm as client
    object.__setattr__(settings, "llm_enabled", llm == "true")
    client.enabled = settings.llm_enabled and bool(settings.openai_base_url)

    from src.agents.orchestrator import OrchestratorAgent
    from src.models.qlearning_treatment import ACTION_DESCRIPTIONS
    from src.schemas.patient_profile import PatientProfile

    orchestrator = OrchestratorAgent()

    def turn(text):
        started = time.perf_counter()
        try:
            return asyncio.run(orchestrator.run_turn(PatientProfile(), text, [])), time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001 — chính là điều cần đo
            return f"{type(exc).__name__}: {str(exc)[:160]}", time.perf_counter() - started

    out = {"status": 0, "confirm": 0, "action": 0, "action_no_gate": 0, "model_flag": 0, "rounds": [], "minus": 0, "low_confidence": 0,
           "errors": [], "seconds": [], "no_gate_wrong": [], "model_wrong": []}
    for i, (text, _, status, confirm, action) in enumerate(CASES[:1] if name in FAULTS else CASES, 1):
        result, seconds = turn(text)
        out["seconds"].append(round(seconds, 2))
        if isinstance(result, str):
            out["errors"].append(result)
            continue
        c, t, p = (result["data"][k] for k in ("consensus", "treatment", "prediction"))
        raw = ACTION_DESCRIPTIONS[t["rl_action_id"]]["name"]
        prob = p["risk_model"]["risk_probability"]
        out["status"] += c["glycemic_status"] == status
        out["confirm"] += c["confirmation_required"] == confirm
        out["action"] += t["recommended_action"].startswith(action)
        out["action_no_gate"] += raw.startswith(action)
        if not raw.startswith(action):
            out["no_gate_wrong"].append((i, raw, t["recommended_action"]))
        flagged = prob >= 0.30
        out["model_flag"] += flagged == (status == "diabetes_range")
        if flagged != (status == "diabetes_range"):
            out["model_wrong"].append((i, round(prob, 3), status))
        out["rounds"].append(c["debate_rounds"])
        out["minus"] += len(c["negative_contradictions_minus"])
        out["low_confidence"] += c["ml_confidence"] < 0.85
    if name in FAULTS:
        result, seconds = turn(QUESTION)
        out["question"] = (result if isinstance(result, str) else result["text"][:200], round(seconds, 2))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("RESULT " + json.dumps(worker(sys.argv[1]), ensure_ascii=False))
        sys.exit()

    def launch(config):
        return subprocess.run([sys.executable, __file__, config], capture_output=True, text=True,
                              env={**os.environ, "LLM_ENABLED": "false", **CONFIGS[config]})

    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(launch, CONFIGS))
    for config, run in zip(CONFIGS, runs):
        lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
        print(f"== {config}\n{lines[0][7:] if lines else run.stderr[-1500:]}", flush=True)
