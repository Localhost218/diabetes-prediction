"""Cổng an toàn điều trị: hạ đường huyết, suy thận nặng, glucose ≥ 250 mg/dL (không cần DB)."""

import asyncio

import pytest

from src.agents.consensus_critic_agent import _guardrails
from src.agents.treatment_rl_agent import TreatmentRLAgent
from src.communication.message_bus import AgentMessage, MessageBus
from src.knowledge.clinical_criteria import evaluate_glycemia
from src.schemas.patient_profile import PatientProfile

AGENT = TreatmentRLAgent(MessageBus())


def _treat(history=None, **fields):
    p = PatientProfile()
    for k, v in {"age_years": 60, "bmi": 26.4, **fields}.items():
        p.set(k, v, "form")
    p.glucose_history = history or []
    gly, alerts = evaluate_glycemia(p), _guardrails(p)
    msg = AgentMessage("test", "TreatmentRLAgent", "REQUEST", "RECOMMEND_TREATMENT", {
        "profile": p.model_dump(),
        "consensus": {"glycemic_status": gly["status"], "confirmation_required": gly["needs_confirmation"],
                      "safety_guardrails": alerts},
        "knowledge": {"graph_rag": {"recommendations": {"contraindications": []}}}})
    return asyncio.run(AGENT.handle(msg)).payload, alerts, gly


@pytest.mark.parametrize("case", [{"glucose_fasting_mgdl": 45}, {"glucose_random_mgdl": 48}, {"ogtt_2h_mgdl": 50},
                                  {"glucose_fasting_mgdl": 95, "history": [110, 95, 48, 100, 105]},
                                  {"glucose_fasting_mgdl": 320, "history": [320, 48]}])
def test_hypoglycemia_never_suggests_glucose_lowering_drugs(case):
    t, alerts, _ = _treat(**case)
    assert any(a.get("code") == "hypoglycemia" for a in alerts)
    assert t["action_id"] == 3 and t["reference_drugs_vn"] == [] and "hạ đường huyết" in t["recommended_action"]


def test_low_fasting_glucose_is_not_labelled_normal():
    assert _treat(glucose_fasting_mgdl=45)[2]["findings"][0]["status_vi"] == "Hạ đường huyết"
    t, alerts, gly = _treat(glucose_fasting_mgdl=54)
    assert alerts == [] and gly["findings"][0]["status_vi"] == "Bình thường" and t["action_id"] == 0


@pytest.mark.parametrize("glucose", [150, 260, 320])
def test_severe_ckd_never_lists_metformin(glucose):
    t, _, _ = _treat(glucose_fasting_mgdl=glucose, hba1c_percent=7.2, egfr=25)
    assert t["action_id"] == 3
    assert not any("Metformin" in d for d in t["reference_drugs_vn"])


def test_egfr_30_keeps_usual_path():
    assert _treat(glucose_fasting_mgdl=150, hba1c_percent=7.2, egfr=30)[0]["action_id"] == 1


def test_prediabetes_with_severe_ckd_has_no_metformin_note():
    t, _, _ = _treat(glucose_fasting_mgdl=110, egfr=25)
    assert t["action_id"] == 0 and not any("Metformin" in n for n in t["notes"])


@pytest.mark.parametrize("glucose,referred", [(249, False), (250, True), (299, True)])
def test_referral_from_250(glucose, referred):
    t, _, _ = _treat(glucose_fasting_mgdl=glucose, hba1c_percent=9.5)
    assert (t["action_id"] == 3) is referred
