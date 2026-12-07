"""Synthetic checks for the platform JSON draft converter (no real HW data)."""
from src.model_sets import hw_grade_v3 as h
from src.model_sets import hw_platform_json as p
from tests.test_hw_grade_v3 import _make


def test_real_mode_display_and_held(tmp_path):
    _make(tmp_path)
    h.run(tmp_path, tmp_path / "o", ai1_commit="x")
    doc = p.build(tmp_path / "o")
    br = {b["bridge"]: b for b in doc["bridges"]}
    assert br["TRUSS"]["display"]["mode"] == "GRADE"
    assert br["BOX"]["display"] == {"mode": "HOLD", "text": "AI 판정 보류"}
    assert {m["hw_state_code"] for m in br["BOX"]["models"]} == {"DATA_SHORTAGE", "NOT_VALIDATED"}
    held = [e for e in doc["events"] if e["risk_level"] == "HELD"]
    assert all(e["risk_score"] is None for e in held)
    assert br["TRUSS"]["latest_event"]["ai1_role"] != "train"


def test_demo_mode(tmp_path):
    _make(tmp_path)
    h.run(tmp_path, tmp_path / "o", ai1_commit="x", demo=True)
    doc = p.build(tmp_path / "o")
    assert doc["demo"] is True
    assert {b["display"]["mode"] for b in doc["bridges"]} == {"DEMO"}
