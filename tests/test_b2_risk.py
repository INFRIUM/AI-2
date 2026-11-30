"""Synthetic checks for the B2 risk design (no real values)."""
import json

import pandas as pd
import pytest

from src.model_sets import b2_risk as b


def test_score_anchors():
    assert b.score(0) == 0
    assert b.score(1) == pytest.approx(26)
    assert b.score(2) == pytest.approx(49)
    assert b.score(3) == pytest.approx(79)
    assert b.score(4) == pytest.approx(100)
    assert b.score(9) == 100
    assert b.score(-3) == pytest.approx(79)
    assert b.score(0.5) == pytest.approx(13)
    assert b.score(None) is None


def test_grade_boundaries_inclusive():
    assert b.grade(1.0) == "정상"
    assert b.grade(1.0001) == "주의"
    assert b.grade(2.0) == "주의"
    assert b.grade(2.5) == "경고"
    assert b.grade(3.0) == "경고"
    assert b.grade(3.01) == "위험"
    assert b.grade(5, hold=True) == b.HELD
    assert b.grade(float("nan")) == b.HELD


def test_grade_and_score_agree():
    for r in [0, 0.3, 0.99, 1.0, 1.5, 2.0, 2.7, 3.0, 3.5, 6]:
        s, g = b.score(r), b.grade(r)
        band = "정상" if s <= 26 else "주의" if s <= 49 else "경고" if s <= 79 else "위험"
        assert band == g


def _synthetic(tmp_path):
    rows = []
    def add(eid, role, state, r, anomaly, hold=False):
        rows.append({"dataset": "old_ada", "experiment_id": eid, "window_start_us": 0,
                     "ai1_model": b.MODEL, "ai1_model_version": "1.0", "anomaly_score": r,
                     "ai1_anomaly": "" if hold else anomaly, "hold": hold, "hold_reason": "x" if hold else "",
                     "top_sensor": "f1 (A1+A3)", "ai1_role": role,
                     "ind_d_f1_pct": -r if r == r else None, "ind_d_f2_pct": 0.1})
    add("N1", "test_normal", "INT", 0.2, False)
    add("N2", "report", "INT", 0.4, False)
    add("D1", "damage", "DMG1", 0.3, False)
    add("D2", "damage", "DMG2", 3.2, True)
    add("D3", "damage", "DMG3", 2.5, True)
    add("H", "damage", "DMG2", 1.5, True, hold=True)
    add("R", "report", "RCV", 0.6, False)
    pd.DataFrame(rows).to_csv(tmp_path / "ai1_results.csv", index=False)
    pd.DataFrame([{"dataset": "old_ada", "experiment_id": r["experiment_id"], "source_record": r["experiment_id"],
                   "damage_state": {"N1": "INT", "N2": "INT", "D1": "DMG1", "D2": "DMG2", "D3": "DMG3",
                                    "H": "DMG2", "R": "RCV"}[r["experiment_id"]],
                   "date": "", "temperature_c": "", "note": ""} for r in rows]).to_csv(
        tmp_path / "experiment_labels.csv", index=False)


def test_run_on_synthetic(tmp_path):
    _synthetic(tmp_path)
    out = tmp_path / "out"
    s = b.run(tmp_path, out, check_md5=False)
    r = s["result"]
    assert r["1_false_alarm"]["n"] == 2 and r["1_false_alarm"]["k"] == 0
    assert r["2_detection"]["n"] == 3 and r["2_detection"]["k"] == 2
    assert r["held"] == 1
    assert r["per_state_detection"]["DMG2"]["danger"] == 1
    assert r["5_ai1_agreement"] == {"ai1_true_ai2_normal": 0, "ai1_false_ai2_abnormal": 0}
    assert s["score_mismatch_rows"] == 0
    g = pd.read_csv(out / "b2_grades.csv")
    assert set(g.loc[g.experiment_id == "R", "group"]) == {"복구"}
    assert g.loc[g.experiment_id == "H", "grade"].item() == b.HELD
    with pytest.raises(SystemExit):
        b.run(tmp_path, out, check_md5=False)
    assert json.loads((out / "b2_summary.json").read_text())["rows"] == 7


def test_md5_mismatch_stops(tmp_path):
    _synthetic(tmp_path)
    with pytest.raises(b.InputError):
        b.run(tmp_path, tmp_path / "o")
