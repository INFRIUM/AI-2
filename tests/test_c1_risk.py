"""Synthetic checks for the C1 risk design (no real values)."""
import json

import pandas as pd
import pytest

from src.model_sets import c1_risk as c


def test_score_points():
    assert c.score(0) == 0
    assert c.score(2) == pytest.approx(26)
    assert c.score(3) == pytest.approx(49)
    assert c.score(4) == pytest.approx(72)
    assert c.score(10) == 79
    assert c.score(-3) == pytest.approx(49)
    assert c.score(None) is None


def test_grades_follow_paper_and_no_danger():
    assert c.grade(2.0) == "정상"
    assert c.grade(2.01) == "주의"
    assert c.grade(3.0) == "주의"
    assert c.grade(3.01) == "경고"
    assert c.grade(50) == "경고"
    assert c.grade(5, hold=True) == c.HELD
    assert c.grade(float("nan")) == c.HELD


def _synthetic(tmp_path):
    rows, states = [], {}
    def add(eid, role, state, z, hold=False):
        states[eid] = state
        rows.append({"dataset": "vanersborg", "experiment_id": eid, "window_start_us": 0,
                     "ai1_model": c.MODEL, "ai1_model_version": "1.1", "anomaly_score": z,
                     "ai1_anomaly": "" if hold else (abs(z) > 3), "hold": hold,
                     "hold_reason": "short" if hold else "", "top_sensor": "SG10", "ai1_role": role,
                     "ind_z_sg9": 0.5, "ind_z_sg10": -z})
    add("N1", "test_normal", "PRE", 1.0)
    add("N2", "test_normal", "PRE", 2.5)
    add("NH", "test_normal", "PRE", 4.0, hold=True)
    add("P1", "damage", "POST", 5.0)
    add("P2", "damage", "POST", 2.8)
    add("D", "damage", "DUR", 6.0)
    pd.DataFrame(rows).to_csv(tmp_path / "ai1_results.csv", index=False)
    pd.DataFrame([{"dataset": "vanersborg", "experiment_id": e, "source_record": e, "damage_state": s,
                   "date": "", "temperature_c": "", "note": ""} for e, s in states.items()]).to_csv(
        tmp_path / "experiment_labels.csv", index=False)


def test_run_on_synthetic(tmp_path):
    _synthetic(tmp_path)
    out = tmp_path / "out"
    s = c.run(tmp_path, out, check_md5=False)
    r = s["result"]
    assert r["1_false_alarm_warning"] == {"k": 0, "n": 2, "rate": 0.0, "limit": 0.05, "pass": True}
    assert r["2_detection_warning"]["k"] == 1 and r["2_detection_warning"]["n"] == 2
    assert r["report_caution_or_above"]["false_alarm"]["k"] == 1
    assert r["report_caution_or_above"]["detection"]["k"] == 2
    assert r["report_false_alarm_including_held"] == {"k": 1, "n": 3, "rate": pytest.approx(1 / 3)}
    assert r["held"] == 1
    assert r["5_ai1_agreement"] == {"ai1_true_ai2_not_warning": 0, "ai1_false_ai2_warning": 0}
    assert s["score_mismatch_rows"] == 0
    g = pd.read_csv(out / "c1_grades.csv")
    assert "위험" not in set(g["grade"])
    assert set(g.loc[g.experiment_id == "D", "group"]) == {"파단 중"}
    with pytest.raises(SystemExit):
        c.run(tmp_path, out, check_md5=False)
    assert json.loads((out / "c1_summary.json").read_text())["rows"] == 6


def test_md5_mismatch_stops(tmp_path):
    _synthetic(tmp_path)
    with pytest.raises(c.InputError):
        c.run(tmp_path, tmp_path / "o")
