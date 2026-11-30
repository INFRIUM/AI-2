"""Synthetic checks for A1 public grade output (no real values)."""
import json

import pandas as pd
import pytest

from src.model_sets import a1_public_grade as p

STEP = p.STEP_US


def _synthetic(tmp_path):
    rows, labels = [], {}

    def add(version, eid, state, role, ratios, start_win=0):
        labels[eid] = state
        for i, r in enumerate(ratios):
            rows.append({"dataset": "hbta", "experiment_id": eid, "window_start_us": (start_win + i) * STEP,
                         "ai1_model": p.MODEL, "ai1_model_version": version, "anomaly_score": r * 10,
                         "ai1_threshold": 10, "score_ratio": r, "hold": False, "ai1_role": role})

    for v in ("1.0-40ch-R3", "1.0-40ch-R1"):
        add(v, "N", "UDS", "test_normal", [0.5, 0.6, 0.4, 0.7, 2.0, 0.3], start_win=40)
        add(v, "D", "DS1", "damage", [2, 3, 2, 3, 2, 3])
    pd.DataFrame(rows).to_csv(tmp_path / "ai1_results.csv", index=False)
    pd.DataFrame([{"dataset": "hbta", "experiment_id": e, "source_record": e, "damage_state": s,
                   "date": "", "temperature_c": "", "note": ""} for e, s in labels.items()]).to_csv(
        tmp_path / "experiment_labels.csv", index=False)


def test_run_on_synthetic(tmp_path):
    _synthetic(tmp_path)
    out = tmp_path / "out"
    s = p.run(tmp_path, out, check_md5=False)
    r = s["results"]["1.0-40ch-R3"]
    assert r["main"] is True and s["results"]["1.0-40ch-R1"]["main"] is False
    assert r["1_false_alarm_warning"] == {"k": 0, "n": 4, "rate": 0.0, "limit": 0.05}
    assert r["2_detection_warning"] == {"k": 4, "n": 4, "rate": 1.0, "limit": 0.80}
    assert r["3_order"]["pass"] is True
    assert r["5_false_alarm_caution_or_above"]["k"] == 1
    assert r["decision"] == "등급 산출 기준 충족"
    assert s["ratio_mismatch_rows"] == 0
    g = pd.read_csv(out / "a1_public_grades.csv")
    assert g["early"].sum() == 8
    assert "위험" not in set(g["grade"])
    with pytest.raises(SystemExit):
        p.run(tmp_path, out, check_md5=False)
    assert json.loads((out / "a1_public_summary.json").read_text())["rows"] == 24


def test_md5_mismatch_stops(tmp_path):
    _synthetic(tmp_path)
    with pytest.raises(p.InputError):
        p.run(tmp_path, tmp_path / "o")
