"""Synthetic checks for the HW grade design v2 (no real HW data)."""
import json

import pandas as pd
import pytest

from src.model_sets import hw_grade as h

STEP = 10_240_000


def _make(tmp_path):
    rows, labels = [], []

    def lab(eid, state, level, date, re=0):
        labels.append({"experiment_id": eid, "damage_state": state, "damage_level": level, "date": date,
                       "reassembled": re})

    def a1(eid, role, ratios):
        for i, r in enumerate(ratios):
            rows.append({"experiment_id": eid, "window_start_us": i * STEP, "ai1_model": "A1_HW_ARMSD",
                         "ai1_model_version": "hw1", "ai1_role": role, "score_ratio": r, "hold": False})

    def b2(eid, role, r, hold=False):
        rows.append({"experiment_id": eid, "window_start_us": 0, "ai1_model": "B2_HW_FREQ",
                     "ai1_model_version": "hw1", "ai1_role": role, "score_ratio": r, "hold": hold,
                     "hold_reason": "short" if hold else None})

    lab("N1", "normal", 0, "2026-12-01"); lab("N3", "normal", 0, "2026-12-03", re=1)
    lab("S", "damage", 1, "2026-12-05"); lab("B", "damage", 2, "2026-12-06")
    a1("N1", "train", [0.3, 0.4, 0.5, 0.2])
    a1("N3", "test_normal", [0.5, 1.4, 0.6, 0.7, 0.4])
    a1("S", "damage", [1.2, 0.8, 1.1, 0.9, 1.3])
    a1("B", "damage", [3, 4, 5, 6, 7])
    b2("N1", "train", 0.2); b2("N3", "test_normal", 0.5); b2("S", "damage", 1.5)
    b2("B", "damage", 3.5); b2("B", "damage", 2.5)  # duplicate key -> must differ in window_start_us
    rows[-1]["window_start_us"] = 1
    rows.append({"experiment_id": "B", "window_start_us": 0, "ai1_model": "C9_OTHER", "ai1_model_version": "x",
                 "ai1_role": "damage", "score_ratio": 9, "hold": False})
    pd.DataFrame(rows).to_csv(tmp_path / "ai1_results.csv", index=False)
    pd.DataFrame(labels).to_csv(tmp_path / "experiment_labels.csv", index=False)


def test_run_on_synthetic(tmp_path):
    _make(tmp_path)
    s = h.run(tmp_path, tmp_path / "out", ai1_commit="abc1234")
    a = s["results"]["A1_HW_ARMSD hw1"]
    b = s["results"]["B2_HW_FREQ hw1"]
    assert a["1_false_alarm"] == {"k": 0, "n": 3, "rate": 0.0, "limit": 0.05}
    assert a["2_big_damage"] == {"k": 3, "n": 3, "rate": 1.0, "limit": 0.80}
    assert a["decision"] == "HW 적합"
    assert b["1_false_alarm"]["k"] == 0 and b["2_big_damage"]["k"] == 2
    assert b["4_small_damage"]["k"] == 1
    assert b["5_reassembly_false_alarm"]["n"] == 1
    assert s["ungraded_rows"] == 1 and s["ai1_commit"] == "abc1234"
    g = pd.read_csv(tmp_path / "out" / "hw_grades.csv")
    assert set(g.loc[(g.ai1_model == "B2_HW_FREQ") & (g.group == "큰 손상"), "grade"]) == {"위험", "경고"}
    assert "위험" not in set(g.loc[g.ai1_model == "A1_HW_ARMSD", "grade"])
    with pytest.raises(SystemExit):
        h.run(tmp_path, tmp_path / "out", ai1_commit="abc1234")


def test_missing_label_column_stops(tmp_path):
    _make(tmp_path)
    lab = pd.read_csv(tmp_path / "experiment_labels.csv").drop(columns=["damage_level"])
    lab.to_csv(tmp_path / "experiment_labels.csv", index=False)
    with pytest.raises(h.InputError):
        h.run(tmp_path, tmp_path / "o", ai1_commit="x")


def test_no_test_normal_is_undecidable(tmp_path):
    _make(tmp_path)
    r = pd.read_csv(tmp_path / "ai1_results.csv")
    r = r[r.ai1_role != "test_normal"]
    r.to_csv(tmp_path / "ai1_results.csv", index=False)
    s = h.run(tmp_path, tmp_path / "o", ai1_commit="x")
    assert s["results"]["A1_HW_ARMSD hw1"]["decision"] == "판정 불가"
    assert json.loads((tmp_path / "o" / "hw_summary.json").read_text())["results"]
