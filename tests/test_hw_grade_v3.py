"""Synthetic checks for the HW grade design v3 (no real HW data)."""
import pandas as pd
import pytest

from src.model_sets import hw_grade_v3 as h

STEP = 10_240_000


def _make(tmp_path, n_normal=20, n_big=10, fa_hits=1):
    rows, labels = [], []

    def lab(eid, bridge, level, date, re=0):
        labels.append({"experiment_id": eid, "bridge": bridge, "damage_state": "normal" if level == 0 else "damage",
                       "damage_level": level, "date": date, "reassembled": re})

    def b2(eid, role, r, hold=False):
        rows.append({"experiment_id": eid, "window_start_us": 0, "ai1_model": "B2_HW_FREQ",
                     "ai1_model_version": "hw1", "ai1_role": role, "score_ratio": r, "hold": hold})

    for i in range(4):
        lab(f"T{i}", "TRUSS", 0, "2026-12-10"); b2(f"T{i}", "train", 0.3)
    for i in range(n_normal):
        day = "2026-12-12" if i % 2 else "2026-12-13"
        lab(f"N{i}", "TRUSS", 0, day, re=int(i == 0)); b2(f"N{i}", "test_normal", 1.5 if i < fa_hits else 0.4)
    for i in range(5):
        lab(f"S{i}", "TRUSS", 1, "2026-12-14"); b2(f"S{i}", "damage", 0.9 if i else 1.2)
    for i in range(n_big):
        lab(f"B{i}", "TRUSS", 2, "2026-12-15"); b2(f"B{i}", "damage", 3.5 if i else 0.8)
    # A1 on BOX with too few windows -> data shortage
    lab("AN", "BOX", 0, "2026-12-12"); lab("AB", "BOX", 1, "2026-12-15")
    for i in range(6):
        rows.append({"experiment_id": "AN", "window_start_us": i * STEP, "ai1_model": "A1_HW", "ai1_model_version": "hw1",
                     "ai1_role": "test_normal", "score_ratio": 0.5, "hold": False})
        rows.append({"experiment_id": "AB", "window_start_us": i * STEP, "ai1_model": "A1_HW", "ai1_model_version": "hw1",
                     "ai1_role": "damage", "score_ratio": 3.0, "hold": False})
    pd.DataFrame(rows).to_csv(tmp_path / "ai1_results.csv", index=False)
    pd.DataFrame(labels).to_csv(tmp_path / "experiment_labels.csv", index=False)


def test_states_and_min_counts(tmp_path):
    _make(tmp_path)
    s = h.run(tmp_path, tmp_path / "out", ai1_commit="abc")
    r = s["results"]
    b2 = r["TRUSS B2_HW_FREQ hw1"]
    assert b2["1_false_alarm"] == {"k": 1, "n": 20, "rate": 0.05, "limit": 0.05}
    assert b2["2_big_damage"]["k"] == 9 and b2["2_big_damage"]["n"] == 10
    assert b2["3_order_median"]["pass"] is True
    assert b2["state"] == "HW 적합"
    assert set(b2["5_false_alarm_by_day"]) == {"2026-12-12", "2026-12-13"}
    assert b2["4_small_damage_by_level"][1]["k"] == 1
    assert r["BOX A1_HW hw1"]["state"] == "데이터 부족"
    assert r["TRUSS A1"]["state"] == "검증 미실시" and r["BOX B2"]["state"] == "검증 미실시"
    with pytest.raises(SystemExit):
        h.run(tmp_path, tmp_path / "out", ai1_commit="abc")


def test_too_few_normal_is_shortage(tmp_path):
    _make(tmp_path, n_normal=19, fa_hits=0)
    s = h.run(tmp_path, tmp_path / "o", ai1_commit="x")
    assert s["results"]["TRUSS B2_HW_FREQ hw1"]["state"] == "데이터 부족"


def test_two_false_alarms_fail(tmp_path):
    _make(tmp_path, fa_hits=2)
    s = h.run(tmp_path, tmp_path / "o", ai1_commit="x")
    assert s["results"]["TRUSS B2_HW_FREQ hw1"]["state"] == "HW 부적합"


def test_per_impact_labels_same_result(tmp_path):
    _make(tmp_path)
    a = h.run(tmp_path, tmp_path / "a", ai1_commit="x")["results"]
    res = pd.read_csv(tmp_path / "ai1_results.csv")
    lab = pd.read_csv(tmp_path / "experiment_labels.csv")
    res[["experiment_id", "window_start_us"]].merge(lab, on="experiment_id").to_csv(
        tmp_path / "experiment_labels.csv", index=False)
    b = h.run(tmp_path, tmp_path / "b", ai1_commit="x")["results"]
    assert a == b


def test_per_impact_labels_missing_row_stops(tmp_path):
    _make(tmp_path)
    res = pd.read_csv(tmp_path / "ai1_results.csv")
    lab = pd.read_csv(tmp_path / "experiment_labels.csv")
    res[["experiment_id", "window_start_us"]].merge(lab, on="experiment_id").iloc[1:].to_csv(
        tmp_path / "experiment_labels.csv", index=False)
    with pytest.raises(h.InputError):
        h.run(tmp_path, tmp_path / "o", ai1_commit="x")


def test_bridge_column_required(tmp_path):
    _make(tmp_path)
    pd.read_csv(tmp_path / "experiment_labels.csv").drop(columns=["bridge"]).to_csv(
        tmp_path / "experiment_labels.csv", index=False)
    with pytest.raises(h.InputError):
        h.run(tmp_path, tmp_path / "o", ai1_commit="x")


def test_demo_label(tmp_path):
    _make(tmp_path)
    s = h.run(tmp_path, tmp_path / "o", ai1_commit="x", demo=True)
    assert s["demo"] is True and s["status"] == h.DEMO_STATUS
    g = pd.read_csv(tmp_path / "o" / "hw_grades.csv")
    assert set(g["status"]) == {h.DEMO_STATUS}
