"""Synthetic checks for the B2 HW risk design (no real HW data)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.model_sets import b2_hw_risk as b

F1 = 8.0          # synthetic scale-model first mode
RATIO = 2.4       # f2 / f1
FS = 200


def decay(f1, f2, xl, rng, seconds=40, impact_s=3.0):
    t = np.arange(int(seconds * FS)) / FS
    tt = np.clip(t - impact_s, 0, None)
    on = (t >= impact_s).astype(float)
    m1 = on * np.exp(-0.01 * 2 * np.pi * f1 * tt) * np.sin(2 * np.pi * f1 * tt)
    m2 = on * np.exp(-0.01 * 2 * np.pi * f2 * tt) * np.sin(2 * np.pi * f2 * tt)
    sig = np.outer(m1, np.sin(np.pi * xl)) + 0.5 * np.outer(m2, np.sin(2 * np.pi * xl))
    return sig + 0.01 * rng.normal(size=sig.shape)


def _make(tmp_path, days=4, f2_ratio_known=True, seconds=40):
    rng = np.random.default_rng(5)
    xl = np.array([0.25, 0.5])
    pd.DataFrame({"channel": ["A1", "A3"], "x_over_L": xl}).to_csv(tmp_path / "sensors.csv", index=False)
    modes = {"f1_hz": F1}
    if f2_ratio_known:
        modes["f2_over_f1"] = RATIO
    (tmp_path / "hw_modes.json").write_text(json.dumps(modes))
    rows = []

    def add(mid, date, state, level, shift):
        f1 = F1 * (1 + shift) * (1 + 0.0005 * rng.normal())
        f2 = RATIO * F1 * (1 + shift) * (1 + 0.0005 * rng.normal())
        sig = pd.DataFrame(decay(f1, f2, xl, rng, seconds=seconds), columns=["A1", "A3"])
        sig.to_csv(tmp_path / f"{mid}.csv", index=False)
        rows.append({"measurement_id": mid, "file": f"{mid}.csv", "date": date, "state": state,
                     "damage_level": level, "fs": FS, "reassembled": 0})

    for d in range(days):
        for k in range(2):
            add(f"N{d}{k}", f"2026-12-0{d + 1}", "normal", 0, 0.0)
    for k in range(3):
        add(f"S{k}", "2026-12-08", "damage", 1, -0.003)   # small: below threshold
        add(f"B{k}", "2026-12-09", "damage", 2, -0.04)    # big: ~4 %
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)


def test_grade_and_score_bands():
    t = 1.0
    assert b.grade(1.0, t) == "정상" and b.grade(1.5, t) == "주의"
    assert b.grade(2.5, t) == "경고" and b.grade(3.5, t) == "위험"
    assert b.risk_score(1.0, t) == pytest.approx(26)
    assert b.risk_score(3.0, t) == pytest.approx(79)
    assert b.risk_score(9.0, t) == 100
    assert b.risk_score(2.0, 2.0) == pytest.approx(26)  # T scales the bands


def test_nperseg_rule():
    assert b.nperseg_for(200) == 1024     # 10 s * 200 = 2000 -> 1024
    assert b.nperseg_for(204.8) == 2048


def test_peak_hold_rules():
    f = np.linspace(0, 20, 401)
    p = np.ones_like(f); p[np.argmin(abs(f - 7.5))] = 2.0
    assert b.peak(f, p, 5, 10)[1] == "봉우리 세기 3 미만"
    p2 = np.ones_like(f); p2[f >= 9.99] = 100
    assert b.peak(f, p2, 5, 10)[1] == "봉우리가 탐색 대역 끝에 걸림"
    p3 = np.ones_like(f); p3[np.argmin(abs(f - 7.5))] = 100
    fr, h = b.peak(f, p3, 5, 10)
    assert h is None and abs(fr - 7.5) < 0.06


def test_run_on_synthetic(tmp_path):
    _make(tmp_path)
    s = b.run(tmp_path, tmp_path / "out")
    c = s["conditions"][0]
    assert c["base_days"] == ["2026-12-01", "2026-12-02"] and c["hold"] is None
    assert c["f2_channels"] == ["A1"]
    assert abs(c["mu_f1"] - F1) < 0.05 and abs(c["mu_f2"] - RATIO * F1) < 0.1
    assert c["threshold_pct"] == pytest.approx(1.0)
    r = s["result"]
    assert r["1_false_alarm_caution_or_above"]["k"] == 0 and r["1_false_alarm_caution_or_above"]["n"] == 4
    assert r["2_big_damage_caution_or_above"] == {"k": 3, "n": 3, "rate": 1.0, "limit": 0.80}
    assert r["4_small_damage"]["caution_or_above"]["k"] == 0
    assert r["3_order"]["pass"] is True    # small damage (-0.3 %) scores above normal, below big
    assert r["decision"] == "HW 검증 통과"
    g = pd.read_csv(tmp_path / "out" / "b2_hw_grades.csv")
    assert set(g.loc[g.group == "큰 손상", "grade"]) == {"위험"}
    with pytest.raises(SystemExit):
        b.run(tmp_path, tmp_path / "out")


def test_default_f2_band_and_short_decay_hold(tmp_path):
    _make(tmp_path, f2_ratio_known=False, seconds=30)
    s = b.run(tmp_path, tmp_path / "o")
    assert s["result"]["decision"] == "판정 불가"
    g = pd.read_csv(tmp_path / "o" / "b2_hw_grades.csv")
    assert (g["grade"] == b.HELD).all()


def test_too_few_days(tmp_path):
    _make(tmp_path, days=2)
    s = b.run(tmp_path, tmp_path / "o")
    assert s["conditions"][0]["hold"].startswith("정상 날짜 2일")
